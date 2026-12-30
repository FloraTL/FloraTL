import type { BackgroundPatch, CaptureRect, ImageRegion, LayoutShape, PartialTranslation } from "../shared/types";
import { OVERLAY_LETTER_SPACING, BREAKS, fitBalloonText, textWidthUnits, type BalloonText } from "./balloonText";
import { letters, OVERLAY_LINE_HEIGHT, writtenIn } from "./letters";
import { canBreak, piecesOf } from "./wordBreaks";
import { canvasRevision, clippedRect, drawnRect, imageKey, intersect, isBlank, pagedCanvases, targetAt, type ImageTarget } from "./imageTargets";
import { fill, texts } from "../shared/texts";

const ATTR = "data-wit-overlay";
const REGION = "region";
const COVER = "cover";
const TOOLBAR = "toolbar";
const MIN_OVERLAY_FONT_SIZE = 9;
// Large manga dialogue and sound effects regularly exceed 22px in the
// captured viewport. Keep only a generous safety ceiling here; the OCR source
// size and the measured source glyph box remain the effective limits.
const MAX_OVERLAY_FONT_SIZE = 72;
// Korean says the same in fewer, wider lines, so it can be a little larger than
// the original lettering and still fit most balloons at one common size.
const LETTER_SCALE = 1.15;
// Vertical lettering leaves the sides of its balloon free, which Korean lines can
// use. Beyond this size, texts that were equally large differ too much.
const BALLOON_SCALE = 1.3;
// Lettering on artwork stands in a narrow column. Korean lines are used there
// only while they keep this share of the original size.
const LINES_KEEP = 0.7;
// A shape in which the text gets much smaller than in the lettering's own box
// is not the whole balloon, for example paper with drawn shading.
const SHAPE_KEEPS = 0.75;
// Lettering of one size stays one size, unless that costs more than this.
const COMMON_SIZE = 0.85;
const visualIds = new WeakMap<Element, number>();
let nextVisualId = 1;
let pageWatchTimer = 0;
let translatedView = true;

/** One translation on the page, pinned to the picture it was read from. */
interface ShownRegion {
  element: HTMLElement;
  /** What hides the original lettering. It lies below the text of every balloon, not only of its own. */
  cover: HTMLElement;
  region: ImageRegion;
  /** Viewport box and scroll position at capture time. */
  box: CaptureRect;
  scroll: { x: number; y: number };
  target?: ImageTarget;
  /** False when the lettering was cut off by the edge of the screen. */
  complete: boolean;
  /** What it was drawn from, to draw it again in another font. */
  capture: { scaleX: number; scaleY: number; viewport: CaptureViewport };
  page: PageProgress;
}
let shown: ShownRegion[] = [];
let trackTimer = 0;
let trackFrame = 0;

/** Balloons of one page shown so far, by region id. */
export type PageProgress = Map<string, ShownRegion>;

export interface ReplacementPlan { replaced: ShownRegion[]; kept: CaptureRect[] }

type OverlayBox = ImageRegion["box"];

export interface CaptureViewport {
  scrollX: number;
  scrollY: number;
  width: number;
  height: number;
}

function clamp(value: number, minimum: number, maximum: number): number {
  return Math.max(minimum, Math.min(maximum, value));
}

export function resolveOverlayTextBox(
  region: ImageRegion,
): OverlayBox {
  // New responses locate actual ink inside the OCR polygons. Older servers
  // used text_box for a whole balloon, which may be shared by two dialogues;
  // accept a refined box only with a restoration patch and within its source.
  const refined = region.background_patch && region.text_box;
  const source = region.box;
  // Writing on a sign, which is turned after it was laid out, reaches beyond its source.
  const turned = refined && isTurned(region);
  const box = turned ? refined : refined && [refined.x, refined.y, refined.width, refined.height].every(Number.isFinite)
    // A speck is not the lettering.
    && refined.width > 0 && refined.width * refined.height > 0.1 * source.width * source.height
    && refined.x >= source.x && refined.y >= source.y
    && refined.x + refined.width <= source.x + source.width + 0.01
    && refined.y + refined.height <= source.y + source.height + 0.01 ? refined : source;
  // Not clamped to the screen: a comic page may continue below or beside it.
  return { x: box.x, y: box.y, width: Math.max(1, box.width), height: Math.max(1, box.height) };
}

function isTurned(region: ImageRegion): boolean {
  return Number.isFinite(region.text_angle ?? NaN) && Boolean(region.text_angle);
}

function usesSpacedWords(text: string): boolean {
  // Hangul must stay together up to a space, including in vertical dialogue.
  // Japanese and Chinese normally permit breaks between ideographs.
  return /\p{Script=Hangul}/u.test(text)
    || !/[\p{Script=Han}\p{Script=Hiragana}\p{Script=Katakana}]/u.test(text);
}

/** Marks where a word may be broken in text that the browser lays out. */
const MAY_BREAK = "\u200b";

/** The text for a plain box, with breaks inside long words if it would be tiny without them. */
function breakable(text: string, width: number, height: number, ceiling: number): string {
  if (!/\p{Script=Hangul}/u.test(text) || !canBreak(text)) return text;
  let chosen = text, size = estimateOverlayFontSize(text, width, height, 0, ceiling, 1);
  for (const { breaking, below, gain, most } of BREAKS) {
    if (size >= ceiling * below) break;
    const broken = text.split(/(\s+)/u).map(part => /\s/u.test(part) ? part
      : piecesOf(part, breaking).map(piece => piece.text).join(MAY_BREAK)).join("");
    const larger = Math.min(estimateOverlayFontSize(broken, width, height, 0, ceiling, 1), ceiling * most);
    if (larger > size * gain) { chosen = broken; size = larger; }
  }
  return chosen;
}

function estimatedLineCount(text: string, unitsPerLine: number): number {
  if (!usesSpacedWords(text)) return Math.ceil(Math.max(1, textWidthUnits(text)) / unitsPerLine);
  const words = text.trim().split(/\s+/u).filter(Boolean).flatMap(word =>
    word.split(MAY_BREAK).map((piece, index) => ({ piece, gap: index ? 0 : 0.35 })));
  let lines = 1, used = 0;
  for (const { piece, gap } of words) {
    const units = textWidthUnits(piece);
    if (units > unitsPerLine) return Infinity;
    const next = used ? used + gap + units : units;
    if (next > unitsPerLine) {
      lines += 1;
      used = units;
    } else used = next;
  }
  return lines;
}

export function estimateOverlayFontSize(
  text: string,
  width: number,
  height: number,
  padding: number,
  maximumFontSize: number = MAX_OVERLAY_FONT_SIZE,
  minimumFontSize: number = MIN_OVERLAY_FONT_SIZE,
): number {
  const innerWidth = Math.max(1, width - padding * 2);
  const innerHeight = Math.max(1, height - padding * 2);
  let low = minimumFontSize;
  let high = Math.min(Math.max(minimumFontSize, maximumFontSize), innerHeight / OVERLAY_LINE_HEIGHT);
  let best = minimumFontSize;

  for (let attempt = 0; attempt < 14; attempt += 1) {
    const candidate = (low + high) / 2;
    const unitsPerLine = Math.max(1, innerWidth / candidate);
    const lineCount = estimatedLineCount(text, unitsPerLine);
    const requiredHeight = lineCount * candidate * OVERLAY_LINE_HEIGHT;
    if (requiredHeight <= innerHeight - 0.5) {
      best = candidate;
      low = candidate;
    } else {
      high = candidate;
    }
  }
  return Math.floor(best * 4) / 4;
}

export function renderedTextFits(
  availableWidth: number,
  availableHeight: number,
  scrollWidth: number,
  scrollHeight: number,
): boolean {
  // client/scroll sizes are integer CSS pixels. A 100%-sized inline or block
  // axis legitimately reports exact equality, so subtracting a fractional
  // safety margin makes every size fail and collapses the text to 9px.
  return scrollWidth <= availableWidth && scrollHeight <= availableHeight;
}

/** The largest size for the translation, with the enlargement that the user chose. */
function overlayFontCeiling(region: ImageRegion, sourceWidth: number, sourceHeight: number): number {
  return Math.max(MIN_OVERLAY_FONT_SIZE, sourceFontCeiling(region, sourceWidth, sourceHeight) * letters().larger);
}

function sourceFontCeiling(region: ImageRegion, sourceWidth: number, sourceHeight: number): number {
  const orientation = region.orientation ?? "horizontal";
  const sourceScale = orientation === "vertical"
    ? sourceWidth / Math.max(1, region.box.width)
    : sourceHeight / Math.max(1, region.box.height);
  if (region.letter_size) {
    return clamp(region.letter_size * LETTER_SCALE * sourceScale, MIN_OVERLAY_FONT_SIZE, MAX_OVERLAY_FONT_SIZE);
  }
  if (typeof region.source_font_size === "number" && Number.isFinite(region.source_font_size) && region.source_font_size > 0) {
    return clamp(region.source_font_size * sourceScale, MIN_OVERLAY_FONT_SIZE, MAX_OVERLAY_FONT_SIZE);
  }
  const sourceUnits = Math.max(1, textWidthUnits(region.source_text));
  const inferredGlyphSize = orientation === "vertical"
    ? Math.sqrt((sourceWidth * sourceHeight) / sourceUnits) * 0.75
    : sourceHeight * 0.78;
  return clamp(inferredGlyphSize, MIN_OVERLAY_FONT_SIZE, MAX_OVERLAY_FONT_SIZE);
}

/** Size of the original lettering on the screen, where it was measured. */
function originalSize(region: ImageRegion, ceiling: number): number {
  return ceiling / letters().larger / (region.letter_size ? LETTER_SCALE : 1);
}

function placeInBalloon(text: string, shape: LayoutShape, scaleX: number, scaleY: number, ceiling: number): BalloonText | null {
  return fitBalloonText(text, {
    y: shape.y * scaleY, row_height: shape.row_height * scaleY,
    spans: shape.spans.map(([left, right]) => [left * scaleX, right * scaleX]),
  }, ceiling);
}

/** Place Korean lines inside the balloon that held vertical Japanese. */
function balloonText(region: ImageRegion, scaleX: number, scaleY: number): BalloonText | null {
  const shape = region.layout_shape, width = region.box.width * scaleX, height = region.box.height * scaleY;
  if (!shape?.spans.length || !usesSpacedWords(region.translated_text)) return null;
  const usual = overlayFontCeiling(region, width, height);
  const ceiling = region.letter_size && region.orientation === "vertical" ? usual * BALLOON_SCALE / LETTER_SCALE : usual;
  const placed = placeInBalloon(region.translated_text, shape, scaleX, scaleY, ceiling);
  const beside = estimateOverlayFontSize(region.translated_text, width, height, 0, ceiling, 1);
  return placed && placed.fontSize < SHAPE_KEEPS * beside ? null : placed;
}

/**
 * Korean is read left to right, so vertical Japanese is replaced by lines in
 * the balloon. Lettering outside a balloon has only its own narrow column;
 * there it stays vertical if lines would be much smaller than the original.
 */
function readsLeftToRight(region: ImageRegion, balloon: BalloonText | null, scaleX: number, scaleY: number): boolean {
  if ((region.orientation ?? "horizontal") !== "vertical") return true;
  if (!usesSpacedWords(region.translated_text)) return false;
  const width = region.box.width * scaleX, height = region.box.height * scaleY;
  const ceiling = overlayFontCeiling(region, width, height);
  const lines = balloon?.fontSize ?? estimateOverlayFontSize(region.translated_text, width, height, 0, ceiling, 1);
  const enough = balloon ? MIN_OVERLAY_FONT_SIZE : Math.max(MIN_OVERLAY_FONT_SIZE, LINES_KEEP * originalSize(region, ceiling));
  if (lines >= enough) return true;
  const column = estimateOverlayFontSize(region.translated_text, height, width, 0, ceiling, 1);
  return lines * 1.3 >= column;
}

function fitRenderedText(
  container: HTMLElement,
  text: HTMLElement,
  startingFontSize: number,
  padding: number,
  metadataTarget: HTMLElement = container,
  /** Share of the font size by which glyph boxes may rise above their line. */
  ascent = 0,
): number {
  const availableWidth = container.clientWidth - padding * 2;
  const availableHeight = container.clientHeight - padding * 2;
  let fontSize = startingFontSize;
  const fits = () => {
    if (!renderedTextFits(availableWidth, availableHeight, text.scrollWidth, text.scrollHeight)) return false;
    // Flex centering and vertical glyphs can overflow the start edge without
    // increasing scrollWidth/scrollHeight. Measure the actual text fragments.
    const bounds = container.getBoundingClientRect();
    const range = document.createRange();
    range.selectNodeContents(text);
    if (typeof range.getClientRects !== 'function') return true;
    const slack = .5 + ascent * Number.parseFloat(text.style.fontSize);
    return [...range.getClientRects()].every(rect => rect.left >= bounds.left - .5
      && rect.top >= bounds.top - slack && rect.right <= bounds.right + .5 && rect.bottom <= bounds.bottom + slack);
  };

  // JSDOM has no layout engine, while a real page reports client/scroll
  // dimensions synchronously after insertion. The estimator above remains the
  // deterministic fallback for tests and the rendered measurement handles
  // differences between Latin, Hangul, and the page's actual font metrics.
  if (availableWidth > 0 && availableHeight > 0
    && !fits()) {
    // Prefer the readable estimate, but never clip a long translation just
    // because the original text footprint needs a font smaller than 9px.
    let low = 0.25, high = startingFontSize;
    fontSize = low;
    for (let attempt = 0; attempt < 16; attempt += 1) {
      const candidate = (low + high) / 2;
      text.style.fontSize = `${candidate}px`;
      if (fits()) {
        fontSize = candidate;
        low = candidate;
      } else high = candidate;
    }
  }
  const fitted = Math.max(0.25, Math.floor(fontSize * 4) / 4);
  text.style.fontSize = `${fitted}px`;
  metadataTarget.style.fontSize = `${fitted}px`;
  metadataTarget.dataset.fittedFontSize = String(fitted);
  return fitted;
}

/** Smaller text always fits where larger text did. */
function setFontSize(element: HTMLElement, text: HTMLElement | null, wanted: number): void {
  const size = Math.max(0.25, Math.floor(wanted * 4) / 4);
  element.dataset.fittedFontSize = String(size);
  element.style.fontSize = `${size}px`;
  if (text) text.style.fontSize = `${size}px`;
}

/** Give vertical lettering that had one size in the original one size again. */
function useCommonSizes(items: Iterable<ShownRegion>): void {
  const groups = new Map<number, HTMLElement[]>();
  for (const { element, region } of items) {
    if (element.dataset.orientation !== "vertical" || !region.letter_size) continue;
    groups.set(region.letter_size, [...groups.get(region.letter_size) ?? [], element]);
  }
  for (const elements of groups.values()) {
    const sizes = elements.map(element => Number(element.dataset.fittedFontSize));
    const common = Math.max(Math.min(...sizes), COMMON_SIZE * Number(elements[0].dataset.originalSize));
    elements.forEach((element, index) => {
      if (sizes[index] <= common) return;
      setFontSize(element, element.querySelector<HTMLElement>("[data-wit-text-layer] > span"), common);
    });
  }
}

function stopPageWatch(): void {
  if (pageWatchTimer) window.clearInterval(pageWatchTimer);
  pageWatchTimer = 0;
}

function visualId(element: Element): number {
  let id = visualIds.get(element);
  if (!id) {
    id = nextVisualId++;
    visualIds.set(element, id);
  }
  return id;
}

const visibleCanvasPages = () => pagedCanvases().filter(({ rect }) =>
  rect.x + rect.width > 0 && rect.x < innerWidth && rect.y + rect.height > 0 && rect.y < innerHeight);

/** Where the visible pages stand, and whether all of them are drawn and can be read. */
export function visibleCanvasPlaces(): { places: string; drawn: boolean } {
  const visible = visibleCanvasPages();
  return {
    places: visible.map(({ rect }) => [rect.x, rect.y, rect.width, rect.height].map(Math.round).join(" ")).join(","),
    drawn: visible.length > 0 && visible.every(({ canvas }) => !isBlank(canvas)),
  };
}

export function visibleCanvasPageSignature(): string | null {
  const visible = visibleCanvasPages();
  if (!visible.length) return null;
  return visible
    .sort((left, right) => left.rect.x - right.rect.x)
    .map(({ canvas }) => `${visualId(canvas)}.${canvasRevision(canvas)}`)
    .join(",");
}

function watchForCanvasPageChange(): void {
  stopPageWatch();
  const original = visibleCanvasPageSignature();
  if (!original) return;
  let candidate = original;
  let confirmations = 0;
  pageWatchTimer = window.setInterval(() => {
    const current = visibleCanvasPageSignature() ?? "";
    // Pages may also have been put below each other, or be out of sight.
    if (current === original || (!current && pagedCanvases().length)) {
      candidate = original;
      confirmations = 0;
      return;
    }
    if (current === candidate) confirmations += 1;
    else {
      candidate = current;
      confirmations = 1;
    }
    if (confirmations >= 2) clearOverlays();
  }, 200);
}

/** Where a translation belongs now, in viewport coordinates. */
function currentBox({ box, scroll, target }: ShownRegion): CaptureRect {
  if (!target) return { ...box, x: box.x + scroll.x - window.scrollX, y: box.y + scroll.y - window.scrollY };
  const now = drawnRect(target.element), then = target.rect;
  const scaleX = now.width / then.width, scaleY = now.height / then.height;
  return {
    x: now.x + (box.x - then.x) * scaleX, y: now.y + (box.y - then.y) * scaleY,
    width: box.width * scaleX, height: box.height * scaleY,
  };
}

function contains(outer: CaptureRect, inner: CaptureRect): boolean {
  return inner.x >= outer.x && inner.y >= outer.y
    && inner.x + inner.width <= outer.x + outer.width && inner.y + inner.height <= outer.y + outer.height;
}

/**
 * Decide before a new capture what it will replace. Lettering that was read
 * whole earlier and is now cut off by the screen edge is kept as it is.
 */
export function planReplacement(areas: CaptureRect[]): ReplacementPlan {
  const plan: ReplacementPlan = { replaced: [], kept: [] };
  for (const item of shown) {
    const box = currentBox(item);
    if (!areas.some(area => intersect(area, box))) continue;
    if (item.complete && !areas.some(area => contains(area, box))) plan.kept.push(box);
    else plan.replaced.push(item);
  }
  return plan;
}

function forget(items: ShownRegion[]): void {
  items.forEach(item => { item.element.remove(); item.cover.remove(); });
  shown = shown.filter(item => !items.includes(item));
}

/** Follow pictures that scroll, slide or shift; drop those that are gone. */
function followPictures(): void {
  forget(shown.filter(({ target }) => target
    && (!target.element.isConnected || imageKey(target.element) !== target.key)));
  const clips = new Map<Element, CaptureRect | null>();
  for (const item of shown) {
    if (!item.target) continue;
    const { element, cover, box, scroll, target } = item;
    const place = (style: Partial<CSSStyleDeclaration>) => [element, cover].forEach(layer => Object.assign(layer.style, style));
    const now = currentBox(item);
    if (!clips.has(target.element)) clips.set(target.element, clippedRect(target.element));
    const clip = now.width > 0 && now.height > 0 ? clips.get(target.element) : null;
    // Not `visibility`: the layers inside reset every inherited property.
    if (!clip || !intersect(clip, now)) { place({ clipPath: "inset(100%)" }); continue; }
    // Cut off where the viewer cuts off the picture, not at the edge of the text.
    const whole = target.element.getBoundingClientRect();
    const cut = clip.x > whole.left + 1 || clip.y > whole.top + 1
      || clip.x + clip.width < whole.right - 1 || clip.y + clip.height < whole.bottom - 1;
    place({ clipPath: cut ? `inset(${[
      (clip.y - now.y) * box.height / now.height, (now.x + now.width - clip.x - clip.width) * box.width / now.width,
      (now.y + now.height - clip.y - clip.height) * box.height / now.height, (clip.x - now.x) * box.width / now.width,
    ].map(value => `${value.toFixed(1)}px`).join(" ")})` : "none" });
    const moveX = now.x + window.scrollX - box.x - scroll.x, moveY = now.y + window.scrollY - box.y - scroll.y;
    const scaleX = now.width / box.width, scaleY = now.height / box.height;
    const still = Math.abs(moveX) < 0.5 && Math.abs(moveY) < 0.5
      && Math.abs(scaleX - 1) < 0.005 && Math.abs(scaleY - 1) < 0.005;
    place({ transform: still ? "none" : `translate(${moveX}px, ${moveY}px) scale(${scaleX}, ${scaleY})` });
  }
  if (!shown.length) clearOverlays();
}

function picturePlaces(): string {
  return [...new Set(shown.map(item => item.target?.element))].map(element => {
    const rect = element?.getBoundingClientRect();
    return rect ? `${rect.left},${rect.top},${rect.width}` : "";
  }).join(";");
}

let places = "", stillFrames = 0;
/** Some viewers slide their pages without any scroll event: watch until they rest. */
function followSoon(): void {
  stillFrames = 0;
  places = "";
  trackFrame ||= requestAnimationFrame(followFrame);
}

function followFrame(): void {
  const now = picturePlaces();
  if (now === places) stillFrames += 1;
  else { places = now; stillFrames = 0; followPictures(); }
  trackFrame = shown.length && stillFrames < 20 ? requestAnimationFrame(followFrame) : 0;
}

const MOVING = ["scroll", "wheel", "touchmove", "keydown", "transitionrun"] as const;

function startFollowing(): void {
  if (trackTimer) return;
  trackTimer = window.setInterval(() => {
    followPictures();
    if (picturePlaces() !== places) followSoon();
  }, 250);
  for (const name of MOVING) document.addEventListener(name, followSoon, { capture: true, passive: true });
}

function stopFollowing(): void {
  window.clearInterval(trackTimer);
  if (trackFrame) cancelAnimationFrame(trackFrame);
  trackTimer = trackFrame = 0;
  for (const name of MOVING) document.removeEventListener(name, followSoon, { capture: true });
}

export function clearOverlays(): void {
  stopPageWatch();
  stopFollowing();
  shown = [];
  document.querySelectorAll(`[${ATTR}]`).forEach(node => node.remove());
}

function makeViewButton(label: string, translated: boolean): HTMLButtonElement {
  const button = document.createElement("button");
  button.type = "button";
  button.textContent = label;
  button.dataset.translated = String(translated);
  Object.assign(button.style, {
    appearance: "none", border: "0", borderRadius: "8px", padding: "8px 12px", cursor: "pointer",
    font: "700 13px/1 system-ui, 'Noto Sans KR', sans-serif", transition: "background .15s, color .15s"
  });
  button.onclick = event => {
    event.stopPropagation();
    setOverlayVisibility(translated);
  };
  return button;
}

function updateToolbar(translated: boolean): void {
  document.querySelectorAll<HTMLButtonElement>(`[${ATTR}="${TOOLBAR}"] button[data-translated]`).forEach(button => {
    const selected = button.dataset.translated === String(translated);
    button.style.background = selected ? "#1d6a53" : "#eef5f0";
    button.style.color = selected ? "#ffffff" : "#334155";
  });
}

function showReadingPanel(): void {
  const existing = document.querySelector(`[${ATTR}="reader"]`);
  if (existing) { existing.remove(); return; }
  const panel = document.createElement('section');
  panel.setAttribute(ATTR, 'reader'); panel.setAttribute('role', 'region'); panel.setAttribute('aria-label', texts().page.read);
  Object.assign(panel.style, {all:'initial',position:'fixed',right:'18px',top:'18px',width:'min(420px, calc(100vw - 36px))',maxHeight:'calc(100vh - 100px)',overflowY:'auto',boxSizing:'border-box',padding:'18px',background:'#fff',color:'#111827',border:'1px solid #94a3b8',borderRadius:'12px',boxShadow:'0 5px 22px #0005',zIndex:'2147483647',pointerEvents:'auto',font:'18px/1.65 system-ui, sans-serif'});
  const close = document.createElement('button'); close.textContent=texts().page.closeLarge;close.type='button';
  close.style.cssText='all:initial;display:block;padding:8px 12px;background:#e2e8f0;border-radius:8px;cursor:pointer;font:600 14px system-ui;color:#111827';
  close.onclick=()=>panel.remove();panel.append(close);
  const heading=document.createElement('p');heading.textContent=texts().page.largeText;
  heading.style.cssText='all:initial;display:block;margin:12px 0;font:14px/1.5 system-ui;color:#475569';panel.append(heading);
  shown.forEach(({region},index)=>{
    const paragraph=document.createElement('p');paragraph.lang=writtenIn();paragraph.textContent=`${index+1}. ${region.translated_text}`;
    paragraph.style.cssText='all:initial;display:block;margin:14px 0;padding-bottom:12px;border-bottom:1px solid #e2e8f0;font:18px/1.65 system-ui,sans-serif;color:#111827;word-break:keep-all;overflow-wrap:anywhere;white-space:pre-wrap';
    panel.append(paragraph);
  });
  panel.onkeydown=event=>{if(event.key==='Escape'){event.stopPropagation();panel.remove();}};
  document.documentElement.append(panel);close.focus();
}

function showToolbar(): void {
  document.querySelector(`[${ATTR}="${TOOLBAR}"]`)?.remove();
  const toolbar = document.createElement("div");
  toolbar.setAttribute(ATTR, TOOLBAR);
  Object.assign(toolbar.style, {
    position: "fixed", right: "18px", bottom: "18px", display: "flex", gap: "5px", padding: "5px",
    background: "#ffffff", border: "1px solid #cbd5e1", borderRadius: "12px",
    boxShadow: "0 5px 18px rgba(15,23,42,.28)", zIndex: "2147483647", pointerEvents: "auto"
  });
  toolbar.append(makeViewButton(texts().page.translation, true), makeViewButton(texts().page.original, false));
  const reading = document.createElement('button');reading.type='button';reading.textContent=texts().page.large;
  reading.style.cssText="appearance:none;border:0;border-radius:8px;padding:8px 12px;cursor:pointer;font:700 13px/1 system-ui;background:#e2e8f0;color:#334155";
  reading.onclick=event=>{event.stopPropagation();showReadingPanel();};toolbar.append(reading);
  document.documentElement.appendChild(toolbar);
  updateToolbar(true);
}

async function drawSourcePatch(
  patch: BackgroundPatch, scaleX: number, scaleY: number,
  regionLeft: number, regionTop: number, viewport: CaptureViewport,
): Promise<HTMLCanvasElement> {
  if (!/^data:image\/png;base64,[A-Za-z0-9+/]+={0,2}$/.test(patch.image_data_url)) {
    throw new Error("The redrawn background is no PNG");
  }
  // Decode a local Blob rather than loading a page <img>. This works even
  // when a site's Content Security Policy prohibits data: image URLs.
  const bytes = Uint8Array.from(atob(patch.image_data_url.split(",")[1]), character => character.charCodeAt(0));
  const bitmap = await createImageBitmap(new Blob([bytes], { type: "image/png" }));
  try {
    if (bitmap.width !== (patch.pixel_width ?? patch.box.width)
      || bitmap.height !== (patch.pixel_height ?? patch.box.height)) {
      throw new Error("The redrawn background has another size");
    }
    const canvas = document.createElement("canvas");
    canvas.dataset.witSourceCover = "";
    canvas.dataset.witSourcePatch = "";
    canvas.width = bitmap.width;
    canvas.height = bitmap.height;
    const context = canvas.getContext("2d");
    if (!context) throw new Error("No canvas");
    context.drawImage(bitmap, 0, 0);
    Object.assign(canvas.style, {
      all: "initial", position: "absolute", display: "block", pointerEvents: "none",
      left: `${viewport.scrollX + patch.box.x * scaleX - regionLeft}px`,
      top: `${viewport.scrollY + patch.box.y * scaleY - regionTop}px`,
      width: `${patch.box.width * scaleX}px`, height: `${patch.box.height * scaleY}px`,
      background: "transparent", zIndex: "0",
    });
    if (patch.clip_box) {
      const clip = patch.clip_box, box = patch.box;
      const inset = [
        (clip.y - box.y) / box.height,
        (box.x + box.width - clip.x - clip.width) / box.width,
        (box.y + box.height - clip.y - clip.height) / box.height,
        (clip.x - box.x) / box.width,
      ].map(value => `${clamp(value * 100, 0, 100)}%`).join(" ");
      canvas.style.clipPath = `inset(${inset})`;
    }
    return canvas;
  } finally {
    bitmap.close();
  }
}

/** How wide the stroke around letters on artwork is, in letters. */
const TEXT_OUTLINE = 0.24;

const isColor = (value?: string | null): value is string => /^#[0-9a-f]{6}$/i.test(value ?? "");

/** Put one translation and its cover on the page and return them with their box on the screen. */
function drawRegion(region: ImageRegion, { scaleX, scaleY, viewport }: ShownRegion["capture"]): Pick<ShownRegion, "element" | "cover" | "box"> {
  const el = document.createElement("div");
  el.setAttribute(ATTR, REGION);
  el.dataset.regionId = region.id;
  const box = region.box;
  const sourceWidth = Math.max(1, box.width * scaleX);
  const sourceHeight = Math.max(1, box.height * scaleY);
  const backgroundMode = region.background_mode ?? "white";
  const candidate = balloonText(region, scaleX, scaleY);
  const verticalWriting = !readsLeftToRight(region, candidate, scaleX, scaleY);
  const turned = region.orientation === "vertical" && !verticalWriting;
  const { smaller } = letters();
  const balloon = verticalWriting ? null
    : candidate && smaller < 1 ? placeInBalloon(region.translated_text, region.layout_shape!, scaleX, scaleY, candidate.fontSize * smaller) ?? candidate : candidate;
  // Upright text is as long as its column, so there the whole column is used.
  const layoutBox = verticalWriting ? region.box : resolveOverlayTextBox(region);
  // Line boxes are rounded to whole pixels, so leave them one on each side.
  const width = balloon ? balloon.width + 2 : Math.max(1, layoutBox.width * scaleX);
  const height = balloon ? balloon.height + 1 : Math.max(1, layoutBox.height * scaleY);
  const left = viewport.scrollX + (balloon ? balloon.x - 1 : layoutBox.x * scaleX);
  const top = viewport.scrollY + (balloon ? balloon.y : layoutBox.y * scaleY);
  const patch = region.background_patch;
  // OCR boxes already trace the original glyphs tightly. Extra inner
  // padding would immediately force an otherwise matching font to shrink.
  const padding = 0;
  const ceiling = overlayFontCeiling(region, sourceWidth, sourceHeight);
  const content = verticalWriting ? region.translated_text : breakable(region.translated_text, width, height, ceiling);
  const fontSize = balloon?.fontSize ?? estimateOverlayFontSize(
    content,
    verticalWriting ? height : width,
    verticalWriting ? width : height,
    padding,
    ceiling,
  );
  Object.assign(el.style, {
    all: "initial",
    position: "absolute", left: `${left}px`, top: `${top}px`, width: `${width}px`, height: `${height}px`,
    boxSizing: "border-box", display: "block", fontSize: `${fontSize}px`, lineHeight: String(OVERLAY_LINE_HEIGHT),
    overflow: "visible", textAlign: "center", color: "#111827", background: "transparent",
    opacity: patch ? "0" : "1",
    border: "0", boxShadow: "none",
    zIndex: "2147483646", pointerEvents: "none", fontFamily: letters().fonts,
    // Transforms start at the element's own corner; see followPictures().
    contain: "layout style", transformOrigin: "0 0"
  });
  el.dataset.sourceWidth = String(sourceWidth);
  el.dataset.sourceHeight = String(sourceHeight);
  el.dataset.layoutWidth = String(width);
  el.dataset.layoutHeight = String(height);
  el.dataset.orientation = verticalWriting ? "vertical" : "horizontal";
  el.dataset.backgroundMode = backgroundMode;
  if (verticalWriting) el.dataset.originalSize = String(originalSize(region, ceiling) * smaller);
  if (region.source_font_size) el.dataset.sourceFontSize = String(region.source_font_size);

  // Drawn on its own, so that no balloon hides the text of the one beside it.
  const under = document.createElement("div");
  under.setAttribute(ATTR, COVER);
  Object.assign(under.style, {
    all: "initial", position: "absolute", left: `${left}px`, top: `${top}px`, width: `${width}px`, height: `${height}px`,
    display: "block", overflow: "visible", zIndex: "2147483645", pointerEvents: "none", contain: "layout style", transformOrigin: "0 0",
  });
  if (!patch && backgroundMode === "white") {
    const coverMargin = clamp(Math.min(sourceWidth, sourceHeight) * 0.12, 3, 6);
    const sourceLeft = viewport.scrollX + box.x * scaleX;
    const sourceTop = viewport.scrollY + box.y * scaleY;
    const paper = document.createElement("div");
    paper.dataset.witSourceCover = "";
    const coverRadius = Math.max(3, Math.min(12, Math.min(sourceWidth, sourceHeight) * 0.28));
    Object.assign(paper.style, {
      position: "absolute",
      left: `${sourceLeft - left - coverMargin}px`,
      top: `${sourceTop - top - coverMargin}px`,
      width: `${sourceWidth + coverMargin * 2}px`,
      height: `${sourceHeight + coverMargin * 2}px`,
      borderRadius: `${coverRadius}px`,
      background: "rgb(255, 255, 255)",
      backdropFilter: "none",
      webkitBackdropFilter: "none",
      boxShadow: "none",
      zIndex: "0",
    });
    under.appendChild(paper);
  }

  const textLayer = document.createElement("div");
  textLayer.dataset.witTextLayer = "";
  Object.assign(textLayer.style, {
    all: "initial",
    position: "absolute", inset: "0", boxSizing: "border-box", display: "flex",
    alignItems: "center", justifyContent: "center", padding: `${padding}px`,
    // Strokes of some fonts reach a little beyond the letter.
    overflow: "visible", zIndex: "1", pointerEvents: "none",
  });
  const text = document.createElement("span");
  // keep-all still permits breaks around some punctuation. Wrap complete
  // space-delimited Korean words so quoted names/particles stay together.
  const appendWords = (parent: HTMLElement, content: string) => {
    for (const part of content.split(/(\s+|\u200b)/u)) {
      if (!part) continue;
      if (part === MAY_BREAK) parent.append(document.createElement("wbr"));
      else if (/^\s+$/u.test(part)) parent.append(document.createTextNode(part));
      else {
        const word = document.createElement('span');
        word.dataset.witWord = '';
        word.style.whiteSpace = 'nowrap';
        word.textContent = part;
        parent.append(word);
      }
    }
  };
  if (balloon) {
    balloon.lines.forEach((content, index) => {
      const line = document.createElement("span");
      line.style.cssText = "display:block;white-space:nowrap";
      appendWords(line, balloon.spaced[index + 1] ? `${content} ` : content);
      text.append(line);
    });
  } else if (/\p{Script=Hangul}/u.test(region.translated_text)) appendWords(text, content);
  else text.textContent = region.translated_text;
  // Chinese and Japanese share characters that look different.
  text.lang = /\p{Script=Hangul}/u.test(region.translated_text) ? "ko" : writtenIn();
  Object.assign(text.style, {
    all: "initial",
    display: "block", width: verticalWriting ? "auto" : "100%", height: verticalWriting ? "100%" : "auto",
    maxWidth: "100%", maxHeight: "100%", fontSize: `${fontSize}px`,
    color: isColor(region.text_color) ? region.text_color : "#111827",
    fontFamily: letters().fonts,
    fontWeight: letters().weight, lineHeight: String(OVERLAY_LINE_HEIGHT), letterSpacing: `${OVERLAY_LETTER_SPACING}em`,
    // The browser never splits Korean words by itself; long ones carry their
    // own places to break (see breakable()). Balancing also avoids a needlessly short last line.
    overflowWrap: "normal", wordBreak: usesSpacedWords(region.translated_text) ? "keep-all" : "normal",
    // A column starts where the original did, so that neighbours line up.
    whiteSpace: "normal", textAlign: verticalWriting ? "start" : "center", textWrap: "balance", hyphens: "none", lineBreak: "strict",
    writingMode: verticalWriting ? "vertical-rl" : "horizontal-tb",
    textOrientation: verticalWriting ? "upright" : "mixed",
    // Half of the stroke lies under the letters.
    webkitTextStroke: patch && isColor(region.text_outline) ? `${TEXT_OUTLINE}em ${region.text_outline}`
      : !patch && backgroundMode === "outline" ? "2.5px rgba(255,255,255,.98)" : "0 transparent",
    paintOrder: "stroke fill", textShadow: "none"
  });
  textLayer.appendChild(text);
  el.appendChild(textLayer);
  el.title = fill(texts().page.tip, { text: region.translated_text });
  document.documentElement.append(under, el);
  // Balloon lines were measured before they were placed. Fitting them again
  // would shrink nearly all of them, because a font's glyph box is taller
  // than our tight lines, and costs a page layout for every step.
  if (balloon && text.scrollWidth <= textLayer.clientWidth) el.dataset.fittedFontSize = String(fontSize);
  else {
    const fitted = fitRenderedText(textLayer, text, fontSize, padding, el, turned ? 0.3 : 0);
    if (!balloon && smaller < 1) setFontSize(el, text, fitted * smaller);
  }
  // After fitting, which measures upright text.
  if (patch && !balloon && !verticalWriting && isTurned(region)) textLayer.style.transform = `rotate(${region.text_angle}deg)`;
  if (patch) {
    void drawSourcePatch(patch, scaleX, scaleY, left, top, viewport).then(canvas => {
      if (!el.isConnected) return;
      under.append(canvas);
      el.dataset.restorationReady = "true";
      el.style.opacity = "1";
    }).catch(error => {
      // Never show translated text over still-visible source lettering.
      console.warn("The background could not be drawn; the original stays", error);
      el.remove();
      under.remove();
    });
  }
  return { element: el, cover: under, box: { x: left - viewport.scrollX, y: top - viewport.scrollY, width, height } };
}

/** Draw what is on the page again, after the font was changed. Nothing is translated for it. */
export function redrawOverlays(): void {
  if (!shown.length) return;
  for (const item of shown) {
    const { element, cover } = item;
    Object.assign(item, drawRegion(item.region, item.capture));
    element.remove();
    cover.remove();
  }
  for (const page of new Set(shown.map(item => item.page))) useCommonSizes(shown.filter(item => item.page === page));
  setOverlayVisibility(translatedView);
  if (shown.some(item => item.target)) followPictures();
}

export function showOverlays(
  result: PartialTranslation,
  viewport: CaptureViewport = {
    scrollX: window.scrollX,
    scrollY: window.scrollY,
    width: window.innerWidth,
    height: window.innerHeight,
  },
  /** Ordinary page: add to what is shown instead of starting over. */
  merge?: { targets: ImageTarget[]; plan: ReplacementPlan },
  /** Page that arrives balloon by balloon. The last call holds all of them. */
  { progress = new Map(), partial = false }: { progress?: PageProgress; partial?: boolean } = {},
): void {
  const first = !progress.size, visible = translatedView;
  if (!merge && first) clearOverlays();
  // Earlier translations stay until something takes their place.
  if (merge && !partial) forget(merge.plan.replaced);
  const scaleX = viewport.width / result.image_width, scaleY = viewport.height / result.image_height;
  for (const region of result.regions.filter(item => item.translation_success !== false && item.translated_text.trim())) {
    const sourceBox = {
      x: region.box.x * scaleX, y: region.box.y * scaleY,
      width: Math.max(1, region.box.width * scaleX), height: Math.max(1, region.box.height * scaleY),
    };
    if (merge?.plan.kept.some(box => sameLettering(box, sourceBox))) continue;
    const earlier = progress.get(region.id);
    if (earlier && shown.includes(earlier)) {
      if (earlier.region.translated_text === region.translated_text) continue;
      forget([earlier]);
    }
    if (merge && partial) forget(merge.plan.replaced.filter(item => sameLettering(currentBox(item), sourceBox)));
    const target = merge && targetAt(merge.targets, sourceBox);
    const { element, cover, box } = drawRegion(region, { scaleX, scaleY, viewport });
    const item: ShownRegion = {
      element, cover, box, region, target, complete: !target || !isCutOff(sourceBox, target),
      scroll: { x: viewport.scrollX, y: viewport.scrollY },
      capture: { scaleX, scaleY, viewport }, page: progress,
    };
    shown.push(item);
    progress.set(region.id, item);
  }
  if (!partial) {
    const final = new Set(result.regions.filter(item => item.translation_success !== false).map(item => item.id));
    forget([...progress].filter(([id]) => !final.has(id)).map(([, item]) => item));
    useCommonSizes([...progress.values()].filter(item => shown.includes(item)));
  }
  if (!shown.length) return clearOverlays();
  if (first || !document.querySelector(`[${ATTR}="${TOOLBAR}"]`)) showToolbar();
  // Later balloons must not undo a switch to the original picture.
  setOverlayVisibility(first || visible);
  if (merge) {
    followPictures();
    if (shown.some(item => item.target)) startFollowing();
  } else watchForCanvasPageChange();
}

function sameLettering(a: CaptureRect, b: CaptureRect): boolean {
  const common = intersect(a, b);
  return Boolean(common) && common!.width * common!.height > 0.3 * Math.min(a.width * a.height, b.width * b.height);
}

/** Whether lettering touches an edge at which the screen, not the picture, ends. */
function isCutOff(box: CaptureRect, { rect, visible }: ImageTarget): boolean {
  const margin = 3;
  return (visible.x > rect.x + 1 && box.x <= visible.x + margin)
    || (visible.y > rect.y + 1 && box.y <= visible.y + margin)
    || (visible.x + visible.width < rect.x + rect.width - 1 && box.x + box.width >= visible.x + visible.width - margin)
    || (visible.y + visible.height < rect.y + rect.height - 1 && box.y + box.height >= visible.y + visible.height - margin);
}

export function isTranslatedView(): boolean { return translatedView; }

export function setOverlayVisibility(visible: boolean): void {
  translatedView = visible;
  if (!visible) document.querySelector(`[${ATTR}="reader"]`)?.remove();
  document.querySelectorAll<HTMLElement>(`[${ATTR}="${REGION}"], [${ATTR}="${COVER}"]`).forEach(el => el.style.display = visible ? "block" : "none");
  updateToolbar(visible);
}
