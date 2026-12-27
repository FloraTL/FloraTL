import type { CaptureRect } from "../shared/types";

/** An element whose pixels, not its HTML text, are the content. */
export interface ImageTarget {
  element: Element;
  /** Changes when the element starts to show another picture. */
  key: string;
  /** Whole picture as drawn, in viewport coordinates; see drawnRect(). */
  rect: CaptureRect;
  /** Part of it that is on screen and not clipped by a scroll container. */
  visible: CaptureRect;
}

// Icons, avatars and buttons are not worth a translation pass.
const MIN_WIDTH = 80;
const MIN_HEIGHT = 32;
const MIN_FRAME = 240;

function parentOf(element: Element): Element | null {
  if (element.assignedSlot) return element.assignedSlot;
  if (element.parentElement) return element.parentElement;
  const root = element.getRootNode();
  return root instanceof ShadowRoot ? root.host : null;
}

export function intersect(a: CaptureRect, b: CaptureRect): CaptureRect | null {
  const x = Math.max(a.x, b.x), y = Math.max(a.y, b.y);
  const width = Math.min(a.x + a.width, b.x + b.width) - x;
  const height = Math.min(a.y + a.height, b.y + b.height) - y;
  return width > 0 && height > 0 ? { x, y, width, height } : null;
}

function rectOf(element: Element): CaptureRect {
  const { left, top, width, height } = element.getBoundingClientRect();
  return { x: left, y: top, width, height };
}

/** Where on one axis the picture starts in the room its box leaves. */
function positionOf(value: string | undefined, room: number, scale: number): number {
  const number = Number.parseFloat(value ?? "");
  if (!Number.isFinite(number) || /calc/.test(value!)) return room / 2;
  return value!.endsWith("%") ? room * number / 100 : number * scale;
}

/**
 * Where the pixels of a picture are drawn. A viewer may stretch the element
 * over the whole screen and show the page in its middle (`object-fit`).
 */
export function drawnRect(element: Element): CaptureRect {
  const rect = rectOf(element), name = element.tagName.toLowerCase();
  if (name !== "canvas" && name !== "img") return rect;
  const style = getComputedStyle(element), scale = rect.width / ((element as HTMLElement).offsetWidth || rect.width) || 1;
  const edge = (side: string) => scale * ((Number.parseFloat(style.getPropertyValue(`padding-${side}`)) || 0)
    + (Number.parseFloat(style.getPropertyValue(`border-${side}-width`)) || 0));
  const box = { x: rect.x + edge("left"), y: rect.y + edge("top"), width: 0, height: 0 };
  box.width = rect.width - edge("left") - edge("right");
  box.height = rect.height - edge("top") - edge("bottom");
  const { width, height } = name === "canvas" ? element as HTMLCanvasElement
    : { width: (element as HTMLImageElement).naturalWidth, height: (element as HTMLImageElement).naturalHeight };
  if (box.width <= 0 || box.height <= 0) return rect;
  if (!width || !height || !/^(contain|cover|none|scale-down)$/.test(style.objectFit)) return box;
  const contain = Math.min(box.width / width, box.height / height);
  const zoom = style.objectFit === "contain" ? contain : style.objectFit === "cover" ? Math.max(box.width / width, box.height / height)
    : style.objectFit === "none" ? scale : Math.min(contain, scale);
  const [across, down] = style.objectPosition.split(/ (?![^(]*\))/);
  return {
    x: box.x + positionOf(across, box.width - width * zoom, scale), y: box.y + positionOf(down, box.height - height * zoom, scale),
    width: width * zoom, height: height * zoom,
  };
}

/** Canvases as large as a comic page. */
export function largeCanvases(): { canvas: HTMLCanvasElement; rect: CaptureRect }[] {
  return [...document.querySelectorAll("canvas")]
    .filter(canvas => !canvas.closest("[data-wit-overlay]"))
    .map(canvas => ({ canvas, rect: drawnRect(canvas) }))
    .filter(({ rect }) => rect.width >= 240 && rect.height >= 300);
}

/**
 * The pages of a viewer that turns them: several canvases side by side. One
 * decorative canvas is no viewer, and pages below each other are read by
 * scrolling, so there every page is translated for itself.
 */
export function pagedCanvases(): { canvas: HTMLCanvasElement; rect: CaptureRect }[] {
  const canvases = largeCanvases();
  if (canvases.length < 3) return [];
  const extent = (values: number[]) => Math.max(...values) - Math.min(...values);
  return extent(canvases.map(({ rect }) => rect.y)) > extent(canvases.map(({ rect }) => rect.x)) ? [] : canvases;
}

/** The element's box minus whatever its overflow-clipping ancestors cut off. */
export function clippedRect(element: Element): CaptureRect | null {
  let rect: CaptureRect | null = rectOf(element);
  let position = getComputedStyle(element).position;
  for (let node = parentOf(element); node && rect && position !== "fixed"; node = parentOf(node)) {
    if (node === document.body || node === document.documentElement) break;
    const style = getComputedStyle(node);
    // A static ancestor does not clip an absolutely positioned descendant.
    if (position === "absolute" && style.position === "static" && style.transform === "none") continue;
    if (/(hidden|clip|auto|scroll)/.test(`${style.overflowX} ${style.overflowY}`)) rect = intersect(rect, rectOf(node));
    position = style.position;
  }
  return rect;
}

const SAMPLE = 16;
const samples = new WeakMap<HTMLCanvasElement, { at: number; pixels: Uint8ClampedArray | null; revision: number }>();
let sampler: CanvasRenderingContext2D | null | undefined;

/** Whether nothing is drawn, or the pixels cannot be read. */
export function isBlank(canvas: HTMLCanvasElement): boolean {
  canvasRevision(canvas);
  const pixels = samples.get(canvas)?.pixels;
  return !pixels || pixels.every((value, index) => Math.abs(value - pixels[index % 4]) <= 1);
}

/**
 * Counts visible redraws of a canvas. Some viewers turn the page by drawing
 * the next one onto the same canvas, which no DOM event reports.
 */
export function canvasRevision(canvas: HTMLCanvasElement): number {
  const known = samples.get(canvas), now = performance.now();
  if (known && now - known.at < 150) return known.revision;
  let pixels: Uint8ClampedArray | null = null;
  try {
    sampler ??= Object.assign(document.createElement("canvas"), { width: SAMPLE, height: SAMPLE })
      .getContext("2d", { willReadFrequently: true });
    if (sampler) {
      sampler.clearRect(0, 0, SAMPLE, SAMPLE);
      sampler.drawImage(canvas, 0, 0, SAMPLE, SAMPLE);
      pixels = sampler.getImageData(0, 0, SAMPLE, SAMPLE).data;
    }
  } catch { sampler = undefined; /* Cross-origin pixels cannot be read; the tainted sampler is discarded. */ }
  let revision = known?.revision ?? 0;
  if (pixels && known?.pixels) {
    const difference = pixels.reduce((sum, value, index) => sum + Math.abs(value - known.pixels![index]), 0) / pixels.length;
    // A redraw of the same page differs only by scaling noise.
    if (difference > 4) revision += 1;
    else pixels = known.pixels;
  }
  samples.set(canvas, { at: now, pixels, revision });
  return revision;
}

/** Null when the element is not an image, or its image has not loaded yet. */
export function imageKey(element: Element): string | null {
  switch (element.tagName.toLowerCase()) {
    case "img": {
      const image = element as HTMLImageElement;
      return image.complete && image.naturalWidth > 0 ? `img:${image.currentSrc || image.src}` : null;
    }
    case "canvas": {
      const canvas = element as HTMLCanvasElement;
      return canvas.width && canvas.height ? `canvas:${canvas.width}x${canvas.height}:${canvasRevision(canvas)}` : null;
    }
    case "input":
      return (element as HTMLInputElement).type === "image" ? `input:${(element as HTMLInputElement).src}` : null;
    case "svg":
      return (element as SVGElement).ownerSVGElement ? null : "svg";
    // Comic viewers are often embedded. Their HTML text is hidden for the
    // capture in every frame, so only the pictures inside remain.
    case "iframe":
      return `iframe:${(element as HTMLIFrameElement).src}`;
    case "embed":
    case "object":
      return element.tagName.toLowerCase();
    case "html":
    case "body":
      return null;
  }
  if (element.closest("svg")) return null;
  const background = getComputedStyle(element).backgroundImage;
  return /url\(|image-set\(/.test(background) ? `background:${background}` : null;
}

function shadowRootOf(element: Element): ShadowRoot | null {
  if (!(element instanceof HTMLElement)) return null;
  // Content scripts may also look into closed roots; pages and tests may not.
  return globalThis.chrome?.dom?.openOrClosedShadowRoot?.(element) ?? element.shadowRoot;
}

function isShown(element: Element): boolean {
  if (typeof element.checkVisibility === "function") {
    return element.checkVisibility({ opacityProperty: true, visibilityProperty: true });
  }
  const style = getComputedStyle(element);
  return style.display !== "none" && style.visibility !== "hidden" && style.opacity !== "0";
}

/** Every image on screen, in document order. Page text is never a target. */
export function findVisibleImages(root: ParentNode = document): ImageTarget[] {
  const viewport = { x: 0, y: 0, width: innerWidth, height: innerHeight };
  const targets: ImageTarget[] = [];
  for (const element of root.querySelectorAll("*")) {
    const shadow = shadowRootOf(element);
    if (shadow) targets.push(...findVisibleImages(shadow));
    // Cheap geometry first: most elements are discarded before any style work.
    const rect = rectOf(element);
    if (rect.width < MIN_WIDTH || rect.height < MIN_HEIGHT || !intersect(rect, viewport)) continue;
    if (/^(iframe|embed|object)$/i.test(element.tagName) && (rect.width < MIN_FRAME || rect.height < MIN_FRAME)) continue;
    if (element.closest("[data-wit-overlay]")) continue;
    const key = imageKey(element);
    if (!key || !isShown(element)) continue;
    const clipped = clippedRect(element);
    const drawn = drawnRect(element);
    const onScreen = clipped && intersect(clipped, viewport);
    const visible = onScreen && intersect(onScreen, drawn);
    if (!visible || visible.width < MIN_WIDTH || visible.height < MIN_HEIGHT) continue;
    targets.push({ element, key, rect: drawn, visible });
  }
  return targets;
}

/** Smallest image that contains the centre of a box: the picture it belongs to. */
export function targetAt(targets: ImageTarget[], box: CaptureRect): ImageTarget | undefined {
  const x = box.x + box.width / 2, y = box.y + box.height / 2;
  return targets
    .filter(({ visible: r }) => x >= r.x && x <= r.x + r.width && y >= r.y && y <= r.y + r.height)
    .sort((a, b) => a.rect.width * a.rect.height - b.rect.width * b.rect.height)[0];
}

/**
 * Remembers which part of each picture was already sent, so automatic mode
 * translates new pictures and newly scrolled-in parts, and nothing twice.
 */
export class ImageCoverage {
  private seen = new WeakMap<Element, { key: string; parts: CaptureRect[] }>();

  add(targets: ImageTarget[]): void {
    for (const target of targets) {
      const known = this.seen.get(target.element);
      const parts = known?.key === target.key ? known.parts : [];
      this.seen.set(target.element, { key: target.key, parts: [...parts, this.part(target)] });
    }
  }

  clear(): void { this.seen = new WeakMap(); }

  forget(targets: ImageTarget[]): void {
    for (const { element } of targets) this.seen.delete(element);
  }

  /** Targets of which at least a third of the visible part is new. */
  pending(targets: ImageTarget[]): ImageTarget[] {
    return targets.filter(target => {
      const known = this.seen.get(target.element);
      if (!known || known.key !== target.key) return true;
      const part = this.part(target), steps = 12;
      let fresh = 0;
      for (let row = 0; row < steps; row += 1) for (let column = 0; column < steps; column += 1) {
        const x = part.x + part.width * (column + 0.5) / steps, y = part.y + part.height * (row + 0.5) / steps;
        if (!known.parts.some(p => x >= p.x && x <= p.x + p.width && y >= p.y && y <= p.y + p.height)) fresh += 1;
      }
      return fresh / (steps * steps) >= 1 / 3;
    });
  }

  // Relative to the element, so scrolling and resizing do not matter.
  private part({ rect, visible }: ImageTarget): CaptureRect {
    return {
      x: (visible.x - rect.x) / rect.width, y: (visible.y - rect.y) / rect.height,
      width: visible.width / rect.width, height: visible.height / rect.height,
    };
  }
}
