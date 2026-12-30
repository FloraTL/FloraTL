import { collectWorkContext } from "../shared/workContext";
import { getSettings } from "../shared/settings";
import type {
  CaptureRect, CaptureSelection, ImageTranslationResponse, NativeCanvasCapture, PartialTranslation, RuntimeMessage,
} from "../shared/types";
import { findVisibleImages, ImageCoverage, imageKey, intersect, pagedCanvases, type ImageTarget } from "./imageTargets";
import { comicPages } from "./comicPages";
import { useLetters } from "./letters";
import { captureVisibleMangaCanvases, captureWholePage, visibleMangaCanvasSelection } from "./nativeCapture";
import {
  clearOverlays, isTranslatedView, planReplacement, redrawOverlays, setOverlayVisibility, showOverlays, visibleCanvasPageSignature,
  visibleCanvasPlaces, type PageProgress,
} from "./overlay";
import { selectRegion } from "./selection";
import { texts, useLanguage } from "../shared/texts";

let translating = false;
let autoCanvasWatchTimer = 0;
let autoCanvasTranslateTimer = 0;
let autoCanvasGeneration = 0;
let autoImageTimer = 0;
let autoImageDirtySince = 0;
let autoEnabled = false;
/** This tab continues after a translation the user asked for. */
let continuing = false;
/** The user turned translation off; automatic modes rest until it is on. */
let translationOff = false;
let doneCanvasSignature: string | null = null;
/** Automatic pass that is running; `stale` once its page has been left. */
let running: { isStale: () => boolean; stale: boolean } | null = null;
let canvasPollTimer = 0;
let canvasKeys = "";
let canvasCandidate = "";
let autoMangaMode = true;
let refreshWaiting = false;
/** When the names of what is on the screen were last asked for. */
let namesUsedAt = 0;
const coverage = new ImageCoverage();
const failures = new Map<string, number>();

const AUTO_CANVAS_POLL_MS = 200;
const AUTO_CANVAS_SETTLE_MS = 300;
// Pages that never stand still are translated all the same.
const AUTO_CANVAS_MOST_LOOKS = 8;
const AUTO_IMAGE_SETTLE_MS = 400;
// A page that never stops changing must not postpone translation for ever.
const AUTO_IMAGE_MAX_WAIT_MS = 2000;

// A server that is off must not be asked for ever.
const MOST_FAILURES = 3;
const FAILURE_PAUSE_MS = 3000;
// A finished page rather appears in the usual font than later.
const FONT_WAIT_MS = 1500;

async function exclusively<T>(work: () => Promise<T>): Promise<T> {
  // An explicit click during an automatic pass waits; it is never dropped.
  while (translating) await new Promise(resolve => setTimeout(resolve, 50));
  translating = true;
  try { return await work(); }
  finally { translating = false; }
}

/** Run an automatic pass that a page turn may abandon. */
async function abandonable(isStale: () => boolean, work: () => Promise<unknown>): Promise<boolean> {
  const pass = { isStale, stale: false };
  running = pass;
  try { await work(); }
  catch (error) { if (!pass.stale) throw error; }
  finally { running = null; }
  return !pass.stale;
}

/** Stop working on a page nobody looks at, so that the new one starts at once. */
function dropStalePass(): void {
  if (!running || running.stale || !running.isStale()) return;
  running.stale = true;
  void chrome.runtime.sendMessage({ type: "CANCEL_STALE" } satisfies RuntimeMessage).catch(() => undefined);
}

/** Draw with the chosen font. A tab without translations does not load it. */
function showChosenLetters(): Promise<void> {
  return font = (async () => {
    if (await useLetters((await getSettings()).letters)) redrawOverlays();
  })().catch(error => console.warn("Font could not be used", error));
}
let font: Promise<void> = Promise.resolve();

/** The page being translated, which shows finished balloons as they arrive. */
let awaited: { id: string; show: (partial: PartialTranslation) => void } | null = null;

async function requestTranslation(
  message: Omit<Extract<RuntimeMessage, { type: "CAPTURE_TRANSLATE" }>, "type" | "work_context" | "request_id">,
  show: (partial: PartialTranslation) => void,
): Promise<ImageTranslationResponse> {
  // crypto.randomUUID() does not exist on plain http:// pages.
  const id = `${Date.now()}-${Math.random()}`;
  namesUsedAt = Date.now();
  awaited = { id, show };
  void showChosenLetters();
  const response = await chrome.runtime.sendMessage({
    type: "CAPTURE_TRANSLATE", work_context: collectWorkContext(), request_id: id, ...message,
  } satisfies RuntimeMessage).finally(() => { awaited = null; });
  if (response?.error) throw new Error(response.error.message);
  // A font chosen just before arrives with the settings that the translation started with.
  await Promise.race([font, new Promise(resolve => setTimeout(resolve, FONT_WAIT_MS))]);
  return response;
}

function hasTranslation(response: ImageTranslationResponse): boolean {
  return Boolean(response?.regions?.some(region => region.translation_success !== false));
}

const currentViewport = () => ({ scrollX, scrollY, width: innerWidth, height: innerHeight });

/** Paged canvas viewer: the visible pages replace each other as a whole. */
async function translateViewerPages(
  selection: CaptureSelection,
  expected?: { signature: string; generation: number },
  fresh = false,
): Promise<boolean> {
  const viewport = currentViewport();
  const nativeCapture = captureVisibleMangaCanvases();
  const signature = visibleCanvasPageSignature();
  clearOverlays();
  // The same canvases may later stand below each other and be read one by one.
  coverage.clear();
  await new Promise(resolve => setTimeout(resolve, 0));
  const progress: PageProgress = new Map();
  // A viewer can advance again while OCR/translation is still running. Never
  // paint a late response over a different page. The permanent auto watcher
  // will schedule the newest stable canvas pair instead.
  const turned = () => Boolean(
    (signature && visibleCanvasPageSignature() !== signature)
    || (expected && (expected.generation !== autoCanvasGeneration || expected.signature !== visibleCanvasPageSignature())));
  const response = await requestTranslation(
    { selection, ...(nativeCapture ? { native_capture: nativeCapture } : {}), ...(fresh ? { fresh } : {}) },
    partial => { if (!turned()) showOverlays(partial, viewport, undefined, { progress, partial: true }); },
  );
  if (turned()) return true;
  doneCanvasSignature = signature;
  if (!hasTranslation(response)) { if (progress.size) clearOverlays(); return false; }
  showOverlays(response, viewport, undefined, { progress });
  return true;
}

function boundingBox(rects: CaptureRect[]): CaptureRect {
  const x = Math.floor(Math.min(...rects.map(r => r.x))), y = Math.floor(Math.min(...rects.map(r => r.y)));
  return {
    x, y,
    width: Math.ceil(Math.max(...rects.map(r => r.x + r.width))) - x,
    height: Math.ceil(Math.max(...rects.map(r => r.y + r.height))) - y,
  };
}

/**
 * Ordinary page: send only the given pictures and pin each translation to its
 * picture. `area` is set when the user marked a region by hand; it is sent
 * whole, because it may hold pictures the page does not expose as elements.
 */
async function translateTargets(
  targets: ImageTarget[], area?: CaptureRect, fresh = false, wholePage?: NativeCanvasCapture,
): Promise<boolean> {
  const viewport = currentViewport();
  const url = location.href;
  const images = targets.map(target => target.visible);
  // Nothing of a page that is read as a whole is cut off by the screen.
  if (wholePage) targets = targets.map(target => ({ ...target, rect: wholePage.pages[0].screen, visible: wholePage.pages[0].screen }));
  const plan = planReplacement(area ? [area] : targets.map(target => target.visible));
  if (!area) coverage.add(targets);
  const progress: PageProgress = new Map();
  const gone = () => location.href !== url && !targets.some(target => target.element.isConnected);
  const response = await requestTranslation({
    selection: {
      ...(area ?? boundingBox(images)),
      ...(area ? {} : { images }),
      viewport: { width: viewport.width, height: viewport.height },
    },
    ...(wholePage ? { native_capture: wholePage } : {}),
    ...(fresh ? { fresh } : {}),
  }, partial => { if (!gone()) showOverlays(partial, viewport, { targets, plan }, { progress, partial: true }); });
  if (gone()) return true;
  showOverlays(response, viewport, { targets, plan }, { progress });
  return hasTranslation(response);
}

/** What to send next: the page that fills most of the screen, or else all pictures as they are seen. */
function nextTargets(targets: ImageTarget[]): { targets: ImageTarget[]; wholePage?: NativeCanvasCapture } {
  const area = ({ visible }: ImageTarget) => visible.width * visible.height;
  for (const target of [...targets].sort((a, b) => area(b) - area(a))) {
    const wholePage = captureWholePage(target);
    if (wholePage) return { targets: [target], wholePage };
  }
  return { targets };
}

/** Show changed names. Balloons without them come from the stored results. */
async function showChangedNames(): Promise<void> {
  // Several changes in a row need only one more pass.
  if (refreshWaiting || !document.querySelector('[data-wit-overlay="region"]')) return;
  refreshWaiting = true;
  await exclusively(() => { refreshWaiting = false; return translateVisibleImages(); });
}

async function translateVisibleImages(expected?: { signature: string; generation: number }, fresh = false): Promise<void> {
  const viewer = (await getSettings()).mangaMode ? visibleMangaCanvasSelection() : undefined;
  if (viewer) {
    if (!await translateViewerPages(viewer, expected, fresh) && !expected) throw new Error(texts().page.noLetters);
    return;
  }
  const all = findVisibleImages();
  if (!all.length) throw new Error(texts().page.noImages);
  let left = comicPages(all), found = false;
  if (!left.length) throw new Error(texts().page.noComic);
  while (left.length) {
    const next = nextTargets(left);
    found = await translateTargets(next.targets, undefined, fresh, next.wholePage) || found;
    const waiting = new Set(left.filter(target => !next.targets.includes(target)).map(target => target.element));
    // The reader may have scrolled in the meantime.
    left = waiting.size ? findVisibleImages().filter(target => waiting.has(target.element)) : [];
  }
  if (!found) throw new Error(texts().page.noLetters);
}

async function translateSelection(area: CaptureRect): Promise<void> {
  const targets = findVisibleImages().flatMap(target => {
    const visible = intersect(target.visible, area);
    return visible ? [{ ...target, visible }] : [];
  });
  if (!await translateTargets(targets, area)) throw new Error(texts().page.noLetters);
}

function stopAutoCanvasWatch(): void {
  if (autoCanvasWatchTimer) window.clearInterval(autoCanvasWatchTimer);
  if (autoCanvasTranslateTimer) window.clearTimeout(autoCanvasTranslateTimer);
  autoCanvasWatchTimer = 0;
  autoCanvasTranslateTimer = 0;
  autoCanvasGeneration += 1;
}

async function autoTranslateCanvas(signature: string, generation: number): Promise<void> {
  await exclusively(async () => {
    if (
      !autoEnabled
      || !autoMangaMode
      || generation !== autoCanvasGeneration
      || signature !== visibleCanvasPageSignature()
    ) return;
    await abandonable(
      () => signature !== visibleCanvasPageSignature(),
      () => translateVisibleImages({ signature, generation }),
    );
  }).catch(error => {
    // Automatic mode has no open popup in which to surface a transient page
    // or provider error. Keep watching so the next page can still translate.
    console.warn("Automatic canvas translation failed", error);
  });
}

function startAutoCanvasWatch(): void {
  stopAutoCanvasWatch();
  let stableSignature: string | null = null;
  let candidateSignature = "";
  let candidatePlaces = "";
  let confirmations = 0;
  const schedule = (signature: string, wait = AUTO_CANVAS_SETTLE_MS) => {
    stableSignature = signature;
    if (autoCanvasTranslateTimer) window.clearTimeout(autoCanvasTranslateTimer);
    const generation = ++autoCanvasGeneration;
    autoCanvasTranslateTimer = window.setTimeout(
      () => void autoTranslateCanvas(signature, generation),
      wait,
    );
  };
  const initial = visibleCanvasPageSignature();
  // The page the user has just translated by hand needs no second pass.
  if (initial && initial === doneCanvasSignature && document.querySelector('[data-wit-overlay="region"]')) stableSignature = initial;
  else if (initial && document.visibilityState === "visible") schedule(initial);
  autoCanvasWatchTimer = window.setInterval(() => {
    if (document.visibilityState !== 'visible') return;
    const current = visibleCanvasPageSignature();
    // Put below each other: read one by one until they are side by side again.
    if (!current && stableSignature && !pagedCanvases().length) {
      stableSignature = null;
      dropStalePass();
      imagesMayHaveChanged();
    }
    if (!current || current === stableSignature) {
      candidateSignature = "";
      confirmations = 0;
      return;
    }
    if (current === candidateSignature) confirmations += 1;
    else {
      candidateSignature = current;
      confirmations = 1;
    }
    const { places, drawn } = visibleCanvasPlaces();
    const moving = places !== candidatePlaces;
    candidatePlaces = places;
    if (confirmations < 2) return;

    clearOverlays();
    dropStalePass();
    // Pages that still slide would get their translations in the wrong place.
    if (moving && confirmations < AUTO_CANVAS_MOST_LOOKS) return;
    candidateSignature = "";
    confirmations = 0;
    // Two equal looks at finished pages are enough to begin at once.
    schedule(current, drawn && !moving ? 0 : AUTO_CANVAS_SETTLE_MS);
  }, AUTO_CANVAS_POLL_MS);
}

/** Something on the page moved, loaded or changed: look again once it settles. */
function imagesMayHaveChanged(): void {
  if (!autoEnabled) return;
  const now = Date.now();
  autoImageDirtySince ||= now;
  const wait = Math.max(0, Math.min(AUTO_IMAGE_SETTLE_MS, autoImageDirtySince + AUTO_IMAGE_MAX_WAIT_MS - now));
  window.clearTimeout(autoImageTimer);
  autoImageTimer = window.setTimeout(() => void autoTranslateImages(), wait);
}

async function autoTranslateImages(): Promise<void> {
  autoImageDirtySince = 0;
  if (!autoEnabled || document.visibilityState !== "visible" || !isTranslatedView()) return;
  if (translating) { dropStalePass(); return imagesMayHaveChanged(); }
  // The canvas watcher above owns paged comic viewers.
  if (autoMangaMode && visibleCanvasPageSignature()) return;
  const pending = coverage.pending(comicPages(findVisibleImages()))
    .filter(({ key }) => (failures.get(key) ?? 0) < MOST_FAILURES);
  if (!pending.length) return;
  const { targets, wholePage } = nextTargets(pending);
  const left = () => {
    const visible = findVisibleImages();
    return !targets.some(({ element, key }) => visible.some(now => now.element === element && now.key === key));
  };
  await exclusively(() => abandonable(left, () => translateTargets(targets, undefined, false, wholePage)))
    .then(finished => {
      if (!finished) coverage.forget(targets);
      // Pages wait their turn; nothing has to settle for the next one.
      if (targets.length < pending.length) window.setTimeout(() => void autoTranslateImages(), 0);
    })
    .catch(error => {
      console.warn("Automatic image translation failed", error);
      coverage.forget(targets);
      for (const { key } of targets) failures.set(key, (failures.get(key) ?? 0) + 1);
      return new Promise(resolve => setTimeout(resolve, FAILURE_PAUSE_MS));
    });
  imagesMayHaveChanged();
}

const pageObserver = new MutationObserver(mutations => {
  const own = (node: Node) => Boolean((node instanceof Element ? node : node.parentElement)?.closest("[data-wit-overlay]"));
  if (mutations.some(mutation => !own(mutation.target)
    && ![...mutation.addedNodes, ...mutation.removedNodes].some(own))) imagesMayHaveChanged();
});
const PAGE_EVENTS = ["scroll", "load", "transitionend", "animationend"] as const;

function startAutoImageWatch(): void {
  stopAutoImageWatch();
  pageObserver.observe(document.documentElement, {
    childList: true, subtree: true, attributes: true, attributeFilter: ["src", "srcset", "style", "class", "hidden"],
  });
  // Capturing listeners also hear scroll containers and single images.
  for (const name of PAGE_EVENTS) document.addEventListener(name, imagesMayHaveChanged, { capture: true, passive: true });
  document.addEventListener("visibilitychange", imagesMayHaveChanged);
  window.addEventListener("resize", imagesMayHaveChanged);
  // Redrawing a canvas fires no event. Wait until two looks agree, so that an
  // animated canvas is not translated over and over.
  canvasPollTimer = window.setInterval(() => {
    if (document.visibilityState !== "visible") return;
    const keys = [...document.querySelectorAll("canvas")]
      .filter(canvas => !canvas.closest("[data-wit-overlay]") && canvas.getBoundingClientRect().width >= 240)
      .map(imageKey).join("|");
    if (keys === canvasKeys) return;
    const settled = keys === canvasCandidate;
    canvasCandidate = keys;
    if (settled) { canvasKeys = keys; imagesMayHaveChanged(); }
  }, 300);
  imagesMayHaveChanged();
}

function stopAutoImageWatch(): void {
  pageObserver.disconnect();
  for (const name of PAGE_EVENTS) document.removeEventListener(name, imagesMayHaveChanged, { capture: true });
  document.removeEventListener("visibilitychange", imagesMayHaveChanged);
  window.removeEventListener("resize", imagesMayHaveChanged);
  window.clearTimeout(autoImageTimer);
  window.clearInterval(canvasPollTimer);
  autoImageDirtySince = 0;
}

function configureAutoTranslation(settings: Awaited<ReturnType<typeof getSettings>>): void {
  const enabled = settings.translationEnabled && (settings.autoTranslateDomains.includes(location.hostname)
    || (continuing && settings.continueOnPageTurn));
  translationOff = !settings.translationEnabled;
  if (enabled === autoEnabled && settings.mangaMode === autoMangaMode) return;
  autoEnabled = enabled;
  autoMangaMode = settings.mangaMode;
  if (autoEnabled && autoMangaMode) startAutoCanvasWatch();
  else stopAutoCanvasWatch();
  if (autoEnabled) startAutoImageWatch();
  else stopAutoImageWatch();
}

async function continueInThisTab(): Promise<void> {
  continuing = true;
  await chrome.runtime.sendMessage({ type: "AUTO_STATE", start: true } satisfies RuntimeMessage).catch(() => undefined);
  configureAutoTranslation(await getSettings());
}

chrome.runtime.onMessage.addListener((message: RuntimeMessage, _sender, sendResponse) => {
  (async () => {
    if (message.type === "GET_WORK_CONTEXT") return collectWorkContext();
    if (message.type === "PARTIAL_RESULT") {
      if (awaited?.id === message.request_id) awaited.show(message.result);
      return;
    }
    if (message.type !== "CONTENT_ACTION") return;
    if (message.action === "images") {
      try { await exclusively(() => translateVisibleImages()); }
      finally { await continueInThisTab(); }
    }
    if (message.action === "fresh") {
      await exclusively(() => {
        // What is on the screen must not pass for the new result.
        clearOverlays();
        return translateVisibleImages(undefined, true);
      });
    }
    if (message.action === "select") {
      const region = await selectRegion();
      if (region) await exclusively(() => translateSelection(region));
    }
    if (message.action === "refresh") await showChangedNames();
    if (message.action === "toggle") {
      setOverlayVisibility(!isTranslatedView());
      if (isTranslatedView()) imagesMayHaveChanged();
    }
    return { ok: true };
  })().then(sendResponse).catch(error => sendResponse({ error: { message: error.message } }));
  return true;
});

chrome.storage.onChanged.addListener((changes, areaName) => {
  // The buttons in the page change their language with the next page; no translation is drawn anew for them.
  if (areaName === "local" && changes.interfaceLanguage) useLanguage(changes.interfaceLanguage.newValue ?? "");
  if (areaName === "local" && changes.letters && (awaited || document.querySelector('[data-wit-overlay="region"]'))) void showChosenLetters();
  if (areaName !== "local" || (!changes.autoTranslateDomains && !changes.mangaMode && !changes.continueOnPageTurn && !changes.translationEnabled)) return;
  void getSettings().then(configureAutoTranslation);
});

// The PC program cannot tell Chrome that it was turned on again or that names were changed there.
window.addEventListener("focus", () => {
  const translated = isTranslatedView() && document.querySelector('[data-wit-overlay="region"]');
  if (!translationOff && !translated) return;
  void (async () => {
    const state = await chrome.runtime.sendMessage({ type: "TRANSLATION_STATE" } satisfies RuntimeMessage);
    if (translated && state?.enabled && state.namesChangedAt * 1000 > namesUsedAt) await showChangedNames();
  })().catch(() => undefined);
});

// After an update of the extension this code joins the older copy in the page, which has lost its connection to Chrome.
const REPLACED = "wit-content-replaced";
document.dispatchEvent(new Event(REPLACED));
document.addEventListener(REPLACED, () => {
  autoEnabled = continuing = false;
  stopAutoCanvasWatch();
  stopAutoImageWatch();
  clearOverlays();
}, { once: true });

void (async () => {
  const state = await chrome.runtime.sendMessage({ type: "AUTO_STATE" } satisfies RuntimeMessage).catch(() => null);
  continuing ||= Boolean(state?.active);
  configureAutoTranslation(await getSettings());
})();
