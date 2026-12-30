import type { CaptureRect, CaptureSelection, NativeCanvasCapture, NativeCanvasPage } from "../shared/types";
import { drawnRect, isBlank, pagedCanvases, type ImageTarget } from "./imageTargets";

type MangaCanvas = ReturnType<typeof pagedCanvases>[number];

function mangaCanvases(): MangaCanvas[] {
  return pagedCanvases()
    .filter(({ rect }) => {
      const intersectionWidth = Math.max(0, Math.min(rect.x + rect.width, innerWidth) - Math.max(rect.x, 0));
      const intersectionHeight = Math.max(0, Math.min(rect.y + rect.height, innerHeight) - Math.max(rect.y, 0));
      return intersectionWidth >= Math.min(120, rect.width * 0.2)
        && intersectionHeight >= Math.min(120, rect.height * 0.2);
    })
    .sort((left, right) => left.rect.x - right.rect.x);
}

export function visibleMangaCanvasSelection(): CaptureSelection | undefined {
  const visible = mangaCanvases();
  if (!visible.length) return undefined;
  const segments: CaptureRect[] = visible
    .map(({ rect }) => {
      const left = Math.max(0, rect.x);
      const top = Math.max(0, rect.y);
      const right = Math.min(innerWidth, rect.x + rect.width);
      const bottom = Math.min(innerHeight, rect.y + rect.height);
      return {
        x: Math.floor(left),
        y: Math.floor(top),
        width: Math.max(0, Math.ceil(right) - Math.floor(left)),
        height: Math.max(0, Math.ceil(bottom) - Math.floor(top)),
      };
    })
    .filter(segment => segment.width >= 120 && segment.height >= 120);
  if (!segments.length) return undefined;

  const padding = 2;
  const left = Math.max(0, Math.floor(Math.min(...segments.map(segment => segment.x)) - padding));
  const top = Math.max(0, Math.floor(Math.min(...segments.map(segment => segment.y)) - padding));
  const right = Math.min(innerWidth, Math.ceil(Math.max(...segments.map(segment => segment.x + segment.width)) + padding));
  const bottom = Math.min(innerHeight, Math.ceil(Math.max(...segments.map(segment => segment.y + segment.height)) + padding));
  if (right - left < 240 || bottom - top < 300) return undefined;
  return {
    x: left,
    y: top,
    width: right - left,
    height: bottom - top,
    segments: segments.length > 1 ? segments : undefined,
  };
}

function pageOf(canvas: HTMLCanvasElement, screen: CaptureRect): NativeCanvasPage {
  const imageDataUrl = canvas.toDataURL("image/png");
  if (!/^data:image\/png;base64,/.test(imageDataUrl)) throw new Error("The canvas gave no PNG");
  return { image_data_url: imageDataUrl, screen, pixel_width: canvas.width, pixel_height: canvas.height };
}

/**
 * The whole page behind a picture that is scrolled through. A screenshot would
 * hold only the part on the screen and cut balloons in two at its edge.
 * Undefined when the pixels cannot be read or the picture is no single page.
 */
export function captureWholePage({ element }: ImageTarget): NativeCanvasCapture | undefined {
  const name = element.tagName.toLowerCase();
  if (name !== "canvas" && name !== "img") return undefined;
  const rect = drawnRect(element);
  try {
    let canvas = element as HTMLCanvasElement;
    if (name === "img") {
      const image = element as HTMLImageElement, { naturalWidth: width, naturalHeight: height } = image;
      // What is on the screen as a whole needs no other source.
      if (rect.x >= -1 && rect.y >= -1 && rect.x + rect.width <= innerWidth + 1 && rect.y + rect.height <= innerHeight + 1) return undefined;
      if (!isPageSize(width, height)) return undefined;
      canvas = Object.assign(document.createElement("canvas"), { width, height });
      canvas.getContext("2d")!.drawImage(image, 0, 0);
    }
    if (!isPageSize(canvas.width, canvas.height) || isBlank(canvas)) return undefined;
    return { pages: [pageOf(canvas, rect)], viewport_width: innerWidth, viewport_height: innerHeight };
  } catch { return undefined; /* Pixels of another site; the screenshot remains. */ }
}

/** Long strips stay with the screenshot: shrunk as a whole, their letters could not be read. */
function isPageSize(width: number, height: number): boolean {
  return width >= 240 && height >= 300 && height <= 2.2 * width && width * height <= 12_000_000;
}

export function captureVisibleMangaCanvases(): NativeCanvasCapture | undefined {
  const visible = mangaCanvases();
  if (!visible.length) return undefined;
  if (visible.some(({ canvas }) => canvas.width < 240 || canvas.height < 300)) return undefined;
  try {
    const pages = visible.map(({ canvas, rect }) => pageOf(canvas, rect));
    return { pages, viewport_width: innerWidth, viewport_height: innerHeight };
  } catch (error) {
    // Cross-origin images can taint a page canvas. The background worker then
    // falls back to Chrome's visible-tab screenshot without failing the job.
    console.info("Native manga canvas capture unavailable; using screen capture", error);
    return undefined;
  }
}
