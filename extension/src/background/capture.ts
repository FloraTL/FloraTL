import type {
  CaptureRect, CaptureSelection, ImageRegion, LayoutShape, NativeCanvasCapture, PartialTranslation,
} from "../shared/types";
import { intersect } from "../content/imageTargets";
import { texts } from "../shared/texts";

export const PAGE_CAPTURE_GUTTER = 48;

export interface CapturePlacement {
  stitched: CaptureRect;
  screen: CaptureRect;
}

export interface CroppedCapture {
  blob: Blob;
  fullWidth: number;
  fullHeight: number;
  placements: CapturePlacement[];
  /** Separate pictures, when one placement holds several of them. */
  pictures?: CapturePlacement[];
}

/** Where each picture lies in the upload, the one that is read first in front. */
export function picturesInReadingOrder(
  { placements, pictures }: Pick<CroppedCapture, "placements" | "pictures">, direction: "ltr" | "rtl",
): CaptureRect[] {
  const rows: CapturePlacement[][] = [];
  for (const picture of [...(pictures?.length ? pictures : placements)].sort((a, b) => a.screen.y - b.screen.y)) {
    const row = rows[rows.length - 1], first = row?.[0].screen, { y, height } = picture.screen;
    const shared = first ? Math.min(first.y + first.height, y + height) - Math.max(first.y, y) : 0;
    if (first && shared >= Math.min(first.height, height) / 2) row.push(picture);
    else rows.push([picture]);
  }
  return rows.flatMap(row => row
    .sort((a, b) => (a.screen.x - b.screen.x) * (direction === "rtl" ? -1 : 1))
    .map(picture => picture.stitched));
}

export async function stitchNativeCanvasCapture(capture: NativeCanvasCapture): Promise<CroppedCapture> {
  if (!capture.pages.length) throw new Error(texts().error.canvas);
  const bitmaps = await Promise.all(capture.pages.map(async page => {
    if (!/^data:image\/png;base64,/.test(page.image_data_url)) {
      throw new Error(texts().error.canvas);
    }
    const bitmap = await createImageBitmap(await (await fetch(page.image_data_url)).blob());
    if (bitmap.width !== page.pixel_width || bitmap.height !== page.pixel_height) {
      bitmap.close();
      throw new Error(texts().error.canvas);
    }
    return bitmap;
  }));
  try {
    const separatedPages = bitmaps.length > 1;
    const outputWidth = Math.max(...bitmaps.map(bitmap => bitmap.width));
    const outputHeight = bitmaps.reduce((total, bitmap) => total + bitmap.height, 0)
      + (separatedPages ? PAGE_CAPTURE_GUTTER * (bitmaps.length - 1) : 0);
    const canvas = new OffscreenCanvas(outputWidth, outputHeight);
    const context = canvas.getContext("2d");
    if (!context) throw new Error(texts().error.canvas);
    context.fillStyle = "rgb(127, 127, 127)";
    context.fillRect(0, 0, outputWidth, outputHeight);

    const placements: CapturePlacement[] = [];
    let outputY = 0;
    bitmaps.forEach((bitmap, index) => {
      context.drawImage(bitmap, 0, outputY);
      placements.push({
        stitched: { x: 0, y: outputY, width: bitmap.width, height: bitmap.height },
        screen: capture.pages[index].screen,
      });
      outputY += bitmap.height + (separatedPages ? PAGE_CAPTURE_GUTTER : 0);
    });
    return {
      blob: await canvas.convertToBlob({ type: "image/png" }),
      fullWidth: capture.viewport_width,
      fullHeight: capture.viewport_height,
      placements,
    };
  } finally {
    bitmaps.forEach(bitmap => bitmap.close());
  }
}

function toPixelRect(
  rect: CaptureRect,
  scaleX: number,
  scaleY: number,
  fullWidth: number,
  fullHeight: number,
): CaptureRect | null {
  const x = Math.max(0, Math.floor(rect.x * scaleX));
  const y = Math.max(0, Math.floor(rect.y * scaleY));
  const width = Math.max(0, Math.min(fullWidth - x, Math.ceil(rect.width * scaleX)));
  const height = Math.max(0, Math.min(fullHeight - y, Math.ceil(rect.height * scaleY)));
  return width > 0 && height > 0 ? { x, y, width, height } : null;
}

export async function cropCapture(
  capture: string,
  selection: CaptureSelection,
  tab: { width?: number; height?: number },
): Promise<CroppedCapture> {
  const source = await (await fetch(capture)).blob();
  const bitmap = await createImageBitmap(source);
  const fullWidth = bitmap.width;
  const fullHeight = bitmap.height;
  const scaleX = bitmap.width / Math.max(1, selection.viewport?.width ?? tab.width ?? bitmap.width);
  const scaleY = bitmap.height / Math.max(1, selection.viewport?.height ?? tab.height ?? bitmap.height);
  const requested = selection.segments?.length ? selection.segments : [selection];
  const sourceRects = requested
    .map(rect => toPixelRect(rect, scaleX, scaleY, fullWidth, fullHeight))
    .filter((rect): rect is CaptureRect => rect !== null);
  if (!sourceRects.length) {
    bitmap.close();
    throw new Error(texts().error.offScreen);
  }

  const separatedPages = sourceRects.length > 1;
  const outputWidth = separatedPages ? Math.max(...sourceRects.map(rect => rect.width)) : sourceRects[0].width;
  const outputHeight = separatedPages
    ? sourceRects.reduce((total, rect) => total + rect.height, 0) + PAGE_CAPTURE_GUTTER * (sourceRects.length - 1)
    : sourceRects[0].height;
  const canvas = new OffscreenCanvas(outputWidth, outputHeight);
  const context = canvas.getContext("2d");
  if (!context) {
    bitmap.close();
    throw new Error(texts().error.capture);
  }
  // Gray gutters separate pages without looking like a speech-balloon white
  // component or a black manga glyph to the OCR/background classifiers.
  context.fillStyle = "rgb(127, 127, 127)";
  context.fillRect(0, 0, outputWidth, outputHeight);

  const placements: CapturePlacement[] = [];
  const contained: CapturePlacement[] = [];
  let outputY = 0;
  for (const rect of sourceRects) {
    // Copy only the pictures. Whatever lies between them stays neutral gray.
    const pictures = selection.images
      ? selection.images.map(image => toPixelRect(image, scaleX, scaleY, fullWidth, fullHeight))
      : [rect];
    for (const picture of pictures) {
      const part = picture && intersect(picture, rect);
      if (!part) continue;
      const stitched = { ...part, x: part.x - rect.x, y: outputY + part.y - rect.y };
      context.drawImage(bitmap, part.x, part.y, part.width, part.height, stitched.x, stitched.y, part.width, part.height);
      contained.push({ stitched, screen: part });
    }
    placements.push({
      stitched: { x: 0, y: outputY, width: rect.width, height: rect.height },
      screen: rect,
    });
    outputY += rect.height + (separatedPages ? PAGE_CAPTURE_GUTTER : 0);
  }
  bitmap.close();
  return {
    blob: await canvas.convertToBlob({ type: "image/png" }),
    fullWidth,
    fullHeight,
    placements,
    pictures: contained,
  };
}

function intersectionArea(box: CaptureRect, bounds: CaptureRect): number {
  const width = Math.max(0, Math.min(box.x + box.width, bounds.x + bounds.width) - Math.max(box.x, bounds.x));
  const height = Math.max(0, Math.min(box.y + box.height, bounds.y + bounds.height) - Math.max(box.y, bounds.y));
  return width * height;
}

function mapBox(box: CaptureRect, placement: CapturePlacement): CaptureRect | null {
  const left = Math.max(box.x, placement.stitched.x);
  const top = Math.max(box.y, placement.stitched.y);
  const right = Math.min(box.x + box.width, placement.stitched.x + placement.stitched.width);
  const bottom = Math.min(box.y + box.height, placement.stitched.y + placement.stitched.height);
  if (right <= left || bottom <= top) return null;
  const scaleX = placement.screen.width / placement.stitched.width;
  const scaleY = placement.screen.height / placement.stitched.height;
  return {
    x: placement.screen.x + (left - placement.stitched.x) * scaleX,
    y: placement.screen.y + (top - placement.stitched.y) * scaleY,
    width: (right - left) * scaleX,
    height: (bottom - top) * scaleY,
  };
}

function mapUnclippedBox(box: CaptureRect, placement: CapturePlacement): CaptureRect {
  const scaleX = placement.screen.width / placement.stitched.width;
  const scaleY = placement.screen.height / placement.stitched.height;
  return {
    x: placement.screen.x + (box.x - placement.stitched.x) * scaleX,
    y: placement.screen.y + (box.y - placement.stitched.y) * scaleY,
    width: box.width * scaleX,
    height: box.height * scaleY,
  };
}

function mapShape(shape: LayoutShape, { screen, stitched }: CapturePlacement): LayoutShape | null {
  const scaleX = screen.width / stitched.width, scaleY = screen.height / stitched.height;
  // Only the strips on this page: the balloon must not reach into the next one.
  const first = Math.max(0, Math.ceil((stitched.y - shape.y) / shape.row_height));
  const last = Math.floor((stitched.y + stitched.height - shape.y) / shape.row_height);
  const spans = shape.spans.slice(first, Math.max(first, last)).map(([left, right]): [number, number] => {
    const from = Math.max(left, stitched.x);
    const to = Math.max(from, Math.min(right, stitched.x + stitched.width));
    return [screen.x + (from - stitched.x) * scaleX, screen.x + (to - stitched.x) * scaleX];
  });
  return spans.length ? {
    y: screen.y + (shape.y + first * shape.row_height - stitched.y) * scaleY, row_height: shape.row_height * scaleY, spans,
  } : null;
}

function remapRegion(region: ImageRegion, placements: CapturePlacement[]): ImageRegion | null {
  const placement = placements
    .map(candidate => ({ candidate, area: intersectionArea(region.box, candidate.stitched) }))
    .sort((left, right) => right.area - left.area)[0];
  if (!placement || placement.area <= 0) return null;
  const box = mapBox(region.box, placement.candidate);
  if (!box) return null;
  const { screen, stitched } = placement.candidate;
  const scaleX = screen.width / stitched.width, scaleY = screen.height / stitched.height;
  const mapPolygon = (polygon: number[][]) => polygon.map(([x, y]) => [
    screen.x + (x - stitched.x) * scaleX,
    screen.y + (y - stitched.y) * scaleY,
  ]);
  const patch = region.background_patch;
  const patchClip = patch ? mapBox(patch.clip_box ?? patch.box, placement.candidate) : null;
  return {
    ...region,
    box,
    text_box: region.text_box ? mapBox(region.text_box, placement.candidate) : region.text_box,
    layout_shape: region.layout_shape ? mapShape(region.layout_shape, placement.candidate) : region.layout_shape,
    polygon: region.polygon ? mapPolygon(region.polygon) : region.polygon,
    source_polygons: region.source_polygons?.map(mapPolygon),
    annotation_polygons: region.annotation_polygons?.map(mapPolygon),
    source_font_size: region.source_font_size ? region.source_font_size * Math.min(scaleX, scaleY) : region.source_font_size,
    // Move the PNG without resizing its native pixel grid. Clip only its
    // visible portion when it crosses a stitched page's capture boundary.
    background_patch: patch && patchClip ? {
      ...patch,
      box: mapUnclippedBox(patch.box, placement.candidate),
      clip_box: patchClip,
      pixel_width: patch.pixel_width ?? patch.box.width,
      pixel_height: patch.pixel_height ?? patch.box.height,
    } : null,
  };
}

export function remapImageResponse<T extends PartialTranslation>(result: T, capture: CroppedCapture,
): Omit<T, "regions"> & { regions: ImageRegion[] } {
  return {
    ...result,
    image_width: capture.fullWidth,
    image_height: capture.fullHeight,
    regions: result.regions
      .map(region => remapRegion(region, capture.placements))
      .filter((region): region is ImageRegion => region !== null),
  };
}
