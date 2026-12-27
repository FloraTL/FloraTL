import type { CaptureRect } from "../shared/types";
import { drawnRect, type ImageTarget } from "./imageTargets";

// An opened comic shows its page large. Lists show many small pictures.
const PAGE_HEIGHT = 0.6, PAGE_HEIGHT_ENOUGH = 600;
const MIN_WIDTH = 240, MIN_HEIGHT = 300;
// Wider pictures are banners. A spread of two pages is about 1.4.
const WIDEST = 1.8;
const STRIP_GAP = 24;

const isTall = (height: number) => height >= Math.max(MIN_HEIGHT, Math.min(PAGE_HEIGHT_ENOUGH, PAGE_HEIGHT * innerHeight));

function isPage({ width, height }: CaptureRect): boolean {
  if (width < MIN_WIDTH || height < MIN_HEIGHT || width > WIDEST * height) return false;
  // In a narrow window a landscape spread is as wide as the window, but not tall.
  return isTall(height) || width >= 0.8 * innerWidth;
}

/** The address a picture leads to, if it is not a control of the page itself. */
function linkOf(element: Element): string | null {
  const link = element.closest<HTMLAnchorElement>("a[href]");
  if (!link || !/^https?:/.test(link.href)) return null;
  const here = location.href.replace(/#.*/, "");
  return link.href.replace(/#.*/, "") === here ? null : link.href;
}

/** Height of the column of pieces, one right below the other, that this picture belongs to. */
function columnHeight(target: ImageTarget, pictures: CaptureRect[]): number {
  const { x, width } = target.rect;
  let top = target.rect.y, bottom = top + target.rect.height;
  const column = pictures.filter(rect => rect.height > 0 && Math.abs(rect.x - x) <= 2 && Math.abs(rect.width - width) <= 2);
  for (const rect of [...column].sort((a, b) => a.y - b.y)) {
    if (rect.y + rect.height > bottom && rect.y - bottom <= STRIP_GAP && rect.y >= top) bottom = rect.y + rect.height;
  }
  for (const rect of [...column].sort((a, b) => b.y + b.height - a.y - a.height)) {
    if (rect.y < top && top - rect.y - rect.height <= STRIP_GAP && rect.y + rect.height <= bottom) top = rect.y;
  }
  return bottom - top;
}

/**
 * The pictures that are pages of an opened comic. Covers, thumbnails and
 * banners are left out: their translation would only delay the reading.
 */
export function comicPages(targets: ImageTarget[]): ImageTarget[] {
  let pictures: CaptureRect[] | undefined;
  const pages = targets.filter(target => {
    if (isPage(target.rect)) return true;
    // A webtoon is often cut into pieces that are low on their own.
    if (target.rect.width < MIN_WIDTH || linkOf(target.element)) return false;
    pictures ??= [...document.querySelectorAll("img,canvas")].map(drawnRect);
    const height = columnHeight(target, pictures);
    return isTall(height) && target.rect.width <= WIDEST * height;
  });
  // Old readers link the page to the next one. Several links to different places are a list.
  const links = new Set(pages.map(({ element }) => linkOf(element)).filter(Boolean));
  return links.size > 1 ? pages.filter(({ element }) => !linkOf(element)) : pages;
}
