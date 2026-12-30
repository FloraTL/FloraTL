import type { Letters, RuntimeMessage } from "../shared/types";

const USUAL_FONTS = "system-ui, 'Noto Sans KR', sans-serif";
// Lines are this high, and what is drawn of any font stands in their middle.
export const OVERLAY_LINE_HEIGHT = 1.08;
const TALLEST = ["뷁", "꽳", "힣", "릃"], ORDINARY = [..."가나를말했요"];
// Handwriting is drawn small within its size. It is enlarged to what the usual letters look like, up to this.
const MOST_ENLARGED = 1.35;

/**
 * What the translations on this page are drawn with. `larger` raises the size they may
 * reach where there is room; `smaller` is the share of the found size that is used.
 */
let drawn = { fonts: USUAL_FONTS, weight: "600", larger: 1, smaller: 1 };
let wanted = "", language = "ko";
const files = new Map<string, Promise<void>>();

export const letters = () => drawn;
/** The language of the translations, as HTML names it. */
export const writtenIn = () => language;

/** How high the letters are drawn, in hundredths of the font size: above and below their line. */
function drawnHeights(fonts: string, weight: number, sample: string[]): { above: number; below: number }[] {
  const pen = typeof OffscreenCanvas === "undefined" ? null : new OffscreenCanvas(1, 1).getContext("2d");
  if (!pen) return [];
  pen.font = `${weight} 100px ${fonts}`;
  return sample.map(letter => pen.measureText(letter)).map(size => ({ above: size.actualBoundingBoxAscent, below: size.actualBoundingBoxDescent }));
}

function enlargement(fonts: string, weight: number): number {
  const height = (of: string) => drawnHeights(of, weight, ORDINARY).reduce((sum, { above, below }) => sum + above + below, 0);
  const usual = height(USUAL_FONTS), here = height(fonts);
  return usual > 0 && here > 0 ? Math.max(1, Math.min(MOST_ENLARGED, usual / here)) : 1;
}

/** Room above and below the letters of a file. Fonts state very different amounts, some far too much. */
function middle(name: string, weight: number): { ascentOverride: string; descentOverride: string; lineGapOverride: string } | null {
  const sizes = drawnHeights(`"${name}"`, weight, TALLEST);
  const above = Math.max(...sizes.map(size => size.above)), below = Math.max(...sizes.map(size => size.below));
  if (!(above > 0)) return null;
  const spare = (OVERLAY_LINE_HEIGHT * 100 - above - below) / 2;
  return { ascentOverride: `${Math.max(0, above + spare)}%`, descentOverride: `${Math.max(0, below + spare)}%`, lineGapOverride: "0%" };
}

/** A page may forbid fonts from elsewhere, so the program's file comes as a message, not as an address. */
async function load({ key, weight, weights }: Letters): Promise<void> {
  const answer = await chrome.runtime.sendMessage({ type: "FONT_FILE", key } satisfies RuntimeMessage);
  if (!answer?.data) throw new Error(answer?.error?.message ?? "no font");
  const data = Uint8Array.from(atob(answer.data), letter => letter.charCodeAt(0)).buffer;
  const name = `wit-${key}`, first = await new FontFace(`${name}-size`, data, { weight: weights }).load();
  document.fonts.add(first);
  const room = middle(`${name}-size`, weight);
  document.fonts.delete(first);
  document.fonts.add(await new FontFace(name, data, { weight: weights, ...room }).load());
}

/** Whether the translations on the page have to be drawn again. */
export async function useLetters(chosen: Letters): Promise<boolean> {
  const asked = wanted = JSON.stringify(chosen);
  const usual = chosen.usual || USUAL_FONTS, first = chosen.key ? `wit-${chosen.key}` : chosen.family;
  const fonts = first ? `"${first}", ${usual}` : usual;
  language = chosen.language || "ko";
  if (chosen.key) {
    const name = `${chosen.key} ${chosen.weight}`;
    if (!files.has(name)) files.set(name, load(chosen));
    try { await files.get(name)!; }
    catch (error) {
      // What is on the page stays readable; the next page tries again.
      console.warn("Font could not be loaded", error);
      files.delete(name);
      return false;
    }
  }
  const next = { fonts, weight: String(chosen.weight), larger: Math.max(1, chosen.scale) * enlargement(fonts, chosen.weight), smaller: Math.min(1, chosen.scale) };
  if (asked !== wanted || JSON.stringify(next) === JSON.stringify(drawn)) return false;
  drawn = next;
  return true;
}
