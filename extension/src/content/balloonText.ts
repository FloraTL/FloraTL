import type { LayoutShape } from "../shared/types";
import { letters, OVERLAY_LINE_HEIGHT } from "./letters";
import { canBreak, piecesOf, type Breaking } from "./wordBreaks";

export const OVERLAY_LETTER_SPACING = -0.02;
// Text looks centred within a fraction of a letter of the balloon's middle. A
// little size is given up to get there, trying the closest distance first.
const CENTRED_WITHIN = [0.25, 0.6];
const CENTRED_SIZE = 0.85;

// Breaks inside a word are tried when the text would be smaller than `below`
// of the wanted size, and used when they make it larger by `gain`. Breaks
// without a natural place only go as far as `most`, to break fewer words.
export const BREAKS: { breaking: Breaking; below: number; gain: number; most: number }[] = [
  { breaking: "dots", below: 1, gain: 1.15, most: 1 },
  { breaking: "natural", below: 0.85, gain: 1.25, most: 1 },
  { breaking: "anywhere", below: 0.6, gain: 1.2, most: 0.75 },
];
// Text this small is hard to read, so its words are broken sooner.
const SMALL = { size: 12, below: 0.75, most: 0.9 };

export function textWidthUnits(text: string): number {
  return [...text.trim()].reduce((total, character) => {
    if (/\s/u.test(character)) return total + 0.35;
    if (/[.,!?…·:;'"“”‘’()[\]{}<>〈〉「」『』、。！？―—-]/u.test(character)) return total + 0.55;
    if (/[\u0000-\u024f]/u.test(character)) return total + 0.62;
    return total + 1;
  }, 0);
}

/** A piece of text that stays on one line. Widths are in font sizes. */
interface Token { text: string; width: number; gap: number; cost: number }
interface Placement { lines: string[]; spaced: boolean[]; widths: number[]; row: number }
export interface BalloonText {
  fontSize: number; lines: string[];
  /** Whether a space, not the middle of a word, stood before this line. */
  spaced: boolean[];
  x: number; y: number; width: number; height: number;
}

let pen: OffscreenCanvasRenderingContext2D | null | undefined;
let measured = "";
const widths = new Map<string, number>();

function measure(text: string): number {
  if (pen === undefined) pen = typeof OffscreenCanvas === "undefined" ? null : new OffscreenCanvas(1, 1).getContext("2d");
  if (!pen) return textWidthUnits(text);
  const font = `${letters().weight} 100px ${letters().fonts}`;
  if (font !== measured) {
    pen.font = measured = font;
    widths.clear();
  }
  let width = widths.get(text);
  if (width === undefined) {
    width = pen.measureText(text).width / 100 + [...text].length * OVERLAY_LETTER_SPACING;
    if (widths.size > 2000) widths.clear();
    widths.set(text, width);
  }
  return width;
}

function tokenize(text: string, breaking: Breaking): Token[] {
  const space = measure("가 가") - 2 * measure("가");
  return text.trim().split(/\s+/u).filter(Boolean).flatMap(word => piecesOf(word, breaking)
    .map(({ text: part, cost }, index) => ({ text: part, width: measure(part), gap: index ? 0 : space, cost })));
}

/** Free span of each line of a block that starts at the given strip. */
function lineSpans(shape: LayoutShape, row: number, count: number, lineHeight: number): [number, number][] | null {
  const spans: [number, number][] = [];
  for (let line = 0; line < count; line += 1) {
    const first = Math.floor(row + line * lineHeight + 1e-6), last = Math.ceil(row + (line + 1) * lineHeight - 1e-6);
    if (last > shape.spans.length) return null;
    let left = -Infinity, right = Infinity;
    for (let index = first; index < last; index += 1) {
      left = Math.max(left, shape.spans[index][0]);
      right = Math.min(right, shape.spans[index][1]);
    }
    if (right <= left) return null;
    spans.push([left, right]);
  }
  return spans;
}

/** Whether the words, in order, need exactly these lines. */
function fills(tokens: Token[], room: number[]): boolean {
  let line = 0, used = 0;
  for (const token of tokens) {
    const next = used ? used + token.gap + token.width : token.width;
    if (next <= room[line]) { used = next; continue; }
    if (used) line += 1;
    if (line >= room.length || token.width > room[line]) return false;
    used = token.width;
  }
  return line === room.length - 1;
}

/** Break the words so that every line is filled to a similar degree. */
function balance(tokens: Token[], room: number[]): Omit<Placement, "row"> | null {
  const total = room.reduce((sum, width) => sum + width, 0);
  const wanted = tokens.reduce((sum, token) => sum + token.width + token.gap, 0) / total;
  type State = Omit<Placement, "row"> & { cost: number };
  let best: (State | undefined)[] = [{ cost: 0, lines: [], spaced: [], widths: [] }];
  for (const width of room) {
    const next: typeof best = [];
    best.forEach((state, start) => {
      if (!state) return;
      let used = 0, text = "";
      for (let end = start; end < tokens.length; end += 1) {
        const token = tokens[end];
        used += end === start ? token.width : token.gap + token.width;
        text += end > start && token.gap ? ` ${token.text}` : token.text;
        if (used > width) break;
        const cost = state.cost + (used - width * wanted) ** 2 + tokens[start].cost;
        if (cost < (next[end + 1]?.cost ?? Infinity)) next[end + 1] = {
          cost, lines: [...state.lines, text], spaced: [...state.spaced, start > 0 && tokens[start].gap > 0], widths: [...state.widths, used],
        };
      }
    });
    best = next;
  }
  return best[tokens.length] ?? null;
}

/** The middle of a balloon's area, so that a tail or a narrow end hardly counts. */
function middleOf(shape: LayoutShape): { x: number; y: number } {
  let area = 0, x = 0, y = 0;
  shape.spans.forEach(([left, right], row) => {
    area += right - left;
    x += (right - left) * (left + right) / 2;
    y += (right - left) * (row + 0.5);
  });
  return { x: x / area, y: shape.y + y / area * shape.row_height };
}

/** The largest size whose block lies within ``reach`` of the anchor. */
function largest(tokens: Token[], shape: LayoutShape, anchor: { x: number; y: number }, limit: number, reach = Infinity): { size: number; placement: Placement } | null {
  const rows = shape.spans.length, step = shape.row_height;
  const widest = Math.max(...shape.spans.map(([left, right]) => right - left));
  const longest = Math.max(...tokens.map(token => token.width));
  const total = tokens.reduce((sum, token) => sum + token.width, 0);
  const find = (size: number): { row: number; room: number[] } | null => {
    const lineHeight = size * OVERLAY_LINE_HEIGHT / step;
    if (longest * size > widest) return null;
    const middle = (anchor.y - shape.y) / step;
    for (let count = Math.max(1, Math.ceil(total * size / widest)); count <= tokens.length && count * lineHeight <= rows; count += 1) {
      // From the anchor outwards: the first fit is the nearest.
      const last = Math.floor(rows - count * lineHeight + 1e-6);
      const start = Math.max(0, Math.min(last, Math.round(middle - count * lineHeight / 2)));
      for (let turn = 0; turn <= 2 * Math.max(start, last - start); turn += 1) {
        const row = start + (turn % 2 ? (turn + 1) / 2 : -turn / 2);
        if (row < 0 || row > last) continue;
        if (Math.abs(row + count * lineHeight / 2 - middle) > Math.max(1, reach / step)) continue;
        const spans = lineSpans(shape, row, count, lineHeight);
        if (!spans) continue;
        const center = spans.reduce((sum, [left, right]) => sum + left + right, 0) / (2 * count);
        for (const x of [anchor.x, center]) {
          if (Math.abs(x - anchor.x) > reach) continue;
          const room = spans.map(([left, right]) => 2 * Math.min(x - left, right - x) / size);
          if (fills(tokens, room)) return { row, room };
        }
      }
    }
    return null;
  };
  let low = 1, high = limit, best = find(low);
  if (!best) return null;
  for (let attempt = 0; attempt < 10; attempt += 1) {
    const size = (low + high) / 2, found = find(size);
    if (found) { best = found; low = size; } else high = size;
  }
  const broken = balance(tokens, best.room);
  return broken && { size: low, placement: { ...broken, row: best.row } };
}

/**
 * Lay a translation out in centred lines that follow the balloon's outline, in
 * the largest size that fits but never above the original lettering. It stays in
 * the middle of the balloon unless that costs much of its size. Words are
 * kept whole unless one long word would make the text much smaller.
 */
export function fitBalloonText(text: string, shape: LayoutShape, maximumFontSize: number): BalloonText | null {
  // Looking beyond the final size picks the line breaks that suit the balloon.
  const anchor = middleOf(shape);
  const search = (breaking: Breaking, most = 1) => {
    const tokens = tokenize(text, breaking), limit = most < 1 ? maximumFontSize * most : maximumFontSize * 2;
    let anywhere: ReturnType<typeof largest> | undefined;
    for (const reach of CENTRED_WITHIN) {
      const centred = largest(tokens, shape, anchor, limit, reach * maximumFontSize);
      if (centred && centred.size >= maximumFontSize * most * 0.99) return centred;
      anywhere ??= largest(tokens, shape, anchor, limit);
      if (!anywhere) return null;
      if (centred && centred.size >= CENTRED_SIZE * Math.min(anywhere.size, maximumFontSize)) return centred;
    }
    return anywhere ?? null;
  };
  let result = search("none");
  if (canBreak(text)) for (const { breaking, below, gain, most } of BREAKS) {
    const size = result?.size ?? 0, small = size < SMALL.size;
    if (size >= maximumFontSize * (small ? Math.max(below, SMALL.below) : below)) break;
    const broken = search(breaking, small ? Math.max(most, SMALL.most) : most);
    if (broken && Math.min(broken.size, maximumFontSize) > size * gain) result = broken;
  }
  if (!result) return null;
  const { lines, spaced, widths: lineWidths, row: roomyRow } = result.placement;
  const fontSize = Math.floor(Math.min(result.size, maximumFontSize) * 4) / 4;
  if (!fontSize) return null;
  const lineHeight = fontSize * OVERLAY_LINE_HEIGHT, step = shape.row_height;
  const width = Math.max(...lineWidths) * fontSize, height = lines.length * lineHeight;
  let place: { x: number; y: number } | null = null, distance = Infinity;
  for (let row = 0; row < shape.spans.length; row += 1) {
    const spans = lineSpans(shape, row, lines.length, lineHeight / step);
    if (!spans) continue;
    const from = Math.max(...spans.map(([left], line) => left + lineWidths[line] * fontSize / 2));
    const to = Math.min(...spans.map(([, right], line) => right - lineWidths[line] * fontSize / 2));
    if (from > to + 0.01) continue;
    const x = Math.max(from, Math.min(to, anchor.x)), y = shape.y + row * step;
    const away = Math.hypot(x - anchor.x, y + height / 2 - anchor.y);
    if (away < distance) { distance = away; place = { x, y }; }
  }
  // A smaller block always fits inside the one that was found.
  const center = shape.spans[Math.min(shape.spans.length - 1, roomyRow)];
  place ??= { x: (center[0] + center[1]) / 2, y: shape.y + roomyRow * step };
  return { fontSize, lines, spaced, x: place.x - width / 2, y: place.y, width, height };
}
