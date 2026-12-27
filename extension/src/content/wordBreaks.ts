/**
 * Where a Korean word may go on in the next line. Korean words are kept whole
 * as long as they fit; a long one would make its whole balloon tiny.
 */

/** Costs of a break, in squared letters of uneven lines. */
export const NO_COST = 0, NATURAL = 2, ANYWHERE = 8;
export type Breaking = "none" | "dots" | "natural" | "anywhere";

// Verbs made of a noun and a helper, helpers after a verb, and long particles.
// A reader pauses before them anyway: 비웃음 | 당하겠지만, 후지사키 | 에게는.
const HELPERS = new RegExp(`^(?:${[
  "당(?:하|한|할|함|합|했|해)", "하(?:겠|고|기|는|다|더|던|게|지|면|려|러|여|며|니|시|세|셨|신|실|자|잖|네|나|냐|도록|거)", "[했한할합함]",
  "해(?:서|야|도|요|줘|주|버|보|라|봐|지|졌|진)", "되(?:었|어|고|는|지|면|니|게|겠|려|기|던|더|다|잖|네|나|냐|돌)", "[됐됩돼된될됨]",
  "시(?:키|켜|켰|킨|킬|킵|킴)", "스(?:럽|러|런)", "받(?:았|아|고|는|지|으|은|을|게|겠|던|기)", "버(?:리|려|렸|린|릴|립)",
  "주(?:세|시|셨|신|실|겠|고|는|지|면|었|려|기|던|잖)", "[줬줘]", "있(?:었|어|는|고|지|으|을|게|겠|던|기|잖|네|나|냐|다|습)", "없(?:었|어|는|고|지|으|을|게|겠|던|기|잖|네|나|냐|다|습|이)",
  "싶(?:었|어|은|고|지|으|다|네|잖)", "않(?:았|아|은|는|고|지|으|을|게|겠|던|기|네|나|냐|다|습)", "못(?:했|해|하|한|할|합)", "같(?:았|아|은|고|지|으|이|네|다|습)",
  "이(?:라고|라는|라도|라면|라서|라니|란|었|에요|잖아|니까|지만|거든|든지|야말로)", "에(?:서|게|게서|게는|게도)", "한테", "까지", "부터", "처럼", "보다", "으로", "이나", "마저", "조차", "밖에", "만큼", "대로", "께서",
].join("|")})`, "u");
// 3초까지만 | 이야. Only after a particle: 고양이야 is 고양이 + 야.
const PARTICLE = /[가-힣](?:까지만?|부터|에서만?|한테만?|[은는을를]?만)$/u, COPULA = /^이(?:야|다|지|죠|에요|었|라서|니까|잖|거든)/u;
// A tail that belongs to its stem: splitting it off, or inside it, reads badly.
const ENDINGS = /^(?:[가-힣]?(?:습니다|습니까|니까|는데|은데|ㄴ데|지만|거든|잖아|네요|어요|아요|에요|예요|세요|군요|구나|다고|라고|냐고|자고|면서|도록|든지|더니|어서|아서|으면|려고|는지|을까|을게|던데))/u;
const HANGUL = /[가-힣]/u;
const DOTS = /(?:\.{2,}|…+)/u;

/** The word in pieces; `cost` belongs to a line that starts with that piece. */
export function piecesOf(word: string, breaking: Breaking): { text: string; cost: number }[] {
  if (breaking === "none") return [{ text: word, cost: 0 }];
  const letters = [...word], costs = new Map<number, number>();
  for (let at = 1; at < letters.length; at += 1) {
    const before = letters.slice(0, at).join(""), after = letters.slice(at).join("");
    // "a...b" may break after the dots, "a..." before them.
    if (/[^.…](?:\.{2,}|…+)$/u.test(before) && /^[^.…!?~]/u.test(after)) costs.set(at, NO_COST);
    else if (/[^.…]$/u.test(before) && /^(?:\.{2,}|…+)[.!?…]*$/u.test(after)) costs.set(at, NO_COST);
    else if (/[가-힣][,·/~!?]+$/u.test(before) && /^[가-힣A-Za-z0-9]/u.test(after)) costs.set(at, NO_COST);
    else if (breaking !== "dots") {
      // Never a lone syllable, neither in front nor behind. A number with its unit is none.
      const head = before.split(DOTS).at(-1)!, tail = after.split(DOTS)[0];
      if (!/(?:[가-힣]|[0-9])[가-힣]['"’”」』)]?$/u.test(head) || !/^[가-힣]{2}/u.test(tail)) continue;
      // 비웃음 | 당하겠지만, not 비웃음당 | 하겠지만.
      if (/['"’”」』)]$/u.test(head)) costs.set(at, NATURAL);
      else if (HELPERS.test(tail) || PARTICLE.test(head) && COPULA.test(tail)) { if (costs.get(at - 1) !== NATURAL) costs.set(at, NATURAL); }
      else if (breaking === "anywhere" && !insideEnding(head, tail)) costs.set(at, ANYWHERE);
    }
  }
  // Pieces of one syllable could end up alone on a line. Natural places win.
  for (const [at, cost] of [...costs].sort(([a], [b]) => a - b)) {
    if (cost === ANYWHERE && (costs.has(at - 1) || (costs.get(at + 1) ?? ANYWHERE) < ANYWHERE)) costs.delete(at);
  }
  const pieces: { text: string; cost: number }[] = [];
  let start = 0, cost = 0;
  for (const [at, price] of [...costs, [letters.length, 0] as const]) {
    pieces.push({ text: letters.slice(start, at).join(""), cost });
    start = at; cost = price;
  }
  return pieces;
}

function insideEnding(head: string, tail: string): boolean {
  for (let back = 0; back <= 2; back += 1) {
    const joined = [...head].slice([...head].length - back).join("") + tail;
    const ending = ENDINGS.exec(joined)?.[0];
    // Before the ending with nothing else in between, or in its middle.
    if (ending && [...ending].length > back) return true;
  }
  return false;
}

/** Whether a word is long enough to be worth a break at all. */
export function canBreak(text: string): boolean {
  return text.split(/\s+/u).some(word => HANGUL.test(word) && [...word].length >= 4) || /[^.…\s](?:\.{2,}|…)/u.test(text);
}
