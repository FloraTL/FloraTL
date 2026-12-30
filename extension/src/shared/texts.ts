import type korean from "../../../locales/ko.json";

type Shown = Omit<typeof korean.extension, "about"> & {
  language: { name: string; tag: string; also?: string[] }; languages: Record<string, string>; ways: Record<string, string>;
};
/** Put here by the build from `locales`, see texts.mjs. */
declare const __TEXTS__: Record<string, Shown>;
const ALL = __TEXTS__, USUAL = "en";

/** The language for a name such as en-US or zh-Hant-HK; English when there is none. */
function nearest(tag: string): string {
  const parts = tag.toLowerCase().split("-");
  for (let end = parts.length; end; end -= 1) {
    const start = parts.slice(0, end).join("-");
    const found = Object.entries(ALL).find(([code, { language }]) => [code, ...language.also ?? []].some(name => name.toLowerCase() === start));
    if (found) return found[0];
  }
  return USUAL;
}
/** A group of texts, not the forms of one text for different numbers. */
const isGroup = (value: any): boolean => typeof value === "object" && value !== null && !Array.isArray(value)
  && !Object.keys(value).every(key => ["zero", "one", "two", "few", "many", "other"].includes(key));
/** English fills what a language lacks. */
const over = (base: any, texts: any): any => !isGroup(base) || !isGroup(texts) ? texts ?? base
  : { ...base, ...Object.fromEntries(Object.keys(texts).map(key => [key, over(base[key], texts[key])])) };

let code = "", shown: Shown;
/** The program says which language the user chose. Before it was asked, Chrome's own language serves. */
export function useLanguage(chosen: string): void {
  const next = chosen in ALL ? chosen : nearest(globalThis.chrome?.i18n?.getUILanguage?.() || navigator.language);
  if (next === code) return;
  code = next;
  shown = over(ALL[USUAL], ALL[code]);
}
useLanguage("");

export const texts = (): Shown => shown;
/** What a language is called; Chrome knows the names that have no text here. */
export const languageName = (language: string): string =>
  shown.languages[language] ?? new Intl.DisplayNames(shown.language.tag, { type: "language" }).of(language) ?? language;

/** Fill `{name}`. A text with several forms is chosen by the number `n`. */
export function fill(text: string | Record<string, string>, values: Record<string, string | number>): string {
  const form = typeof text === "string" ? text : text[new Intl.PluralRules(shown.language.tag).select(Number(values.n))] ?? text.other;
  return form.replace(/\{(\w+)\}/g, (_, name) => String(values[name] ?? ""));
}
