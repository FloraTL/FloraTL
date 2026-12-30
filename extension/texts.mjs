import { mkdirSync, readdirSync, readFileSync, writeFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const folder = resolve(dirname(fileURLToPath(import.meta.url)), "../locales");
const locales = Object.fromEntries(readdirSync(folder).filter(name => name.endsWith(".json")).sort()
  .map(name => [name.slice(0, -5), JSON.parse(readFileSync(resolve(folder, name), "utf8"))]));

/** The part of every language file that the extension shows; the rest would only make each page slower. */
const texts = Object.fromEntries(Object.entries(locales).map(([code, { language, extension, app }]) => {
  const { about, ...shown } = extension;
  return [code, { language, ...shown, languages: app.read.languages, ways: app.read.ways }];
}));

export const define = { __TEXTS__: JSON.stringify(texts) };

/** Chrome shows the name and the description in its own language. */
export function writeChromeTexts(dist) {
  for (const { language, extension } of Object.values(locales)) {
    const target = resolve(dist, "_locales", language.tag.replace("-", "_"));
    mkdirSync(target, { recursive: true });
    writeFileSync(resolve(target, "messages.json"), JSON.stringify(
      { name: { message: extension.about.name }, description: { message: extension.about.description } }));
  }
}
