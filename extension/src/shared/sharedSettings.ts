import { api } from "./api";
import { getSettings, saveSettings } from "./settings";
import type { SharedAnswer, SharedSettings } from "./types";

/** The program keeps these; Chrome holds a copy that open tabs listen to. */
const SHARED = [
  "provider", "sourceLanguage", "targetLanguage", "readingDirection", "fallbackEnabled", "continueOnPageTurn",
  "freshForgetsNames", "mangaMode", "minConfidence", "cloudConsents", "autoTranslateDomains",
] as const satisfies readonly (keyof SharedSettings)[];

async function remember(answer: SharedAnswer): Promise<SharedAnswer> {
  const copy = await getSettings(), next = { ...answer.settings, translationEnabled: answer.translationEnabled, ...(answer.letters && { letters: answer.letters }), ...(answer.interfaceLanguage && { interfaceLanguage: answer.interfaceLanguage }) };
  const changed = Object.entries(next).filter(([name, value]) => JSON.stringify(value) !== JSON.stringify(copy[name as keyof typeof next]));
  if (changed.length) await saveSettings(Object.fromEntries(changed));
  return answer;
}

/** Before 0.3.14 the settings lived here only. The program takes them over once. */
async function handOver(): Promise<SharedAnswer> {
  const copy = await getSettings(), settings = Object.fromEntries(SHARED.map(name => [name, copy[name]])) as unknown as SharedSettings;
  return api.importSettings(settings);
}

let asking: Promise<SharedAnswer> | null = null;
/** Bring the copy up to date. Fails while the program is closed; then the copy still serves. */
export function syncSettings(): Promise<SharedAnswer> {
  return asking ??= (async () => {
    const answer = await api.sharedSettings();
    return remember(answer.imported ? answer : await handOver());
  })().finally(() => { asking = null; });
}

export async function changeSettings(update: Partial<SharedSettings>): Promise<SharedAnswer> {
  return remember(await api.changeSettings(update));
}
