import { useLanguage } from "./texts";
import type { Settings } from "./types";

export const DEFAULT_SETTINGS: Settings = {
  serverUrl: "http://127.0.0.1:8765",
  pairingToken: "",
  translationEnabled: true,
  provider: "ollama",
  sourceLanguage: "auto",
  targetLanguage: "ko",
  fallbackEnabled: false,
  cloudConsents: [],
  minConfidence: 0.35,
  autoTranslateDomains: [],
  mangaMode: true,
  readingDirection: "ltr",
  continueOnPageTurn: true,
  freshForgetsNames: false,
  letters: { key: "", family: "", weights: "", weight: 600, scale: 1 },
  interfaceLanguage: ""
};

export async function getSettings(): Promise<Settings> {
  const settings = await chrome.storage.local.get(DEFAULT_SETTINGS) as Settings;
  // Everything that shows a text has asked for the settings before.
  useLanguage(settings.interfaceLanguage);
  return settings;
}

/** Only for what belongs to this browser. `changeSettings` changes what the program keeps. */
export async function saveSettings(update: Partial<Settings>): Promise<void> {
  await chrome.storage.local.set(update);
}
