import type { CloudService, ProviderId, Settings } from "./types";

const NAMES: Record<"libretranslate" | "ollama" | CloudService, string> = {
  libretranslate: "가벼운 번역", ollama: "로컬 AI 번역", antigravity: "Gemini 구독",
  chatgpt: "ChatGPT 구독",
};

export const providerName = (provider: ProviderId): string => NAMES[provider];

export function hasConsent(settings: Pick<Settings, "cloudConsents">, provider: ProviderId): boolean {
  return settings.cloudConsents.includes(provider as CloudService);
}
