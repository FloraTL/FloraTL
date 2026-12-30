import { texts } from "./texts";
import type { CloudService, ProviderId, Settings } from "./types";


export const providerName = (provider: ProviderId): string => texts().ways[provider];

export function hasConsent(settings: Pick<Settings, "cloudConsents">, provider: ProviderId): boolean {
  return settings.cloudConsents.includes(provider as CloudService);
}
