/** The program replaces the files of this extension when it is updated. Chrome does not notice; this does. */

const mark = (tabId: number) => `continue:${tabId}`;

/** Remember, as long as the tab lives, that it goes on translating by itself. */
export async function followTab(tabId: number, host: string): Promise<void> {
  await chrome.storage.session.set({ [mark(tabId)]: host });
}
export async function followsTab(tabId: number, host: string): Promise<boolean> {
  return Boolean(host) && (await chrome.storage.session.get(mark(tabId)))[mark(tabId)] === host;
}
export const forgetTab = (tabId: number) => chrome.storage.session.remove(mark(tabId));

/**
 * Load the files again when the program has another version than this code.
 * Chrome stops an extension that does so over and over, for example when it
 * was loaded from another folder; so each version gets one try, and none
 * while the user has the popup or the page with the names open.
 */
export async function loadNewVersion(version: string): Promise<boolean> {
  if (version === chrome.runtime.getManifest().version) return false;
  if ((await chrome.storage.local.get("triedVersion")).triedVersion === version) return false;
  if ((await chrome.runtime.getContexts({ contextTypes: ["POPUP", "TAB"] as chrome.runtime.ContextType[] })).length) return false;
  // Chrome forgets the session storage with the old code.
  await chrome.storage.local.set({ triedVersion: version, followedTabs: await chrome.storage.session.get() });
  chrome.runtime.reload();
  return true;
}

/** Pages that were translating by themselves go on with the new code, without being loaded again. */
export async function resumeTabs(autoTranslateDomains: string[]): Promise<void> {
  const { followedTabs = {} } = await chrome.storage.local.get("followedTabs");
  await chrome.storage.local.remove("followedTabs");
  await chrome.storage.session.set(followedTabs);
  for (const tab of await chrome.tabs.query({ url: ["http://*/*", "https://*/*"] })) {
    const host = new URL(tab.url!).hostname;
    if (tab.discarded || !(autoTranslateDomains.includes(host) || followedTabs[mark(tab.id!)] === host)) continue;
    await chrome.scripting.executeScript({ target: { tabId: tab.id! }, files: ["content.js"] }).catch(() => undefined);
  }
}
