import { api } from "../shared/api";
import { getSettings, saveSettings } from "../shared/settings";
import { syncSettings } from "../shared/sharedSettings";
import type { PartialTranslation, RuntimeMessage } from "../shared/types";
import { cropCapture, picturesInReadingOrder, remapImageResponse, stitchNativeCanvasCapture } from "./capture";
import { followsTab, followTab, forgetTab, loadNewVersion, resumeTabs } from "./newVersion";
import { captureRequestedTab } from './safeCapture';
import { waitForStart } from "./startRequest";
import { texts } from "../shared/texts";

/** The server decides; the copy in the settings is what open tabs listen to. */
async function rememberTranslationState(enabled: boolean): Promise<void> {
  if ((await getSettings()).translationEnabled !== enabled) await saveSettings({ translationEnabled: enabled });
}

async function showTranslationState(): Promise<void> {
  await chrome.action.setBadgeBackgroundColor({ color: "#6b7280" });
  await chrome.action.setBadgeText({ text: (await getSettings()).translationEnabled ? "" : "OFF" });
}

let currentJobId: string | null = null;
let currentJobTab: number | undefined;

async function activeTab(): Promise<chrome.tabs.Tab> {
  const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
  if (!tab?.id) throw new Error(texts().error.noTab);
  return tab;
}

async function sendContentAction(tab: chrome.tabs.Tab, action: "images" | "fresh" | "select" | "toggle") {
  const url = tab.url ?? "";
  if (!/^https?:\/\//i.test(url)) {
    throw new Error(texts().error.notHere);
  }
  try {
    return await chrome.tabs.sendMessage(tab.id!, { type: "CONTENT_ACTION", action });
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error);
    if (!message.includes("Receiving end does not exist") && !message.includes("Could not establish connection")) throw error;
    await chrome.scripting.executeScript({ target: { tabId: tab.id! }, files: ["content.js"] });
    return chrome.tabs.sendMessage(tab.id!, { type: "CONTENT_ACTION", action });
  }
}

chrome.runtime.onMessage.addListener((message: RuntimeMessage, sender, sendResponse) => {
  (async () => {
    // Chrome may have just started this background: errors need their language.
    await getSettings();
    if (message.type === "RUN_ACTION") {
      if (message.action === "cancel") {
        if (!currentJobId) return { cancelled: false };
        const result = await api.cancel(currentJobId);
        currentJobId = null;
        return result;
      }
      const tab = await activeTab();
      return sendContentAction(tab, message.action);
    }
    if (message.type === "AUTO_STATE") {
      // Lives as long as the tab: following a chapter must survive real page
      // loads, but opening the site again tomorrow must not start it.
      const host = new URL(sender.tab?.url ?? sender.url ?? "about:blank").hostname;
      if (message.start) await followTab(sender.tab!.id!, host);
      return { active: await followsTab(sender.tab!.id!, host) };
    }
    if (message.type === "CANCEL_STALE") {
      if (!currentJobId || currentJobTab !== sender.tab?.id) return { cancelled: false };
      return api.cancel(currentJobId);
    }
    if (message.type === "FONT_FILE") return api.fontFile(message.key);
    if (message.type === "TRANSLATION_STATE") {
      // The reader is back from the program's window. Open tabs hear of a new font through the copy.
      if (message.enabled === undefined) void syncSettings().catch(() => undefined);
      const state = message.enabled === undefined ? await api.translationState() : await api.switchTranslation(message.enabled);
      await rememberTranslationState(state.enabled);
      return state;
    }
    if (message.type === "CAPTURE_TRANSLATE") {
      const jobId = `job-${crypto.randomUUID()}`;
      currentJobId = jobId;
      currentJobTab = sender.tab?.id;
      try {
      // A setting changed in the window counts from the next page on.
      await syncSettings().catch(() => undefined);
      let cropped = null;
      let upload: Blob | string | null = null;
      if (message.native_capture) {
        try {
          cropped = await stitchNativeCanvasCapture(message.native_capture);
          upload = cropped.blob;
        } catch (error) {
          console.warn("Native manga canvas capture failed; using screen capture", error);
        }
      }
      if (!upload) {
        const capture = await captureRequestedTab(sender.tab);
        cropped = message.selection ? await cropCapture(capture, message.selection, sender.tab!) : null;
        upload = cropped?.blob ?? capture;
      }
      const tabId = sender.tab?.id, requestId = message.request_id;
      const showEarly = tabId && requestId ? (partial: PartialTranslation) => {
        const result = cropped ? remapImageResponse(partial, cropped) : partial;
        // The page may be gone already; the complete result reports problems.
        void chrome.tabs.sendMessage(
          tabId, { type: "PARTIAL_RESULT", request_id: requestId, result } satisfies RuntimeMessage,
          { frameId: sender.frameId ?? 0 },
        ).catch(() => undefined);
      } : undefined;
      const result = await api.translateImage(
        upload, jobId, message.work_context, showEarly,
        cropped ? direction => picturesInReadingOrder(cropped!, direction) : undefined,
        message.fresh,
      )
        .finally(() => { if (currentJobId === jobId) currentJobId = null; });
      const mappedResult = cropped ? remapImageResponse(result, cropped) : result;
      // The reader need not wait for it.
      void api.pageDone().catch(() => undefined);
      return mappedResult;
      } finally { if (currentJobId === jobId) currentJobId = null; }
    }
  })().then(sendResponse).catch(async error => {
    // Turned off in the PC program: tell the open tabs as well.
    if (error.code === "translation_off") await rememberTranslationState(false);
    sendResponse({ error: { code: error.code ?? "extension_error", message: error.message } });
  });
  return true;
});

chrome.tabs.onRemoved.addListener(tabId => void forgetTab(tabId));
chrome.storage.onChanged.addListener((changes, area) => {
  if (area === "local" && changes.translationEnabled) void showTranslationState();
});
void showTranslationState();
void syncSettings().catch(() => undefined);
const listen = () => void waitForStart(tab => sendContentAction(tab, "images"));
listen();

// The program cannot call Chrome, so Chrome asks once a minute: settings, the switch and new versions of this extension.
const FOLLOW = "follow-program";
void chrome.alarms.get(FOLLOW).then(alarm => alarm ?? chrome.alarms.create(FOLLOW, { periodInMinutes: 1 }));
chrome.alarms.onAlarm.addListener(alarm => {
  if (alarm.name !== FOLLOW) return;
  listen();
  void (async () => {
    const { version } = await syncSettings();
    if (!currentJobId) await loadNewVersion(version);
  })().catch(() => undefined);
});
chrome.runtime.onInstalled.addListener(({ reason }) => {
  // The program's window tells that it worked. An open settings page would hold up the next version.
  if (reason === "install") void syncSettings().catch(() => chrome.runtime.openOptionsPage());
  else void getSettings().then(settings => resumeTabs(settings.autoTranslateDomains));
});
