import "../shared/style.css";
import { api } from "../shared/api";
import { providerName } from "../shared/providers";
import { getSettings } from "../shared/settings";
import { changeSettings, syncSettings } from "../shared/sharedSettings";
import { fill, texts } from "../shared/texts";
import type { RuntimeMessage, Settings, SharedSettings } from "../shared/types";

// The texts need the language that the program told Chrome.
const stored = await getSettings(), t = texts().popup;
document.documentElement.lang = texts().language.tag;
const app = document.querySelector<HTMLElement>("#app")!;
app.style.width = "370px";
app.innerHTML = `
  <h1>Floranslate</h1>
  <section class="card stack">
    <label class="switch"><input type="checkbox" role="switch" id="translation" checked><span><strong id="translationTitle">${t.on}</strong><small id="translationNote"></small></span></label>
    <button class="primary" data-action="images">${t.images}</button>
    <label>${t.direction}<select id="direction"><option value="ltr">${t.ltr}</option><option value="rtl">${t.rtl}</option></select></label>
    <label class="check"><input type="checkbox" id="autoDomain"> ${t.site}</label>
    <button class="secondary" data-action="fresh">${t.fresh}</button>
    <button class="secondary" data-action="select">${t.select}</button>
    <p class="muted">${t.onlyImages}</p>
    <div class="grid"><button data-action="toggle">${t.toggle}</button><button data-action="cancel">${t.cancel}</button></div>
    <p id="message" class="message">${t.checking}</p>
  </section>
  <div id="names"></div>
  <section class="card stack">
    <strong id="provider"></strong>
    <p class="muted">${t.inApp}</p>
    <button id="openApp">${t.openSettings}</button>
  </section>
  <button id="options">${t.connection}</button>`;

const message = document.querySelector<HTMLElement>("#message")!;
const fail = (error: unknown) => { message.textContent = error instanceof Error ? error.message : String(error); message.classList.add("error"); };
const direction = document.querySelector<HTMLSelectElement>("#direction")!, autoDomain = document.querySelector<HTMLInputElement>("#autoDomain")!;
let hostname = "";
function showSettings(settings: Settings) {
  document.querySelector("#provider")!.textContent = fill(t.way, { name: providerName(settings.provider) });
  direction.value = settings.readingDirection;
  autoDomain.checked = settings.autoTranslateDomains.includes(hostname);
}
/** The program keeps the setting; without it the old value stays and is shown again. */
async function change(update: Partial<SharedSettings>) {
  message.classList.remove("error");
  try { await changeSettings(update); message.textContent = t.saved; }
  catch (error) { fail(error); }
  showSettings(await getSettings());
}

const translationSwitch = document.querySelector<HTMLInputElement>("#translation")!;
function showTranslation(enabled: boolean, note = enabled ? t.onText : t.offText) {
  translationSwitch.checked = enabled;
  document.querySelector("#translationTitle")!.textContent = enabled ? t.on : t.off;
  document.querySelector("#translationNote")!.textContent = note;
  document.querySelectorAll<HTMLButtonElement>("[data-action=images],[data-action=fresh],[data-action=select]")
    .forEach(button => { button.disabled = !enabled; });
}
async function askTranslation(enabled?: boolean): Promise<{ enabled: boolean; message?: string }> {
  const state = await chrome.runtime.sendMessage({ type: "TRANSLATION_STATE", enabled } satisfies RuntimeMessage);
  if (state?.error) throw new Error(state.error.message);
  return state;
}
translationSwitch.onchange = async () => {
  const enabled = translationSwitch.checked;
  translationSwitch.disabled = true; message.classList.remove("error");
  message.textContent = enabled ? t.turningOn : t.turningOff;
  try {
    const state = await askTranslation(enabled);
    showTranslation(state.enabled); message.textContent = state.message ?? "";
  } catch (error: any) { showTranslation(!enabled); message.textContent = error.message; message.classList.add("error"); }
  finally { translationSwitch.disabled = false; }
};

async function init() {
  showTranslation(stored.translationEnabled);
  const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
  hostname = /^https?:/.test(tab?.url ?? "") ? new URL(tab.url!).hostname : "";
  autoDomain.disabled = !hostname;
  showSettings(stored);
  try {
    const { enabled } = await askTranslation();
    showTranslation(enabled);
    await syncSettings();
    showSettings(await getSettings());
    message.textContent = enabled ? t.ready : t.isOff;
  }
  catch (error) { fail(error); }
}

direction.onchange = () => void change({ readingDirection: direction.value as SharedSettings["readingDirection"] });
autoDomain.onchange = async () => {
  const domains = new Set((await getSettings()).autoTranslateDomains);
  autoDomain.checked ? domains.add(hostname) : domains.delete(hostname);
  await change({ autoTranslateDomains: [...domains] });
};
document.querySelector<HTMLButtonElement>("#openApp")!.onclick = async () => {
  message.classList.remove("error");
  try { await api.openApp("read"); window.close(); } catch (error) { fail(error); }
};
document.querySelectorAll<HTMLButtonElement>("[data-action]").forEach(button => button.onclick = async () => {
  message.classList.remove("error"); message.textContent = t.starting; button.disabled = true;
  try {
    const response = await chrome.runtime.sendMessage({ type: "RUN_ACTION", action: button.dataset.action as "images" | "fresh" | "select" | "toggle" | "cancel" } satisfies RuntimeMessage);
    if (response?.error) throw new Error(response.error.message); message.textContent = t.done;
  } catch (error: any) { message.textContent = error.message; message.classList.add("error"); }
  finally { button.disabled = false; }
});
document.querySelector<HTMLButtonElement>("#options")!.onclick = () => chrome.runtime.openOptionsPage();
chrome.storage.onChanged.addListener(changes => { if (changes.interfaceLanguage) location.reload(); });
void init();

import { mountNameCandidates } from '../shared/nameCandidates';
void mountNameCandidates(document.querySelector<HTMLElement>("#names")!);
