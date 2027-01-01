import "../shared/style.css";
import { api } from "../shared/api";
import { getSettings, saveSettings } from "../shared/settings";
import { syncSettings } from "../shared/sharedSettings";
import { texts } from "../shared/texts";

// The texts need the language that the program told Chrome.
const settings = await getSettings(), t = texts().options;
document.documentElement.lang = texts().language.tag;
document.title = t.title;
const app = document.querySelector<HTMLElement>("#app")!;
app.style.maxWidth = "880px"; app.style.margin = "0 auto";
app.innerHTML = `
  <h1>Floranslate</h1>
  <section class="card stack"><h2>${t.heading}</h2>
    <p id="message" class="message">${t.connecting}</p>
    <p class="muted">${t.inApp}</p>
    <div class="grid"><button data-screen="read">${texts().popup.openSettings}</button><button data-screen="names">${texts().names.manage}</button></div>
    <details><summary>${t.advanced}</summary><div class="stack">
      <div class="row"><label>${t.address}<input id="serverUrl"></label><label>${t.code}<input id="token" type="password" autocomplete="off"></label></div>
      <button id="save">${t.save}</button></div></details>
  </section>`;

const serverUrl = document.querySelector<HTMLInputElement>("#serverUrl")!, token = document.querySelector<HTMLInputElement>("#token")!;
const message = document.querySelector<HTMLElement>("#message")!;
async function attempt(work: () => Promise<unknown>, done: string) {
  try { await work(); message.textContent = done; message.classList.remove("error"); }
  catch (error) { message.textContent = error instanceof Error ? error.message : String(error); message.classList.add("error"); }
}

document.querySelector<HTMLButtonElement>("#save")!.onclick = async () => {
  await saveSettings({ serverUrl: serverUrl.value.trim().replace(/\/$/, ""), pairingToken: token.value.trim() });
  await attempt(syncSettings, t.saved);
};
for (const button of document.querySelectorAll<HTMLButtonElement>("[data-screen]"))
  button.onclick = () => void attempt(() => api.openApp(button.dataset.screen!), t.opened);

chrome.storage.onChanged.addListener(changes => { if (changes.interfaceLanguage) location.reload(); });
void (async () => {
  serverUrl.value = settings.serverUrl; token.value = settings.pairingToken;
  // The program may still be starting.
  for (let tries = 0; tries < 20; tries += 1) {
    await attempt(syncSettings, t.connected);
    if (!message.classList.contains("error")) return;
    await new Promise(done => setTimeout(done, 3000));
  }
})();
