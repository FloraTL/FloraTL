import "../shared/style.css";
import { api } from "../shared/api";
import { getSettings, saveSettings } from "../shared/settings";
import { syncSettings } from "../shared/sharedSettings";

const app = document.querySelector<HTMLElement>("#app")!;
app.style.maxWidth = "880px"; app.style.margin = "0 auto";
app.innerHTML = `
  <h1>FloraTL</h1>
  <section class="card stack"><h2>앱과 연결</h2>
    <p id="message" class="message">앱과 연결하는 중…</p>
    <p class="muted">번역 방식, 언어, 자동 번역 같은 설정과 작품·이름은 앱에서 바꿉니다.</p>
    <div class="grid"><button data-screen="read">앱에서 설정 열기</button><button data-screen="names">앱에서 이름 관리</button></div>
    <details><summary>고급: 앱 없이 서버만 실행할 때</summary><div class="stack">
      <div class="row"><label>서버 주소<input id="serverUrl"></label><label>연결 코드<input id="token" type="password" autocomplete="off"></label></div>
      <button id="save">저장하고 연결 확인</button></div></details>
  </section>`;

const serverUrl = document.querySelector<HTMLInputElement>("#serverUrl")!, token = document.querySelector<HTMLInputElement>("#token")!;
const message = document.querySelector<HTMLElement>("#message")!;
const CONNECTED = "앱에 연결되어 있습니다. Chrome에서 만화를 열고 앱의 '번역 시작'을 누르세요.";
async function attempt(work: () => Promise<unknown>, done: string) {
  try { await work(); message.textContent = done; message.classList.remove("error"); }
  catch (error) { message.textContent = error instanceof Error ? error.message : String(error); message.classList.add("error"); }
}

document.querySelector<HTMLButtonElement>("#save")!.onclick = async () => {
  await saveSettings({ serverUrl: serverUrl.value.trim().replace(/\/$/, ""), pairingToken: token.value.trim() });
  await attempt(syncSettings, "저장했고 서버에 연결했습니다.");
};
for (const button of document.querySelectorAll<HTMLButtonElement>("[data-screen]"))
  button.onclick = () => void attempt(() => api.openApp(button.dataset.screen!), "앱 창을 열었습니다.");

void (async () => {
  const settings = await getSettings();
  serverUrl.value = settings.serverUrl; token.value = settings.pairingToken;
  // The program may still be starting.
  for (let tries = 0; tries < 20; tries += 1) {
    await attempt(syncSettings, CONNECTED);
    if (!message.classList.contains("error")) return;
    await new Promise(done => setTimeout(done, 3000));
  }
})();
