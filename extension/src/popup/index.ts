import "../shared/style.css";
import { api } from "../shared/api";
import { providerName } from "../shared/providers";
import { getSettings } from "../shared/settings";
import { changeSettings, syncSettings } from "../shared/sharedSettings";
import type { RuntimeMessage, Settings, SharedSettings } from "../shared/types";

const app = document.querySelector<HTMLElement>("#app")!;
app.style.width = "370px";
app.innerHTML = `
  <h1>FloraTL</h1>
  <section class="card stack">
    <label class="switch"><input type="checkbox" role="switch" id="translation" checked><span><strong id="translationTitle">번역 사용</strong><small id="translationNote"></small></span></label>
    <button class="primary" data-action="images">화면의 이미지 번역</button>
    <label>읽는 방향<select id="direction"><option value="ltr">왼쪽 위부터 (웹툰·한국 만화)</option><option value="rtl">오른쪽 위부터 (일본 만화)</option></select></label>
    <label class="check"><input type="checkbox" id="autoDomain"> 이 사이트는 열자마자 항상 자동 번역</label>
    <button class="secondary" data-action="fresh">기록 없이 다시 번역</button>
    <button class="secondary" data-action="select">선택 영역의 이미지 번역</button>
    <p class="muted">이미지 속 글자만 번역합니다. 페이지의 일반 글자는 그대로 둡니다.</p>
    <div class="grid"><button data-action="toggle">원본 / 번역 전환</button><button data-action="cancel">작업 취소</button></div>
    <p id="message" class="message">서버 상태를 확인하는 중…</p>
  </section>
  <div id="names"></div>
  <section class="card stack">
    <strong id="provider"></strong>
    <p class="muted">번역 방식, 언어, 이어서 번역하기 같은 설정은 앱에서 바꿉니다.</p>
    <button id="openApp">앱에서 설정 열기</button>
  </section>
  <button id="options">연결 확인</button>`;

const message = document.querySelector<HTMLElement>("#message")!;
const fail = (error: unknown) => { message.textContent = error instanceof Error ? error.message : String(error); message.classList.add("error"); };
const direction = document.querySelector<HTMLSelectElement>("#direction")!, autoDomain = document.querySelector<HTMLInputElement>("#autoDomain")!;
let hostname = "";
function showSettings(settings: Settings) {
  document.querySelector("#provider")!.textContent = `번역 방식: ${providerName(settings.provider)}`;
  direction.value = settings.readingDirection;
  autoDomain.checked = settings.autoTranslateDomains.includes(hostname);
}
/** The program keeps the setting; without it the old value stays and is shown again. */
async function change(update: Partial<SharedSettings>) {
  message.classList.remove("error");
  try { await changeSettings(update); message.textContent = "저장했습니다."; }
  catch (error) { fail(error); }
  showSettings(await getSettings());
}

const translationSwitch = document.querySelector<HTMLInputElement>("#translation")!;
function showTranslation(enabled: boolean, note = enabled
  ? "끄면 진행 중인 번역을 멈추고 모델을 모두 내립니다."
  : "다시 켤 때까지 모델을 올리지 않습니다. 자동 번역도 쉽니다.") {
  translationSwitch.checked = enabled;
  document.querySelector("#translationTitle")!.textContent = enabled ? "번역 사용" : "번역 꺼짐";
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
  message.textContent = enabled ? "번역을 켜는 중…" : "진행 중인 번역을 멈추고 모델을 내리는 중…";
  try {
    const state = await askTranslation(enabled);
    showTranslation(state.enabled); message.textContent = state.message ?? "";
  } catch (error: any) { showTranslation(!enabled); message.textContent = error.message; message.classList.add("error"); }
  finally { translationSwitch.disabled = false; }
};

async function init() {
  const settings = await getSettings();
  showTranslation(settings.translationEnabled);
  const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
  hostname = /^https?:/.test(tab?.url ?? "") ? new URL(tab.url!).hostname : "";
  autoDomain.disabled = !hostname;
  showSettings(settings);
  try {
    const { enabled } = await askTranslation();
    showTranslation(enabled);
    await syncSettings();
    showSettings(await getSettings());
    message.textContent = enabled ? "준비됨" : "번역이 꺼져 있습니다.";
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
  message.classList.remove("error"); message.textContent = "작업을 시작하는 중…"; button.disabled = true;
  try {
    const response = await chrome.runtime.sendMessage({ type: "RUN_ACTION", action: button.dataset.action as "images" | "fresh" | "select" | "toggle" | "cancel" } satisfies RuntimeMessage);
    if (response?.error) throw new Error(response.error.message); message.textContent = "작업을 완료했습니다.";
  } catch (error: any) { message.textContent = error.message; message.classList.add("error"); }
  finally { button.disabled = false; }
});
document.querySelector<HTMLButtonElement>("#options")!.onclick = () => chrome.runtime.openOptionsPage();
void init();

import { mountNameCandidates } from '../shared/nameCandidates';
void mountNameCandidates(document.querySelector<HTMLElement>("#names")!);
