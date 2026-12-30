import { hasConsent } from "./providers";
import { getSettings, saveSettings } from "./settings";
import type { CaptureRect, Settings, WorkContext, Work, NameCandidates, NameEntry, ImageTranslationResponse, PartialTranslation, SharedAnswer, SharedSettings } from "./types";
import { fill, texts } from "./texts";

export class ApiError extends Error {
  constructor(public code: string, message: string, public status: number) { super(message); }
}

/** The program puts its code into the folder of this extension, where nothing else in Chrome can read it. */
async function codeFromProgram(): Promise<string> {
  try { return String((await (await fetch(chrome.runtime.getURL("connection.json"), { cache: "no-store" })).json()).code ?? ""); }
  catch { return ""; }
}

async function send(path: string, init: RequestInit = {}, refused = ""): Promise<Response> {
  const settings = await getSettings();
  let code = refused ? "" : settings.pairingToken;
  if (!code) {
    code = await codeFromProgram();
    if (!code || code === refused) throw new ApiError("not_connected", texts().error.notConnected, refused ? 401 : 0);
    await saveSettings({ pairingToken: code });
  }
  const headers = new Headers(init.headers);
  headers.set("X-Pairing-Token", code);
  if (init.body && typeof init.body === "string") headers.set("Content-Type", "application/json");
  let response: Response;
  try { response = await fetch(`${settings.serverUrl}${path}`, { ...init, headers }); }
  catch { throw new ApiError("not_running", texts().error.notRunning, 0); }
  if (!response.ok) {
    const body = await response.json().catch(() => ({}));
    const detail = body.error ?? body.detail ?? {};
    // The program made a new code since. Its folder has it.
    if (detail.code === "invalid_pairing_token" && !refused) return send(path, init, code);
    throw new ApiError(detail.code ?? "request_failed", detail.message ?? fill(texts().error.request, { status: response.status }), response.status);
  }
  return response;
}

async function request<T>(path: string, init: RequestInit = {}): Promise<T> {
  return (await send(path, init)).json();
}

/** Read a page that arrives balloon by balloon, one JSON object per line. */
export async function readPage(
  response: Response, onPartial: (partial: PartialTranslation) => void,
): Promise<ImageTranslationResponse> {
  if (!response.headers.get("content-type")?.includes("ndjson")) return response.json();
  const reader = response.body!.pipeThrough(new TextDecoderStream()).getReader();
  let text = "";
  for (;;) {
    let part: ReadableStreamReadResult<string>;
    try { part = await reader.read(); }
    catch { throw new ApiError("not_running", texts().error.lost, 0); }
    if (part.done) throw new ApiError("incomplete", texts().error.incomplete, 0);
    text += part.value;
    for (let end; (end = text.indexOf("\n")) >= 0; text = text.slice(end + 1)) {
      const line = JSON.parse(text.slice(0, end));
      if (line.error) throw new ApiError(line.error.code ?? "request_failed", line.error.message ?? texts().error.failed, 0);
      if (line.result) return line.result;
      if (line.partial) onPartial(line.partial);
    }
  }
}

export const api = {
  createWork: (title: string) => request<Work>('/v1/glossary/works', {method:'POST', body: JSON.stringify({title})}),
  bindWork: (id: string, context: WorkContext) => request<Work>(`/v1/glossary/works/${encodeURIComponent(id)}/bind`, {method:'POST', body:JSON.stringify(context)}),
  saveName: (id: string, entry: NameEntry, language: string) => request<Work>(`/v1/glossary/works/${encodeURIComponent(id)}/entries?language=${encodeURIComponent(language)}`, {method:'POST', body:JSON.stringify(entry)}),
  nameCandidates: (context: WorkContext, language: string) => request<NameCandidates|null>(`/v1/glossary/candidates?language=${encodeURIComponent(language)}`, {method:'POST', body:JSON.stringify(context)}),
  suggestNames: (id: string, sources: string[], load_model: boolean) => request<{model_loaded: boolean; suggestions: Record<string, string[]>}>(`/v1/glossary/works/${encodeURIComponent(id)}/suggest`, {method:'POST', body:JSON.stringify({sources, load_model})}),
  /** After a page: starts the pause after which the models are freed. */
  pageDone: () => request("/v1/memory/optimize?keep_ollama_ready=true", { method: "POST" }),
  sharedSettings: () => request<SharedAnswer>("/v1/settings/reading"),
  changeSettings: (update: Partial<SharedSettings>) => request<SharedAnswer>("/v1/settings/reading", { method: "POST", body: JSON.stringify(update) }),
  importSettings: (settings: SharedSettings) => request<SharedAnswer>("/v1/settings/reading/import", { method: "POST", body: JSON.stringify(settings) }),
  /** Messages between parts of an extension are text, so the font travels as text. */
  fontFile: async (key: string) => {
    const bytes = new Uint8Array(await (await send(`/v1/fonts/${encodeURIComponent(key)}`)).arrayBuffer());
    let text = "";
    for (let at = 0; at < bytes.length; at += 0x8000) text += String.fromCharCode(...bytes.subarray(at, at + 0x8000));
    return { data: btoa(text) };
  },
  /** Bring the program's window to the front with this screen. */
  openApp: (screen: string, work = "") => request("/v1/desktop/open", { method: "POST", body: JSON.stringify({ screen, work }) }),
  /** Answers when the button in the program's window is pressed, or after a while with null. */
  waitForStart: () => request<{ number?: number | null }>("/v1/desktop/start/wait"),
  reportStart: (number: number, report: { phase: string; site?: string; message?: string }) =>
    request(`/v1/desktop/start/${number}`, { method: "POST", body: JSON.stringify(report) }),
  translationState: () => request<{ enabled: boolean; namesChangedAt: number }>("/v1/settings/translation"),
  switchTranslation: (enabled: boolean) => request<{ enabled: boolean; cancelled: number; message: string }>("/v1/settings/translation", { method: "POST", body: JSON.stringify({ enabled }) }),
  translateImage: async (image: string | Blob, jobId: string, work_context?: WorkContext, onPartial?: (partial: PartialTranslation) => void,
    pictures?: (direction: Settings["readingDirection"]) => CaptureRect[],
    /** Do not use what is stored about this page. */
    fresh = false,
  ) => {
    const settings = await getSettings();
    const blob = typeof image === "string" ? await (await fetch(image)).blob() : image;
    const form = new FormData();
    form.set("image", blob, "capture.png"); form.set("source_language", settings.sourceLanguage); form.set("target_language", settings.targetLanguage);
    form.set("job_id", jobId); form.set("reading_direction", settings.readingDirection);
    if (pictures) form.set("pictures", JSON.stringify(pictures(settings.readingDirection)));
    if (onPartial) form.set("stream", "true");
    if (fresh) { form.set("fresh", "true"); form.set("forget_names", String(settings.freshForgetsNames)); }
    if (work_context) form.set("work_context", JSON.stringify(work_context));
    form.set("provider", settings.provider); form.set("fallback_enabled", String(settings.fallbackEnabled)); form.set("cloud_consent", String(hasConsent(settings, settings.provider)));
    form.set("preprocessing", JSON.stringify({
      min_confidence: settings.minConfidence,
      orientation: true,
      small_text: true,
      manga_mode: settings.mangaMode,
      // A 1.5x first pass is faster on CPU. The backend selectively rechecks
      // suspicious missing rows from the original crop at 2x.
      scale: settings.mangaMode ? 1.5 : 1,
      contrast: settings.mangaMode ? 1.35 : 1,
      grayscale: settings.mangaMode,
      denoise: false
    }));
    const response = await send("/v1/translate/image", { method: "POST", body: form });
    return onPartial ? readPage(response, onPartial) : response.json() as Promise<ImageTranslationResponse>;
  },
  cancel: (jobId: string) => request(`/v1/jobs/${encodeURIComponent(jobId)}/cancel`, { method: "POST" })
};
