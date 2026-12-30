import { api } from "../shared/api";
import { texts } from "../shared/texts";

/** Chrome's tab that the user looks at, also while the program's window is in front of it. */
async function tabInView(): Promise<chrome.tabs.Tab> {
  const last = await chrome.windows.getLastFocused({ windowTypes: ["normal"], populate: true }).catch(() => undefined);
  const tab = last?.tabs?.find(item => item.active);
  if (!tab?.id || !/^https?:/i.test(tab.url ?? "")) throw new Error(texts().error.openComic);
  // A picture of the page can only be taken while its window is on the screen.
  await chrome.windows.update(last!.id!, { focused: true, ...(last!.state === "minimized" && { state: "normal" as const }) });
  if (last!.state === "minimized") await new Promise(done => setTimeout(done, 400));
  return tab;
}

async function start(number: number, translate: (tab: chrome.tabs.Tab) => Promise<{ error?: { message: string } } | undefined>): Promise<void> {
  const report = (phase: string, more = {}) => api.reportStart(number, { phase, ...more }).catch(() => undefined);
  try {
    const tab = await tabInView();
    await report("started", { site: new URL(tab.url!).hostname });
    const answer = await translate(tab);
    if (answer?.error) throw new Error(answer.error.message);
    await report("done");
  } catch (error) { await report("failed", { message: error instanceof Error ? error.message : String(error) }); }
}

let waiting = false;
/**
 * Wait for the button in the program's window as long as the program runs.
 * Ends when it is closed; the background calls this again once a minute.
 */
export async function waitForStart(translate: Parameters<typeof start>[1]): Promise<void> {
  if (waiting) return;
  waiting = true;
  try {
    for (;;) {
      const { number } = await api.waitForStart();
      // An earlier program does not know the question.
      if (number === undefined) return;
      if (number !== null) void start(number, translate);
      // Chrome puts a background to sleep that uses none of its functions for 30 seconds.
      await chrome.runtime.getPlatformInfo();
    }
  } catch { /* The program is closed. */ } finally { waiting = false; }
}
