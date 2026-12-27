/**
 * Hides everything that is page text, not picture, while a screenshot is
 * taken. The program translates lettering inside images only; ordinary text is
 * the job of the browser's own page translation, so it must never reach OCR,
 * not even where a heading is laid over a photo.
 *
 * User-origin `!important` rules win over any rule of the page and also reach
 * its frames. Nothing in the document itself is modified.
 */
const FREEZE = "*,*::before,*::after{transition:none!important}";
const HIDE = `
*,*::before,*::after,*::placeholder,*::marker,*::selection{
  color:transparent!important;-webkit-text-fill-color:transparent!important;
  -webkit-text-stroke-color:transparent!important;text-shadow:none!important;
  text-decoration-color:transparent!important;-webkit-text-emphasis-color:transparent!important;
  caret-color:transparent!important}
*{-webkit-background-clip:border-box!important;background-clip:border-box!important}
[data-wit-overlay]{opacity:0!important}`;

async function nextPaint(tabId: number): Promise<void> {
  await chrome.scripting.executeScript({
    target: { tabId },
    func: () => new Promise<void>(resolve => {
      const timer = setTimeout(resolve, 250);
      requestAnimationFrame(() => requestAnimationFrame(() => { clearTimeout(timer); resolve(); }));
    }),
  });
}

export async function withPageTextHidden<T>(tabId: number, capture: () => Promise<T>): Promise<T> {
  const target = { tabId, allFrames: true };
  const freeze = { target, css: FREEZE, origin: "USER" as const };
  const hide = { target, css: HIDE, origin: "USER" as const };
  try {
    await chrome.scripting.insertCSS(freeze);
    await chrome.scripting.insertCSS(hide);
    await nextPaint(tabId);
    return await capture();
  } finally {
    // Colours first, transitions after: otherwise the text would fade back in.
    await chrome.scripting.removeCSS(hide).catch(() => undefined);
    await nextPaint(tabId).catch(() => undefined);
    await chrome.scripting.removeCSS(freeze).catch(() => undefined);
  }
}
