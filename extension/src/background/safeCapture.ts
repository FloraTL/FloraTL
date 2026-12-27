import { withPageTextHidden } from "./pageText";

/** Chrome screenshots refer to the active tab, never implicitly to the sender. */
export async function captureRequestedTab(tab: chrome.tabs.Tab | undefined): Promise<string> {
  if (tab?.id === undefined || tab.windowId === undefined) throw new Error('캡처 요청 탭을 찾을 수 없습니다.');
  const {id, windowId} = tab;
  let changed = false;
  const activated = (info: chrome.tabs.TabActiveInfo) => { if (info.windowId === windowId) changed = true; };
  const updated = (tabId: number, info: chrome.tabs.TabChangeInfo) => {
    if (tabId === id && (info.url !== undefined || info.status === 'loading')) changed = true;
  };
  const removed = (tabId: number) => { if (tabId === id) changed = true; };
  const verify = async () => {
    const [active] = await chrome.tabs.query({active:true, windowId});
    if (changed || active?.id !== id || (tab.url && active.url !== tab.url)) {
      throw new Error('다른 탭은 캡처하지 않습니다. 번역할 탭을 앞에 띄운 뒤 다시 시도하세요.');
    }
  };
  chrome.tabs.onActivated.addListener(activated);
  chrome.tabs.onUpdated.addListener(updated);
  chrome.tabs.onRemoved.addListener(removed);
  try {
    await verify();
    const image = await withPageTextHidden(id, () => chrome.tabs.captureVisibleTab(windowId, {format:'png'}));
    await verify();
    return image;
  } finally {
    chrome.tabs.onActivated.removeListener(activated);
    chrome.tabs.onUpdated.removeListener(updated);
    chrome.tabs.onRemoved.removeListener(removed);
  }
}
