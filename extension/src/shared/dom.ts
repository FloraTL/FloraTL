import type { WorkContext } from './types';
import { texts } from './texts';

export function element<K extends keyof HTMLElementTagNameMap>(tag: K, text = '') {
  const node = document.createElement(tag); node.textContent = text; return node;
}

export function button(text: string, action: () => Promise<void>, message: HTMLElement) {
  const node = element('button', text);
  node.onclick = async () => {
    node.disabled = true;
    try { await action(); } catch (error) { message.textContent = String(error instanceof Error ? error.message : error); }
    finally { node.disabled = false; }
  };
  return node;
}

/** The page behind the popup and the work it shows. */
export async function currentPage(): Promise<{ tabId: number; context: WorkContext }> {
  const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
  if (!tab?.id || !/^https?:/.test(tab.url || '')) throw Error(texts().error.openPage);
  let context: WorkContext;
  try { context = await chrome.tabs.sendMessage(tab.id, { type: 'GET_WORK_CONTEXT' }); }
  catch {
    await chrome.scripting.executeScript({ target: { tabId: tab.id }, files: ['content.js'] });
    context = await chrome.tabs.sendMessage(tab.id, { type: 'GET_WORK_CONTEXT' });
  }
  if (!context?.url) throw Error(texts().error.reload);
  return { tabId: tab.id, context };
}
