import type { WorkContext } from './types';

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
  if (!tab?.id || !/^https?:/.test(tab.url || '')) throw Error('번역할 웹페이지를 열어주세요.');
  let context: WorkContext;
  try { context = await chrome.tabs.sendMessage(tab.id, { type: 'GET_WORK_CONTEXT' }); }
  catch {
    await chrome.scripting.executeScript({ target: { tabId: tab.id }, files: ['content.js'] });
    context = await chrome.tabs.sendMessage(tab.id, { type: 'GET_WORK_CONTEXT' });
  }
  if (!context?.url) throw Error('페이지를 새로고침한 뒤 다시 열어주세요.');
  return { tabId: tab.id, context };
}
