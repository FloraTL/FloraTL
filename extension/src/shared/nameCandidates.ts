import { api } from './api';
import { button, currentPage, element } from './dom';
import { getSettings } from './settings';
import type { NameCandidate, NameCandidates, NameEntry, WorkContext } from './types';

const SHOWN = 5;
const LANGUAGES: Record<string, string> = { ko: '한국어', en: '영어', ja: '일본어', zh: '중국어 간체', 'zh-TW': '중국어 번체' };
const EXAMPLES: Record<string, string> = { ko: '마츠하', en: 'Matsuha', ja: 'エマ', zh: '松叶', 'zh-TW': '松葉' };

/** Names found while translating, to be accepted or dismissed on the spot. */
export async function mountNameCandidates(root: HTMLElement) {
  const section = element('section'); section.className = 'card stack'; section.id = 'name-candidates';
  const heading = element('strong', '이름 후보');
  const hint = element('p'); hint.className = 'muted'; hint.style.margin = '0';
  const list = element('div'); list.className = 'stack';
  const message = element('p'); message.className = 'message'; message.setAttribute('role', 'status');
  section.append(heading, hint, list);
  root.append(section);
  let page: { tabId: number; context: WorkContext };
  let found: NameCandidates | null = null;
  let shown = SHOWN;
  // The spellings belong to the language the page is translated into.
  let language = 'ko';
  let asked = false;

  /** Show the change at once; balloons without the name come from the cache. */
  const translateAgain = () => void chrome.tabs.sendMessage(page.tabId, { type: 'CONTENT_ACTION', action: 'refresh' }).catch(() => undefined);

  async function save(entry: NameEntry, done: string, undo?: NameEntry) {
    await api.saveName(found!.work.id, entry, language);
    translateAgain();
    await refresh();
    message.textContent = done;
    if (undo) {
      const back = button('되돌리기', () => save(undo, `${undo.source_text}을(를) 후보로 되돌렸습니다.`), message);
      back.className = 'chip';
      message.append(' ', back);
    }
  }

  function row(name: NameCandidate) {
    const { options, count, sentence, ...entry } = name;
    const box = element('div'); box.className = 'name-row stack'; box.dataset.name = name.source_text;
    const title = element('div');
    title.append(element('strong', name.source_text), element('small', ` ${name.reading ? `(${name.reading}) · ` : ''}${count}번 나옴`));
    const example = element('small', sentence); example.className = 'muted';
    const custom = element('input'); custom.placeholder = '직접 입력'; custom.maxLength = 100;
    custom.setAttribute('aria-label', `${name.source_text}의 ${LANGUAGES[language]} 표기 직접 입력`);
    const choices = element('div'); choices.className = 'chips';
    let chosen = name.target_text;
    const choose = (value: string) => {
      chosen = value;
      for (const chip of choices.querySelectorAll('button')) chip.setAttribute('aria-pressed', String(chip.textContent === value));
      accept.disabled = !(custom.value.trim() || chosen);
    };
    for (const option of options) {
      const chip = element('button', option); chip.className = 'chip';
      chip.onclick = () => { custom.value = ''; choose(option); };
      choices.append(chip);
    }
    custom.oninput = () => choose('');
    choices.append(custom);
    const accept = button('등록', async () => {
      const target = custom.value.trim() || chosen;
      await save({ ...entry, target_text: target, status: 'confirmed', locked: true }, `${name.source_text} → ${target} 등록했습니다.`);
    }, message);
    accept.className = 'primary';
    const dismiss = button('이름 아님', () => save(
      { ...entry, status: 'rejected', locked: true }, `${name.source_text}을(를) 후보에서 뺐습니다.`, { ...entry, status: 'candidate', locked: false },
    ), message);
    const actions = element('div'); actions.className = 'row'; actions.append(accept, dismiss);
    box.append(title, example, choices, actions);
    choose(chosen);
    return box;
  }

  function addByHand() {
    const details = element('details');
    const source = element('input'); source.placeholder = '원문 이름 (예: 松葉)'; source.maxLength = 80;
    const target = element('input'); target.placeholder = `${LANGUAGES[language]} 이름 (예: ${EXAMPLES[language]})`; target.maxLength = 100;
    const add = button('추가', async () => {
      const source_text = source.value.trim(), target_text = target.value.trim();
      if (!source_text || !target_text) throw Error(`원문과 ${LANGUAGES[language]} 이름을 모두 입력하세요.`);
      if (!found) {
        const work = await api.createWork(page.context.title?.trim() || new URL(page.context.url).hostname);
        await api.bindWork(work.id, page.context);
        found = { work, names: [] };
      }
      await save({ source_text, reading: '', target_text, status: 'confirmed', locked: true, confidence: 1, source_kind: 'manual' },
        `${source_text} → ${target_text} 등록했습니다.`);
    }, message);
    details.append(element('summary', '목록에 없는 이름 추가'), source, target, add);
    return details;
  }

  function render() {
    const names = found?.names ?? [];
    heading.textContent = `이름 후보 ${names.length}개`;
    hint.textContent = names.length
      ? '표기를 고르고 등록하면 이 작품에서 계속 그 표기를 씁니다.'
      : '번역하면서 찾은 이름이 여기에 나옵니다.';
    list.replaceChildren(...names.slice(0, shown).map(row));
    if (names.length > shown) list.append(button(`${names.length - shown}개 더 보기`, async () => { shown = names.length; render(); }, message));
    list.append(addByHand(), button('앱에서 이름 관리', async () => { await api.openApp('names', found?.work.id); window.close(); }, message));
  }

  async function refresh() {
    found = await api.nameCandidates(page.context, language);
    render();
  }

  /** Ask for spellings of names whose reading is not printed. */
  async function suggest(load_model: boolean) {
    // The model is only asked for Korean spellings.
    if (language !== 'ko') return;
    const sources = (found?.names ?? []).filter(name => !name.reading && !name.suggestions?.length).slice(0, 10).map(name => name.source_text);
    if (!sources.length) return;
    const { model_loaded } = await api.suggestNames(found!.work.id, sources, load_model);
    if (model_loaded) {
      // Do not wipe a spelling that is being typed.
      if (![...list.querySelectorAll('input')].some(input => input.value)) await refresh();
      return;
    }
    if (asked) return;
    asked = true;
    const ask = button('독음 없는 이름의 표기 제안 받기', async () => {
      message.textContent = '번역 모델에 물어보는 중…';
      await suggest(true);
      ask.remove(); message.textContent = '제안은 틀릴 수 있으니 확인하고 등록하세요.';
    }, message);
    section.insertBefore(ask, message);
  }

  section.append(message);
  try {
    page = await currentPage();
    const { targetLanguage } = await getSettings();
    if (targetLanguage in LANGUAGES) language = targetLanguage;
    await refresh();
  } catch (error) {
    hint.textContent = String(error instanceof Error ? error.message : error);
    return;
  }
  // The list is already usable without suggestions.
  await suggest(false).catch(() => undefined);
}
