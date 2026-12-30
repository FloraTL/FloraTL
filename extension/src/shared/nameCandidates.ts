import { api } from './api';
import { button, currentPage, element } from './dom';
import { getSettings } from './settings';
import type { NameCandidate, NameCandidates, NameEntry, WorkContext } from './types';
import { fill, languageName, texts } from './texts';

const SHOWN = 5;
/** How a name such as 松葉 or Emma is spelled in the language of the translation. */
const EXAMPLES: Record<string, string> = { ko: '마츠하', en: 'Matsuha', ja: 'エマ', zh: '松叶', 'zh-TW': '松葉' };

/** Names found while translating, to be accepted or dismissed on the spot. */
export async function mountNameCandidates(root: HTMLElement) {
  // Now the language is known.
  const settings = await getSettings(), t = texts().names;
  const section = element('section'); section.className = 'card stack'; section.id = 'name-candidates';
  const heading = element('strong', t.title);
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
      const back = button(t.undo, () => save(undo, fill(t.undone, { name: undo.source_text })), message);
      back.className = 'chip';
      message.append(' ', back);
    }
  }

  function row(name: NameCandidate) {
    const { options, count, sentence, ...entry } = name;
    const box = element('div'); box.className = 'name-row stack'; box.dataset.name = name.source_text;
    const title = element('div');
    title.append(element('strong', name.source_text), element('small', ` ${name.reading ? `(${name.reading}) · ` : ''}${fill(t.seen, { n: count })}`));
    const example = element('small', sentence); example.className = 'muted';
    const custom = element('input'); custom.placeholder = t.type; custom.maxLength = 100;
    custom.setAttribute('aria-label', fill(t.typeFor, { name: name.source_text, language: languageName(language) }));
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
    const accept = button(t.register, async () => {
      const target = custom.value.trim() || chosen;
      await save({ ...entry, target_text: target, status: 'confirmed', locked: true }, fill(t.registered, { name: name.source_text, target }));
    }, message);
    accept.className = 'primary';
    const dismiss = button(t.notName, () => save(
      { ...entry, status: 'rejected', locked: true }, fill(t.dropped, { name: name.source_text }), { ...entry, status: 'candidate', locked: false },
    ), message);
    const actions = element('div'); actions.className = 'row'; actions.append(accept, dismiss);
    box.append(title, example, choices, actions);
    choose(chosen);
    return box;
  }

  function addByHand() {
    const details = element('details');
    const source = element('input'); source.placeholder = t.source; source.maxLength = 80;
    const target = element('input'); target.placeholder = fill(language in EXAMPLES ? t.targetExample : t.target, { language: languageName(language), example: EXAMPLES[language] }); target.maxLength = 100;
    const add = button(t.add, async () => {
      const source_text = source.value.trim(), target_text = target.value.trim();
      if (!source_text || !target_text) throw Error(fill(t.both, { language: languageName(language) }));
      if (!found) {
        const work = await api.createWork(page.context.title?.trim() || new URL(page.context.url).hostname);
        await api.bindWork(work.id, page.context);
        found = { work, names: [] };
      }
      await save({ source_text, reading: '', target_text, status: 'confirmed', locked: true, confidence: 1, source_kind: 'manual' },
        fill(t.registered, { name: source_text, target: target_text }));
    }, message);
    details.append(element('summary', t.addMissing), source, target, add);
    return details;
  }

  function render() {
    const names = found?.names ?? [];
    heading.textContent = fill(t.count, { n: names.length });
    hint.textContent = names.length
      ? t.hint
      : t.none;
    list.replaceChildren(...names.slice(0, shown).map(row));
    if (names.length > shown) list.append(button(fill(t.more, { n: names.length - shown }), async () => { shown = names.length; render(); }, message));
    list.append(addByHand(), button(t.manage, async () => { await api.openApp('names', found?.work.id); window.close(); }, message));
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
    const ask = button(t.ask, async () => {
      message.textContent = t.asking;
      await suggest(true);
      ask.remove(); message.textContent = t.check;
    }, message);
    section.insertBefore(ask, message);
  }

  section.append(message);
  try {
    page = await currentPage();
    language = settings.targetLanguage || language;
    await refresh();
  } catch (error) {
    hint.textContent = String(error instanceof Error ? error.message : error);
    return;
  }
  // The list is already usable without suggestions.
  await suggest(false).catch(() => undefined);
}
