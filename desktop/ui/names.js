"use strict";
/** The works and the names in them. Everything typed stays here until it is saved. */
const namesScreen = ({ T, api, main, esc, fill, button, goButton, report, toast, draw, target }) => {
  const TABS = { candidate: "waiting", confirmed: "known", rejected: "dropped" };
  const SEARCH_FROM = 10, ASK_AT_ONCE = 10;
  let works = null, id = "", names = [], tab = "candidate", panel = "", merging = null, query = "", asking = "", before = "", language = "ko";
  const drafts = new Map(), chosen = new Set();

  const work = () => works.find(item => item.id === id);
  /** Two chapters that became two works are told apart by the titles of their pages. */
  const label = item => esc(works.some(other => other !== item && other.title === item.title) ? item.page_title : item.title);
  const shownNames = () => names.filter(name => name.status === tab);
  const spelling = name => drafts.get(name.source_text) ?? name.target_text;
  const found = name => [name.source_text, name.reading, spelling(name)].some(text => text.includes(query.trim()));
  /** Every language has spellings of its own; the ones for the pages being read are shown. */
  const say = (text, values = {}) => fill(text, { language: T.read.languages[language], ...values });
  // The model is only asked how a name is spelled in Korean.
  const unread = () => language !== "ko" ? [] : names.filter(name => name.status === "candidate" && !name.reading && !name.target_text && !name.suggestions.length);
  const ofWork = (act, text, part = "") => button(act, text, "", part, "quiet");
  const forget = () => { drafts.clear(); chosen.clear(); panel = ""; merging = null; };

  async function load() {
    if (target() !== language) { language = target(); forget(); }
    const list = await api.all_works();
    if (!list) return draw(); // Between two engines; the next round asks again.
    if (!list.some(item => item.id === id)) { id = list[0]?.id ?? ""; forget(); }
    const asked = id, spoken = language, answer = asked ? await api.work_names(asked, spoken) : null;
    if (asked !== id || spoken !== language) return;
    works = list; names = answer?.names ?? [];
    for (const source of chosen) if (!shownNames().some(name => name.source_text === source)) chosen.delete(source);
    draw();
  }
  /** Do something that can be taken back, and offer that. */
  async function change(action, done, values = {}) {
    const last = id;
    if (!report(await action())) return draw();
    before = last;
    chosen.clear(); panel = ""; merging = null;
    await load();
    toast(done.replace(/\{(\w+)\}/g, (_, name) => values[name] ?? ""), T.names.undo);
  }
  const save = (entries, done, values) => change(async () => {
    const answer = await api.change_work(id, { entries, language });
    if (answer.ok) for (const entry of entries) drafts.delete(entry.source_text);
    return answer;
  }, done, values);

  const screen = {
    TABS,
    typing: () => main.contains(document.activeElement) && document.activeElement.matches(".names input:not([type=checkbox],[type=radio])"),
    load,
    async open(work) {
      forget(); query = "";
      if (work) id = work;
      await load();
      tab = names.some(name => name.status === "candidate") || !names.length ? "candidate" : "confirmed";
      draw();
    },

    view() {
      const t = T.names;
      const head = `<div class="row sp"><h1>${t.title}</h1><div class="row">${button("nameImport", t.import)}${works?.length ? button("namePanel", t.export, "", "export") : ""}${works?.length > 1 ? button("namePanel", t.removeAll, "", "removeAll") : ""}</div></div>`;
      if (!works?.length) return `<div class="page names">${head}<p role="status">${works ? t.noWorks : T.home.preparingText}</p></div>`;
      const now = work();
      const list = works.map(item => `<button class="work" id="nameWork-${item.id}" data-act="nameWork" data-part="${item.id}" ${item === now ? 'aria-current="true"' : ""}><span>${label(item)}</span>
        ${item.candidates ? `<i aria-label="${fill(T.home.candidates, { n: item.candidates })}">${item.candidates}</i>` : ""}</button>`).join("");
      return `<div class="page wide names">${head}<div class="split"><div class="works" role="group" aria-label="${t.works}">${list}</div>
        <div class="work-page">${screen.heading(now)}${screen.panel(now)}${language === "ko" ? "" : `<p><small>${say(t.otherLanguage)}</small></p>`}${screen.table()}</div></div></div>`;
    },

    heading(now) {
      const t = T.names, sites = [...new Set(now.bindings.map(address => /^(?:title:|https?:\/\/)([^/|]*)/.exec(address)?.[1] ?? address))];
      const facts = [sites.join(", "), now.automatic ? t.automatic : ""].filter(Boolean).join(" · ");
      const title = panel === "title"
        ? `<form class="row" data-form="title"><input class="field" id="work-title" maxlength="300" value="${esc(drafts.get("") ?? now.title)}" aria-label="${t.workTitle}"><button class="btn">${t.save}</button>${ofWork("namePanel", T.disk.cancel, "close")}</form>`
        : `<h2>${esc(now.title)}</h2>`;
      return `<div class="row sp top"><div>${title}<small>${esc(facts)}</small></div><div class="row tools">${ofWork("namePanel", t.rename, "title")}${works.length > 1 ? ofWork("namePanel", t.merge, "merge") : ""}
        ${now.bindings.length ? ofWork("namePanel", t.addresses, "addresses") : ""}${ofWork("nameRemove", t.remove)}</div></div>`;
    },

    panel(now) {
      const t = T.names, close = button("namePanel", T.disk.cancel, "", "close");
      if (panel === "export") return `<div class="ask"><b>${t.exportWhat}</b><div class="row">${button("nameExport", t.exportOne, "", "one")}${button("nameExport", t.exportAll, "", "all")}${close}</div></div>`;
      if (panel === "removeAll") return `<div class="ask"><b>${fill(t.removeAllAsk, { n: works.length })}</b><p>${t.removeAllText}</p><div class="row">${button("nameRemoveAll", t.removeAll)}${close}</div></div>`;
      if (panel === "addresses") return `<div class="ask"><b>${t.addressesText}</b>${now.bindings.map((address, index) => {
        const [, host, title] = /^title:([^|]*)\|(.*)$/.exec(address) ?? [];
        return `<div class="row sp"><span>${host ? fill(t.byTitle, { host, title }) : esc(address.split("|")[0])}</span>${button("nameDisconnect", t.disconnect, "", String(index))}</div>`;
      }).join("")}<div class="row">${button("namePanel", t.close, "", "close")}</div></div>`;
      if (panel === "merge" && !merging) return `<div class="ask"><b>${t.mergeWith}</b><div class="row">${works.filter(item => item !== now).map(item => button("nameInto", label(item), "", item.id)).join("")}${close}</div></div>`;
      if (panel === "merge") {
        const into = works.find(item => item.id === merging.into);
        const clashes = merging.clashes.map(({ source, choices }, index) => `<fieldset class="row"><legend><b lang="ja">${esc(source)}</b> ${t.clash}</legend>${choices.map((choice, place) =>
          `<label class="row"><input type="radio" name="clash-${index}" id="clash-${index}-${place}" value="${esc(choice)}" ${merging.picks[source] === choice ? "checked" : ""}>${esc(choice)}</label>`).join("")}</fieldset>`).join("");
        return `<div class="ask"><b>${label(now)} → ${into ? label(into) : ""}</b><p>${fill(t.mergeText, { n: names.length })}</p><p>${t.mergeAddresses}</p>${clashes}<div class="row">${goButton("nameMerge", t.merge)}${close}</div></div>`;
      }
      const twin = works.find(item => item.same === id) ?? (now.same && works.find(item => item.id === now.same));
      return twin && !panel ? `<div class="ask"><b>${t.sameWork}</b><p>${label(now)}<br>${label(twin)}</p>
        <div class="row">${goButton("nameSame", t.same)}${button("nameDifferent", t.different)}</div></div>` : "";
    },

    table() {
      const t = T.names, rows = shownNames(), visible = rows.filter(found), silent = unread().length, picked = rows.filter(name => chosen.has(name.source_text)).length;
      const tabs = Object.entries(TABS).map(([status, text]) => `<button role="tab" id="nameTab-${status}" data-act="nameTab" data-part="${status}" aria-selected="${status === tab}">${t[text]} ${names.filter(name => name.status === status).length}</button>`).join("");
      const ask = tab === "candidate" && silent ? `<div class="row sp silent"><small>${fill(t.silent, { n: silent })}</small>${button("nameGuess", asking || t.guess, asking ? "disabled" : "")}</div>` : "";
      const line = name => {
        const source = esc(name.source_text), value = spelling(name);
        const options = tab === "candidate" ? name.options.filter(option => option !== value) : [];
        return `<div class="name" data-source="${source}" ${found(name) ? "" : "hidden"}><input type="checkbox" id="pick-${source}" ${chosen.has(name.source_text) ? "checked" : ""} aria-label="${fill(t.pick, { name: name.source_text })}">
          <div lang="ja"><b>${source}</b><small>${name.reading ? esc(name.reading) : `<span lang="ko">${t.noReading}</span>`}</small></div>
          <div class="to"><input class="field" id="spell-${source}" maxlength="100" value="${esc(value)}" placeholder="${say(t.spelling)}" aria-label="${say(t.spellingOf, { name: name.source_text })}">
          ${options.length ? `<div class="options">${options.map((option, index) => `<button id="option-${index}-${source}" data-act="nameOption" data-part="${source}" data-value="${esc(option)}">${esc(option)}</button>`).join("")}</div>` : ""}</div>
          <small>${name.count ? fill(t.seen, { n: name.count }) : ""}</small>${name.sentence ? `<small class="sentence" lang="ja">${esc(name.sentence)}</small>` : ""}</div>`;
      };
      return `<div><div class="row sp tabs-line"><div class="tabs" role="tablist">${tabs}</div>${names.length > SEARCH_FROM ? `<input type="search" class="field" id="name-search" value="${esc(query)}" placeholder="${t.search}" aria-label="${t.search}">` : ""}</div>
        ${rows.length ? `<div class="row sp bulk"><label class="row"><input type="checkbox" id="pick-all" ${visible.length && visible.every(name => chosen.has(name.source_text)) ? "checked" : ""}>${picked ? fill(t.picked, { n: picked }) : t.pickAll}</label>
          <div class="row">${tab === "confirmed" ? "" : goButton("nameDecide", t.register, picked ? "" : "disabled", "confirmed")}${tab === "rejected" ? "" : button("nameDecide", t.notName, picked ? "" : "disabled", "rejected")}</div></div>${ask}${rows.map(line).join("")}`
          : `<p class="none">${tab === "candidate" ? t.noneWaiting : t.none}</p>`}
        <form class="add" data-form="add"><input class="field" id="add-source" maxlength="80" value="${esc(drafts.get("+source") ?? "")}" placeholder="${t.sourceExample}" aria-label="${t.source}">
          <input class="field" id="add-target" maxlength="100" value="${esc(drafts.get("+target") ?? "")}" placeholder="${say(t.spellingExample, { example: t.examples[language] })}" aria-label="${say(t.spelling)}"><button class="btn">${t.add}</button></form></div>`;
    },

    actions: {
      async nameWork(data) { await screen.open(data.part); main.scrollTop = 0; },
      nameTab(data) { tab = data.part; chosen.clear(); draw(); },
      namePanel(data) { panel = data.part === "close" ? "" : data.part; merging = null; drafts.delete(""); draw(); main.querySelector("#work-title, .ask button")?.focus(); },
      nameOption(data) { drafts.set(data.part, data.value); chosen.add(data.part); draw(); },
      async nameDecide(data) {
        const picked = shownNames().filter(name => chosen.has(name.source_text));
        const blank = data.part === "confirmed" && picked.find(name => !spelling(name).trim());
        if (blank) { toast(say(T.names.blank)); return document.getElementById(`spell-${blank.source_text}`).focus(); }
        const entries = picked.map(name => ({ ...name, target_text: spelling(name).trim(), status: data.part, locked: true }));
        await save(entries, data.part === "confirmed" ? T.names.registered : T.names.taken, { n: entries.length });
      },
      async nameGuess() {
        const sources = unread().map(name => name.source_text), from = id;
        for (let start = 0; start < sources.length; start += ASK_AT_ONCE) {
          asking = fill(T.names.guessing, { n: start, all: sources.length }); draw();
          const answer = await api.suggest_names(from, sources.slice(start, start + ASK_AT_ONCE));
          if (!report(answer)) break;
          if (id === from) await load();
          if (start + ASK_AT_ONCE >= sources.length) toast(T.names.guessed);
        }
        asking = ""; draw();
      },
      nameRemove: () => change(() => api.delete_work(id), T.names.removed, { title: work().title }),
      nameRemoveAll: () => change(() => api.delete_all_works(), T.names.removedAll, { n: works.length }),
      nameDisconnect: data => change(() => api.change_work(id, { disconnect: work().bindings[data.part] }), T.names.disconnected),
      nameDifferent: () => change(() => api.tell_apart(id), T.names.toldApart),
      async nameSame() {
        const newer = work().same ? id : works.find(item => item.same === id).id, into = works.find(item => item.id === newer).same;
        if (newer !== id) { id = newer; forget(); await load(); }
        await screen.actions.nameInto({ part: into });
      },
      async nameInto(data) {
        const there = (await api.work_names(data.part, language))?.names ?? [], clashes = [];
        for (const name of names) {
          const other = there.find(item => item.source_text === name.source_text);
          if (name.status === "confirmed" && other?.status === "confirmed" && other.target_text !== name.target_text) clashes.push({ source: name.source_text, choices: [other.target_text, name.target_text] });
        }
        panel = "merge"; merging = { into: data.part, clashes, picks: Object.fromEntries(clashes.map(clash => [clash.source, clash.choices[0]])) };
        draw(); main.querySelector("#nameMerge")?.focus();
      },
      async nameMerge() {
        const from = id, { into, picks } = merging;
        await change(async () => {
          const answer = await api.merge_works(from, into, picks, language);
          if (answer.ok) id = into;
          return answer;
        }, T.names.merged);
      },
      async nameUndo() {
        if (!report(await api.undo_names(), T.names.undone)) return;
        id = before; forget();
        await load();
      },
      async nameExport(data) {
        const answer = await api.export_names(data.part === "one" ? id : "");
        if (report(answer, answer.path ? T.names.exported : "")) { panel = ""; draw(); }
      },
      async nameImport() {
        const answer = await api.import_names();
        if (!report(answer) || !answer.work) return;
        before = id;
        await screen.open(answer.work);
        toast(T.names.imported, T.names.undo);
      },
    },

    input({ id: field, value }) {
      if (field === "name-search") {
        // Typing must not be interrupted, so the lines are only hidden.
        query = value;
        for (const row of main.querySelectorAll(".name")) row.hidden = !found(names.find(name => name.source_text === row.dataset.source));
      } else drafts.set({ "work-title": "", "add-source": "+source", "add-target": "+target" }[field] ?? field.replace(/^spell-/, ""), value);
    },

    async changed({ id: field, checked, value, name: group }) {
      if (field === "pick-all") for (const name of shownNames().filter(found)) checked ? chosen.add(name.source_text) : chosen.delete(name.source_text);
      else if (field.startsWith("pick-")) checked ? chosen.add(field.slice(5)) : chosen.delete(field.slice(5));
      else if (field.startsWith("clash-")) merging.picks[merging.clashes[group.slice(6)].source] = value;
      else if (field.startsWith("spell-")) {
        const name = names.find(item => item.source_text === field.slice(6));
        if (!name || tab === "rejected") return;
        if (tab === "candidate") {
          if (!value.trim()) return;
          chosen.add(name.source_text);
          // Going on to the next field counts as typing, so the screen is not drawn anew yet.
          document.getElementById(`pick-${name.source_text}`).checked = true;
          for (const status of ["confirmed", "rejected"]) main.querySelector(`#nameDecide-${status}`).disabled = false;
        }
        else if (!value.trim()) { drafts.delete(name.source_text); toast(say(T.names.blank)); }
        else if (value.trim() !== name.target_text) return save([{ ...name, target_text: value.trim(), locked: true }], T.names.saved, { name: value.trim() });
      } else return;
      draw();
    },

    async submit(form) {
      if (form === "title") {
        const title = (drafts.get("") ?? work().title).trim();
        if (!title) return toast(T.names.blankTitle);
        return change(() => api.change_work(id, { title }), T.names.renamed);
      }
      const source_text = (drafts.get("+source") ?? "").trim(), target_text = (drafts.get("+target") ?? "").trim();
      if (!source_text || !target_text) return toast(say(T.names.addBoth));
      const known = names.find(name => name.source_text === source_text) ?? { source_text };
      drafts.delete("+source"); drafts.delete("+target"); tab = "confirmed";
      await save([{ ...known, target_text, status: "confirmed", locked: true }], T.names.saved, { name: target_text });
    },
  };
  return screen;
};
