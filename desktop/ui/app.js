"use strict";
{
const $ = selector => document.querySelector(selector);
const main = $("#main");
const esc = value => String(value).replace(/[&<>"']/g, letter => `&#${letter.charCodeAt(0)};`);
/** The form of a text for the number `n`; most texts have only one. */
const formOf = (text, { n }) => typeof text === "string" ? text : text[new Intl.PluralRules(T.language.tag).select(Number(n))] ?? text.other;
const fill = (text, values) => formOf(text, values).replace(/\{(\w+)\}/g, (_, name) => esc(values[name] ?? ""));
/** The same for what is shown as plain text. */
const plain = (text, values) => formOf(text, values).replace(/\{(\w+)\}/g, (_, name) => values[name] ?? "");
/** A language without a text here has the name that the browser knows. */
const languageName = code => T.read.languages[code] ?? new Intl.DisplayNames(T.language.tag, { type: "language" }).of(code) ?? code;
const calm = matchMedia("(prefers-reduced-motion: reduce)");
const SCREENS = ["home", "names", "fonts", "read", "link", "disk", "set"], PARTS = ["engine", "models", "translator"], MODES = ["large", "small"];
const WAYS = { here: ["ollama", "libretranslate"], cloud: ["chatgpt", "antigravity"] };
const COLORS = ["#ff8a4c", "#ffc063", "#f7a3b8"];

let T, api, shown = "", screen = "home", state = null, works = [], storage = null, asking = "", switching = null, changing = "", busy = "", lastJobs = 0, providers = null, linked = false, freeing = false, offered = {}, names, fonts;
// A model of the user's own choice: what was typed, what was found, and which file of it is chosen.
let address = "", found = null, wanted = "", finding = false;

const size = bytes => bytes >= 1024 ** 3 ? `${new Intl.NumberFormat(T.language.tag, { minimumFractionDigits: 1, maximumFractionDigits: 1 }).format(bytes / 1024 ** 3)}GB` : bytes >= 1024 ** 2 ? `${Math.round(bytes / 1024 ** 2)}MB` : bytes ? T.disk.small : "0MB";
const when = seconds => {
  const date = new Date(seconds * 1000);
  return date.toDateString() === new Date().toDateString()
    ? fill(T.when.today, { time: `${date.getHours()}:${String(date.getMinutes()).padStart(2, "0")}` })
    : new Intl.DateTimeFormat(T.language.tag, { month: "long", day: "numeric" }).format(date);
};
const button = (act, text, more = "", part = "", kind = "btn") => `<button class="${kind}" id="${act}${part && `-${part}`}" data-act="${act}" ${part && `data-part="${part}"`} ${more}>${text}</button>`;
const goButton = (act, text, more = "", part = "") => button(act, text, more, part, "btn go");

/* ---------- Screens ---------- */
function situation() {
  const { engine, on, known, jobs } = state;
  if (engine === "failed") return { title: T.home.failed, text: T.home.failedText, problem: "restart" };
  if (engine === "port_in_use") return { title: T.home.port, text: T.home.portText, problem: "restart" };
  if (engine === "stopped") return { title: T.home.stopped, text: "", problem: "restart" };
  if (switching !== null) return { title: switching ? T.home.on : T.home.off, text: switching ? T.home.turningOn : T.home.turningOff, lit: switching };
  if (freeing) return { title: T.home.on, text: T.home.freeing, lit: true };
  if (engine === "starting") return known && !on ? { title: T.home.off, text: T.home.emptying } : { title: T.home.preparing, text: T.home.preparingText };
  if (!known) return { title: T.home.preparing, text: T.home.preparingText };
  return { title: on ? T.home.on : T.home.off, text: jobs ? T.home.working : on ? T.home.onText : T.home.offText, lit: on, ready: true };
}

/** How this PC reads and translates. Another choice than the present one needs new files. */
function modeChoice(now) {
  const t = T.setup, { running, gpuKnown, nvidia, readsOnGpu, recommended } = state.setup;
  const lacks = id => gpuKnown && !nvidia && id !== now && readsOnGpu.includes(id);
  return MODES.map(id => `<div class="item ${id === now ? "now" : ""} way"><label class="row sp way"><input type="radio" name="mode" id="mode-${id}" value="${id}" ${id === now ? "checked" : ""} ${running || lacks(id) ? "disabled" : ""}><span><h3>${t.modes[id]}</h3><small>${t.modes[`${id}Text`]}</small></span><span class="size">${lacks(id) ? t.needsNvidia : gpuKnown && id === recommended ? t.suits : ""}</span></label>
    ${changing === id ? `<div class="ask"><p>${t.changeText}</p><div class="row">${button("changeMode", t.change, "", id)}${button("keep", T.disk.cancel)}</div></div>` : ""}</div>`).join("");
}
const modeBox = now => `<h2>${T.setup.pc}</h2><div class="box" role="radiogroup" aria-label="${T.setup.pc}">${modeChoice(now)}</div>`;

/** The installation has the whole window until the engine works, and later while it runs. */
const installing = () => state.engine === "setup" || state.setup.running && !state.setup.model;

/** Translate what Chrome shows, without the button of the extension. */
function startBox(on) {
  const t = T.start, { phase, site, message } = state.start ?? {}, connected = state.chrome === "seen";
  const busy = phase === "asked" || state.jobs > 0;
  // Pages that the tab translates by itself count more than what became of the button.
  const goesOn = state.jobs > 0 && !["asked", "started"].includes(phase);
  const text = !connected ? t.noChrome : phase === "asked" ? t.asked : phase === "started" ? fill(t.started, { site }) : goesOn ? t.working
    : phase === "done" ? `${fill(t.done, { site })}${state.reading?.continueOnPageTurn ? ` ${t.goesOn}` : ""}` : t.text;
  const free = state.held ? button("freeModels", t.free, `title="${t.freeText}" ${busy ? "disabled" : ""}`) : "";
  return `<div class="begin"><div class="row">${goButton("start", busy ? t.busy : on ? t.go : t.onAndGo, connected && !busy ? "" : "disabled")}${free}</div>
    ${phase === "failed" && connected && !goesOn ? `<p role="alert">${esc(message) || t.noAnswer}</p>` : `<small role="status">${text}</small>`}</div>`;
}

/** An installation of an earlier version translates on with what it has. */
function newModelNote(halted) {
  const { total, done } = state.setup.parts.find(part => part.id === "translator");
  return `<div class="note"><span><b>${halted ? T.home.halted : T.home.newModel}</b><br>${fill(T.home.newModelText, { size: size(total - done) })}</span>${button("getModel", halted ? T.setup.goOn : T.home.getModel)}</div>`;
}

function chromeNote() {
  if (state.chrome === "refused") return `<div class="note bad"><b>${T.chrome.refused}</b>${goButton("link", T.chrome.reconnect)}</div>`;
  if (state.chrome === "unknown") return `<div class="note">${T.chrome.unknown}${button("link", T.chrome.connect)}</div>`;
  return `<div class="note"><span>${T.chrome.seen}<br>${fill(T.chrome.last, { when: when(state.chromeSeenAt) })}</span></div>`;
}

/** The efforts a model knows. ChatGPT may also decide by itself; the others only where there is nothing to choose. */
function effortsOf(id, model) {
  const known = offered[id]?.find(item => item.id === model)?.efforts;
  return known && (id !== "chatgpt" && known.length ? known : ["", ...known]);
}
/** The model and its effort, apart from each other. The lists are those of the user's own account. */
function choice(id, off) {
  const t = T.read, now = state.reading, model = now[`${id}Model`], effort = now[`${id}Effort`], list = offered[id] ?? [];
  const option = (value, name, chosen) => `<option value="${esc(value)}" ${value === chosen ? "selected" : ""}>${esc(name)}</option>`;
  const options = older => list.filter(item => item.older === older).map(item => option(item.id, item.name, model)).join("");
  const known = effortsOf(id, model), efforts = known ?? [effort], select = (name, inside) => `<select class="pick" id="read-${name}" ${off} aria-label="${t[name]}">${inside}</select>`;
  // The chosen model stays visible until the list is here, and also when the account has lost it.
  return `<div class="row sp"><span>${t.model}${offered[id] ? "" : `<small role="status">${t.askingModels}</small>`}</span>${select(`${id}Model`, (model && !list.some(item => item.id === model) ? option(model, model, model) : "")
      + options(false) + (options(true) && `<optgroup label="${t.olderModels}">${options(true)}</optgroup>`))}</div>
    <div class="row sp"><span>${t.effort}<small>${known?.length === 1 ? t.noEffort : t.effortText}</small></span>${
      select(`${id}Effort`, [...(efforts.includes(effort) ? [] : [effort]), ...efforts].map(value => option(value, t.efforts[value] ?? value, effort)).join(""))}</div>`;
}

/* The local models. "" or "default" in a setting is the usual model. */
const OWN_MODELS = { ja: "localModelJa", en: "localModelEn", zh: "localModelZh" };
const modelName = name => T.models[name]?.name ?? state.localModels.find(model => model.name === name)?.label ?? name;
const usualModel = () => state.localModels.find(model => model.usual)?.name;
/** Which model translates a language, or null without any, as in local_ai.py of the engine. */
function modelFor(language, without = "") {
  const now = state.reading ?? {}, usual = now.localModel || usualModel(), own = now[OWN_MODELS[language]];
  return [own === "default" ? "" : own, usual, usualModel(), ...state.localModels.map(model => model.name)]
    .find(name => name !== without && state.localModels.some(model => model.name === name && model.installed)) ?? null;
}
function localChoice(off) {
  const t = T.read, now = state.reading, has = name => state.localModels.some(model => model.name === name && model.installed);
  const row = (language, key, title, text) => {
    const best = language ? "" : usualModel(), stored = now[key] ?? "";
    // The recommended model has one entry, also when it was once chosen by its name.
    const chosen = stored === best || !best && stored === "default" ? "" : stored;
    const option = (value, name, model) => `<option value="${esc(value)}" ${value === chosen ? "selected" : ""} ${model && !has(model) && value !== chosen ? "disabled" : ""}>${esc(name)}${model && !has(model) ? ` · ${t.notHere}` : ""}</option>`;
    const list = [option("", best ? fill(t.advised, { name: modelName(best) }) : t.sameModel, best),
      ...state.localModels.filter(({ name }) => name !== best).map(({ name }) => option(name, modelName(name), name))].join("");
    const wanted = chosen === "default" || !chosen && !best ? "" : chosen || best, used = modelFor(language);
    const instead = wanted && !has(wanted) && used ? fill(t.instead, { name: modelName(used) }) : "";
    return `<div class="row sp"><span>${title}${instead || text ? `<small>${instead || text}</small>` : ""}</span><select class="pick" id="read-${key}" ${off} aria-label="${title}">${list}</select></div>`;
  };
  return `${row("", "localModel", t.localModel, t.localModelText)}${["ja", "en", "zh"].map(language => row(language, OWN_MODELS[language], t.localLanguages[language], "")).join("")}
    <div class="row sp"><small>${t.localNote}</small>${button("go", t.manageModels, 'data-to="disk"', "models", "quiet")}</div>`;
}

/** Where the user brings a model that this app does not offer. */
function ownModel(fixed) {
  const t = T.own, off = finding ? "disabled" : fixed, file = found?.files.find(item => item.name === wanted);
  const choice = !found ? "" : `<div class="ask"><b>${esc(found.title)}</b>
    ${found.files.length > 1 ? `<label class="row sp"><span>${t.file}<small>${t.fileText}</small></span><select class="pick" id="own-file" aria-label="${t.file}">${found.files.map(item => `<option value="${esc(item.name)}" ${item === file ? "selected" : ""}>${esc(item.name)} · ${size(item.size)}</option>`).join("")}</select></label>` : `<p>${size(file.size)}</p>`}
    ${file.heavy ? `<p>${t.heavy}</p>` : ""}
    <p>${found.online ? found.licence ? fill(t.licence, { name: found.licence }) : t.noLicence : t.fromFile} ${t.yours}</p>
    <div class="row">${goButton("ownGet", found.online ? T.disk.install : t.put, off)}${found.online ? button("ownPage", t.page) : ""}${button("ownForget", T.disk.cancel)}</div></div>`;
  return `<div class="item sub"><h3>${t.title}</h3><small>${t.text}</small>
    <form class="row own" id="own-form"><input class="field" id="own-address" maxlength="300" spellcheck="false" autocomplete="off" placeholder="${t.example}" value="${esc(address)}" aria-label="${t.address}"><button class="btn" ${off}>${finding ? t.finding : t.find}</button>${button("ownFile", t.choose, off)}</form>${choice}</div>`;
}

/** What the chosen service needs: a program, a login or a model. */
function access(id, status, off) {
  const t = T.read, login = state.logins?.[id], quiet = (act, text, part = "") => button(act, text, off, part, "quiet");
  if (login === undefined) return "";
  const waiting = text => `<div class="row sp"><p role="status">${text}</p>${button("cancelSignIn", T.disk.cancel, off, id)}</div>`;
  if (id !== "chatgpt") {
    if (login.waiting) return waiting(t.inConsole);
    if (status === "not_installed") return `<div class="row sp"><p>${t.setupText[id]}</p>${button("openPage", t.setup, "", `${id}_setup`)}</div>`;
    if (status === "signed_out") return `<div class="row">${goButton("signIn", t.signIn, off, id)}</div>`;
    return choice(id, off);
  }
  if (login.waiting) return waiting(t.inBrowser);
  const problem = login.problem ? `<p role="alert"><b>${t.problems[login.problem] ?? t.problems.refused}</b></p>` : "";
  const go = button("signIn", t.chatgptGo, off, id, "btn gpt");
  if (!login.signedIn) return `${problem}<p>${t.chatgptAsk}${login.account ? `<small>${fill(t.chatgptAgain, { account: login.account })}</small>` : ""}</p>
    <div class="row">${go}${login.account ? quiet("otherAccount", t.otherAccount) : ""}</div>`;
  if (!login.plan) return `${problem}<p>${t.chatgptNoPlan}</p><div class="row">${go}${quiet("signOut", t.signOut)}</div>`;
  return `${login.welcome ? `<div class="ask" role="status"><b>${t.welcome}</b><p>${t.welcomeText}</p><div class="row">${button("welcomed", t.gotIt)}</div></div>` : ""}${problem}
    ${choice(id, off)}
    <div class="row sp"><span>${t.usesPlan}<small>${esc(login.account)}</small></span><span class="row">${quiet("openPage", t.usage, "chatgpt_usage")}${quiet("signOut", t.signOut)}</span></div>`;
}

/** Always with the word that everybody finds, whatever language is shown. */
const languageTitle = () => T.set.language === "Language" ? "Language" : `${T.set.language} · Language`;
const languagePick = () => `<select class="pick" id="language" aria-label="${languageTitle()}">${T.interfaceLanguages.map(({ code, name }) => `<option value="${code}" ${code === T.language.code ? "selected" : ""}>${esc(name)}</option>`).join("")}</select>`;

const VIEWS = {
  home() {
    const now = situation();
    const halted = ["paused", "failed"].includes(state.setup.phase) && !state.setup.model;
    const missing = state.chrome !== "refused" && !state.localAi && !state.task.name && state.reading?.provider === "ollama";
    const note = now.problem ? `<div class="row">${goButton("restart", T.set.restartButton)}${button("logs", T.set.logs)}</div>`
      : !now.ready ? "" : missing
        ? `<div class="note bad"><b>${halted ? T.home.halted : T.home.noModel}</b>${goButton("getModel", halted ? T.setup.goOn : T.home.getModel)}</div>`
        : state.localUpdate && state.reading?.provider === "ollama" && !state.task.name && state.chrome === "seen" ? newModelNote(halted) : chromeNote();
    const sheets = works.map((work, index) => `<button class="sheet" id="book${index}" data-act="book" data-part="${work.id}" title="${esc(work.title)}">${plant(index)}<span><b>${esc(work.title)}</b>${work.candidates ? `<em>${fill(T.home.candidates, { n: work.candidates })}</em>` : ""}</span></button>`).join("");
    return `<div class="garden ${now.lit ? "on" : ""}"><div class="stage">
      <label class="bloom">${bloom()}<input type="checkbox" role="switch" id="power" ${now.lit ? "checked" : ""} ${now.ready ? "" : "disabled"} aria-label="${T.home.power}" title="${now.lit ? T.home.turnOff : T.home.turnOn}"></label>
      <div class="now"><h1>${now.title}</h1><p>${now.text}</p>${now.ready && !missing ? startBox(now.lit) : ""}${note}</div></div>
      <div class="sheets" ${sheets ? `role="group" aria-label="${T.home.books}"` : ""}>${sheets || (now.ready ? `<p class="empty">${T.home.noBooks}</p>` : "")}</div></div>`;
  },

  setup() {
    const t = T.setup, { phase, running, parts, chosen, seconds, waiting, unfinished, error, free, need, gpu, gpuKnown } = state.setup;
    const mine = parts.filter(part => chosen.includes(part.id));
    const total = mine.reduce((sum, part) => sum + part.total, 0), done = mine.reduce((sum, part) => sum + part.done, 0);
    const problem = phase === "failed" ? `<div class="ask" role="alert"><b>${fill(t.errors[error.code] ?? t.errors.other, error)}</b></div>` : "";
    if (phase === "idle" && !unfinished) {
      const fact = (name, value) => `<div><small>${name}</small><h3>${value}</h3></div>`;
      return `<div class="page setup"><div class="row sp"><h1>${done ? t.update : t.title}</h1>${languagePick()}</div><p>${done ? t.updateText : t.intro}</p>
        <div class="box facts">${fact(t.download, fill(t.about, { size: size(total - done) }))}${fact(t.space, fill(free >= need ? t.enough : t.short, { size: size(free), need: size(need) }))}${fact(t.graphics, !gpuKnown ? t.looking : gpu ? esc(gpu) : t.noGraphics)}</div>
        <div class="box"><div><small>${t.pc}</small><h3>${t.modes[state.setup.mode]}</h3><small>${t.modes[`${state.setup.mode}Text`]} ${t.changeLater}</small></div></div>
        <div class="row">${goButton("installAll", t.start)}<small>${t.where}</small></div></div>`;
    }
    const title = !running ? phase === "failed" ? t.failed : t.paused : phase === "finishing" ? t.finishing : phase === "checking" ? t.checking : t.downloading;
    const text = !running ? "" : phase === "finishing" ? t.finishingText : waiting ? t.waiting : seconds ? fill(seconds > 90 ? t.minutes : t.soon, { n: Math.round(seconds / 60) }) : "";
    const percent = total ? Math.floor(done / total * 100) : 0;
    return `<div class="page setup"><h1>${title}</h1>
      <div class="kit" aria-hidden="true">${mine.map(part => `<i style="--k:${COLORS[PARTS.indexOf(part.id)]};--p:${part.done / part.total * 100}"></i>`).join("")}</div>
      <div><div class="bar" role="progressbar" aria-valuenow="${percent}" aria-valuemin="0" aria-valuemax="100" aria-label="${t.progress}"><i style="width:${percent}%"></i></div>
        <div class="row sp"><span>${size(done)} / ${size(total)}</span><span role="status">${text}</span><span>${percent}%</span></div></div>
      ${problem}<div class="box">${mine.map(part => `<div class="row sp"><span><h3>${t[part.id]}</h3><small>${t[`${part.id}Text`]}</small></span><span class="size">${part.done >= part.total ? t.done : part.done ? `${Math.floor(part.done / part.total * 100)}%` : size(part.total)}</span></div>`).join("")}</div>
      <div class="row">${running ? button("pauseInstall", t.pause, phase === "finishing" ? "disabled" : "") : goButton("installAll", phase === "failed" ? t.retry : t.goOn)}${phase === "failed" ? button("logs", T.set.logs) : ""}<small>${t.keeps}</small></div>
      ${running ? "" : modeBox(state.setup.mode)}</div>`;
  },

  read() {
    const t = T.read, now = state.reading, off = state.engine === "ready" && now ? "" : "disabled";
    if (!now) return `<div class="page"><h1>${t.title}</h1><p role="status">${T.home.preparingText}</p></div>`;
    const line = (title, text, end) => `<div class="row sp"><span><h3>${title}</h3>${text ? `<small>${text}</small>` : ""}</span>${end}</div>`;
    const pick = (name, values, names) => `<select class="pick" id="read-${name}" ${off} aria-label="${t[name]}">${values.map(value => `<option value="${esc(value)}" ${value === now[name] ? "selected" : ""}>${esc(names ? names[value] : value === "auto" ? t.languages.auto : languageName(value))}</option>`).join("")}</select>`;
    const flag = name => `<label class="row sp"><span><h3>${t[name]}</h3><small>${t[`${name}Text`]}</small></span><input type="checkbox" role="switch" class="sw" id="read-${name}" data-on="${T.set.on}" data-off="${T.set.off}" ${now[name] ? "checked" : ""} ${off} aria-label="${t[name]}"></label>`;
    const chosen = now.provider;
    const { chatgpt } = state.logins ?? {};
    // This one is known without asking a program.
    const known = { chatgpt: chatgpt && (chatgpt.plan ? "ready" : chatgpt.signedIn ? "unauthorized" : "signed_out") };
    const way = id => {
      const status = known[id] || providers?.find(item => item.provider_id === id)?.status;
      const get = id === "libretranslate" || id === "ollama" && !state.localAi;
      return `<div class="item ${id === chosen ? "now" : ""} way"><label class="row sp way"><input type="radio" name="way" id="way-${id}" value="${id}" ${id === chosen ? "checked" : ""} ${off}><span><h3>${t.ways[id]}</h3><small>${t.ways[`${id}Text`]}</small></span><span class="size">${status ? t.status[status] ?? t.status.error : ""}</span></label>
        ${asking === id ? `<div class="ask"><p>${fill(t.consent, { to: t.sendsTo[id] })}<br>${id === "chatgpt" ? "" : `${t.alsoSends}<br>`}${id === "antigravity" ? `${t.improves}<br>` : ""}${t.shares}</p><div class="row">${button("agree", t.agree, "", id)}${button("keep", T.disk.cancel)}</div></div>` : ""}
        ${id === chosen ? access(id, status, off) : ""}
        ${id === chosen && id === "ollama" && state.localAi ? localChoice(off) : ""}
        ${id === chosen && get && ["not_installed", "missing_model", "not_running"].includes(status) ? `<div class="row">${button("go", T.home.getModel, 'data-to="disk"')}</div>` : ""}</div>`;
    };
    const sites = now.autoTranslateDomains;
    return `<div class="page"><h1>${t.title}</h1><p>${t.intro}</p>
      ${state.readingImported || state.chrome === "unknown" ? "" : `<div class="ask"><b>${t.notImported}</b><div class="row">${button("openChrome", T.link.openChrome)}</div></div>`}
      <div class="box">${line(t.readingDirection, t.readingDirectionText, pick("readingDirection", ["ltr", "rtl"], t.directions))}
        ${line(t.sourceLanguage, "", pick("sourceLanguage", ["auto", ...state.languages.sources]))}${line(t.targetLanguage, t.targetLanguageText, pick("targetLanguage", Object.keys(state.languages.targets)))}</div>
      <h2>${t.here}</h2><div class="box" role="radiogroup" aria-label="${t.here}">${WAYS.here.map(way).join("")}</div>
      <h2>${t.cloud}</h2><div class="box" role="radiogroup" aria-label="${t.cloud}">${WAYS.cloud.map(way).join("")}</div>
      <h2>${t.more}</h2><div class="box">${line(t.backgroundText, t.backgroundTextText, pick("backgroundText", ["large", "all", "none"], t.backgrounds))}
        ${["setPhrases", "soundEffects", "restoreBackground", "continueOnPageTurn", "freshForgetsNames", "fallbackEnabled", "mangaMode"].map(flag).join("")}
        ${line(t.minConfidence, t.minConfidenceText, `<span class="row"><input type="range" id="read-minConfidence" min="0" max="1" step="0.05" value="${now.minConfidence}" ${off} aria-label="${t.minConfidence}"><span class="size">${Math.round(now.minConfidence * 100)}%</span></span>`)}</div>
      <h2>${t.sites}</h2><div class="box">${sites.length ? sites.map((site, index) => line(esc(site), "", button("dropSite", t.dropSite, off, String(index)))).join("") : line(t.noSites, t.noSitesText, "")}</div></div>`;
  },

  names: () => names.view(),
  fonts: () => fonts.view(),

  link() {
    const t = T.link, pictures = steps(t);
    if (linked) return `<div class="page"><h1>${t.done}</h1><p role="status">${t.doneText}</p><div class="row">${goButton("go", t.home, 'data-to="home"')}${button("go", T.nav.read, 'data-to="read"', "read")}</div></div>`;
    return `<div class="page"><h1>${t.title}</h1><p>${t.intro}</p>
      <ol class="how">${pictures.map((picture, index) => `<li>${picture}<h3>${index + 1}. ${t[`step${index + 1}`]}</h3><small>${t[`step${index + 1}Text`]}</small></li>`).join("")}</ol>
      <div class="row">${goButton("openChrome", t.openChrome)}${button("copyPath", t.copyPath)}${button("openFolder", t.openFolder)}</div>
      <p role="status">${state.chrome === "seen" ? `${T.chrome.seen}. ${fill(T.chrome.last, { when: when(state.chromeSeenAt) })}` : state.chrome === "refused" ? T.chrome.refused : t.waiting}</p>
      ${state.chrome === "refused" ? `<div class="box"><div class="row sp"><span><h3>${t.trouble}</h3><small>${t.troubleText}</small></span>${button("newCode", t.makeCode, state.engine === "ready" ? "" : "disabled")}</div></div>` : ""}</div>`;
  },

  disk() {
    const t = T.disk;
    if (!storage) return `<div class="page"><h1>${t.title}</h1><p role="status">${t.measuring}</p></div>`;
    const largest = Math.max(1, ...storage.map(part => part.bytes)), task = state.task, setup = state.setup, fixed = task.name || busy || setup.running ? "disabled" : "";
    const translator = setup.parts.find(item => item.id === "translator");
    /** One translation model, which is downloaded in its row while the app goes on. */
    const modelRow = part => {
      const uses = state.reading?.provider === "ollama" ? ["ja", "en", "zh"].filter(language => modelFor(language) === part.id) : [];
      const working = setup.running && setup.model === part.id, halted = !working && setup.model === part.id && ["paused", "failed"].includes(setup.phase), percent = Math.floor(translator.done / translator.total * 100);
      const facts = [part.own ? part.licence ? fill(T.own.licence, { name: part.licence }) : T.own.brought : "", part.installed || !part.left ? "" : fill(t.getModel, { size: size(part.left) }), uses.length ? fill(t.usedFor, { languages: uses.map(language => T.read.localLanguages[language]).join(", ") }) : ""].filter(Boolean).join(" ");
      const after = modelFor(uses[0], part.id);
      const action = working ? button("pauseInstall", T.setup.pause, setup.phase === "finishing" ? "disabled" : "") : part.can === "install" ? goButton("install", halted ? T.setup.goOn : t.install, fixed, part.id) + (part.own ? button("ownForget", t.cancel, fixed) : "") : button("ask", t.remove, fixed, part.id);
      return `<div class="item sub"><div class="row sp"><span><h3>${esc(modelName(part.id))}</h3><small>${[T.models[part.id]?.text, facts].filter(Boolean).join("<br>")}</small></span><span class="row"><span class="size">${part.bytes && !working ? size(part.bytes) : ""}</span>${action}</span></div>
        ${working ? `<div class="bar" role="progressbar" aria-valuenow="${percent}" aria-valuemin="0" aria-valuemax="100" aria-label="${T.setup.progress}"><i style="width:${percent}%"></i></div><p role="status">${setup.phase === "finishing" ? T.setup.finishing : setup.waiting ? T.setup.waiting : `${size(translator.done)} / ${size(translator.total)}`}</p>`
          : part.bytes ? `<div class="bar" aria-hidden="true"><i style="width:${Math.max(1, part.bytes / largest * 100)}%"></i></div>` : ""}
        ${halted && setup.phase === "failed" ? `<div class="ask" role="alert"><b>${fill(T.setup.errors[setup.error.code] ?? T.setup.errors.other, setup.error)}</b></div>` : ""}
        ${asking === part.id ? `<div class="ask"><p>${fill(t.sureModel, { size: size(part.bytes) })}${uses.length ? ` ${after ? fill(t.sureUsed, { name: modelName(after) }) : t.sureLast}` : ""}</p><div class="row">${button("remove", t.remove, fixed, part.id)}${button("keep", t.cancel, busy ? "disabled" : "")}</div></div>` : ""}</div>`;
    };
    const lastModel = storage.filter(part => part.model).at(-1);
    const rows = storage.filter(part => part.bytes || part.can === "install" || part.id === task.name).map(part => {
      if (part.model) return modelRow(part) + (part === lastModel ? ownModel(fixed) : "");
      const working = part.id === task.name, percent = working ? /(\d+)%/.exec(task.text)?.[1] : null;
      const facts = [part.installed && part.version ? fill(t.version, part) : "", part.installed || working ? "" : fill(t[`${part.id}Get`], { size: size(translator.total - translator.done) })].filter(Boolean).join(" ");
      const action = working ? "" : part.can === "install" ? goButton("install", t.install, fixed, part.id)
        : part.can && part.bytes ? button("ask", t.remove, fixed, part.id) : "";
      return `<div class="item"><div class="row sp"><span><h3>${t[part.id]}</h3><small>${t[`${part.id}Text`]}${facts ? `<br>${facts}` : ""}</small></span><span class="row"><span class="size">${part.bytes && !working ? size(part.bytes) : ""}</span>${action}</span></div>
        ${working ? `<div class="bar"><i style="width:${percent ?? 0}%"></i></div><p role="status">${esc(task.text || t.starting)}</p><small>${t.keepOpen}</small>`
          : part.bytes ? `<div class="bar" aria-hidden="true"><i style="width:${Math.max(1, part.bytes / largest * 100)}%"></i></div>` : ""}
        ${asking === part.id ? `<div class="ask"><p>${part.id === "ollama" ? fill(t.sureOllama, { size: size(part.whole), models: part.models.join(", ") || "-" }) : fill(part.id === "unused" ? t.sureUnused : t.sure, { size: size(part.bytes) })}</p>
          <div class="row">${button("remove", t.remove, fixed, part.id)}${button("keep", t.cancel, busy ? "disabled" : "")}</div></div>` : ""}</div>`;
    });
    return `<div class="page"><h1>${t.title}</h1><p>${fill(t.total, { size: size(storage.reduce((sum, part) => sum + part.bytes, 0)) })}</p><div class="box">${rows.join("")}</div></div>`;
  },

  set() {
    const t = T.set, ready = state.engine === "ready" && state.known, idle = state.idleRelease ? Math.round(state.idleSeconds) : 0;
    const choice = (id, title, text, on) => `<label class="row sp"><span><h3>${title}</h3><small>${text}</small></span><input type="checkbox" role="switch" class="sw" id="${id}" data-on="${t.on}" data-off="${t.off}" ${on ? "checked" : ""} ${ready ? "" : "disabled"} aria-label="${title}"></label>`;
    const line = (title, text, end) => `<div class="row sp"><span><h3>${title}</h3>${text ? `<small>${text}</small>` : ""}</span>${end}</div>`;
    const chrome = { refused: T.chrome.refused, unknown: T.chrome.unknown }[state.chrome] ?? `${T.chrome.seen}. ${fill(T.chrome.last, { when: when(state.chromeSeenAt) })}`;
    return `<div class="page"><h1>${t.title}</h1>
      <div class="box">${line(languageTitle(), t.languageText, languagePick())}${line(t.follow, t.followText, `<select class="pick" id="translations" aria-label="${t.follow}">${Object.entries(t.followChoices).map(([choice, name]) => `<option value="${choice}" ${choice === state.translationsFollow ? "selected" : ""}>${name}</option>`).join("")}</select>`)}</div>
      <div class="box">${line(t.idle, t.idleText, `<select class="pick" id="idle" ${ready ? "" : "disabled"} aria-label="${t.idle}">${[90, 300, 900, 0].map(seconds => `<option value="${seconds}" ${seconds === idle ? "selected" : ""}>${t.idleTimes[seconds]}</option>`).join("")}</select>`)}${choice("update", t.update, t.updateText, state.autoUpdate)}</div>
      ${state.setup.own ? "" : modeBox(changing || state.setup.mode)}
      <div class="box">${line(t.chrome, chrome, button("link", T.chrome.reconnect))}${line(t.restart, t.restartText, button("restart", t.restartButton, state.engine === "starting" ? "disabled" : ""))}
        ${line(t.logs, t.logsText, button("logs", t.openFolder))}${line(t.version, "", `<span>${esc(state.version)}</span>`)}</div></div>`;
  },
};

/* ---------- Drawing ---------- */
function draw() {
  if (!state) return;
  document.documentElement.dataset.engine = state.engine;
  const view = installing() ? "setup" : screen;
  document.documentElement.dataset.screen = view;
  const page = VIEWS[view]();
  if (page === shown || ({ names, fonts })[view]?.typing() || document.activeElement?.id === "own-address") return;
  const focused = main.contains(document.activeElement) ? document.activeElement.id : "";
  main.innerHTML = shown = page;
  if (focused) (document.getElementById(focused) ?? main).focus({ preventScroll: true });
  $("#nav").innerHTML = SCREENS.map(name => `<button data-act="go" data-to="${name}" ${name === screen ? 'aria-current="page"' : ""}>${thing(name)}<span>${T.nav[name]}</span></button>`).join("");
}

let toastTimer;
function toast(text, undo = "") {
  $("#toast").textContent = text;
  if (undo) $("#toast").insertAdjacentHTML("beforeend", ` ${button("nameUndo", undo, "", "", "quiet")}`);
  $("#toast").hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { $("#toast").hidden = true; }, undo ? 15000 : Math.max(2600, text.length * 90));
}
function report(answer, done) {
  if (answer.ok) { if (done) toast(done); } else toast(T.error[answer.code] ?? answer.detail);
  return answer.ok;
}

/** Open the screen out of the thing that was pressed. */
function go(name, from, work = "") {
  const start = screen === "home" && from && !calm.matches ? from.getBoundingClientRect() : null;
  screen = name; asking = ""; linked = false;
  if (name === "disk") void measure();
  if (name === "read") {
    // The account may offer other models than the last time.
    offered = {};
    void askProviders();
  }
  if (name === "names") void names.open(work);
  if (name === "fonts") void fonts.load();
  draw();
  main.scrollTop = 0;
  if (start) {
    const page = main.getBoundingClientRect(), inset = (...sides) => `inset(${sides.map(side => `${Math.max(0, side)}px`).join(" ")})`;
    main.animate([{ clipPath: inset(start.top - page.top, page.right - start.right, page.bottom - start.bottom, start.left - page.left) }, { clipPath: "inset(0)" }],
      { duration: 300, easing: "cubic-bezier(.2,.8,.2,1)" });
  }
  main.focus({ preventScroll: true });
}

/** Installed programs are asked whether somebody is signed in, which takes a while. */
async function askProviders() {
  void askModels();
  providers = await api.providers();
  draw();
  void askModels();
}
async function askModels() {
  const id = state.reading?.provider;
  const connected = id === "chatgpt" ? state.logins?.chatgpt.plan : id in (state.logins ?? {}) && providers?.find(item => item.provider_id === id)?.status === "ready";
  if (!connected || id in offered) return;
  offered[id] = null; // Asked once, also when it fails; opening the screen again asks again.
  const answer = await api.models(id);
  offered[id] = report(answer) ? answer.models : [];
  await refresh();
}
async function setReading(values) {
  const saved = report(await api.set_reading(values));
  if (!saved) shown = ""; // Show the old value again.
  await refresh();
  void askModels();
  return saved;
}

/** The language of the translations goes with that of the app, stays, or the user is asked. */
async function translateInto(language) {
  // The first installation starts with the language of the app anyway.
  if (installing() || !state.reading || !state.languages?.targets[language] || state.reading.targetLanguage === language) return;
  const follows = state.translationsFollow === "ask" ? await askToFollow(language) : state.translationsFollow === "always";
  if (follows && await setReading({ targetLanguage: language })) toast(fill(T.set.followed, { name: languageName(language) }));
}
async function askToFollow(language) {
  const t = T.set, box = $("#follow");
  box.innerHTML = `<form method="dialog"><h2 id="follow-title">${fill(t.followAsk, { name: languageName(language) })}</h2><p>${fill(t.followNow, { name: languageName(state.reading.targetLanguage) })}</p>
    <label class="row"><input type="checkbox" id="follow-keep"><span>${t.followKeep}<small>${t.followKeepText}</small></span></label>
    <div class="row"><button class="btn go" value="always" autofocus>${t.yes}</button><button class="btn" value="never">${t.no}</button></div></form>`;
  box.returnValue = ""; // Escape answers for this time only.
  box.showModal();
  await new Promise(closed => box.addEventListener("close", closed, { once: true }));
  const answer = box.returnValue;
  if (answer && $("#follow-keep").checked) report(await api.let_translations_follow(answer));
  return answer === "always";
}

async function measure() { storage = await api.storage(); draw(); }

const ACTIONS = {
  go: (data, from) => go(data.to, from),
  link: (_, from) => go("link", from),
  async start() {
    if (!state.on) {
      const answer = await turn(true);
      if (!answer.ok) return;
    }
    report(await api.start());
    await refresh();
  },
  async freeModels() {
    freeing = true; draw();
    const answer = await api.free_models();
    freeing = false;
    report(answer, T.done.freed);
    await refresh();
  },
  async getModel() { await ACTIONS.install({ part: "ollama" }); },
  async installAll() { report(await api.install_all(state.setup.chosen)); await refresh(); },
  async changeMode(data) { changing = shown = ""; report(await api.change_pc(data.part)); await refresh(); },
  async pauseInstall() { report(await api.pause_install()); await refresh(); },
  book: (data, from) => go("names", from, data.part),
  async restart() { report(await api.restart_engine(), T.done.restart); await refresh(); },
  async logs() { report(await api.open_logs()); },
  async openChrome() { report(await api.open_chrome(), T.done.openChrome); },
  async openFolder() { report(await api.open_extension()); },
  async copyPath() { report(await api.copy_extension_path(), T.done.copyPath); },
  async newCode() { report(await api.new_code(), T.done.newCode); await refresh(); },
  async install(data) { report(await api.install(data.part)); await refresh(); },
  async agree(data) {
    asking = "";
    await setReading({ cloudConsents: [...state.reading.cloudConsents, data.part], provider: data.part });
    void askProviders();
  },
  async signIn(data) { report(await api.sign_in(data.part)); await refresh(); },
  async otherAccount() { report(await api.sign_in("chatgpt", true)); await refresh(); },
  async cancelSignIn(data) { report(await api.cancel_sign_in(data.part)); await refresh(); },
  async signOut() {
    const answer = await api.sign_out();
    report(answer, answer.confirmed ? T.read.signedOut : T.read.notRevoked);
    await refresh();
  },
  async welcomed() { report(await api.chatgpt_welcomed()); await refresh(); },
  async openPage(data) { report(await api.open_page(data.part)); },
  async dropSite(data) { await setReading({ autoTranslateDomains: state.reading.autoTranslateDomains.filter((_, index) => index !== Number(data.part)) }); },
  async ownFile() { await lookFor(() => api.choose_model_file()); },
  async ownGet() {
    const answer = await api.get_found_model(wanted);
    if (report(answer)) { found = null; address = ""; }
    await refresh();
    await measure();
  },
  async ownPage() { report(await api.open_model_page()); },
  async ownForget() {
    found = null;
    report(await api.forget_model());
    await refresh();
    await measure();
  },
  ask(data) { asking = data.part; draw(); document.getElementById(`remove-${data.part}`).focus(); },
  keep() { asking = changing = shown = ""; draw(); },
  async remove(data) {
    busy = data.part; draw();
    const answer = await api.remove(data.part);
    busy = asking = "";
    report(answer, T.disk.removed);
    await refresh();
    await measure();
  },
};

document.addEventListener("click", event => {
  const pressed = event.target.closest("button[data-act]");
  if (pressed) void ACTIONS[pressed.dataset.act](pressed.dataset, pressed);
});
/** Show what a repository or a file holds before anything is installed. */
async function lookFor(ask) {
  finding = true; draw();
  const answer = await ask();
  finding = false;
  if (report(answer) && answer.found) { found = answer.found; wanted = found.chosen; }
  draw();
}

main.addEventListener("input", event => { if (event.target.id === "own-address") address = event.target.value; ({ names, fonts })[screen]?.input(event.target); });
main.addEventListener("submit", event => {
  event.preventDefault();
  // Otherwise the screen would wait for the end of typing.
  document.activeElement.blur();
  if (screen === "disk") return void (address.trim() && lookFor(() => api.find_model(address)));
  void (screen === "fonts" ? fonts.submit() : names.submit(event.target.dataset.form));
});
/** Turn translation on or off while the flower opens or closes. */
async function turn(on) {
  switching = on; draw();
  if (!calm.matches) for (const petal of document.querySelectorAll(".petal")) {
    const { transform } = getComputedStyle(petal), size = petal.closest(".inner") ? [.36, .44, .58, .58] : [.62, .7, 1, 1], closed = `rotate(var(--r)) scale(${size[0]},${size[1]})`, open = `rotate(var(--r)) scale(${size[2]},${size[3]})`;
    if (transform !== "none") petal.animate([{ transform: on ? closed : open }, { transform: on ? open : closed }], { duration: 520, easing: "cubic-bezier(.2,1.300,.4,1)" });
  }
  const answer = await api.switch(on);
  switching = null;
  report(answer);
  await refresh();
  return answer;
}

main.addEventListener("change", async event => {
  if (screen === "names" || screen === "fonts") return (screen === "names" ? names : fonts).changed(event.target);
  const { id, checked, value, type, name } = event.target;
  if (id === "own-file") { wanted = value; draw(); }
  if (name === "mode") {
    // Before the first installation there is nothing to replace.
    if (state.engine === "setup") { report(await api.change_pc(value)); shown = ""; await refresh(); }
    else { changing = value === state.setup.mode ? "" : value; draw(); if (changing) $(`#changeMode-${value}`).focus(); }
  }
  if (name === "way") {
    asking = "";
    // Text leaves this PC only after the user agreed, for each service.
    if (WAYS.cloud.includes(value) && !state.reading.cloudConsents.includes(value)) { asking = value; draw(); $(`#agree-${value}`).focus(); }
    else await setReading({ provider: value });
  }
  const service = /^read-(chatgpt|antigravity)Model$/.exec(id)?.[1];
  if (service) {
    // An effort that the new model does not know would be refused.
    const efforts = effortsOf(service, value) ?? [""], effort = state.reading[`${service}Effort`];
    await setReading({ [`${service}Model`]: value, [`${service}Effort`]: efforts.includes(effort) ? effort : ["", "medium"].find(usual => efforts.includes(usual)) ?? efforts[0] });
  } else if (id.startsWith("read-")) await setReading({ [id.slice(5)]: type === "checkbox" ? checked : type === "range" ? Number(value) : value });
  if (id === "language") {
    if (report(await api.choose_language(value))) { await speak(); await translateInto(value); } else { shown = ""; draw(); }
  }
  if (id === "translations") { report(await api.let_translations_follow(value)); shown = ""; await refresh(); }
  if (id === "power") await turn(checked);
  if (id === "idle") { report(await api.set_idle_release(Number(value))); shown = ""; await refresh(); }
  if (id === "update") { report(await api.set_auto_update(checked)); shown = ""; await refresh(); }
});

/* ---------- Following the engine ---------- */
let counted = 0;
async function refresh() {
  const before = state;
  state = await api.state();
  // The books change only when a page was translated.
  if (state.engine === "ready" && (before?.engine !== "ready" || (lastJobs && !state.jobs) || ++counted % 15 === 0)) {
    works = (await api.works()) ?? works;
    if (screen === "names") void names.load();
    if (screen === "fonts" && before?.engine !== "ready") void fonts.load();
  }
  lastJobs = state.jobs;
  if (JSON.stringify(state.logins) !== JSON.stringify(before?.logins)) {
    offered = {};
    if (screen === "read") void askProviders();
  }
  const wanted = state.wantedScreen;
  if (before && wanted?.number && wanted.number !== before.wantedScreen?.number && SCREENS.includes(wanted.name)) go(wanted.name, null, wanted.work);
  const ended = before?.setup.running && !state.setup.running;
  if (ended && state.setup.model) {
    if (state.setup.phase === "done") toast(T.done.installed);
    if (screen === "disk") await measure();
  } else if (ended && state.setup.phase === "done") {
    toast(T.done.installed);
    storage = null;
    // A new user goes on with the one step that Chrome does not let the app do.
    if (state.chrome === "unknown") go("link"); else if (screen === "disk") await measure();
  }
  // Chrome signals once a minute, so a longer silence means the extension was just added.
  if (screen === "link" && before && state.chrome === "seen" && (before.chrome !== "seen" || state.chromeSeenAt - before.chromeSeenAt > 150)) linked = true;
  if (before?.task.name && !state.task.name) {
    toast(state.task.error ? T.error.install_failed.replace("{detail}", state.task.error) : T.done.installed);
    await measure();
  }
  draw();
}
async function follow() {
  try { await refresh(); } catch (error) { console.error(error); }
  setTimeout(follow, document.hidden ? 3000 : 1000);
}
document.addEventListener("visibilitychange", () => { if (!document.hidden && api) void refresh().catch(console.error); });
/** Take the texts of the chosen language and build with them what keeps some. */
async function speak() {
  T = await api.texts();
  document.documentElement.lang = T.language.tag;
  for (const name of ["font", "head"]) document.documentElement.style.setProperty(`--${name === "font" ? "ui" : name}`, T.language[name]);
  names = namesScreen({ T, api, main, esc, fill, plain, languageName, example: language => state.languages?.targets[language]?.example ?? "", button, goButton, report, toast, draw, target: () => state?.reading?.targetLanguage ?? "ko" });
  fonts = fontsScreen({ T, api, main, esc, fill, languageName, letters: language => state.languages?.targets[language]?.font, button, goButton, report, toast, draw, size, reading: () => state.reading, setReading });
  Object.assign(ACTIONS, names.actions, fonts.actions);
  $("#nav").setAttribute("aria-label", T.nav.label);
  if (screen === "names") void names.open("");
  if (screen === "fonts") void fonts.load();
  shown = "";
  draw();
}
async function begin() {
  api = window.pywebview.api;
  await speak();
  void follow();
}
if (window.pywebview?.api) void begin(); else window.addEventListener("pywebviewready", () => void begin(), { once: true });
}
