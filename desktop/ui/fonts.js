"use strict";
/** The fonts of the translations: what is here, what can be downloaded and how it looks in a balloon. */
const fontsScreen = ({ T, api, main, esc, fill, languageName, letters, button, goButton, report, toast, draw, size, reading, setReading }) => {
  // Handwriting is measured with the same letters as in Chrome (letters.ts).
  const ORDINARY = "\uac00\ub098\ub97c\ub9d0\ud588\uc694", SYLLABLES = 11172, KOREAN = ["ko", "en"];
  const usual = () => letters(reading().targetLanguage) ?? "system-ui, sans-serif";
  /** What the balloons say, in the language of the translations. */
  const samples = () => T.samples[reading()?.targetLanguage] ?? T.samples.en;
  const loaded = new Map();
  let fonts = null, installed = null, busy = "", trying = null;

  const chosen = () => fonts.find(font => font.id === reading().font && font.here) ?? null;
  const family = font => !font ? usual() : font.kind === "installed" ? `'${esc(font.name)}', ${usual()}` : `'app-${font.id}', ${usual()}`;
  /** Whether the font has a bold of its own; Windows draws one for its fonts. */
  const hasBold = font => !font?.files.length || font.files.length > 1 || font.files[0].weights[0] < font.files[0].weights[1];
  const scale = () => trying ?? reading().fontScale;

  /** As in Chrome (letters.ts): handwriting, which is drawn small, is enlarged to what the usual letters look like. */
  function enlargement(font) {
    const pen = document.createElement("canvas").getContext("2d");
    const [ordinary, here] = [usual(), family(font)].map(fonts => {
      pen.font = `${reading().fontBold ? 600 : 400} 100px ${fonts}`;
      return [...ORDINARY].map(letter => pen.measureText(letter)).reduce((sum, size) => sum + size.actualBoundingBoxAscent + size.actualBoundingBoxDescent, 0);
    });
    return Math.max(1, Math.min(1.35, ordinary / here || 1));
  }
  /** Fonts that are here are shown in their own letters. */
  async function showFiles() {
    for (const font of fonts) for (const file of font.here ? font.files : []) {
      if (loaded.has(file.key)) continue;
      loaded.set(file.key, null);
      const answer = await api.font_data(file.key);
      if (!answer.ok) { loaded.delete(file.key); continue; }
      const face = await new FontFace(`app-${font.id}`, bytes(answer.data), { weight: file.weights.join(" ") }).load();
      document.fonts.add(face);
      loaded.set(file.key, face);
    }
  }
  // Messages are shown as plain text.
  const named = (text, name) => text.replace("{name}", () => name);
  const bytes = text => Uint8Array.from(atob(text), letter => letter.charCodeAt(0)).buffer;

  async function load() {
    fonts = (await api.fonts()) ?? fonts;
    draw();
    if (fonts) await showFiles().catch(console.error);
  }

  function picture(font) {
    const t = T.fonts, bold = reading().fontBold && hasBold(font), share = scale() / 100 * enlargement(font);
    const text = (x, y, width, height, letters, content, more = "") => `<foreignObject x="${x}" y="${y}" width="${width}" height="${height}"><div style="font-family:${family(font)};font-weight:${bold ? 600 : 400};font-size:${(letters * share).toFixed(1)}px;${more}">${content}</div></foreignObject>`;
    return `<svg viewBox="0 0 400 420" role="img" aria-label="${t.preview}"><rect width="400" height="420" fill="#e3efe8"/><path d="M0 420V300L90 250l70 60 90-90 150 110v90z" fill="#b5d3c3"/>
      <ellipse cx="130" cy="105" rx="112" ry="82" fill="#fff" stroke="#111" stroke-width="3"/>${text(45, 50, 170, 110, 25, samples().sample)}
      <ellipse cx="292" cy="240" rx="92" ry="66" fill="#fff" stroke="#111" stroke-width="3"/>${text(222, 196, 140, 88, 19, samples().sampleSmall)}
      ${text(24, 330, 352, 70, 40, samples().sampleSound, "-webkit-text-stroke:5px #fff;paint-order:stroke fill")}</svg>`;
  }

  const screen = {
    load,
    /** A new page would take the slider out of the hand. */
    typing: () => Boolean(main.querySelector("#font-scale:active")),
    view() {
      const t = T.fonts, now = reading();
      const head = `<div class="row sp"><h1>${t.title}</h1><div class="row">${button("fontWindows", t.fromWindows, busy ? "disabled" : "")}${goButton("fontFile", t.fromFile, busy ? "disabled" : "")}</div></div>`;
      if (!fonts || !now) return `<div class="page wide">${head}<p role="status">${T.home.preparingText}</p></div>`;
      const used = chosen(), bold = hasBold(used);
      const panel = installed ? `<form class="ask" data-form="font"><b>${t.pickWindows}</b><div class="row"><select class="pick" id="windows-font" aria-label="${t.pickWindows}">${installed.map(name => `<option>${esc(name)}</option>`).join("")}</select>
        <button class="btn">${t.addWindows}</button>${button("fontClose", T.disk.cancel)}</div></form>` : "";
      const line = font => {
        const here = !font || font.here, now = here && font === used, id = font?.id ?? "usual";
        const missing = !font?.missing ? "" : font.missing === SYLLABLES ? t.noKorean : t.someMissing;
        const facts = !font ? [t.usualText] : [t[font.kind], font.size ? size(font.size) : "", font.id in t.styles ? t.styles[font.id] : ""];
        const sample = here ? `<p style="font-family:${family(font)}">${samples().sample}</p>` : `<img src="samples/${font.id}.png" alt="" height="34">`;
        const actions = now ? `<b>${t.used}</b>` : busy === id ? `<span role="status">${t.getting}</span>` : !here ? button("fontGet", t.get, busy ? "disabled" : "", id)
          : `${button("fontUse", t.use, "", id)}${font ? button("fontRemove", t.remove, busy ? "disabled" : "", id) : ""}`;
        return `<div class="font ${now ? "now" : ""}"><div>${sample}<h3>${font ? esc(font.name) : t.usual}</h3><small>${facts.filter(Boolean).join(" · ")}${missing ? `<br>${missing}` : ""}${font?.licence ? `<br>${esc(font.licence)}` : ""}</small></div><div class="row">${actions}</div></div>`;
      };
      return `<div class="page wide">${head}${panel}<div class="fonts"><div class="try">${picture(used)}
        <label class="row sp"><span>${t.size}</span><input type="range" id="font-scale" min="80" max="120" step="5" value="${scale()}" aria-label="${t.size}"><output class="size">${scale()}%</output></label>
        <label class="row"><input type="checkbox" id="font-bold" ${now.fontBold && bold ? "checked" : ""} ${bold ? "" : "disabled"}>${t.bold}${bold ? "" : `<small>${t.oneWeight}</small>`}</label><small>${t.sizeText}</small></div>
        <div class="page list"><div class="box">${[null, ...fonts].map(line).join("")}</div>${KOREAN.includes(now.targetLanguage) ? "" : `<small>${fill(t.otherLetters, { language: languageName(now.targetLanguage) })}</small>`}<small>${t.licences}</small><small>${t.ownFiles}</small></div></div></div>`;
    },

    /** The preview follows the slider; the size is stored when it is let go. */
    input({ id, value }) {
      if (id !== "font-scale") return;
      trying = Number(value);
      main.querySelector(".try svg").outerHTML = picture(chosen());
      main.querySelector(".try output").textContent = `${value}%`;
    },
    async changed({ id, value, checked }) {
      if (id === "font-scale") { await setReading({ fontScale: Number(value) }); trying = null; }
      if (id === "font-bold") await setReading({ fontBold: checked });
    },
    async submit() {
      const name = main.querySelector("#windows-font").value;
      if (!report(await api.add_windows_font(name), named(T.fonts.added, name))) return;
      installed = null;
      await load();
    },

    actions: {
      async fontUse(data) {
        await setReading({ font: data.part === "usual" ? "" : data.part });
        toast(T.fonts.changed);
      },
      async fontGet(data) {
        const { name } = fonts.find(font => font.id === data.part);
        busy = data.part; draw();
        const answer = await api.get_font(data.part);
        busy = "";
        report(answer, named(T.fonts.got, name));
        await load();
      },
      async fontRemove(data) {
        const { name } = fonts.find(font => font.id === data.part);
        report(await api.remove_font(data.part), named(T.fonts.removed, name));
        await load();
      },
      async fontWindows() {
        installed = installed ? null : await api.windows_fonts();
        draw(); main.querySelector("#windows-font")?.focus();
      },
      fontClose() { installed = null; draw(); },
      async fontFile() {
        const answer = await api.choose_font();
        if (!report(answer)) return;
        if (answer.tooLarge) return toast(T.fonts.tooLarge);
        if (!answer.data) return;
        // The window and Chrome read fonts with the same program, which is stricter than Windows.
        try { await new FontFace("app-check", bytes(answer.data)).load(); }
        catch { return toast(T.fonts.refused); }
        const added = await api.add_font();
        if (report(added)) toast(named(T.fonts.added, added.name));
        await load();
      },
    },
  };
  return screen;
};
