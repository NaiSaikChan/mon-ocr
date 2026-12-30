"use strict";
// The pages of ./mon app: home, setup (choose pages) and edit (check and correct). The address says which one is open.
const $ = id => document.getElementById(id), body = document.body, view = $("view");
const memory = { get: k => { try { return localStorage["mon-" + k]; } catch { return undefined; } }, set: (k, v) => { try { localStorage["mon-" + k] = v; } catch {} } };
let lang = memory.get("lang") in LANGUAGES ? memory.get("lang") : "my";
let w = WORDS[lang], N = digits[lang];
let route = {}, timer = 0;
const mac = /Mac/.test(navigator.platform);

// ---------------------------------------------------------------- small helpers

function el(tag, props = {}, ...children) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(props)) {
    if (k === "class") e.className = v;
    else if (k === "style") Object.assign(e.style, v);
    else if (k in e && k !== "list") e[k] = v;
    else if (v !== null && v !== undefined) e.setAttribute(k, v);
  }
  e.append(...children.flat().filter(c => c !== null && c !== undefined && c !== false));
  return e;
}

const ICONS = {
  turn: "M20 11a8 8 0 1 0-2.3 6M20 5v6h-6", left: "M15 5l-7 7 7 7", right: "M9 5l7 7-7 7", x: "M6 6l12 12M18 6L6 18", check: "M5 13l4.5 4.5L19 7",
  draw: "M4 8V4h4M16 4h4v4M20 16v4h-4M8 20H4v-4M12 9v6M9 12h6", plus: "M12 5v14M5 12h14", minus: "M5 12h14", fit: "M3 12h18M7 8l-4 4 4 4M17 8l4 4-4 4", undo: "M8 5L4 9l4 4M4 9h10a6 6 0 0 1 0 12h-3", redo: "M16 5l4 4-4 4M20 9H10a6 6 0 0 0 0 12h3",
  search: "M11 18a7 7 0 1 0 0-14 7 7 0 0 0 0 14zM16 16l5 5", save: "M12 4v11M7 11l5 5 5-5M5 20h14", more: "M5 12h.01M12 12h.01M19 12h.01", list: "M4 6h16M4 12h16M4 18h16", help: "M9 9a3 3 0 1 1 4 2.8c-.8.4-1 1-1 2.2M12 17.5v.01M12 22a10 10 0 1 0 0-20 10 10 0 0 0 0 20z", trash: "M5 7h14M10 7V4h4v3M7 7l1 13h8l1-13",
};
function icon(name) {
  const s = document.createElementNS("http://www.w3.org/2000/svg", "svg"), p = document.createElementNS(s.namespaceURI, "path");
  s.setAttribute("viewBox", "0 0 24 24"); s.setAttribute("aria-hidden", "true"); p.setAttribute("d", ICONS[name]);
  if (name === "more") p.setAttribute("stroke-width", "3.4");
  s.append(p); return s;
}
const button = (label, onclick, cls = "", more = {}) => el("button", { type: "button", class: "btn " + cls, onclick, ...more }, label);
const iconButton = (name, label, onclick, more = {}) => el("button", { type: "button", class: "btn icon plain", title: label, "aria-label": label, onclick, ...more }, icon(name));

function explain(e) {
  const [code, detail] = [e.message, e.detail];
  return w.errors[code] ? w.errors[code] + (code === "disk" && detail ? ` (${detail})` : "") : `${w.unknown} ${code}`;
}

async function answer(r) {
  if (r.ok) return r;
  const data = await r.json().catch(() => ({ error: r.status }));
  throw Object.assign(new Error(data.error), { detail: data.detail });
}
async function call(url, sent) {
  let r;
  try { r = await fetch(url, sent && { method: "POST", headers: { "X-Mon-Feedback": "1" }, body: JSON.stringify(sent) }); }
  catch { offline(true); throw new Error("offline"); }
  offline(false);
  return answer(r);
}
const ask = async (url, sent) => (await call(url, sent)).json();
function offline(yes) { $("alert").hidden = !yes; if (yes) $("alert").textContent = w.errors.offline; }
const query = o => "?" + new URLSearchParams(o);

let toastTimer = 0;
function toast(text, label, action) {
  $("toast").replaceChildren(text, ...(label ? [el("button", { type: "button", onclick: () => { $("toast").hidden = true; action(); } }, label)] : []));
  $("toast").hidden = false;
  clearTimeout(toastTimer); toastTimer = setTimeout(() => { $("toast").hidden = true; }, label ? 9000 : 4500);
}
const wrong = e => e.message === "offline" || toast(explain(e));

function duration(seconds) {
  const m = Math.round(seconds / 60);
  if (m < 1) return w.seconds;
  return m < 60 ? w.minutes(N(m)) : w.hours(N(Math.floor(m / 60)), N(m % 60));
}

function dialog(content, onclose) {
  const d = el("dialog", {}, content);
  d.onclose = () => { d.remove(); onclose?.(); };
  body.append(d); d.showModal();
  return d;
}
function confirmBox(title, why, label, action, extra = null, cls = "danger") {
  const d = dialog(el("div", { class: "stack" }, el("h2", {}, title), el("p", {}, why), extra, el("div", { class: "row" },
    button(w.cancel, () => d.close(), "", { autofocus: true }), button(label, () => { d.close(); action(); }, cls))));
}

// "1-3,5" <-> a set of numbers. null: not understood
function parseRange(text, last) {
  const out = new Set();
  text = text.replace(/[၀-၉]/g, d => d.charCodeAt(0) - 0x1040).replace(/[–—]/g, "-").replace(/၊/g, ",").replace(/^[\s,]+|[\s,]+$/g, "");
  if (!text) return out;
  for (const part of text.split(",")) {
    const m = /^\s*(\d+)\s*(?:-\s*(\d+)\s*)?$/.exec(part), a = m && +m[1], b = m && +(m[2] || m[1]);
    if (!m || a < 1 || b > last || a > b) return null;
    for (let i = a; i <= b; i++) out.add(i);
  }
  return out;
}
function writeRange(set) {
  const out = [];
  for (const n of [...set].sort((a, b) => a - b)) {
    const last = out.at(-1);
    if (last && last[1] === n - 1) last[1] = n; else out.push([n, n]);
  }
  return out.map(([a, b]) => a === b ? a : `${a}-${b}`).join(", ");
}

// ---------------------------------------------------------------- top bar and address

function go(name, doc = "") { const to = name === "home" ? "#/" : `#/${name}/${doc}`; if (location.hash === to) show(); else location.hash = to; }

function header(step, doc, actions = []) {
  const steps = doc && el("ol", { class: "steps" }, w.steps.map((s, i) => {
    const jump = [null, () => leave(() => go("setup", doc.id)), doc.ready ? () => leave(() => go("edit", doc.id)) : null, step === 2 ? () => exportBox() : null][i];
    return el("li", {}, el("button", { type: "button", disabled: i === step || !jump || i > 1 && !doc.ready, onclick: jump, title: s, "aria-current": i === step ? "step" : null }, s));
  }));
  const languages = el("select", { class: "lang", "aria-label": w.language, onchange: e => leave(() => { setLanguage(e.target.value); show(); }) },
    Object.entries(LANGUAGES).map(([k, name]) => el("option", { value: k, selected: k === lang }, name)));
  $("top").replaceChildren(...[el("button", { type: "button", class: "brand", title: w.home, onclick: () => leave(() => go("home")) }, el("i"), "Mon OCR"),
    doc && step === 2 && el("input", { id: "name", value: doc.title, title: w.title, "aria-label": w.title, maxLength: 200, spellcheck: false,
      onchange: e => ask("/configure", { doc: doc.id, title: e.target.value }).then(d => { doc.title = e.target.value = d.title; }).catch(wrong) }),
    steps, el("div", { class: "right" }, actions, languages, iconButton("help", w.help, () => tour(step === 2)))].filter(Boolean));
}
function setLanguage(k) { lang = k; w = WORDS[k]; N = digits[k]; memory.set("lang", k); document.documentElement.lang = k; }

async function leave(then) { if (E.dirty && !await save()) return; then(); }

async function show() {
  clearTimeout(timer);
  closeMenu();
  const [, name, doc] = /^#\/(setup|edit)\/([\w-]+)$/.exec(location.hash) || [];
  route = { name: name || "home", doc };
  const mine = route;
  E = blank();
  document.title = "Mon OCR";
  try { await { home, setup, edit }[route.name](doc, () => route === mine); }
  catch (e) { wrong(e); if (e.message === "no-document") go("home"); else if (e.message === "offline") timer = setTimeout(show, 3000); else throw e; }
}
function again(f, ms) { const mine = route; clearTimeout(timer); timer = setTimeout(() => route === mine && f().catch(wrong).finally(() => {}), ms); }

// ---------------------------------------------------------------- adding files

let uploading = false;
async function add(files, doc = "") {
  files = [...files].sort((a, b) => a.name.localeCompare(b.name, undefined, { numeric: true }));
  if (!files.length || uploading) return;
  uploading = true;
  const line = el("p"), bar = el("i", { style: { width: "0" } }), problems = [];
  const d = dialog(el("div", { class: "stack" }, line, el("div", { class: "meter" }, bar)));
  d.oncancel = e => e.preventDefault();
  let result = null;
  for (const f of files) {
    const say = p => { line.textContent = w.uploading(f.name, N(p)); bar.style.width = p + "%"; };
    say(0);
    try { result = await send(f, doc, say); doc = result.id; } catch (e) { problems.push([f.name, explain(e)]); if (e.message === "offline") break; }
  }
  d.close(); uploading = false;
  if (problems.length) {
    const p = dialog(el("div", { class: "stack" }, problems.map(([name, why]) => el("div", {}, el("b", {}, name), el("p", {}, why))),
      el("div", { class: "row" }, button(w.close, () => p.close(), "main"))));
  }
  if (result) go("setup", result.id);
}
function send(file, doc, progress, more = {}) {
  return new Promise((done, fail) => {
    const x = new XMLHttpRequest();
    x.open("POST", "/upload" + query({ name: file.name, doc, ...more })); x.setRequestHeader("X-Mon-Feedback", "1"); x.responseType = "json";
    x.upload.onprogress = e => progress(Math.round(100 * e.loaded / Math.max(1, e.total)));
    x.onload = () => x.status === 200 ? done(x.response) : fail(new Error(x.response?.error || x.status));
    x.onerror = () => fail(new Error("offline"));
    x.send(file);
  });
}
function choose(doc = "") { $("picker").value = ""; $("picker").onchange = () => add($("picker").files, doc); $("picker").click(); }
const canDrop = e => route.name !== "edit" && [...(e.dataTransfer?.types || [])].includes("Files");
addEventListener("dragover", e => { e.preventDefault(); if (canDrop(e)) body.classList.add("over"); });
addEventListener("dragleave", e => { if (!e.relatedTarget) body.classList.remove("over"); });
addEventListener("drop", e => { e.preventDefault(); body.classList.remove("over"); if (canDrop(e)) add(e.dataTransfer.files, route.name === "setup" ? route.doc : ""); });

// ---------------------------------------------------------------- home

function describe(d, engine) {
  const a = N(d.ready), b = N(d.pages);
  if (d.state === "queued") return [engine.doc === d.id ? w.stateReading(a, b) : w.stateWaiting, d.ready / d.pages, ""];
  if (d.state === "paused") return [w.statePaused(a, b), d.ready / d.pages, ""];
  if (d.state === "failed") return [w.stateFailed, d.ready / d.pages, ""];
  if (!d.ready) return [w.stateNew, 0, ""];
  return d.done === d.pages ? [w.stateDone, 1, "good"] : [w.stateCheck(N(d.done), b), d.done / d.pages, "good"];
}

async function home(_, here) {
  const list = el("div");
  const draw = async () => {
    const { docs, engine } = await ask("/state");
    if (!here()) return;
    again(draw, engine.phase && engine.phase !== "blocks" ? 2500 : 15000);
    if (list.contains(document.activeElement) && list.dataset.was === JSON.stringify(docs)) return;
    list.dataset.was = JSON.stringify(docs);
    list.replaceChildren(el("h2", {}, w.recent), docs.length ? el("ul", { class: "docs" }, docs.map(d => {
      const [state, share, cls] = describe(d, engine), [file, page] = d.first.split("-");
      return el("li", {}, el("button", { type: "button", class: "open", onclick: () => go(d.ready || d.state === "queued" ? "edit" : "setup", d.id) },
        el("img", { src: "/thumb" + query({ doc: d.id, file, page: +page }), alt: "", loading: "lazy" }),
        el("span", {}, el("b", {}, d.title), el("span", { class: "dim small" }, `${w.pages(N(d.pages))}, ${when(d.updated)}`)),
        el("span", { class: "small" }, state, el("div", { class: "meter " + cls }, el("i", { style: { width: 100 * share + "%" } })))),
        iconButton("trash", w.remove, () => confirmBox(w.removeAsk(d.title), w.removeWhy, w.remove, () => ask("/delete", { doc: d.id }).then(draw).catch(wrong))));
    })) : el("p", { class: "dim" }, w.none));
  };
  header(-1, null);
  view.replaceChildren(el("div", { class: "home" }, el("h1", {}, w.hero),
    el("div", { class: "leaf" }, button(w.choose, () => choose(), "main big"), el("p", {}, w.drop), el("p", { class: "dim small" }, w.kinds), el("p", { class: "now" }, w.dropNow)),
    el("p", { class: "dim small" }, w.privacy), list));
  await draw();
  if (!memory.get("toured")) tour(false);
}
function when(time) { const t = new Date(time); return lang === "en" ? t.toLocaleDateString("en-GB", { day: "numeric", month: "short", year: "numeric" }) : N(`${t.getDate()}-${t.getMonth() + 1}-${t.getFullYear()}`); }

// ---------------------------------------------------------------- choosing pages

async function setup(id, here) {
  let doc = await ask("/doc" + query({ doc: id }));
  if (!here()) return;
  const have = () => new Set(doc.list.filter(p => p.status !== "waiting" && p.status !== "failed").map(p => p.key));
  let read = have(), sending = Promise.resolve(), last = {};
  const files = () => doc.files.map(f => ({ id: f.id, chosen: f.chosen, turns: f.turns }));
  const chosen = f => f.kind === "image" || !f.chosen && !f.custom ? new Set(Array.from({ length: f.pages }, (_, i) => i + 1)) : parseRange(f.text ?? f.chosen, f.pages);
  const locked = doc.state === "queued";
  const send = (more = {}) => sending = sending.then(() => ask("/configure", { doc: id, files: files(), ...more })).catch(wrong);
  const summary = el("div", { class: "stack side" }), main = el("div");

  function sum() {
    const sets = doc.files.map(chosen), ok = sets.every(s => s && s.size);
    let all = 0, done = 0;
    sets.forEach((s, i) => s?.forEach(n => { all++; done += read.has(`${doc.files[i].id}-${String(n).padStart(4, "0")}`); }));
    const todo = all - done;
    summary.replaceChildren(el("label", { class: "field" }, el("span", {}, w.title), el("input", { value: doc.title, maxLength: 200, spellcheck: false, onchange: e => { doc.title = e.target.value; send({ title: doc.title }); } })),
      doc.files.some(f => f.kind === "pdf") ? el("label", { class: "check" }, el("input", { type: "checkbox", checked: doc.margins, disabled: locked, onchange: e => { doc.margins = e.target.checked; send({ margins: doc.margins }); } }), el("span", {}, w.margins), el("small", {}, w.marginsHint)) : "",
      el("div", {}, el("p", { class: "sum" }, w.toRead(N(todo))), done ? el("p", { class: "dim" }, w.already(N(done))) : "", todo ? el("p", { class: "dim" }, w.about(duration(todo * doc.engine.seconds))) : ""),
      locked ? el("p", { class: "note" }, w.errors.busy) : ok ? "" : el("p", { class: "note bad" }, w.rangeNone),
      todo && !locked ? button(w.start, start, "main big", { disabled: !ok }) : button(w.toEditor, start, "main big", { disabled: !ok }));
  }
  async function start() {
    await sending;
    try {
      const now = await ask("/configure", { doc: id, title: doc.title, margins: doc.margins, ...(locked ? {} : { files: files() }) });
      if (!locked && now.ready < now.pages || now.list.some(p => p.status === "failed")) await ask("/start", { doc: id });
      go("edit", id);
    } catch (e) { wrong(e); }
  }
  const change = (redraw = true) => { if (doc.files.every(f => chosen(f)?.size)) { doc.files.forEach(f => { if (f.kind === "pdf" && f.text !== undefined) f.chosen = f.custom ? writeRange(chosen(f)) : ""; }); send(); } if (redraw) draw(); else sum(); };

  function tile(f, n, set) {
    const turn = f.turns[n] || 0, done = read.has(`${f.id}-${String(n).padStart(4, "0")}`), img = el("img", { src: "/thumb" + query({ doc: id, file: f.id, page: n, turn }), alt: "", loading: "lazy" });
    const label = f.kind === "pdf" ? N(n) : f.name, at = doc.files.indexOf(f), picture = f.kind === "image";
    const move = by => { doc.files.splice(at + by, 0, ...doc.files.splice(at, 1)); change(); };
    const e = el("div", { class: "leafpage" }, el("button", { type: "button", "aria-pressed": !!set?.has(n), "aria-label": `${picture ? f.name : w.page(N(n))}${done ? ", " + w.read1 : ""}`, disabled: locked, onclick: picture ? null : ev => pick(f, n, ev.shiftKey) },
      el("span", { class: "frame" }, img), el("span", { class: "small", style: { overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap", maxWidth: "100%" } }, label, done ? el("span", { class: "dim" }, ` (${w.read1})`) : "")),
      el("span", { class: "tick" }, icon("check")),
      el("div", { class: "mini" }, picture && doc.files.length > 1 ? el("button", { type: "button", title: w.earlier, "aria-label": w.earlier, disabled: locked || !at, onclick: () => move(-1) }, icon("left")) : "",
        done || locked ? "" : el("button", { type: "button", title: w.turn, "aria-label": w.turn, onclick: () => { const t = ((f.turns[n] || 0) + 90) % 360; if (t) f.turns[n] = t; else delete f.turns[n]; img.src = "/thumb" + query({ doc: id, file: f.id, page: n, turn: t }); change(false); } }, icon("turn")),
        picture && doc.files.length > 1 ? el("button", { type: "button", title: w.later, "aria-label": w.later, disabled: locked || at === doc.files.length - 1, onclick: () => move(1) }, icon("right")) : "",
        picture ? removal(f, true) : ""));
    return e;
  }
  function pick(f, n, range) {
    const set = chosen(f) || new Set(), on = !set.has(n);
    if (!f.custom && !f.chosen) { set.clear(); set.add(n); }   // the first click on "all pages" starts a new choice
    else if (range && last[f.id]) for (let i = Math.min(n, last[f.id]); i <= Math.max(n, last[f.id]); i++) set.add(i);
    else on ? set.add(n) : set.delete(n);
    last[f.id] = n; f.custom = true; f.text = writeRange(set);
    change(false); refresh(f);
  }
  function removal(f, small) {
    const remove = async () => { await sending; doc = { ...doc, ...await ask("/remove_file", { doc: id, file: f.id }) }; if (!doc.files.length) { await ask("/delete", { doc: id }); return go("home"); } read = have(); draw(); };
    const click = () => [...read].some(k => k.startsWith(f.id + "-")) ? confirmBox(w.removeFileAsk, w.removeFileWhy, w.removeFile, () => remove().catch(wrong)) : remove().catch(wrong);
    return small ? el("button", { type: "button", title: w.removeFile, "aria-label": w.removeFile, disabled: locked, onclick: click }, icon("x")) : iconButton("x", w.removeFile, click, { disabled: locked });
  }
  const parts = {};
  function refresh(f) {   // without drawing hundreds of pictures again
    const { grid, choice, range, input, note } = parts[f.id], set = chosen(f), custom = !!(f.custom || f.chosen);
    [...grid.children].forEach((t, i) => t.firstChild.setAttribute("aria-pressed", !!set?.has(i + 1)));
    choice.children[0].setAttribute("aria-pressed", !custom); choice.children[1].setAttribute("aria-pressed", custom);
    range.hidden = !custom;
    if (document.activeElement !== input) input.value = f.text ?? f.chosen;
    input.setAttribute("aria-invalid", !set); note.hidden = !!set;
  }
  function pdf(f) {
    const at = doc.files.indexOf(f), move = by => { doc.files.splice(at + by, 0, ...doc.files.splice(at, 1)); change(); };
    const mode = custom => { f.custom = custom; f.text = custom ? f.text || f.chosen || "" : ""; if (!custom) f.chosen = ""; change(false); refresh(f); if (custom) p.input.focus(); };
    const p = parts[f.id] = {};
    p.choice = el("div", { class: "switch" }, el("button", { type: "button", disabled: locked, onclick: () => mode(false) }, w.all), el("button", { type: "button", disabled: locked, onclick: () => mode(true) }, w.some));
    p.input = el("input", { inputMode: "text", placeholder: "1-10, 15", disabled: locked, spellcheck: false, oninput: () => { f.custom = true; f.text = p.input.value; change(false); refresh(f); } });
    p.note = el("p", { class: "note bad" }, w.rangeBad(N(f.pages)));
    p.range = el("div", { class: "range" }, el("label", { class: "field" }, el("span", {}, w.range), p.input), el("p", { class: "dim small" }, `${w.rangeHint}${lang !== "en" ? "။" : "."} ${w.pick}`), p.note);
    p.grid = el("div", { class: "grid" }, Array.from({ length: f.pages }, (_, i) => tile(f, i + 1, new Set())));
    const several = doc.files.length > 1;
    const section = el("section", { class: "file" }, el("header", {}, el("h3", { title: f.name }, f.name), el("span", { class: "dim" }, w.pages(N(f.pages))), p.choice,
      el("div", { class: "right" }, several ? iconButton("left", w.earlier, () => move(-1), { disabled: locked || !at }) : "", several ? iconButton("right", w.later, () => move(1), { disabled: locked || at === doc.files.length - 1 }) : "", removal(f))), p.range, p.grid);
    refresh(f);
    return section;
  }
  function draw() {
    const out = [], scroll = view.scrollTop;
    for (let i = 0; i < doc.files.length; i++) {
      const f = doc.files[i];
      if (f.kind === "pdf") { out.push(pdf(f)); continue; }
      const group = [f];
      while (doc.files[i + 1]?.kind === "image") group.push(doc.files[++i]);
      out.push(el("section", { class: "file" }, el("header", {}, el("h3", {}, w.pictures), el("span", { class: "dim" }, w.pages(N(group.length)))), el("div", { class: "grid" }, group.map(g => tile(g, 1, new Set([1]))))));
    }
    main.replaceChildren(el("h1", { style: { fontSize: "24px" } }, w.setupTitle), ...out, el("div", {}, button([icon("plus"), w.moreFiles], async () => { await sending; choose(id); }, "", { disabled: locked })));
    view.scrollTop = scroll;
    sum();
  }
  header(1, doc);
  view.replaceChildren(el("div", { class: "setup" }, main, summary));
  draw();
}

// ---------------------------------------------------------------- checking and correcting

const blank = () => ({ doc: null, key: "", page: null, blocks: [], free: [], cleared: false, visit: 0, on: -1, dirty: false, past: [], future: [], stamp: 0, zoom: 100, queue: Promise.resolve(), saver: 0 });
let E = blank();
const HEAD = /^(Section-Header|Title)$/;
const entry = k => E.doc.list.find(p => p.key === k), place = k => E.doc.list.findIndex(p => p.key === k);
const pageName = p => p.page ? w.page(N(p.page)) : E.doc.kinds.length > 1 ? p.file : w.page(N(place(p.key) + 1));   // pictures between the pages of a book go by their name

async function edit(id, here) {
  const doc = await ask("/doc" + query({ doc: id }));
  if (!here()) return;
  E.doc = doc;
  const label = (name, text) => [icon(name), el("span", { class: "label" }, text)];
  header(2, doc, [button(label("search", w.findButton), findBox, "plain", { title: w.findButton }), button(label("save", w.exportButton), () => exportBox(), "main", { id: "export" })]);
  view.replaceChildren(el("div", { class: "edit" + (memory.get("rail") === "0" ? " wide" : "") }, el("div", { id: "progress", hidden: true }), el("nav", { id: "rail", "aria-label": w.list }),
    el("section", { class: "panel", "aria-label": w.image }, el("div", { class: "bar" }, iconButton("list", w.list, () => { const wide = view.firstChild.classList.toggle("wide"); memory.set("rail", wide ? "0" : "1"); }), el("h2", { id: "where" }),
      iconButton("minus", w.zoomOut, () => zoom(E.zoom / 1.25)), iconButton("fit", w.fit, () => zoom(100)), iconButton("plus", w.zoomIn, () => zoom(E.zoom * 1.25))),
      el("div", { class: "bar tools2", id: "blocks" }, el("label", { class: "check" }, el("input", { type: "checkbox", id: "show", checked: memory.get("boxes") !== "0", onchange: e => showBlocks(e.target.checked) }), el("span", {}, w.showBlocks)),
        button([icon("draw"), w.drawBlock], () => setDrawing(!drawing()), "", { id: "draw", title: w.drawHint, "aria-pressed": "false" }), button([icon("trash"), w.clearBlocks], clearBlocks, "", { id: "clear" })),
      el("div", { id: "paper" }), el("p", { id: "drawhint", class: "hint", hidden: true }, w.drawHint)),
    el("section", { class: "panel", "aria-label": w.text }, el("div", { class: "bar" }, el("h2", {}, w.text), el("span", { id: "state", role: "status" }),
      iconButton("undo", w.undo, () => undo(E.past, E.future), { id: "undo" }), iconButton("redo", w.redo, () => undo(E.future, E.past), { id: "redo" }),
      button(el("b", {}, "B"), () => style(1), "icon plain", { id: "bold", title: `${w.bold} (${mac ? "⌘" : "Ctrl+"}B)`, "aria-label": w.bold, onmousedown: e => e.preventDefault() }),   // the text stays selected
      button(el("i", {}, "I"), () => style(2), "icon plain", { id: "italic", title: `${w.italic} (${mac ? "⌘" : "Ctrl+"}I)`, "aria-label": w.italic, onmousedown: e => e.preventDefault() }),
      button("A−", () => textSize(-1), "icon plain", { title: w.smaller, "aria-label": w.smaller }), button("A+", () => textSize(1), "icon plain", { title: w.bigger, "aria-label": w.bigger }), iconButton("more", w.more, pageMenu)),
      el("div", { id: "text" }), el("div", { class: "bar foot" }, iconButton("left", w.prev, () => step(-1), { id: "before" }), el("span", { id: "count", class: "dim small" }), iconButton("right", w.nextPage, () => step(1), { id: "after" }),
        el("span", { style: { flex: 1 } }), el("button", { type: "button", id: "done", onclick: mark })))));
  $("paper").addEventListener("wheel", e => { if (e.ctrlKey) { e.preventDefault(); zoom(E.zoom * Math.exp(-e.deltaY / 200)); } }, { passive: false });
  showBlocks($("show").checked); textSize(0); rail(); progress(); buttons();
  const start = doc.list.find(p => p.key === memory.get("at-" + id)) || doc.list.find(p => p.status !== "waiting" && !p.done) || doc.list[0];
  await open(start.key);
  poll();
}

function poll() {
  const busy = E.doc.state === "queued", placing = E.page && !E.page.again && !E.page.searched && E.page.status === "read";
  again(async () => {
    const mine = E;
    try {
      const doc = await ask("/doc" + query({ doc: E.doc.id }));
      if (mine !== E) return;
      const before = entry(E.key), was = E.doc;
      E.doc = { ...doc, title: was.title };
      if (JSON.stringify(was.list) !== JSON.stringify(doc.list)) { rail(); foot(); }
      progress();
      const now = entry(E.key);
      if (!now) return await open(doc.list[0].key);
      if (before.status !== now.status || before.again !== now.again || before.version !== now.version) await open(E.key, true);
      else if (placing) await boxesFound();
      if (doc.ready) allowExport();
    } finally { if (mine === E) poll(); }
  }, busy ? 1500 : E.doc.engine.phase === "blocks" ? 3000 : 8000);
}
function allowExport() { document.querySelectorAll(".steps button")[3]?.removeAttribute("disabled"); }

// The places of the paragraphs arrive after the text. Nothing that was typed meanwhile may change.
async function boxesFound() {
  const key = E.key, p = await ask("/page" + query({ doc: E.doc.id, key }));
  if (key !== E.key || !p.searched || E.dirty) return;
  if (p.blocks.length === E.blocks.length && p.blocks.every((b, i) => b.text === E.blocks[i].text)) {
    E.page = p; E.free = p.free;
    p.blocks.forEach((b, i) => { E.blocks[i].boxes = b.boxes; E.blocks[i].label = b.label; $("text").querySelectorAll(".block")[i]?.classList.toggle("head", HEAD.test(b.label)); });
    boxes(); placingLine();
  }
}
function placingLine() {
  document.querySelector(".placing")?.remove();
  if (E.page && !E.page.searched && E.page.status === "read" && ["blocks", "reading"].includes(E.doc.engine.phase) && E.page.picture) $("paper").append(el("div", { class: "placing" }, w.placing));
}

function progress() {
  const d = E.doc, e = d.engine, bar = $("progress"), a = N(d.ready), b = N(d.pages), mine = e.doc === d.id;
  bar.hidden = !["queued", "paused", "failed"].includes(d.state) || d.state === "paused" && d.ready === d.pages;
  bar.className = d.state === "failed" ? "bad" : "";
  document.title = d.state === "queued" ? `${a}/${b} ${d.title}` : `${d.title} - Mon OCR`;
  if (bar.hidden) { bar.replaceChildren(); return; }
  const meter = busy => el("div", { class: "meter" + (busy ? " busy" : "") }, el("i", { style: { width: 100 * d.ready / d.pages + "%" } }));
  const run = () => ask("/start", { doc: d.id }).then(refresh).catch(wrong);
  const stop = () => ask("/pause", { doc: d.id }).then(refresh).then(() => toast(w.pausing)).catch(wrong);
  if (d.state === "queued") {
    const text = !mine ? w.waitingLine : e.phase === "loading" ? w.loading : `${w.readingLine(a, b)}${e.left ? (lang !== "en" ? "၊ " : ", ") + w.left(duration(e.left)) : ""}`;
    bar.replaceChildren(el("span", {}, text), meter(mine), d.ready && d.ready < d.pages && e.phase === "reading" ? el("span", { class: "small" }, w.canStart) : "", button(w.pause, stop));
  } else {
    const text = d.state === "paused" ? w.pausedLine(a, b) : d.error === "memory" ? w.failedMemory : d.error === "model" ? w.failedModel : `${w.failedOther} ${d.error}`;
    bar.replaceChildren(el("span", {}, text), meter(false), button(w.goOn, run, "main"));
  }
}
async function refresh() { const doc = await ask("/doc" + query({ doc: E.doc.id })); E.doc = { ...doc, title: E.doc.title }; rail(); progress(); foot(); poll(); }

function rail() {
  const d = E.doc, turns = Object.fromEntries(d.files.map(f => [f.id, f.turns]));
  const make = p => {
    const [file, n] = p.key.split("-"), cls = p.status === "waiting" ? "waiting" : p.status === "failed" ? "failed" : p.done ? "done" : p.bad ? "look" : "";
    const note = { waiting: w.waiting, failed: w.failedMark, done: w.isDone, look: w.needsLook, "": "" }[cls];
    return el("button", { type: "button", class: cls, "data-key": p.key, "aria-current": p.key === E.key, onclick: () => leave(() => open(p.key)) },
      el("img", { src: "/thumb" + query({ doc: d.id, file, page: +n, turn: turns[file][+n] || 0 }), alt: "", loading: "lazy" }), el("span", {}, pageName(p)), note ? el("small", {}, note) : "");
  };
  const now = d.list.map(p => JSON.stringify([p, turns[p.key.split("-")[0]]])), old = $("rail");
  if (old.childElementCount !== now.length) old.replaceChildren(...d.list.map(make));
  else d.list.forEach((p, i) => { if (old.was?.[i] !== now[i]) old.children[i].replaceWith(make(p)); });   // keeps the scroll place
  old.was = now;
  for (const b of old.children) b.setAttribute("aria-current", b.dataset.key === E.key);
}

async function open(key, same = false) {
  const p = entry(key), id = E.doc.id;
  if (!same) { E.past = []; E.future = []; }
  E.key = key; E.on = -1; E.dirty = false; E.page = null; E.blocks = []; E.free = []; E.cleared = false; E.visit = ++visits;
  memory.set("at-" + id, key);
  rail(); foot();
  document.querySelector("#rail [aria-current=true]")?.scrollIntoView({ block: "nearest", inline: "nearest" });
  say("");
  $("where").textContent = pageName(p) + (E.doc.files.length > 1 && pageName(p) !== p.file ? ` (${p.file})` : "");
  const sharp = v => "/view" + query({ doc: id, key, v });   // drawn from the original file, not from the small picture
  const sheet = src => { $("paper").replaceChildren(el("div", { id: "sheet", style: { width: E.zoom + "%" } }, el("img", { id: "image", src, alt: w.image, draggable: false }))); drawable($("sheet")); };
  if (p.status === "waiting" && !p.again) {
    sheet(sharp(""));
    $("text").replaceChildren(el("div", { class: "empty" }, el("p", {}, w.waitingPage), el("p", { class: "small" }, w.waitingDraw)));
    return buttons();
  }
  const got = await ask("/page" + query({ doc: id, key }));
  if (key !== E.key) return;
  E.page = got; E.blocks = got.blocks; E.free = got.free; E.cleared = got.cleared;
  sheet(got.picture ? "/image" + query({ doc: id, key, v: got.version }) : sharp(got.version));
  if (got.picture) {   // the picture that was read is there at once; the sharper one follows
    const better = new Image(), shown = $("image");
    better.onload = () => { shown.src = better.src; };
    better.src = sharp(got.version);
  }
  $("paper").scrollTop = $("text").scrollTop = 0;
  if (got.again) { $("text").replaceChildren(el("div", { class: "empty" }, el("p", {}, w.waitingAgain))); return buttons(); }
  if (!E.blocks.length) E.blocks = [empty()];
  render(); placingLine();
  if (!memory.get("toured-edit") && !document.querySelector("dialog, #coach")) tour(true);
}

function say(text, bad = false) { $("state").textContent = text; $("state").className = bad ? "bad" : ""; }

function foot() {
  const i = place(E.key), p = entry(E.key), done = p?.done;
  $("count").textContent = w.pageOf(N(i + 1), N(E.doc.list.length));
  $("before").disabled = i <= 0; $("after").disabled = i >= E.doc.list.length - 1;
  $("done").className = "btn " + (done ? "good" : "main"); $("done").textContent = done ? w.isDone : w.markDone; $("done").title = done ? w.unmark : w.markHint;
  $("done").disabled = !p || p.status === "waiting";
}
function buttons() {
  const p = entry(E.key), can = p && !p.again && (E.page ? !E.page.again : p.status === "waiting");
  $("draw").disabled = !can; if (!can) setDrawing(false);
  $("clear").disabled = !E.page || E.page.again || !E.blocks.some(b => b.text || b.boxes.length) && !E.free.length;
  $("undo").disabled = !E.past.length; $("redo").disabled = !E.future.length;
}

function render() {
  const p = E.page, top = $("text").scrollTop;
  const note = { repeats: w.badRepeats, "too long": w.badLong, missing: w.badMissing }[p.bad];
  $("text").replaceChildren(...[p.status === "blank" && el("p", { class: "note" }, w.blank), p.status === "failed" && el("p", { class: "note bad" }, w.failedPage), note && !p.done && el("p", { class: "note" }, note)].filter(Boolean),
    ...E.blocks.map((b, i) => {
      const area = rich(el("div", { class: "area", role: "textbox", "aria-multiline": "true", "aria-label": w.block(N(i + 1)), "data-hint": b.wait ? w.blockStates[jobs.get(b.wait)?.state] || "" : w.typeHere }), b.text,
        () => { if (Date.now() - E.stamp > 1200 || E.typed !== i) remember(); E.stamp = Date.now(); E.typed = i; b.text = area.text; touched(); }, !b.wait);
      const tool = (label, f, more = {}) => el("button", { type: "button", onclick: f, ...more }, label);
      const row = el("div", { class: "block" + (HEAD.test(b.label) ? " head" : "") + (b.wait ? " wait" : "") }, area, el("div", { class: "tools" },
        tool(w.asText, () => focus(i, 0), { class: "astext" }),
        tool(w.heading, () => change(() => { b.label = HEAD.test(b.label) ? "Text" : "Section-Header"; }), { "aria-pressed": HEAD.test(b.label) }),
        tool(w.join, () => join(i), { disabled: !i }), tool(w.up, () => move(i, -1), { disabled: !i }), tool(w.down, () => move(i, 1), { disabled: i === E.blocks.length - 1 }),
        tool(w.drop1, () => { change(() => { E.blocks.splice(i, 1); if (!E.blocks.length) E.blocks.push(empty()); E.on = -1; }); toast(w.removed, w.undoIt, () => undo(E.past, E.future)); })));
      area.onfocus = () => select(i, "box");
      const show = () => { row.querySelector(".grid")?.remove(); const g = b.wait ? null : grid(area, i); row.classList.toggle("table", !!g); if (g) area.after(g); };
      area.onblur = show; show();
      area.onkeydown = e => typing(e, area, i);
      return row;
    }));
  $("text").scrollTop = top;
  boxes(); buttons();
}

// ---- bold and italic
// Kept in the text as <b>...</b>, <i>...</i> and <b><i>...</i></b>, never across a line break or a |. The same rule is in text.py.
// A look is a number: 1 bold, 2 italic, 3 both. Places in a text are counted without the marks.

const STYLED = /<b><i>([^\n|]+?)<\/i><\/b>|<b>([^\n|]+?)<\/b>|<i>([^\n|]+?)<\/i>/g;
function pieces(text) {   // [[look, letters]]
  const out = []; let at = 0;
  for (const m of text.matchAll(STYLED)) { out.push([0, text.slice(at, m.index)], m[1] ? [3, m[1]] : m[2] ? [1, m[2]] : [2, m[3]]); at = m.index + m[0].length; }
  return [...out, [0, text.slice(at)]].filter(p => p[1]);
}
const plain = text => pieces(text).map(p => p[1]).join("");
function markup(list) {   // the opposite of pieces; spaces at the ends stay outside
  const same = [];
  for (const [look, t] of list) same.at(-1)?.[0] === look ? same.at(-1)[1] += t : same.push([look, t]);
  return same.map(([look, t]) => !look ? t : t.replace(/[^\n|]+/g, part => part.replace(/^(\s*)(.*?)(\s*)$/, (all, a, x, b) =>
    x ? a + (look & 1 ? "<b>" : "") + (look & 2 ? "<i>" : "") + x + (look & 2 ? "</i>" : "") + (look & 1 ? "</b>" : "") + b : all))).join("");
}
function parts(text, ...at) {   // the pieces of a text, cut at these places
  const out = at.map(() => []).concat([[]]); let from = 0;
  for (const [look, t] of pieces(text)) {
    const ends = [0, ...at.map(a => Math.min(t.length, Math.max(0, a - from))), t.length];
    out.forEach((o, i) => { if (ends[i + 1] > ends[i]) o.push([look, t.slice(ends[i], ends[i + 1])]); });
    from += t.length;
  }
  return out;
}
const cut = (text, a, b = Infinity) => markup(parts(text, a, b)[1]);

// Makes an element a text field that shows bold and italic. It gets: text, put(text), chosen() and choose(from, to), changed().
function rich(node, text, changed, open = true) {
  const read = () => {
    const out = [];
    const walk = (e, look) => e.childNodes.forEach(c => {
      if (c.nodeType === 3) out.push([look, c.data]);
      else if (c.tagName === "BR") { if (c !== node.lastChild) out.push([0, "\n"]); }   // the last one only keeps an empty line open
      else { if (/^(DIV|P)$/.test(c.tagName) && out.length) out.push([0, "\n"]); walk(c, look | (/^(B|STRONG)$/.test(c.tagName) ? 1 : 0) | (/^(I|EM)$/.test(c.tagName) ? 2 : 0)); }
    });
    walk(node, 0);
    return markup(out);
  };
  node.put = text => {
    node.text = text;
    node.replaceChildren(...pieces(text).map(([look, t]) => look === 3 ? el("b", {}, el("i", {}, t)) : look ? el(look === 1 ? "b" : "i", {}, t) : t));
    if (!text || text.endsWith("\n")) node.append(el("br"));
    node.classList.toggle("none", !text);
  };
  node.chosen = () => {
    const s = getSelection(), length = plain(node.text).length;
    if (!s.rangeCount || !node.contains(s.anchorNode) || !node.contains(s.focusNode)) return [length, length];
    const r = s.getRangeAt(0), before = r.cloneRange();
    before.selectNodeContents(node); before.setEnd(r.startContainer, r.startOffset);
    const from = before.toString().length;
    return [from, from + r.toString().length];
  };
  node.choose = (from, to) => {
    const spot = at => {
      const walker = document.createTreeWalker(node, NodeFilter.SHOW_TEXT); let last = null;
      while (walker.nextNode()) { last = walker.currentNode; if (at <= last.length) return [last, at]; at -= last.length; }
      return last ? [last, last.length] : [node, 0];
    };
    getSelection().setBaseAndExtent(...spot(from), ...spot(to));
  };
  node.changed = changed;
  node.lang = "mnw"; node.spellcheck = false; node.tabIndex = 0;
  if (open) try { node.contentEditable = "plaintext-only"; } catch { node.contentEditable = "true"; }   // older browsers
  node.addEventListener("beforeinput", e => {
    if (e.inputType !== "insertParagraph" && e.inputType !== "insertLineBreak") return;
    e.preventDefault();   // browsers write line breaks in different ways
    const [from, to] = node.chosen(), [a, , b] = parts(node.text, from, to);
    node.put(markup([...a, [0, "\n"], ...b])); node.choose(from + 1, from + 1); node.changed();
  });
  node.addEventListener("input", e => {
    node.text = read(); node.classList.toggle("none", !node.text);
    if (!e.isComposing && node.querySelector("div, p, span, strong, em, br:not(:last-child)")) { const at = node.chosen(); node.put(node.text); node.choose(...at); }
    node.changed();
  });
  node.put(text);
  return node;
}

// The letters that belong together are never torn apart: a sign stays with its letter, and a stacked letter with the one above.
function whole(text, from, to) {
  const inside = i => i > 0 && i < text.length && (/^\p{M}/u.test(text.slice(i)) || /[\u1039\u200d]$/.test(text.slice(0, i)));
  while (inside(from)) from--;
  while (inside(to)) to++;
  return [from, to];
}
const field = () => document.activeElement?.isContentEditable && document.activeElement.chosen ? document.activeElement : null;
const allHave = (list, look) => { const letters = list.filter(p => p[1].trim()); return letters.length > 0 && letters.every(p => p[0] & look); };
function style(look) {
  const node = field(), at = node ? node.chosen() : [0, 0];
  if (at[0] === at[1]) return toast(w.selectFirst);
  const [from, to] = whole(plain(node.text), ...at);
  const [a, now, b] = parts(node.text, from, to), off = allHave(now, look);
  E.stamp = 0;   // a step of its own for undo
  node.put(markup([...a, ...now.map(([l, t]) => [off ? l & ~look : l | look, t]), ...b])); node.choose(from, to); node.changed();
  E.stamp = 0; styleButtons();
}
function styleButtons() {
  const node = field(), [from, to] = node ? node.chosen() : [0, 0], now = from < to ? parts(node.text, from, to)[1] : [];
  $("bold")?.setAttribute("aria-pressed", allHave(now, 1)); $("italic")?.setAttribute("aria-pressed", allHave(now, 2));
}

// A paragraph is a table when each of its lines is one row: | cell | cell |. The same rule is in text.py.
function tableRows(text) {
  const lines = text.split("\n").map(l => l.trim()).filter(Boolean);
  if (!lines.length || !lines.every(l => l.length > 2 && l[0] === "|" && l.at(-1) === "|")) return null;
  const cells = lines.map(l => l.slice(1, -1).split("|").map(c => c.trim())), wide = Math.max(...cells.map(r => r.length));
  return cells.map(r => [...r, ...Array(wide - r.length).fill("")]);
}
const tableText = cells => cells.map(r => `| ${r.map(c => c.replace(/\|/g, "/").split(/\s+/).join(" ").trim()).join(" | ")} |`).join("\n");
// The cells can be edited in place. The text of the whole table stays in the text field, which shows when it is chosen.
function grid(area, i) {
  const cells = tableRows(area.text);
  if (!cells) return null;
  const table = el("table", { lang: "mnw", "aria-label": w.block(N(i + 1)) }, cells.map((r, y) => el("tr", {}, r.map((c, x) => {
    const td = rich(el("td", { onfocus: () => select(i, "box"), onkeydown: e => { if (e.key === "Enter" && !e.metaKey && !e.ctrlKey) { e.preventDefault(); table.rows[y + 1]?.cells[x].focus(); } } }), c,
      () => { cells[y][x] = td.text; area.put(tableText(cells)); area.changed(); });
    return td;
  }))));
  return el("div", { class: "grid" }, table);
}

const rows = () => $("text").querySelectorAll(".block");
function textSize(by) { const s = Math.min(34, Math.max(13, (+memory.get("size") || 18) + 2 * by)); memory.set("size", s); document.documentElement.style.setProperty("--text", s + "px"); }
function zoom(to) { E.zoom = Math.min(400, Math.max(40, to)); if ($("sheet")) $("sheet").style.width = E.zoom + "%"; }

function boxes() {
  if (!$("sheet")) return;
  document.querySelectorAll(".box").forEach(b => b.remove());
  const seen = new Map();   // several paragraphs can be in one box
  E.blocks.forEach((b, i) => b.boxes.forEach(q => { const k = q.join(); seen.set(k, { q, of: [...(seen.get(k)?.of || []), i] }); }));
  const add = (q, cls, title, onclick) => {
    const e = el("button", { type: "button", class: "box" + cls, title, "aria-label": title, tabIndex: -1, onclick, style: { left: q[0] / 10 + "%", top: q[1] / 10 + "%", width: (q[2] - q[0]) / 10 + "%", height: (q[3] - q[1]) / 10 + "%" } });
    $("sheet").append(e); return e;
  };
  for (const { q, of } of seen.values()) add(q, "", w.block(N(of[0] + 1)), () => select(of.includes(E.on) ? of[(of.indexOf(E.on) + 1) % of.length] : of[0], "row")).dataset.of = of.join();
  for (const f of E.free) add(f.box, " free", w.freeHint, () => readBlock(f.box, f.label)).append(el("span", {}, "+"));
  marks();
}
function marks() {
  rows().forEach((e, i) => e.classList.toggle("on", i === E.on));
  document.querySelectorAll(".box[data-of]").forEach(e => e.classList.toggle("on", e.dataset.of.split(",").includes(String(E.on))));
}
function select(i, show) {
  E.on = i; marks();
  const row = rows()[i];
  if (show === "row") row?.scrollIntoView({ block: "center", behavior: "smooth" });
  if (show === "text") { row.scrollIntoView({ block: "nearest" }); row.querySelector(".area").focus({ preventScroll: true }); }
  if (show === "box") document.querySelector(".box.on")?.scrollIntoView({ block: "nearest" });
}
function focus(i, at) { select(i, "text"); rows()[i].querySelector(".area").choose(at, at); }

// ---- changes, undo and saving

const snapshot = () => JSON.stringify({ blocks: E.blocks, free: E.free, cleared: E.cleared, on: E.on });
function remember() { E.past.push(snapshot()); if (E.past.length > 200) E.past.shift(); E.future = []; buttons(); }
function change(f) { remember(); E.stamp = 0; f(); render(); touched(); }
function undo(from, to) {
  if (!from.length) return;
  to.push(snapshot());
  const s = JSON.parse(from.pop());
  E.blocks = s.blocks; E.free = s.free; E.cleared = s.cleared; E.on = Math.min(s.on, s.blocks.length - 1); E.stamp = 0;
  render(); if (E.on >= 0) select(E.on, "row"); touched();
}
function touched() { E.dirty = true; say(w.unsaved); clearTimeout(E.saver); E.saver = setTimeout(() => save(), 900); }

// Saves run one after another, so that an older text never replaces a newer one.
function save(done = entry(E.key)?.done ?? false) {
  const mine = E, key = E.key;
  clearTimeout(E.saver);
  if (!E.page) return Promise.resolve(true);
  const sent = JSON.stringify(E.blocks), cleared = E.cleared;
  E.dirty = false; say(w.saving);
  return E.queue = E.queue.then(async () => {
    try {
      const p = await ask("/save", { doc: mine.doc.id, key, blocks: JSON.parse(sent), done, cleared });
      if (mine !== E) return true;
      const e = entry(key); if (e) e.done = p.done;
      if (key === E.key && !E.dirty) { E.page = { ...E.page, done: p.done, edited: p.edited }; say(w.saved); }
      rail(); foot();
      return true;
    } catch (e) {
      if (mine === E && key === E.key) { E.dirty = true; say(`${w.unsaved}. ${explain(e)}`, true); E.saver = setTimeout(() => save(), 5000); }
      return false;
    }
  });
}

async function mark() {
  if (!E.page) return;
  const done = !entry(E.key).done;
  if (!await save(done) || !done) return;
  const i = place(E.key), list = E.doc.list, next = [...list.slice(i + 1), ...list.slice(0, i)].find(p => !p.done && p.status !== "waiting");
  if (next) return open(next.key).catch(wrong);
  if (list.every(p => p.done)) toast(w.allChecked, w.exportButton, exportBox); else render();
}
function step(by) { const p = E.doc.list[place(E.key) + by]; if (p) leave(() => open(p.key).catch(wrong)); }

function join(i) {
  if (!i || E.blocks[i].wait || E.blocks[i - 1].wait) return;
  const a = E.blocks[i - 1], b = E.blocks[i], at = plain(a.text).length + 1;
  change(() => { E.blocks.splice(i - 1, 2, { ...a, text: `${a.text} ${b.text}`, boxes: [...a.boxes, ...b.boxes.filter(q => !a.boxes.some(p => p.join() === q.join()))] }); E.on = i - 1; });
  focus(i - 1, at);
}
function split(i, at) {
  const b = E.blocks[i], parts = [cut(b.text, 0, at).trimEnd(), cut(b.text, at).trimStart()];
  if (!parts[0] || !parts[1]) return;
  change(() => { E.blocks.splice(i, 1, ...parts.map(text => ({ ...b, text }))); E.on = i + 1; });
  focus(i + 1, 0);
}
function move(i, by) { if (E.blocks[i + by]) { change(() => { E.blocks.splice(i + by, 0, ...E.blocks.splice(i, 1)); E.on = i + by; }); rows()[i + by].scrollIntoView({ block: "nearest" }); } }
// ---- drawing blocks: each one is read as soon as it is drawn

const jobs = new Map();   // blocks that are being read: name -> { doc, key, box, label, visit, version, state }
let visits = 0;
const empty = () => ({ text: "", label: "Text", boxes: [] });
const drawing = () => !!$("paper")?.classList.contains("drawing");
function setDrawing(yes) {
  $("paper").classList.toggle("drawing", yes); $("draw").setAttribute("aria-pressed", yes); $("drawhint").hidden = !yes;
  if (yes && !$("show").checked) showBlocks(true);
  if (!yes) $("draft")?.remove();
}
function showBlocks(yes) { $("show").checked = yes; $("paper").classList.toggle("plain", !yes); memory.set("boxes", yes ? "1" : "0"); if (!yes) setDrawing(false); }

function drawable(sheet) {
  let from = null;
  const point = e => { const r = sheet.getBoundingClientRect(), lim = v => Math.round(Math.min(1000, Math.max(0, v * 1000))); return [lim((e.clientX - r.left) / r.width), lim((e.clientY - r.top) / r.height)]; };
  const box = e => { const p = point(e); return [Math.min(from[0], p[0]), Math.min(from[1], p[1]), Math.max(from[0], p[0]), Math.max(from[1], p[1])]; };
  sheet.onpointerdown = e => {
    if (!drawing() || e.button || !$("image").naturalWidth) return;
    e.preventDefault(); from = point(e); sheet.setPointerCapture(e.pointerId); $("draft")?.remove(); sheet.append(el("div", { id: "draft" }));
  };
  sheet.onpointermove = e => {
    if (!from || !$("draft")) return;
    const q = box(e);
    Object.assign($("draft").style, { left: q[0] / 10 + "%", top: q[1] / 10 + "%", width: (q[2] - q[0]) / 10 + "%", height: (q[3] - q[1]) / 10 + "%" });
  };
  sheet.onpointerup = e => {
    if (!from) return;
    const q = box(e), ok = $("draft"); from = null; $("draft")?.remove();
    if (ok && q[2] - q[0] > 8 && q[3] - q[1] > 5) readBlock(q);
  };
  sheet.onpointercancel = () => { from = null; $("draft")?.remove(); };
}

// After the last block that starts above it in the same column, or that is in a column further left.
function position(blocks, box) {
  return blocks.findLastIndex(b => b.boxes.some(q => q[2] <= box[0] + 10 || q[1] <= box[1] && Math.min(q[2], box[2]) > Math.max(q[0], box[0]))) + 1;
}
const covered = (q, box) => Math.max(0, Math.min(q[2], box[2]) - Math.max(q[0], box[0])) * Math.max(0, Math.min(q[3], box[3]) - Math.max(q[1], box[1])) >= 0.7 * (q[2] - q[0]) * (q[3] - q[1]);
// The text of a block takes the place of the older blocks that it was drawn over.
const under = (b, box) => !b.wait && b.boxes.length > 0 && b.boxes.every(q => covered(q, box));

async function readBlock(box, label = "Text") {
  const doc = E.doc.id, key = E.key, mine = E;
  try {
    if (E.dirty && !await save()) return;
    const { name } = await ask("/read_block", { doc, key, box });
    const job = { doc, key, box, label, visit: 0, version: "", state: "waiting" };
    jobs.set(name, job);
    follow(name, job);
    if (mine !== E || key !== E.key) return;
    if (!E.page || E.page.status !== "read") { await refresh(); if (mine !== E || key !== E.key) return; if (E.page?.status !== "drawn") await open(key, true); }   // from now on a page of drawn blocks
    if (mine !== E || key !== E.key || !E.page || !jobs.has(name)) return;
    job.visit = E.visit; job.version = E.page.version;
    remember();
    E.blocks = E.blocks.filter(b => b.text || b.boxes.length || b.wait); E.free = E.free.filter(f => !covered(f.box, box));
    const i = position(E.blocks, box);
    E.blocks.splice(i, 0, { text: "", label, boxes: [box], wait: name });
    render(); select(i, "row");
  } catch (e) { wrong(e); }
}

async function follow(name, job) {
  let a = null;
  while (!a) {
    await new Promise(done => setTimeout(done, 700));
    try {
      const now = await ask("/block" + query({ name }));
      if (["read", "failed"].includes(now.state)) a = now;
      else if (job.state !== now.state) { job.state = now.state; const i = E.blocks.findIndex(b => b.wait === name), t = rows()[i]?.querySelector(".area"); if (i >= 0 && t) t.dataset.hint = w.blockStates[job.state]; }
    } catch (e) { if (e.message !== "offline") a = { state: "failed", error: "block" }; }
  }
  jobs.delete(name);
  await deliver(name, job, a).catch(wrong);
}

async function deliver(name, job, a) {
  const texts = a.texts || [], found = texts.length > 0, plain = ({ wait, ...b }) => b;
  const fill = blocks => blocks.flatMap(b => b.wait !== name ? [b] : found ? texts.map(text => ({ ...plain(b), text })) : [plain(b)]);
  if (!found) toast(a.state === "failed" ? explain(new Error(a.error)) : w.blockEmpty);
  const here = E.doc?.id === job.doc && E.key === job.key && E.page && !E.page.again;
  if (here && E.visit === job.visit) {
    const there = E.blocks.some(b => b.wait === name), now = E.on >= 0 ? E.blocks[E.on] : null, cursor = document.activeElement?.className === "area" && now && !now.wait ? document.activeElement.chosen() : null;
    for (const list of [E.past, E.future]) list.forEach((s, i) => { if (s.includes(name)) { const old = JSON.parse(s); old.blocks = fill(old.blocks); list[i] = JSON.stringify(old); } });
    if (!there) return;   // removed meanwhile
    const old = found ? E.blocks.filter(b => under(b, job.box)) : [];
    if (old.length) { const s = JSON.parse(snapshot()); s.blocks = s.blocks.filter(b => b.wait !== name); s.on = -1; E.past.push(JSON.stringify(s)); E.future = []; }
    const first = E.blocks.findIndex(b => b.wait === name), chosen = E.on === first;
    E.blocks = fill(E.blocks.filter(b => !old.includes(b)));
    E.on = chosen ? E.blocks.findIndex(b => b.boxes[0]?.join() === job.box.join()) : E.blocks.indexOf(now);
    E.stamp = 0; render();
    if (cursor && E.on >= 0) { focus(E.on, 0); rows()[E.on].querySelector(".area").choose(...cursor); }
    if (found) touched();
    if (old.length) toast(w.blockReplaced(N(old.length)), w.undoIt, () => undo(E.past, E.future));
    else if (found && a.bad) toast(w.blockBad);
    return;
  }
  if (!found) return;
  const fresh = texts.map(text => ({ text, label: job.label, boxes: [job.box] }));
  const add = blocks => { const left = blocks.filter(b => (b.text || b.boxes.length) && !under(b, job.box)); left.splice(position(left, job.box), 0, ...fresh); return left; };
  if (here) return change(() => { E.blocks = add(E.blocks); E.on = -1; });
  const p = await ask("/page" + query({ doc: job.doc, key: job.key }));   // another page is open now
  if (!p.again && (!job.visit || p.version === job.version)) await ask("/save", { doc: job.doc, key: job.key, blocks: add(p.blocks), done: p.done, cleared: p.cleared });
}

function clearBlocks() {
  const go = () => {
    change(() => { E.blocks = [empty()]; E.free = []; E.cleared = true; E.on = -1; const p = entry(E.key); if (p) p.done = false; });
    foot(); toast(w.cleared, w.undoIt, () => undo(E.past, E.future));
  };
  E.page.edited || E.dirty || entry(E.key).done ? confirmBox(w.clearAsk, w.clearWhy, w.clearBlocks, go) : go();
}
function typing(e, area, i) {
  if (e.isComposing || E.blocks[i].wait) return;
  const [a, b] = area.chosen(), value = plain(area.text);
  if (e.key === "Backspace" && a === 0 && b === 0 && i) {
    e.preventDefault();
    if (value) join(i); else { change(() => { E.blocks.splice(i, 1); E.on = i - 1; }); focus(i - 1, plain(E.blocks[i - 1].text).length); }
  } else if (e.key === "Enter" && !e.metaKey && !e.ctrlKey && a === b && (value[a - 1] === "\n" || value[a] === "\n")) { e.preventDefault(); split(i, a); }
  else if (e.key === "ArrowUp" && !e.altKey && a === 0 && b === 0 && i) { e.preventDefault(); focus(i - 1, plain(E.blocks[i - 1].text).length); }
  else if (e.key === "ArrowDown" && !e.altKey && a === value.length && E.blocks[i + 1]) { e.preventDefault(); focus(i + 1, 0); }
}

// ---- menu of the page

function closeMenu() { $("menu")?.remove(); }
function pageMenu(e) {
  if ($("menu")) return closeMenu();
  if (!E.page || E.page.again) return;
  const r = e.currentTarget.getBoundingClientRect(), item = (text, f, off) => el("button", { type: "button", role: "menuitem", disabled: off, onclick: () => { closeMenu(); f(); } }, text);
  const menu = el("div", { id: "menu", role: "menu", style: { top: r.bottom + 4 + "px", right: innerWidth - r.right + "px" } },
    item(w.copy, () => navigator.clipboard.writeText(E.blocks.map(b => plain(b.text)).join("\n\n")).then(() => toast(w.copied), wrong)),
    item(w.againButton, readAgain), item(w.restore, () => confirmBox(w.restoreAsk, w.restoreWhy, w.restoreGo, async () => {
      clearTimeout(E.saver); await E.queue; E.dirty = false;
      ask("/restore", { doc: E.doc.id, key: E.key }).then(refresh).then(() => open(E.key)).catch(wrong);
    }), E.page.status === "drawn" || !E.page.edited && !E.dirty));
  body.append(menu); menu.firstChild.focus();
  setTimeout(() => addEventListener("click", closeMenu, { once: true }));
}
function readAgain() {
  const turn = el("select", {}, [0, 90, 180, 270].map(t => el("option", { value: t, selected: t === E.page.turn }, w.degrees(N(t)))));
  const pdf = !!entry(E.key).page, margins = el("input", { type: "checkbox", checked: E.doc.margins });
  confirmBox(w.againAsk, w.againWhy, w.againGo, async () => {
    if (E.dirty) await save();
    await ask("/again", { doc: E.doc.id, key: E.key, turn: +turn.value, margins: margins.checked }).then(refresh).then(() => open(E.key)).catch(wrong);
  }, el("div", { class: "stack" }, el("label", { class: "field" }, el("span", {}, w.againTurn), turn), pdf ? el("label", { class: "check" }, margins, el("span", {}, w.margins)) : ""), "main");
}

// ---- find and replace

async function findBox() {
  if (E.dirty) await save();
  const field = document.activeElement, selected = field?.chosen ? plain(field.text).slice(...field.chosen()) : "";
  const what = el("input", { class: "words", value: selected.includes("\n") ? "" : selected, spellcheck: false, autofocus: true }), by = el("input", { class: "words", spellcheck: false });
  const found = el("p", { class: "dim", role: "status" }), hits = el("ul", { class: "hits" }), all = button(w.replaceAll(N(0)), replaceAll, "main", { disabled: true });
  let count = 0, wait = 0;
  const look = async () => {
    const asked = what.value;
    const r = asked ? (await ask("/find", { doc: E.doc.id, what: asked })).found : [];
    if (asked !== what.value) return;
    count = r.reduce((s, x) => s + x.count, 0);
    found.textContent = !asked ? "" : count ? w.found(N(count), N(r.length)) : w.foundNone;
    all.textContent = w.replaceAll(N(count)); all.disabled = !count;
    hits.replaceChildren(...r.slice(0, 100).map(x => el("li", {}, el("button", { type: "button", onclick: () => { d.close(); open(x.key).then(() => { const i = E.blocks.findIndex(b => plain(b.text).includes(asked)); if (i >= 0) { const at = plain(E.blocks[i].text).indexOf(asked); focus(i, 0); rows()[i].querySelector(".area").choose(at, at + asked.length); } }).catch(wrong); } },
      el("small", {}, `${pageName(entry(x.key))} (${N(x.count)})`), el("span", {}, x.around[0], el("mark", {}, x.around[1]), x.around[2])))));
  };
  async function replaceAll() {
    try {
      const r = await ask("/replace", { doc: E.doc.id, what: what.value, by: by.value });
      d.close(); await open(E.key);
      toast(w.replaced(N(r.count)), w.undoIt, () => leave(() => ask("/undo_replace", { doc: E.doc.id }).then(() => open(E.key)).catch(wrong)));
    } catch (e) { wrong(e); }
  }
  what.oninput = () => { clearTimeout(wait); wait = setTimeout(() => look().catch(wrong), 250); };
  const d = dialog(el("div", { class: "stack" }, el("div", {}, el("h2", {}, w.findTitle), el("p", { class: "dim small" }, w.findHint)), el("label", { class: "field" }, el("span", {}, w.find), what), found, hits,
    el("label", { class: "field" }, el("span", {}, w.by), by), el("div", { class: "row" }, button(w.close, () => d.close()), all)));
  look().catch(wrong);
}

// ---------------------------------------------------------------- export

const COLORS = { docx: "#1f5bb5", pdf: "#b3261e", epub: "#2d7a35", txt: "#565061" };
/** The cover and what library programs show about a book. `values` gives what the user chose. */
function bookFields() {
  const old = E.doc.book, field = (name, input) => el("label", { class: "field" }, el("span", {}, name), input);
  const title = el("input", { value: old.title, maxLength: 200 }), author = el("input", { value: old.author, maxLength: 200, placeholder: w.optional });
  const language = el("select", {}, Object.entries(w.languages).map(([value, name]) => el("option", { value, selected: value === old.language }, `${name} (${value})`)));
  const year = el("input", { value: old.year, maxLength: 4, pattern: "[0-9၀-၉]{1,4}", inputMode: "numeric", placeholder: w.yearHint, title: w.errors.year });
  const first = E.doc.files[0], shown = el("div", { class: "shown" }), problem = el("p", { class: "note bad", hidden: true });
  let cover = old.cover;
  const file = el("input", { type: "file", accept: "image/png,image/jpeg", hidden: true, onchange: () => file.files[0] && take(file.files[0]) });
  const pick = el("button", { type: "button", class: "btn", onclick: () => { file.value = ""; file.click(); } });
  const choice = (value, text) => el("label", { class: "check" }, el("input", { type: "radio", name: "cover", value, onclick: e => { if (value === "own" && !E.doc.book.own) { e.preventDefault(); pick.click(); } }, onchange: () => { cover = value; show(); } }), el("span", {}, text));
  const choices = el("div", {}, choice("first", w.coverFirst), choice("own", w.coverOwn), choice("none", w.coverNone), pick, file);
  function show() {
    for (const i of choices.querySelectorAll("[name=cover]")) i.checked = i.value === cover;
    pick.textContent = E.doc.book.own ? w.coverChange : w.coverPick;
    const src = { first: "/thumb" + query({ doc: E.doc.id, file: first.id, page: 1, turn: first.turns[1] || 0 }), own: "/cover" + query({ doc: E.doc.id, v: E.doc.book.own }) }[cover];
    shown.replaceChildren(src ? el("img", { src, alt: w.cover }) : el("span", { class: "dim small" }, w.coverNone));
  }
  async function take(picture) {
    problem.hidden = true; pick.disabled = true;
    try {
      const { book } = await send(picture, E.doc.id, p => { pick.textContent = `${p}%`; }, { cover: 1 });
      E.doc.book.own = book.own; cover = "own";  // only now: E.doc can be a new object after the wait
    }
    catch (e) { problem.textContent = e.message === "type" ? w.coverType : explain(e); problem.hidden = false; }
    pick.disabled = false; show();
  }
  show();
  return {
    box: el("div", { class: "book" }, el("fieldset", { class: "cover" }, el("legend", {}, w.cover), shown, choices), problem,
      el("div", { class: "two" }, field(w.bookTitle, title), field(w.author, author), field(w.bookLanguage, language), field(w.year, year))),
    values: () => ({ title: title.value, author: author.value, language: language.value, year: year.value, cover }),
  };
}

async function exportBox() {
  if (!E.doc) return;  // the page is still opening
  if (E.dirty && !await save()) return;
  await E.queue;
  const list = E.doc.list, ready = list.filter(p => p.status !== "waiting" && p.status !== "failed"), checked = ready.filter(p => p.done), waiting = list.length - ready.length;
  let kind = memory.get("format") in COLORS ? memory.get("format") : "docx";
  const name = el("input", { value: E.doc.title, required: true, maxLength: 200, spellcheck: false, id: "filename" }), ext = el("b"), book = bookFields();
  const pages = el("input", { type: "checkbox", checked: false }), pagesText = el("span"), problem = el("p", { class: "note bad", hidden: true });
  const which = (value, text, off, on) => el("label", { class: "check" }, el("input", { type: "radio", name: "which", value, disabled: off, checked: on }), el("span", {}, text));
  const pick = () => { ext.textContent = "." + kind; book.box.hidden = kind === "txt"; pagesText.textContent = kind === "txt" ? w.newPagesTxt : w.newPages; };
  const submit = button([icon("save"), w.save], null, "main big", { type: "submit" });
  const canPick = "showSaveFilePicker" in window, elsewhere = canPick ? button(w.saveIn, () => form.reportValidity() && make(true)) : "";
  const form = el("form", { onsubmit: e => { e.preventDefault(); make(false); } }, el("h2", {}, w.exportTitle),
    el("fieldset", { class: "formats" }, el("legend", {}, w.format), Object.entries(w.formats).map(([k, [label, why]]) => el("label", { style: {} }, el("input", { type: "radio", name: "format", value: k, checked: k === kind, onchange: () => { kind = k; pick(); } }),
      (i => (i.style.setProperty("--c", COLORS[k]), i))(el("i", {}, k.toUpperCase())), el("b", {}, label), el("small", {}, why)))),
    el("div", { class: "field" }, el("label", { htmlFor: "filename" }, el("b", {}, w.fileName)), el("div", { class: "named" }, name, ext)), book.box,
    el("fieldset", { class: "which" }, el("legend", {}, w.which), which("all", w.expAll(N(ready.length)), false, true), which("done", w.expDone(N(checked.length)), !checked.length), which("this", `${w.expThis} (${pageName(entry(E.key))})`, !ready.some(p => p.key === E.key))),
    el("label", { class: "check" }, pages, pagesText),
    waiting || checked.length < ready.length ? el("div", { class: "note small" }, waiting ? el("p", {}, w.warnWaiting(N(waiting))) : "", checked.length < ready.length ? el("p", {}, w.warnCheck(N(ready.length - checked.length))) : "") : "",
    el("p", { class: "dim small" }, w.textOnly), problem, el("div", { class: "row" }, button(w.cancel, () => d.close()), elsewhere, submit));
  pick();
  const d = dialog(form);
  name.focus(); name.select();

  async function make(choosePlace) {
    let target = null;
    if (choosePlace) {
      try { target = await showSaveFilePicker({ suggestedName: `${name.value.trim()}.${kind}`, types: [{ accept: { [{ txt: "text/plain", pdf: "application/pdf", epub: "application/epub+zip", docx: "application/vnd.openxmlformats-officedocument.wordprocessingml.document" }[kind]]: ["." + kind] } }] }); }
      catch (e) { if (e.name === "AbortError") return; choosePlace = false; }
    }
    const keys = { all: ready, done: checked, this: ready.filter(p => p.key === E.key) }[new FormData(form).get("which")].map(p => p.key);
    memory.set("format", kind); problem.hidden = true; submit.disabled = true; submit.replaceChildren(w.making);
    try {
      const r = await call("/export", { doc: E.doc.id, format: kind, name: name.value, book: book.values(), keys, new_pages: pages.checked });
      const file = target ? target.name : decodeURIComponent(r.headers.get("X-File-Name")), missing = decodeURIComponent(r.headers.get("X-Missing") || ""), data = await r.blob();
      if (target) { const out = await target.createWritable(); await out.write(data); await out.close(); }
      else { const url = URL.createObjectURL(data), a = el("a", { href: url, download: file }); body.append(a); a.click(); a.remove(); setTimeout(() => URL.revokeObjectURL(url), 60000); }
      Object.assign(E.doc.book, book.values());
      d.replaceChildren(el("div", { class: "stack" }, el("div", { class: "done-mark" }, icon("check")), el("h2", {}, w.made), el("p", {}, el("b", { style: { overflowWrap: "anywhere" } }, file), " ", target ? w.madeThere : w.madeWhere),
        missing ? el("p", { class: "note" }, w.missing(missing)) : "", el("div", { class: "row" }, button(w.another, () => { d.close(); exportBox(); }), button(w.close, () => d.close(), "main", { autofocus: true }))));
    } catch (e) {
      problem.textContent = explain(e); problem.hidden = false; submit.disabled = false; submit.replaceChildren(icon("save"), w.save);
    }
  }
}

// ---------------------------------------------------------------- how to use

function tour(editing) { editing ? coach(0) : welcome(0); }
function welcome(i) {
  const last = i === w.tour.length - 1, [title, text] = w.tour[i], turn = to => { d.onclose = () => d.remove(); d.close(); welcome(to); };
  const d = dialog(el("div", { class: "stack" }, el("h2", {}, title), el("p", { style: { minHeight: "7em" } }, text), el("div", { class: "row" }, el("div", { class: "dots", "aria-hidden": "true" }, w.tour.map((_, k) => el("i", { class: k === i ? "on" : "" }))),
    i ? button(w.back, () => turn(i - 1)) : button(w.skip, () => d.close(), "plain"), button(last ? w.understood : w.next, () => last ? d.close() : turn(i + 1), "main", { autofocus: true }))), () => memory.set("toured", 1));
}
function coach(i) {
  for (const id of ["coach", "spot", "catch"]) $(id)?.remove();
  const step = w.tourEdit[i], end = () => { for (const id of ["coach", "spot", "catch"]) $(id)?.remove(); memory.set("toured-edit", 1); };
  if (!step || route.name !== "edit") return end();
  const r = document.querySelector(step[0]).getBoundingClientRect(), last = i === w.tourEdit.length - 1;
  const box = el("div", { id: "coach", role: "dialog", "aria-label": step[1] }, el("h3", {}, step[1]), el("p", {}, step[2]),
    last ? el("details", {}, el("summary", {}, w.keys), el("div", { class: "keys" }, w.keyList.flatMap(([k, t]) => [el("span", {}, el("kbd", {}, k.replaceAll("{mod}", mac ? "⌘" : "Ctrl"))), el("span", {}, t)]))) : "",
    el("div", { class: "row", style: { display: "flex", gap: "8px", justifyContent: "flex-end" } }, last ? "" : button(w.skip, end, "plain"), button(last ? w.gotIt : w.next, () => coach(i + 1), "main")));
  body.append(el("div", { id: "catch" }), el("div", { id: "spot", style: { left: r.left - 4 + "px", top: r.top - 4 + "px", width: r.width + 8 + "px", height: r.height + 8 + "px" } }), box);
  const place = () => {
    const h = box.offsetHeight, big = r.height > innerHeight / 2;
    box.style.left = Math.min(innerWidth - 336, Math.max(16, big ? r.left + (r.width - 320) / 2 : r.right - 320)) + "px";
    box.style.top = Math.max(16, Math.min(innerHeight - h - 16, big ? r.top + (r.height - h) / 2 : r.top > innerHeight / 2 ? r.top - h - 16 : r.bottom + 16)) + "px";
  };
  place(); box.querySelector("details")?.addEventListener("toggle", place);
  box.onkeydown = e => { if (e.key === "Escape") end(); };
  box.querySelector(".btn.main").focus();
}

// ---------------------------------------------------------------- keys

addEventListener("keydown", e => {
  if (e.key === "Escape") { closeMenu(); if (drawing()) setDrawing(false); }
  if (route.name !== "edit" || !E.doc || document.querySelector("dialog, #coach")) return;
  const command = mac ? e.metaKey : e.ctrlKey, run = f => { e.preventDefault(); f(); }, key = e.key.toLowerCase(), field = e.target.tagName === "INPUT";
  if (command && key === "s") run(() => save());
  else if (command && e.key === "Enter") run(mark);
  else if (command && e.code === "KeyF") run(findBox);
  else if (command && e.code === "KeyZ" && !field) run(() => e.shiftKey ? undo(E.future, E.past) : undo(E.past, E.future));
  else if (command && e.code === "KeyY" && !field) run(() => undo(E.future, E.past));
  else if (command && !e.shiftKey && !e.altKey && !field && (e.code === "KeyB" || e.code === "KeyI")) run(() => style(e.code === "KeyB" ? 1 : 2));
  else if (e.code === "KeyD" && !command && !e.altKey && !/^(INPUT|SELECT)$/.test(e.target.tagName) && !e.target.isContentEditable && !$("draw").disabled) run(() => setDrawing(!drawing()));
  else if (e.key === "PageDown") run(() => step(1));
  else if (e.key === "PageUp") run(() => step(-1));
});
document.addEventListener("selectionchange", styleButtons);
addEventListener("beforeunload", e => { if (E.dirty || jobs.size) e.preventDefault(); });
addEventListener("hashchange", () => show().catch(console.error));
setLanguage(lang);
Promise.all([document.fonts.load("17px MonUI", "က"), document.fonts.load("17px MonText", "က")]).finally(() => show().catch(console.error));
