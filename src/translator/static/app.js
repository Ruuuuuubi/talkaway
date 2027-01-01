"use strict";
// Control panel for the local translator. Speech is processed on the computer running the app;
// this page sends commands and shows live events from /ws. A phone that opens the page uses its
// own microphone and speaker (phone mode).

const $ = (id) => document.getElementById(id);
let S = null;            // last /api/state
let langName = {};       // code -> name
let entries = [];
let quitting = false;
// Opened from another device (a phone), not on the computer itself.
const REMOTE = !["127.0.0.1", "localhost", "[::1]", "::1"].includes(location.hostname);

async function api(path, body) {
  const opts = body === undefined ? {} : {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
  };
  const r = await fetch(path, opts);
  if (!r.ok) {
    let msg = r.statusText;
    try { msg = (await r.json()).detail || msg; } catch (_) { /* not JSON */ }
    throw new Error(msg);
  }
  const type = r.headers.get("content-type") || "";
  return type.includes("json") ? r.json() : r.text();
}

let toastTimer = 0;
function toast(msg) {
  const t = $("toast");
  t.textContent = msg;
  t.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { t.hidden = true; }, msg.length > 80 ? 12000 : 5000);
}
async function act(fn) {
  try { return await fn(); } catch (e) { toast(e.message); }
}

const n = (c) => langName[c] || c;
const calm = () => matchMedia("(prefers-reduced-motion: reduce)").matches;
const EASE = "cubic-bezier(0.22, 1, 0.36, 1)";
// Change a text with a short rise, only when it really changed.
function setText(el, text) {
  if (el.textContent === text) return;
  el.textContent = text;
  if (!calm()) el.animate([{ opacity: 0, transform: "translateY(6px)" }, { opacity: 1, transform: "none" }], { duration: 240, easing: EASE });
}
// A button that confirms itself for a moment ("Copied").
function confirmOn(b, text) {
  const label = b.querySelector("span") || b;
  if (b.classList.contains("done")) return;
  const was = label.textContent;
  b.classList.add("done");
  label.textContent = text;
  setTimeout(() => { b.classList.remove("done"); label.textContent = was; }, 16);
}
function svg(paths) {
  const t = document.createElement("template");
  t.innerHTML = `<svg class="icon" viewBox="0 0 24 24" aria-hidden="true">${paths}</svg>`;
  return t.content.firstChild;
}
const ICON = {
  speak: '<path d="M4 9.5v5h3.5L12 18.5v-13L7.5 9.5zM15 9.2a4 4 0 0 1 0 5.6M17.6 6.6a7.6 7.6 0 0 1 0 10.8"/>',
  copy: '<rect x="8" y="8" width="12" height="12" rx="2"/><path d="M16 8V6a2 2 0 0 0-2-2H6a2 2 0 0 0-2 2v8a2 2 0 0 0 2 2h2"/>',
};
const SLIDERS = ["incoming_speed", "outgoing_speed", "vad_threshold",
  "incoming_original_volume", "outgoing_self_monitor_volume", "outgoing_native_passthrough"];
const CALL_DEVICES = ["call_mic_device", "call_their_device", "call_headphones_device", "call_send_device"];
const userName = () => n(S.config.user_language);
const targetCode = () => S.config.target_language || S.auto_target;
const targetName = () => (targetCode() ? n(targetCode()) : "Auto");
const gb = (bytes) => (bytes / 2 ** 30 >= 0.1 ? `${(bytes / 2 ** 30).toFixed(1)} GB` : `${Math.max(1, Math.round(bytes / 2 ** 20))} MB`);

// Language lists: Auto first (where allowed), then English, then the rest by name.
function orderedLanguages(filter) {
  const list = S.languages.filter(filter);
  return [...list.filter((l) => l.code === "en"), ...list.filter((l) => l.code !== "en")];
}

let swapped = false;
// ---- rendering --------------------------------------------------------------------------
function renderLabels() {
  const u = userName();
  const t = targetCode() ? n(targetCode()) : null;
  const put = (id, text) => {
    const span = document.createElement("span");
    span.textContent = text;
    $(id).replaceChildren(span);
    return span;
  };
  const a = put("lang-a", u);
  const b = put("target", S.config.target_language ? n(S.config.target_language)
    : S.auto_target ? `Auto (${n(S.auto_target)})` : "Auto");
  if (swapped) {  // the two names change places
    swapped = false;
    const from = (x) => [{ opacity: 0, transform: `translateX(${x}px)` }, { opacity: 1, transform: "none" }];
    a.animate(from(48), { duration: 420, easing: EASE });
    b.animate(from(-48), { duration: 420, easing: EASE });
  }
  const ovr = S.config.direction_override;
  // Short, so it stays on one line on a phone.
  $("type-text").placeholder = ovr ? `Type in ${n(ovr.split(">")[0])}` : "Type and press Enter";
  $("announce-a").textContent = `Announce in ${u}`;
  $("announce-b").textContent = t ? `Announce in ${t}` : "Announce in the other language";
  $("announce-b").disabled = !t;
}

// The big button: one state at a time, each with its own colour and motion (style.css).
let hearingUntil = 0;
function toggleState() {
  const st = S.engine.status;
  if (st === "resting" || st === "error") return st;
  if (st !== "ready" || (S.speech && S.speech.switching)) return "loading";
  const live = S.live.state;
  if (live === "processing" || live === "speaking") return live;  // typed text too, with the microphone off
  if (!S.live.listening) return "ready";
  return performance.now() < hearingUntil ? "hearing" : "listening";
}

const LINE_MODE = { loading: "load", listening: "live", hearing: "live", processing: "work", speaking: "speak" };
let shownError = false;
const personOf = (code) => (code === S.config.user_language ? "me" : "them");
function renderToggle() {
  const b = $("toggle");
  const state = toggleState();
  const st = S.engine.status;
  const listenOnly = S.live.mode === "listen", call = S.live.mode === "call";
  const setup = pendingCall && state === "ready";  // Call chosen, but its sound devices are not
  b.dataset.state = state;
  b.disabled = state === "loading" || state === "error";
  b.setAttribute("aria-pressed", String(S.live.listening && st === "ready"));
  const ov = S.config.direction_override, u = userName(), t = targetCode() ? n(targetCode()) : null;
  const [ovA, ovB] = ov ? ov.split(">").map(n) : [];
  const said = pend && pend.info;
  // Two short lines: what it does now, and with which languages.
  const [mode, sub] = {
    loading: ["Loading", S.engine.message || "Starting TalkAway"],
    resting: ["Asleep", S.engine.wake_s ? `Tap to wake it up, about ${Math.ceil(S.engine.wake_s)} s` : "Tap to wake it up"],
    error: ["Could not start", "The reason is shown below"],
    ready: setup ? ["Set up the call", "Choose the sound devices below"]
      : listenOnly ? ["Tap to listen", `Subtitles in ${u}`]
      : [call ? "Tap to start the call" : "Tap to talk", ov ? `${ovA} to ${ovB}` : t ? `${u} and ${t}` : `${u} and any other language`],
    listening: ["Listening", listenOnly ? `Waiting for speech${t ? ` in ${t}` : ""}` : ov ? `Speak ${ovA}` : t ? `Speak ${u} or ${t}` : "Speak now"],
    hearing: [listenOnly || call ? "Hearing speech" : "Hearing you", listenOnly ? "Translating as it goes" : "It translates when you pause"],
    processing: ["Translating", said ? `${said.src_name} to ${said.tgt_name}` : "Working out the words"],
    speaking: ["Speaking", speakingIn ? `In ${speakingIn}` : "Playing the translation"],
  }[state];
  setText($("toggle-mode"), mode);
  setText($("toggle-sub"), sub);
  b.setAttribute("aria-label", `${mode}. ${sub}`);
  speechLine.set(LINE_MODE[state] || "idle");
  if (state !== "listening" && state !== "hearing") $("toggle").querySelector(".ring").style.transform = "";
  $("panic").dataset.active = String(S.live.listening || state === "processing" || state === "speaking");
  if (st === "error") $("status").textContent = S.engine.message;
  else if (shownError) $("status").textContent = "";
  shownError = st === "error";
  // The browser tab shows the state too, for when the page is behind other windows.
  document.title = state === "ready" ? "TalkAway" : `${mode} - TalkAway`;
  renderLights();
}

// Speech level from the server: about 30 times a second while someone speaks.
let speakingIn = "", hearTimer = 0;
function onLevel(ev) {
  const loud = ev.loud ?? ev.prob;
  speechLine.level(loud, S.live.mode === "call" ? ev.who : S.live.mode === "listen" ? "them" : "any");
  if (ev.prob >= (S.config.vad_threshold || 0.5)) {
    const was = performance.now() < hearingUntil;
    hearingUntil = performance.now() + 500;
    clearTimeout(hearTimer);
    hearTimer = setTimeout(renderToggle, 520);
    if (!was) renderToggle();
  }
}
const speechLine = new SpeechLine($("speech-line"), (v) => {
  if (!calm()) $("toggle").querySelector(".ring").style.transform = `scale(${(1 + 0.28 * v).toFixed(3)})`;
});

function renderLights() {
  const sp = S.speech || {};
  for (const dev of ["NPU", "GPU", "CPU"]) {
    const el = $(`light-${dev}`);
    const roles = [];
    const loaded = S.engine.status === "ready";
    if (loaded && sp.device === dev) roles.push("speech recognition");
    if (loaded && sp.probe_device === dev) roles.push("language check");
    el.hidden = !(dev === "CPU" || dev in S.hardware.devices);
    el.dataset.on = String(roles.length > 0);
    el.title = roles.length ? `${dev}: ${roles.join(" and ")}` : `${dev}: idle`;
  }
  $("light-mic").dataset.on = String(S.live.listening);
  $("light-phone").dataset.on = String(!!S.phone_connected);
  $("light-phone").title = S.phone_connected ? "A phone is the microphone and speaker" : "No phone connected";
  $("light-mic").title = S.live.listening ? "Microphone: listening" : "Microphone: off";
  const msel = $("model"), list = S.models.map((m) => m.repo + (m.repo === S.best_model)).join();
  if (msel.dataset.list !== list) {  // models can be added and removed while the page is open
    msel.dataset.list = list;
    const auto = document.createElement("option");
    auto.value = "auto";
    auto.textContent = "Automatic (recommended): the best for your languages";
    msel.replaceChildren(auto, ...S.models.map((m) => {
      const o = document.createElement("option");
      o.value = m.repo;
      o.textContent = m.label;
      return o;
    }));
  }
  if (!sp.switching) msel.value = sp.auto ? "auto" : S.config.whisper_model || sp.model;
  msel.disabled = !!sp.switching || S.engine.status !== "ready";
  const m = S.models.find((x) => x.repo === msel.value);
  const est = S.estimates && S.estimates.speech[msel.value];
  if (m && est) {
    const where = m.device === "GPU" ? (sharedGraphics() ? " on the graphics (shared with main memory here)" : " on the graphics card") : "";
    $("model-hint").textContent = `Uses about ${est.gb} GB of memory${where}. ` +
      (est.downloaded ? `${est.mb} MB on disk.` : `${est.mb} MB download the first time.`) +
      (m.languages ? ` Writes down ${m.languages.join(", ")}. Whisper handles every other language.` : "");
  } else if (msel.value === "auto") {
    $("model-hint").textContent = autoHint();
  }
}
const modelName = (repo) => ((S.models.find((x) => x.repo === repo) || {}).label || "Whisper").split(" (")[0];
// Automatic: say in one or two plain sentences what is used now, and why.
function autoHint() {
  const sp = S.speech, whisper = modelName(sp.whisper);
  if (sp.loading) return `${whisper} works now. ${modelName(sp.loading)} is loading and takes over its languages when it is ready.`;
  const m = S.models.find((x) => x.repo === sp.model && x.languages);
  const pair = [S.config.user_language, S.config.target_language].filter(Boolean).map(n);
  if (!m) return `${whisper} is used now${pair.length ? `: the best choice on this computer for ${pair.join(" and ")}` : ""}.`;
  const tiny = S.models.find((x) => x.repo.endsWith("/TinyASR")), small = pair.filter((l) => (sp.tiny || []).includes(l));
  const own = m === tiny ? small : pair.filter((l) => m.languages.includes(l));
  const beside = m === tiny ? [] : small, rest = pair.filter((l) => !own.includes(l) && !beside.includes(l));
  return `${modelName(sp.model)} writes down ${own.join(" and ") || "the languages it knows"}. ` +
    (beside.length ? `${modelName(tiny.repo)} writes down ${beside.join(" and ")}. ` : "") +
    (sp.tiny_hears ? `${modelName(tiny.repo)} also finds out which language is spoken.` :
      `${whisper} ${rest.length ? `writes down ${rest.join(" and ")}, and ` : ""}finds out which language is spoken.`);
}
const sharedGraphics = () => /igpu/i.test(S.hardware.devices.GPU || "");

function renderBadge() {
  const hw = S.hardware;
  $("hw").textContent = [
    `State ${hw.state}: ${hw.label}, model ${hw.whisper_model.split("/").pop()}`,
    `Devices: ${Object.entries(hw.devices).map(([k, v]) => `${k} (${v})`).join(", ")}`,
    `Audio: ${hw.audio || (hw.pipewire_ok ? hw.pipewire_server : "no microphone or speakers found")}`,
    ...hw.notes,
  ].join("\n");
}

// Transcript: a conversation. The speaker decides the side and the colour.
function sideOf(e) {
  if (S.live.mode === "listen") return "other";
  if (e.src === S.config.user_language) return "you";
  return e.src === targetCode() ? "other" : "third";
}
// Put text in as words that settle one after another (at most half a second for a long sentence).
function words(el, text, animate) {
  const parts = text.split(/(?<=\s)/);
  if (!animate || calm() || parts.length > 80) { el.textContent = text; return; }
  const step = Math.min(45, 500 / parts.length);
  el.replaceChildren(...parts.map((w, i) => {
    const s = document.createElement("span");
    s.className = "w";
    s.textContent = w;
    s.style.setProperty("--d", `${Math.round(i * step)}ms`);
    return s;
  }));
}
function para(cls, lang, text, animate) {
  const p = document.createElement("p");
  p.className = cls;
  if (lang) p.lang = lang;
  words(p, text, animate);
  return p;
}
function iconAct(icon, label, fn) {
  const b = document.createElement("button");
  b.type = "button";
  b.title = label;
  b.setAttribute("aria-label", label);
  b.append(svg(ICON[icon]));
  b.addEventListener("click", () => act(() => fn(b)));
  return b;
}
function bubble(e, animate) {
  const li = document.createElement("li");
  li.dataset.side = sideOf(e);
  if (e.id) li.dataset.id = e.id;
  const meta = document.createElement("div");
  meta.className = "meta";
  const w = document.createElement("span");
  w.className = "who";
  w.textContent = e.direction === "typed" ? "Typed" : { you: "You", other: S.live.mode === "listen" ? "Heard" : "Other person", third: "Another language" }[li.dataset.side];
  const pair = document.createElement("span");
  pair.textContent = e.src === e.tgt ? e.src_name : `${e.src_name} → ${e.tgt_name}`;
  meta.append(w, pair);
  li.append(meta, para("orig", e.src, e.original, animate));
  return li;
}
// The rest of a finished sentence: the translation (unless it is already there), time, buttons.
function finish(li, e, animate) {
  li.dataset.id = e.id;
  const meta = li.querySelector(".meta");
  const when = document.createElement("time");
  when.textContent = e.time.slice(0, 5);
  when.title = e.seconds ? `${e.time}, ready ${e.seconds.toFixed(1)} s after it was said` : e.time;
  meta.append(when);
  const same = !e.translated || e.translated === e.original;
  li.querySelector(".dots")?.remove();
  if (same) li.querySelector(".tr")?.remove();
  else if (li.querySelector(".tr")?.textContent !== e.translated) {
    li.querySelector(".tr")?.remove();
    li.append(para("tr", e.tgt, e.translated, animate));
  }
  for (const msg of e.warnings || []) li.append(para(/could not|failed|cannot|unavailable/i.test(msg) ? "error" : "note", "", msg));
  const acts = document.createElement("div");
  acts.className = "acts";
  const canSpeak = S.languages.find((l) => l.code === e.tgt)?.voice;
  if (!same && canSpeak) acts.append(iconAct("speak", "Say it again", () => api("/api/say-again", { id: e.id })));
  acts.append(iconAct("copy", "Copy this translation", async (b) => {
    await navigator.clipboard.writeText(e.translated || e.original);
    b.classList.add("done");
    setTimeout(() => b.classList.remove("done"), 1600);
  }));
  li.append(acts);
}
// "Redo" only makes sense right after a sentence, so only the newest one offers it.
function offerRedo(li, e) {
  document.querySelectorAll("#log .redo").forEach((b) => b.remove());
  if (!["incoming", "outgoing", "third"].includes(e.direction)) return;
  const other = e.direction === "outgoing" ? targetCode() : S.config.user_language;
  if (!other) return;
  const b = document.createElement("button");
  b.type = "button";
  b.className = "redo";
  b.textContent = `Wrong language? Redo as ${n(other)}`;
  b.addEventListener("click", () => act(async () => { await api("/api/redo", { id: e.id }); b.disabled = true; }));
  li.querySelector(".acts").append(b);
}
// New on top: the bubble rises in and the older ones move down to make room.
function addBubble(li) {
  const log = $("log"), old = [...log.children].slice(0, 8);
  log.prepend(li);
  log.scrollTop = 0;
  $("log-empty").hidden = true;
  if (calm()) return;
  const h = li.offsetHeight + 12;
  for (const o of old) o.animate([{ transform: `translateY(${-h}px)` }, { transform: "none" }], { duration: 240, easing: EASE });
  li.animate([{ opacity: 0, transform: "translateY(-8px) scale(0.98)" }, { opacity: 1, transform: "none" }], { duration: 240, easing: EASE });
}

// The sentence being worked on: what was heard appears first, then the translation, then the voice.
let pend = null;
function onHeard(ev) {
  dropPending();
  const info = { ...ev, original: ev.text };
  const li = bubble(info, true);
  const dots = document.createElement("span");
  dots.className = "dots";
  dots.setAttribute("aria-hidden", "true");
  dots.append(...[0, 1, 2].map(() => document.createElement("i")));
  if (ev.src !== ev.tgt) li.append(dots);
  pend = { info, li };
  speechLine.people(personOf(ev.src), personOf(ev.tgt));
  addBubble(li);
  renderToggle();
}
function onTranslated(ev) {
  if (!pend || pend.info.src === pend.info.tgt) return;
  pend.li.querySelector(".dots")?.remove();
  pend.li.append(para("tr", pend.info.tgt, ev.text, true));
}
function dropPending() {
  if (pend) pend.li.remove();
  pend = null;
}
function onEntry(e) {
  entries.push(e);
  let li;
  if (pend && pend.info.original === e.original) { li = pend.li; finish(li, e, true); }
  else { dropPending(); li = bubble(e, true); finish(li, e, true); addBubble(li); }
  pend = null;
  speakingIn = e.tgt_name;
  speechLine.people(personOf(e.src), personOf(e.tgt));
  offerRedo(li, e);
  renderCount();
}
function renderCount() {
  $("log-empty").hidden = entries.length > 0;
  $("count").textContent = entries.length ? String(entries.length) : "";
  $("clear-log").disabled = !entries.length;
}
function renderLog() {
  const log = $("log");
  log.replaceChildren(...entries.slice().reverse().map((e) => { const li = bubble(e); finish(li, e); return li; }));
  if (entries.length) offerRedo(log.firstChild, entries[entries.length - 1]);
  if (pend) log.prepend(pend.li);
  renderCount();
  log.scrollTop = 0;
}

function renderPhrases() {
  // Quick phrase buttons are off by default (Options > Quick phrases).
  const box = $("phrases");
  const phrases = S.config.quick_phrases.filter(Boolean);
  box.hidden = !S.config.show_quick_phrases || !phrases.length;
  box.replaceChildren(...phrases.map((p) => {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "small";
    b.textContent = p;
    b.addEventListener("click", () => act(() => api("/api/speak", { text: p })));
    return b;
  }));
  if (document.activeElement !== $("phrases-edit")) $("phrases-edit").value = S.config.quick_phrases.join("\n");
}

// The voices take a length (lower = faster); people expect a speed (higher = faster).
const isSpeed = (k) => k.endsWith("_speed");
function showSlider(k) {
  const v = Number($(k).value);
  $(`${k}-out`).textContent = isSpeed(k) ? `${v.toFixed(2)}x` : `${Math.round(v * 100)} %`;
}
function renderSettings() {
  const c = S.config;
  for (const k of SLIDERS) {
    $(k).value = isSpeed(k) ? 1 / c[k] : c[k];
    showSlider(k);
  }
  document.querySelectorAll('input[name="gender"]').forEach((r) => { r.checked = r.value === c.voice_gender; });
  $("restart").hidden = !S.restart_required;
  $("keep_recordings").checked = !!c.keep_recordings;
  $("rest_after_minutes").value = String(c.rest_after_minutes ?? 5);
  $("phone_access").checked = !!c.phone_access;
  renderCallDevices();
  renderGroups();
  $("speak_aloud").checked = !!c.speak_aloud;
  $("show_quick_phrases").checked = !!c.show_quick_phrases;
  const tm = $("translation_model");
  tm.value = c.translation_model || "600M";
  tm.disabled = !!(S.speech && S.speech.switching) || S.engine.status !== "ready";
  const te = S.estimates ? S.estimates.translation : {};
  const TM = { "600M": "Standard, fastest (NLLB-200 600M)", "1.3B": "Better, slower (NLLB-200 1.3B)" };
  if (S.estimates && Object.keys(te).join() !== [...tm.options].map((o) => o.value).join()) {
    tm.replaceChildren(...Object.keys(te).map((k) => new Option(k, k)));
    tm.value = c.translation_model in te ? c.translation_model : "600M";
  }
  for (const o of tm.options) {
    const e = te[o.value];
    o.textContent = `${TM[o.value] || `${o.value.split("/").pop()} (added by you)`}${o.value === S.best_translation ? ", suggested" : ""}${e && !e.downloaded ? `, ${gb(e.mb * 2 ** 20)} download` : ""}`;
  }
  const cur = te[tm.value];
  $("tm-hint").textContent = cur ? `Uses about ${cur.gb} GB of memory, on the processor. ` +
    ({ "600M": "The larger model translates better, but takes about twice as long.",
      "1.3B": "Translates better than the standard model, but takes about twice as long.",
    }[tm.value] || "") : "";
  renderDevices();
  $("theme").value = localStorage.getItem("theme") || "auto";
  renderSpeedTests();
}

// ---- in person, call or subtitles --------------------------------------------------------
let pendingCall = false;  // "Call" was chosen, but its two sound devices are not set yet
const callReady = (c) => !!(c.call_their_device && c.call_send_device);
function renderModes() {
  $("modes").hidden = REMOTE;  // these use the computer's own sound devices
  const c = S.config;
  if (c.call_mode || c.listen_mode) pendingCall = false;
  const mode = pendingCall || c.call_mode ? "call" : c.listen_mode ? "listen" : "local";
  document.querySelectorAll('input[name="mode"]').forEach((r) => { r.checked = r.value === mode; });
  $("modes").style.setProperty("--mode", ["local", "call", "listen"].indexOf(mode));
  $("call-block").hidden = REMOTE || mode !== "call";
  $("listen-block").hidden = REMOTE || mode !== "listen";
  if (mode !== "local" && !audioDevices) act(loadAudioDevices);
}
async function chooseMode(mode) {
  pendingCall = mode === "call" && !callReady(S.config);
  if (pendingCall) {
    if (S.config.listen_mode) await setConfig({ listen_mode: false });
    $("call-devices-box").open = true;
    renderModes();
    renderCallDevices();
    renderToggle();
    return;
  }
  await setConfig(mode === "call" ? { call_mode: true } : mode === "listen" ? { listen_mode: true } : { call_mode: false, listen_mode: false });
  renderToggle();
}
// A call device was chosen; the call mode switches on by itself once both ends are known.
function setCallDevices(patch) {
  if (pendingCall && callReady({ ...S.config, ...patch })) {
    patch.call_mode = true;
    $("call-devices-box").open = false;
  }
  return setConfig(patch);
}

// Options: each closed group shows its current value.
function renderGroups() {
  const c = S.config, m = S.models.find((x) => x.repo === (S.speech && S.speech.model));
  $("now-sound").textContent = c.speak_aloud ? "Speaks aloud" : "Text only";
  const beside = m && (S.speech.tiny || []).length && !m.repo.endsWith("/TinyASR") ? " and TinyASR" : "";
  $("now-models").textContent = m ? `${S.speech.auto ? "Automatic: " : ""}${modelName(m.repo)}${beside}` : "";
  $("now-phone").textContent = S.phone_connected ? "Connected" : c.phone_access ? "Allowed" : "Off";
  $("now-typing").textContent = c.show_quick_phrases ? "Shown" : "Hidden";
  $("now-app").textContent = c.rest_after_minutes ? `Sleeps after ${c.rest_after_minutes} min` : "Never sleeps";
}

// ---- models added by link --------------------------------------------------------------
let customFound = null;
function customSay(text, addable) {
  $("custom-result").textContent = text;
  $("custom-add").hidden = !addable;
}
async function checkCustom() {
  const link = $("custom-link").value.trim();
  if (!link) return customSay("Paste a link first.", false);
  $("custom-check").disabled = true;
  customSay("Checking", false);
  try {
    const m = customFound = await api("/api/custom-model/check", { link });
    customSay(`${m.repo}: ${m.use.toLowerCase()}, ${gb(m.mb * 2 ** 20)} download, licence ${m.licence}. ` +
      "The app can run it. How good it is depends on the model: try the speed test and a few sentences.", true);
  } catch (e) {
    customFound = null;
    customSay(e.message, false);
  } finally { $("custom-check").disabled = false; }
}
async function addCustom() {
  $("custom-add").hidden = true;
  await api("/api/custom-model/add", { link: customFound.repo });
  customSay("Downloading. You can keep using the translator.", false);
}
function onCustom(ev) {
  customSay(ev.error || `Added. Choose it above, under ${ev.use}. To remove it, delete it in the Storage tab.`, false);
  if (ev.added) $("custom-link").value = "";
}

// ---- speed test ------------------------------------------------------------------------
const speedProgress = {};
function renderSpeedTests() {
  for (const card of document.querySelectorAll(".speed-card")) {
    const p = card.dataset.profile;
    const plan = S.estimates && S.estimates.speed_tests[p];
    if (!plan) continue;
    const graphics = plan.estimate_graphics_gb ? `, of which ${plan.estimate_graphics_gb} GB on the graphics` +
      (sharedGraphics() ? " (shared with main memory here)" : "") : "";
    card.querySelector(".est").textContent = `${plan.speech} on the ${plan.speech_device}, ${plan.translation} on the CPU. ` +
      `Estimated memory: about ${plan.estimate_gb} GB${graphics}.` +
      (plan.missing.length ? ` Needs a download first: ${plan.missing.map((m) => `${m.mb} MB`).join(" and ")}.` : "");
    const btn = card.querySelector("button");
    btn.disabled = !!speedProgress[p] || plan.missing.length > 0 || S.live.listening;
    const box = card.querySelector(".result");
    // A saved result counts only for the models the card names now.
    const saved = S.speed_results && S.speed_results[p];
    const r = saved && saved.speech === plan.speech && saved.translation === plan.translation ? saved : null;
    if (speedProgress[p]) {
      box.innerHTML = "";
      const msg = document.createElement("p");
      msg.className = "when";
      msg.textContent = speedProgress[p];
      box.append(msg);
    } else if (r) {
      const rows = [
        ["Speech recognition", `${r.speech_s.toFixed(2)} s`],
        ["Translation", `${r.translation_s.toFixed(2)} s`],
        ["Voice", `${r.voice_s.toFixed(2)} s`],
        ["Per sentence", `${r.total_s.toFixed(2)} s`, true],
        [r.shared_graphics ? "Memory (RAM and graphics)" : "Memory used", r.memory_gb == null ? "not measured" : `${r.memory_gb.toFixed(1)} GB`, true],
      ];
      if (r.graphics_gb != null && r.speech_device === "GPU" && !r.shared_graphics) rows.push(["Graphics card memory", `${r.graphics_gb.toFixed(1)} GB`, true]);
      const dl = document.createElement("dl");
      for (const [k, v, big] of rows) {
        const dt = document.createElement("dt");
        dt.textContent = k;
        const dd = document.createElement("dd");
        dd.textContent = v;
        if (big) dd.className = "big";
        dl.append(dt, dd);
      }
      const when = document.createElement("p");
      when.className = "when";
      when.textContent = `Measured at ${r.time} on a ${r.sentence_s} s spoken sentence.` +
        (r.shared_graphics ? " This computer's graphics share the main memory, so one number covers both." : "");
      box.replaceChildren(dl, when);
    } else {
      box.replaceChildren();
    }
  }
}

// ---- language picker (search by typing) ------------------------------------------------
let pickerFor = null;
function openPicker(which) {
  pickerFor = which;
  $("picker-title").textContent = which === "user" ? "Your language" : "The other person's language";
  $("picker-q").value = "";
  renderPicker();
  $("picker").showModal();
  if (!matchMedia("(pointer: coarse)").matches) $("picker-q").focus();  // phones: no keyboard until asked
}
function pickerItems() {
  const canSpeak = (l) => l.whisper && l.translate;
  const items = orderedLanguages(pickerFor === "user" ? canSpeak : (l) => l.translate)
    .map((l) => ({ code: l.code, name: l.name, note: l.voice ? "" : "text only" }));
  if (pickerFor === "target") items.unshift({ code: "", name: "Auto", note: "detects the other language" });
  return items;
}
function renderPicker() {
  const q = $("picker-q").value.trim().toLowerCase();
  const current = pickerFor === "user" ? S.config.user_language : (S.config.target_language || "");
  const items = pickerItems().filter((it) => !q || it.name.toLowerCase().includes(q) || it.code === q);
  const list = $("picker-list");
  if (!items.length) {
    const li = document.createElement("li");
    li.className = "empty-row";
    li.textContent = "No language matches.";
    list.replaceChildren(li);
    return;
  }
  list.replaceChildren(...items.map((it) => {
    const li = document.createElement("li");
    const b = document.createElement("button");
    b.type = "button";
    b.dataset.code = it.code;
    b.setAttribute("aria-current", String(it.code === current));
    const name = document.createElement("span");
    name.textContent = it.name;
    b.append(name);
    if (it.note && it.code !== current) {
      const s = document.createElement("small");
      s.textContent = it.note;
      b.append(s);
    }
    b.addEventListener("click", () => choose(it.code));
    li.append(b);
    return li;
  }));
}
function choose(code) {
  $("picker").close();
  if (pickerFor === "user") setConfig({ user_language: code });
  else setConfig({ target_language: code || null });
}

function fillSetupSelects() {
  const opts = (filter, withAuto) => {
    const list = orderedLanguages(filter).map((l) => {
      const o = document.createElement("option");
      o.value = l.code;
      o.textContent = l.voice ? l.name : `${l.name} (text only)`;
      return o;
    });
    if (withAuto) {
      const a = document.createElement("option");
      a.value = "";
      a.textContent = "Auto";
      list.unshift(a);
    }
    return list;
  };
  $("setup-lang").replaceChildren(...opts((l) => l.whisper && l.translate, false));
  $("setup-target").replaceChildren(...opts((l) => l.translate, true));
}

function renderMenuBar() {
  $("menu-pair").textContent = `${userName()} ⇄ ${targetName()}`;
  const ov = S.config.direction_override;
  $("menu-mode").textContent = ov ? `${n(ov.split(">")[0])} → ${n(ov.split(">")[1])}` : "Automatic";
}

function setupCompact() {
  // Phones (opened from another device, or a narrow screen): the languages fold into a bar.
  const compact = REMOTE || window.matchMedia("(max-width: 700px)").matches;
  document.body.classList.toggle("compact", compact);
  if (compact) $("menu").open = false;
}

function renderWho() {
  renderMenuBar();
  // Automatic, or a fixed direction for speech and typing. The extra language (English by
  // default) is offered both ways, because either person may switch to it.
  const a = S.config.user_language, b = targetCode(), x = S.config.third_language || "en";
  const opts = [["", "Automatic"]];
  if (b) {
    opts.push([`${a}>${b}`, `${n(a)} → ${n(b)}`], [`${b}>${a}`, `${n(b)} → ${n(a)}`]);
    if (x !== a && x !== b) opts.push([`${x}>${a}`, `${n(x)} → ${n(a)}`], [`${x}>${b}`, `${n(x)} → ${n(b)}`]);
  }
  $("who").replaceChildren(...opts.map(([v, label]) => {
    const o = document.createElement("option");
    o.value = v;
    o.textContent = label;
    return o;
  }));
  $("who").value = S.config.direction_override || "";
}

const TABS = ["translate", "voices", "storage", "options"];
function showTab(name) {
  for (const id of TABS) {
    $(`tab-${id}`).hidden = id !== name;
    $(`tabbtn-${id}`).setAttribute("aria-selected", String(id === name));
  }
  document.querySelector(".tabs").style.setProperty("--tab", TABS.indexOf(name));
  if (name === "voices") act(loadVoices);
  if (name === "storage") act(loadStorage);
  if (name === "options") { act(loadPhone); act(loadAutostart); }
  window.scrollTo({ top: 0 });
}

function renderAll() {
  renderModes();  // first: the button's text depends on it
  renderWho();
  renderLabels();
  renderToggle();
  renderBadge();
  renderPhrases();
  renderSettings();
}

// ---- storage ---------------------------------------------------------------------------
const GROUPS = [
  ["speech", "Speech models", "var(--c1)"],
  ["translation", "Translation models", "var(--c2)"],
  ["voices", "Voices", "var(--c3)"],
  ["cache", "Cache and recordings", "var(--c4)"],
  ["app", "Application", "var(--c5)"],
];
async function loadStorage() {
  const r = await api("/api/storage");
  $("storage-total").innerHTML = "";
  const strong = document.createElement("strong");
  strong.textContent = gb(r.total);
  $("storage-total").append(strong, ` used by the translator. ${gb(r.disk_free)} free on this disk.`);
  const totals = GROUPS.map(([g, label, colour]) => ({
    g, label, colour, bytes: r.items.filter((i) => (i.group === "other" ? "speech" : i.group) === g).reduce((s, i) => s + i.bytes, 0),
  })).filter((t) => t.bytes > 0);
  const bar = $("storage-bar");
  bar.setAttribute("aria-label", totals.map((t) => `${t.label} ${gb(t.bytes)}`).join(", "));
  bar.replaceChildren(...totals.map((t) => {
    const s = document.createElement("span");
    s.style.flex = `${t.bytes} 1 0`;
    s.style.background = t.colour;
    const pct = Math.round((t.bytes / r.total) * 100);
    s.addEventListener("pointermove", (e) => showTip(e, `${t.label}: ${gb(t.bytes)} (${pct} %)`));
    s.addEventListener("pointerleave", hideTip);
    return s;
  }));
  $("storage-legend").replaceChildren(...totals.map((t) => {
    const li = document.createElement("li");
    const i = document.createElement("i");
    i.style.background = t.colour;
    const b = document.createElement("b");
    b.textContent = gb(t.bytes);
    li.append(i, `${t.label} `, b);
    return li;
  }));
  const colour = Object.fromEntries(GROUPS.map(([g, , c]) => [g, c]));
  const order = Object.fromEntries(GROUPS.map(([g], k) => [g, k]));
  const items = r.items.slice().sort((x, y) => (order[x.group] ?? 0) - (order[y.group] ?? 0) || y.bytes - x.bytes);
  $("storage-items").replaceChildren(...items.map((it) => {
    const tr = document.createElement("tr");
    const name = document.createElement("td");
    const sw = document.createElement("span");
    sw.className = "sw";
    sw.style.background = colour[it.group] || colour.speech;
    name.append(sw, it.label);
    if (it.locked || it.note) {
      const why = document.createElement("span");
      why.className = "why";
      why.textContent = it.locked ? `In use: ${it.locked}` : it.note;
      if (it.locked && /voices tab|part of the app/i.test(it.locked)) why.textContent = it.locked[0].toUpperCase() + it.locked.slice(1);
      name.append(why);
    }
    const size = document.createElement("td");
    size.className = "num";
    size.textContent = gb(it.bytes);
    const actn = document.createElement("td");
    if (!it.locked && it.bytes > 0) {
      const del = document.createElement("button");
      del.type = "button";
      del.className = "small";
      del.textContent = "Delete";
      del.setAttribute("aria-label", `Delete ${it.label}`);
      del.addEventListener("click", () => act(async () => {
        const after = it.id === "cache" ? "It is rebuilt when needed; the next start takes up to a minute longer."
          : it.id === "recordings" ? "This cannot be undone."
          : "It downloads again if you select it later.";
        if (!confirm(`Delete ${it.label} (${gb(it.bytes)}) from this computer? ${after}`)) return;
        const res = await api("/api/storage/delete", { id: it.id });
        toast(`Deleted. ${gb(res.freed)} freed.`);
        await loadStorage();
      }));
      actn.append(del);
    }
    tr.append(name, size, actn);
    return tr;
  }));
}
function showTip(e, text) {
  const t = $("tip");
  t.textContent = text;
  t.hidden = false;
  const x = Math.min(e.clientX + 12, window.innerWidth - t.offsetWidth - 8);
  t.style.left = `${x}px`;
  t.style.top = `${e.clientY - 36}px`;
}
function hideTip() { $("tip").hidden = true; }

// ---- voices -----------------------------------------------------------------------------
async function loadVoices() {
  const rows = await api(`/api/voices?q=${encodeURIComponent($("voice-q").value)}`);
  const ul = $("voices");
  ul.replaceChildren(...rows.map((r) => {
    const li = document.createElement("li");
    const name = document.createElement("span");
    name.className = "name";
    name.append(r.name, " ");
    const small = document.createElement("small");
    small.textContent = r.locale + (r.preferred_gender_available ? "" : ` (no ${S.config.voice_gender} voice)`);
    name.append(small);
    const groups = document.createElement("span");
    groups.className = "vgroups";
    li.append(name, groups);
    for (const v of r.voices) {
      const group = document.createElement("span");
      group.className = "vgroup";
      groups.append(group);
      const label = v.gender === "unknown" ? "voice" : v.gender;
      const unsure = ["voice_name", "guess", "dataset"].includes(v.gender_source) ? " (gender not confirmed)" : "";
      if (v.downloaded) {
        const have = document.createElement("span");
        have.className = "have";
        have.textContent = `${label} ready`;
        have.title = v.voice + unsure;
        const prev = button("Preview", () => api("/api/voices/preview", { locale: r.locale, gender: v.gender }));
        prev.setAttribute("aria-label", `Preview ${r.name} ${label} voice`);
        const del = button("Delete", async () => { await api("/api/voices/delete", { locale: r.locale, gender: v.gender }); loadVoices(); });
        del.setAttribute("aria-label", `Delete ${r.name} ${label} voice`);
        group.append(have, prev, del);
      } else {
        const dl = button(`Download ${label}`, () => api("/api/voices/download", { locale: r.locale, gender: v.gender }));
        dl.title = v.voice + unsure;
        group.append(dl);
      }
    }
    return li;
  }));
}
function button(text, fn) {
  const b = document.createElement("button");
  b.type = "button";
  b.textContent = text;
  b.addEventListener("click", () => act(fn));
  return b;
}

// ---- downloads ---------------------------------------------------------------------------
let dlTimer = 0;
function onDownload(ev) {
  clearTimeout(dlTimer);
  const mb = (b) => Math.round(b / 1048576).toLocaleString();
  $("dl").hidden = false;
  $("dl-bar").max = ev.total || 1;
  $("dl-bar").value = ev.total ? Math.min(ev.done, ev.total) : 0;
  if (!ev.total) $("dl-bar").removeAttribute("value");  // size unknown: moving bar
  const pct = ev.total ? ` (${Math.min(100, Math.round((100 * ev.done) / ev.total))} %)` : "";
  $("dl-text").textContent = ev.finished
    ? `${ev.label.replace("Downloading", ev.ok === false ? "Failed:" : "Downloaded")}`
    : `${ev.label}: ${mb(ev.done)} of ${ev.total ? mb(ev.total) : "?"} MB${pct}`;
  if (ev.finished) dlTimer = setTimeout(() => { $("dl").hidden = true; }, 2500);
}

// ---- where each step runs ----------------------------------------------------------------
function renderDevices() {
  const c = S.config, hw = S.hardware;
  const busy = !!(S.speech && S.speech.switching) || S.engine.status !== "ready";
  const opt = (value, text) => { const o = document.createElement("option"); o.value = value; o.textContent = text; return o; };
  const cd = $("compute_device");
  const suggested = (S.speech_devices || []).find((d) => d.id === (hw.gpus && hw.gpus.length && "GPU" in hw.devices ? "GPU" : hw.device));
  cd.replaceChildren(opt("AUTO", `Automatic (suggested: ${suggested ? suggested.label : hw.device})`),
    ...(S.speech_devices || []).map((d) => opt(d.id, d.label)));
  cd.value = c.compute_device || "AUTO";
  cd.disabled = busy;
  const now = S.speech && S.speech.device;
  // Nano, Parakeet and TinyASR always use the processor; this choice is then only for the Whisper beside them.
  const own = (S.models || []).find((m) => S.speech && m.repo === S.speech.model && (m.languages || []).length && m.device === "CPU");
  $("device-hint").textContent = own ? `${modelName(own.repo)} always runs on the processor. This choice is for Whisper, which works beside it.` :
    (now ? `Now running on the ${now}. ` : "") +
    ("GPU" in hw.devices ? "The graphics card is the fastest choice for speech recognition." :
      "No usable graphics card was found, so speech recognition uses the processor.");
  const td = $("translation_device");
  const tdevs = S.translation_devices || ["CPU"];
  td.replaceChildren(...tdevs.map((d) => opt(d, d === "CUDA" ? "NVIDIA graphics card (CUDA)" : "CPU")));
  td.value = tdevs.includes(c.translation_device) ? c.translation_device : "CPU";
  td.disabled = busy || tdevs.length < 2;
  $("tdev-hint").textContent = tdevs.length < 2
    ? "The translation engine can use only NVIDIA graphics cards, so it runs on the processor here. It is quick there."
    : "The graphics card is a little faster; the processor leaves the card free for speech recognition.";
}

// ---- phone setup -------------------------------------------------------------------------
// Call Mode: the sound devices come from the app (names; empty = the system default).
let audioDevices = null;
async function loadAudioDevices() {
  audioDevices = await (await fetch("/api/audio-devices")).json();
  renderCallDevices();
}
function renderCallDevices() {
  if (!audioDevices) return;
  for (const k of CALL_DEVICES) {
    const sel = $(k), list = audioDevices[sel.dataset.kind] || [];
    const def = sel.dataset.kind === "inputs" ? audioDevices.default_input : audioDevices.default_output;
    const cur = S.config[k] || "";
    sel.replaceChildren();
    const o0 = document.createElement("option");
    // Their voice and the virtual microphone have no sensible default: the system microphone
    // would be translated twice, and the system speakers are not the call.
    const needsChoice = k === "call_their_device" || k === "call_send_device";
    o0.value = ""; o0.textContent = needsChoice ? "Choose a device" : `System default${def ? ` (${def})` : ""}`;
    sel.append(o0);
    for (const name of list) {
      const o = document.createElement("option");
      o.value = o.textContent = name;
      sel.append(o);
    }
    if (cur && !list.includes(cur)) {  // saved device not plugged in: keep it visible
      const o = document.createElement("option");
      o.value = cur; o.textContent = `${cur} (not found)`;
      sel.append(o);
    }
    sel.value = cur;
  }
  // Suggest the virtual microphone and loopback this computer already has (VB-CABLE, Steam, ...).
  const sug = audioDevices.suggested || {};
  const todo = (sug.send && sug.send !== S.config.call_send_device) || (sug.their && sug.their !== S.config.call_their_device);
  $("call-suggest").hidden = !todo;
  if (todo) {
    const parts = [];
    if (sug.send) parts.push(`Send to the call: "${sug.send}". In the call app, choose the microphone "${sug.call_app_mic}".`);
    if (sug.their) parts.push(`Their voice: "${sug.their}" (records what this computer plays).`);
    $("call-suggest-text").textContent = `Found on this computer. ${parts.join(" ")}`;
  }
  // Listen only: the default microphone, or any input; loopbacks are this computer's own sound.
  const ls = $("listen_device"), lcur = S.config.listen_device || "";
  ls.replaceChildren();
  const l0 = document.createElement("option");
  l0.value = ""; l0.textContent = `Microphone (system default${audioDevices.default_input ? `: ${audioDevices.default_input}` : ""})`;
  ls.append(l0);
  for (const name of audioDevices.inputs || []) {
    const o = document.createElement("option");
    o.value = name;
    o.textContent = /loop|stereo mix|what u hear|monitor of/i.test(name) ? `${name} - this computer's sound` : name;
    ls.append(o);
  }
  ls.value = (audioDevices.inputs || []).includes(lcur) ? lcur : "";

  const c = S.config, note = $("call-note");
  const msg = !audioDevices.ok ? `No sound devices found: ${audioDevices.error}`
    : !c.call_their_device && !c.call_send_device ? "Choose \"Their voice\" and \"Send to the call\" to finish."
    : !c.call_send_device ? "Choose \"Send to the call\": without it the other person hears nothing."
    : !c.call_their_device ? "Choose \"Their voice\": without it their speech is not translated."
    : !targetCode() ? "Choose the other person's language at the top." : "";
  note.textContent = msg;
  note.hidden = !msg;
}

// Start with the computer: the setting lives in Windows (or the Linux autostart folder), not in
// the config file, so the page always asks the app what is really set.
async function loadAutostart() {
  const r = await (await fetch("/api/autostart")).json();
  renderAutostart(r);
}
function renderAutostart(r) {
  $("autostart-block").hidden = !r.supported || REMOTE;
  $("autostart").checked = r.enabled;
  $("autostart-label").textContent = r.windows ? "Start with Windows, in the background" : "Start when I sign in, in the background";
  $("autostart-where").textContent = r.windows ? "Task Manager lists it under Startup apps." : "";
}

async function loadPhone() {
  const st = await api("/api/phone/status");
  const ok = { installed: st.installed && st.running, running: st.phone_seen, https: st.https, enabled: st.enabled,
               helper: st.helper_running };
  document.querySelectorAll("#phone-steps li").forEach((li) => { li.dataset.ok = String(!!ok[li.dataset.step]); });
  $("phone-url").textContent = st.url || "(appears here once Tailscale is installed and logged in)";
  $("phone-copy").disabled = !st.url;
  let help = "";
  if (!st.installed) help = "Tailscale is not installed on this computer yet.";
  else if (!st.running) help = "Tailscale is installed but not connected. Open it and log in.";
  else if (!st.phone_seen) help = "No phone found on your Tailscale network yet (step 2).";
  else if (!st.https) help = "HTTPS certificates are off for your tailnet (step 3).";
  else if (!st.enabled) help = "Everything is ready: tick the switch in step 4.";
  else if (!st.helper_running) help = st.helper_error
    ? `The phone connection could not start. Tailscale said: ${st.helper_error}`
    : "The phone address is not running. Untick and tick the switch in step 4 to start it again.";
  else help = `Ready. On the phone, open ${st.url} (port ${st.port}). The first visit can take about 10 seconds.`;
  $("phone-help").textContent = help;
}

// ---- setup wizard -----------------------------------------------------------------------
function openSetup() {
  const hw = S.hardware;
  const audio = hw.audio ? `Audio: ${hw.audio}.` : "No microphone or speakers found: use a phone or typing.";
  $("setup-hw").textContent = [...(hw.recommendations || []), audio].join(" ");
  $("setup-fixes").replaceChildren(...hw.fixes.map((f) => {
    const li = document.createElement("li");
    const code = document.createElement("code");
    code.textContent = f;
    li.append(code);
    return li;
  }));
  $("setup-lang").value = S.config.user_language || "en";
  $("setup-target").value = S.config.target_language || "";
  $("setup").showModal();
}

// ---- events -----------------------------------------------------------------------------
let offline = false;
function connect() {
  let beat = 0;
  const ws = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws`);
  ws.onopen = () => {
    beat = setInterval(() => { if (ws.readyState === 1) ws.send("ping"); }, 20000);
    if (offline) { offline = false; $("status").textContent = ""; act(refresh); }  // catch up on what was missed
  };
  ws.onmessage = (m) => {
    const ev = JSON.parse(m.data);
    switch (ev.type) {
      case "state": S.live.state = ev.state;
        if (ev.state === "processing") speakingIn = "";
        if (ev.state === "listening" || ev.state === "idle") dropPending();
        renderToggle(); break;
      case "mode": S.live.mode = ev.mode; S.live.listening = ev.listening; renderToggle(); break;
      case "level": onLevel(ev); break;
      case "heard": onHeard(ev); break;
      case "translated": onTranslated(ev); break;
      case "speaking": speechLine.speak(ev.env, ev.seconds, speechLine.to); break;
      case "entry": onEntry(ev); break;
      case "cleared": entries = []; pend = null; renderLog(); break;
      case "auto_target": S.auto_target = ev.code; renderLabels(); renderToggle(); renderPhrases(); renderWho(); break;
      case "ignored": $("status").textContent = ev.message; setTimeout(() => { $("status").textContent = ""; }, 4000); break;
      case "progress": S.engine.message = ev.message; renderToggle(); break;
      case "engine": if (ev.status) { S.engine.status = ev.status; S.engine.message = ev.message || ""; renderToggle(); }
        refresh(); break;
      case "config": S.config = ev.config; S.restart_required = ev.restart_required; renderAll(); break;
      case "voices": loadVoices(); break;
      case "speech": refresh(); break;
      case "speedtest": onSpeedTest(ev); break;
      case "custom-model": onCustom(ev); break;
      case "download": onDownload(ev); break;
      case "phone": S.phone_connected = ev.connected; renderLights();
        if (!ev.connected && !phone) toast("The phone disconnected. Listening has stopped."); break;
      case "panic": S.live.listening = false; renderToggle(); if (phone) stopPhone();
        toast("Stopped. The microphone is off. Tap the big button to start again."); break;
      case "error": toast(ev.message); break;
    }
  };
  ws.onclose = () => {
    clearInterval(beat);
    if (quitting) return;
    offline = true;
    $("status").textContent = "The connection to the translator was lost. Trying again.";
    setTimeout(connect, 1500);
  };
}

let runningTest = null;
function onSpeedTest(ev) {
  if (ev.progress && runningTest) speedProgress[runningTest] = ev.progress;
  if (ev.result) { delete speedProgress[ev.result.profile]; S.speed_results[ev.result.profile] = ev.result; runningTest = null; }
  if (ev.error) { if (runningTest) delete speedProgress[runningTest]; runningTest = null; toast(ev.error); }
  renderSpeedTests();
}

async function refresh() {
  S = await api("/api/state");
  langName = Object.fromEntries(S.languages.map((l) => [l.code, l.name]));
  entries = await api("/api/transcript");
  renderAll();
  renderLog();
}

async function setConfig(patch) {
  await act(() => api("/api/config", patch));
}

// ---- phone mode -------------------------------------------------------------------------
// The phone's microphone goes to the computer (16 kHz int16 over /ws/phone) and the translated
// speech comes back and plays here. The browser only allows the microphone on HTTPS.
let phone = null;

function downsample(x, ratio) {
  const len = Math.floor(x.length / ratio);
  const out = new Int16Array(len);
  for (let i = 0; i < len; i++) {
    const a = Math.floor(i * ratio), b = Math.min(x.length, Math.floor((i + 1) * ratio));
    let s = 0;
    for (let j = a; j < b; j++) s += x[j];
    out[i] = Math.max(-32768, Math.min(32767, Math.round((s / Math.max(1, b - a)) * 32767)));
  }
  return out;
}

async function startPhone() {
  if (phone) return;
  if (!window.isSecureContext || !navigator.mediaDevices) {
    const url = S.phone_url && S.phone_url.startsWith("https") ? S.phone_url : "the https address shown in Options";
    toast(`The phone microphone only works on the secure address: ${url}`);
    return;
  }
  if (navigator.audioSession) { try { navigator.audioSession.type = "play-and-record"; } catch (_) { /* older Safari */ } }
  const ctx = new (window.AudioContext || window.webkitAudioContext)();
  await ctx.resume();  // must happen inside the tap, or iPhone keeps audio silent
  const wanted = { echoCancellation: true, noiseSuppression: true, autoGainControl: true, channelCount: 1 };
  let stream;
  try {
    try {
      stream = await navigator.mediaDevices.getUserMedia({ audio: wanted });
    } catch (err) {
      if (err.name !== "OverconstrainedError") throw err;
      stream = await navigator.mediaDevices.getUserMedia({ audio: true });  // device lacks an option
    }
  } catch (err) {
    ctx.close();
    // Name the real reason: "not allowed" and "busy" need different fixes.
    const why = {
      NotAllowedError: "The browser did not allow the microphone. Tap again and choose Allow. To stop being asked on iPhone: " +
        "tap the page menu left of the address, then Website Settings > Microphone > Allow.",
      NotReadableError: "The microphone is busy. Close other tabs with this page (or apps using the microphone), then tap again.",
      AbortError: "The microphone is busy. Close other tabs with this page (or apps using the microphone), then tap again.",
      NotFoundError: "No microphone was found on this device.",
    }[err.name];
    throw new Error(why || `The microphone could not start (${err.name}: ${err.message}).`);
  }
  const src = ctx.createMediaStreamSource(stream);
  const proc = ctx.createScriptProcessor(4096, 1, 1);
  const silent = ctx.createGain();
  silent.gain.value = 0;
  src.connect(proc); proc.connect(silent); silent.connect(ctx.destination);
  const ws = new WebSocket(`wss://${location.host}/ws/phone`);
  ws.binaryType = "arraybuffer";
  const p = { ctx, stream, proc, ws, micOn: false, playing: 0, sources: {}, wake: null };
  proc.onaudioprocess = (e) => {
    if (!p.micOn || p.playing || ws.readyState !== 1) return;  // half-duplex: never send while speaking
    ws.send(downsample(e.inputBuffer.getChannelData(0), ctx.sampleRate / 16000).buffer);
  };
  ws.onmessage = async (m) => {
    const ev = JSON.parse(m.data);
    if (ev.type === "mic") p.micOn = ev.on;
    else if (ev.type === "stop") { const s = p.sources[ev.id]; if (s) s.stop(); }
    else if (ev.type === "play") {
      p.playing++;
      try {
        const bytes = Uint8Array.from(atob(ev.wav), (c) => c.charCodeAt(0));
        const buf = await ctx.decodeAudioData(bytes.buffer);
        const s = ctx.createBufferSource();
        s.buffer = buf;
        s.connect(ctx.destination);
        p.sources[ev.id] = s;
        s.onended = () => {
          p.playing = Math.max(0, p.playing - 1);
          delete p.sources[ev.id];
          if (ws.readyState === 1) ws.send(JSON.stringify({ type: "played", id: ev.id }));
        };
        s.start();
      } catch (err) {
        p.playing = Math.max(0, p.playing - 1);
        ws.send(JSON.stringify({ type: "played", id: ev.id }));
        toast(`Could not play the translation: ${err.message}`);
      }
    }
  };
  ws.onclose = () => { if (phone === p) stopPhone("The connection to the computer was lost."); };
  try { p.wake = await navigator.wakeLock.request("screen"); } catch (_) { /* keep-awake not supported */ }
  phone = p;
}

function stopPhone(message) {
  const p = phone;
  phone = null;
  if (p) {
    try { p.ws.close(); } catch (_) { /* already closed */ }
    p.stream.getTracks().forEach((tr) => tr.stop());
    p.proc.disconnect();
    p.ctx.close();
    if (p.wake) p.wake.release().catch(() => {});
  }
  if (message) toast(message);
}

function renderPhoneNote() {
  const note = $("phone-note");
  const insecure = REMOTE && !window.isSecureContext && S && S.phone_url && S.phone_url.startsWith("https");
  note.hidden = !insecure;
  note.textContent = insecure ? `For the phone microphone, open ${S.phone_url}` : "";
}

// The phone's status bar takes the page colour.
function themeColour() {
  document.querySelector('meta[name="theme-color"]').content = getComputedStyle(document.body).backgroundColor;
}
matchMedia("(prefers-color-scheme: dark)").addEventListener("change", themeColour);

// ---- wiring -----------------------------------------------------------------------------
async function init() {
  S = await api("/api/state");
  langName = Object.fromEntries(S.languages.map((l) => [l.code, l.name]));
  fillSetupSelects();
  setupCompact();
  themeColour();
  await refresh();
  connect();
  renderPhoneNote();
  if (!S.config.wizard_done) openSetup();

  $("toggle").addEventListener("click", () => act(async () => {
    // A phone uses its own microphone and speaker: the browser asks for the microphone on the
    // first tap. Switching off releases the microphone again.
    let on = !S.live.listening || S.engine.status === "resting";
    if (REMOTE && on && !phone) {
      await startPhone();
      if (!phone) return;  // microphone refused or not on HTTPS: the toast says why
    }
    if (pendingCall && on) {
      $("call-devices-box").open = true;
      $(S.config.call_their_device ? "call_send_device" : "call_their_device").focus();
      return;
    }
    const r = await api("/api/toggle", { on });
    S.live.listening = r.listening;
    if (REMOTE && !r.listening && phone) stopPhone();
    renderToggle();
  }));
  $("panic").addEventListener("click", () => act(() => api("/api/panic", {})));
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && !$("setup").open && !$("picker").open) { e.preventDefault(); act(() => api("/api/panic", {})); }
  });
  $("announce-a").addEventListener("click", () => act(() => api("/api/announce", { lang: S.config.user_language })));
  $("announce-b").addEventListener("click", () => act(() => api("/api/announce", { lang: targetCode() })));
  $("lang-a").addEventListener("click", () => openPicker("user"));
  $("target").addEventListener("click", () => openPicker("target"));
  $("picker-q").addEventListener("input", renderPicker);
  $("picker-q").addEventListener("keydown", (e) => {
    if (e.key === "Enter") {
      e.preventDefault();
      const first = $("picker-list").querySelector("button");
      if (first) choose(first.dataset.code);
    }
  });
  let swapTurns = 0;
  $("swap").addEventListener("click", () => {
    const b = targetCode();
    if (!b) { toast("Choose the other language first."); return; }
    swapTurns += 180;
    $("swap").firstElementChild.style.rotate = `${swapTurns}deg`;
    swapped = !calm();
    setConfig({ user_language: b, target_language: S.config.user_language });
  });
  $("phone_access").addEventListener("change", (e) => setConfig({ phone_access: e.target.checked }).then(() => act(loadPhone)));
  $("compute_device").addEventListener("change", (e) => setConfig({ compute_device: e.target.value }));
  $("translation_device").addEventListener("change", (e) => setConfig({ translation_device: e.target.value }));
  $("phone-check").addEventListener("click", () => act(loadPhone));
  document.querySelectorAll('input[name="mode"]').forEach((r) => r.addEventListener("change", () => act(() => chooseMode(r.value))));
  $("listen_device").addEventListener("change", (e) => setConfig({ listen_device: e.target.value || null }));
  document.querySelectorAll("[data-subtitles]").forEach((b) => b.addEventListener("click", () => {
    window.open("/subtitles", "subtitles", "width=1000,height=260");
  }));
  $("call-suggest-use").addEventListener("click", () => {
    const sug = (audioDevices && audioDevices.suggested) || {}, patch = {};
    if (sug.send) patch.call_send_device = sug.send;
    if (sug.their) patch.call_their_device = sug.their;
    setCallDevices(patch);
  });
  for (const k of CALL_DEVICES) $(k).addEventListener("change", (e) => setCallDevices({ [k]: e.target.value || null }));
  $("replay").addEventListener("click", () => act(async () => {
    const r = await api("/api/replay", {});
    toast(r.sentences ? `Translating ${r.sentences} sentence${r.sentences > 1 ? "s" : ""} from the last 10 seconds again.`
      : "Nothing was heard in the last 10 seconds.");
  }));
  $("autostart").addEventListener("change", (e) => act(async () => {
    try { renderAutostart(await api("/api/autostart", { on: e.target.checked })); }
    finally { await loadAutostart(); }
  }));
  $("phone-copy").addEventListener("click", () => act(async () => {
    await navigator.clipboard.writeText($("phone-url").textContent);
    confirmOn($("phone-copy"), "Copied");
  }));
  $("rest_after_minutes").addEventListener("change", (e) => setConfig({ rest_after_minutes: Number(e.target.value) }));
  $("rest-now").addEventListener("click", () => act(() => api("/api/rest", {})));
  $("keep_recordings").addEventListener("change", (e) => setConfig({ keep_recordings: e.target.checked }));
  for (const k of ["speak_aloud", "show_quick_phrases"]) {
    $(k).addEventListener("change", (e) => setConfig({ [k]: e.target.checked }));
  }
  $("theme").addEventListener("change", (e) => {
    localStorage.setItem("theme", e.target.value);
    document.documentElement.dataset.theme = e.target.value;
    themeColour();
  });
  $("who").addEventListener("change", (e) => setConfig({ direction_override: e.target.value || null }));
  $("custom-form").addEventListener("submit", (e) => { e.preventDefault(); act(checkCustom); });
  $("custom-link").addEventListener("input", () => customSay("", false));
  $("custom-add").addEventListener("click", () => act(addCustom));
  $("translation_model").addEventListener("change", (e) => act(async () => {
    const size = e.target.value;
    S.speech.switching = true;
    S.config.translation_model = size;
    renderSettings();
    await api("/api/translation-model", { size });
  }));
  document.querySelectorAll("[data-speedtest]").forEach((b) => b.addEventListener("click", () => act(async () => {
    const p = b.dataset.speedtest;
    runningTest = p;
    speedProgress[p] = "Starting";
    renderSpeedTests();
    try {
      await api("/api/speedtest", { profile: p });
    } catch (err) {
      delete speedProgress[p];
      runningTest = null;
      renderSpeedTests();
      throw err;
    }
  })));
  document.querySelectorAll('[role="tab"]').forEach((tab) => tab.addEventListener("click", () => showTab(tab.id.replace("tabbtn-", ""))));
  $("model").addEventListener("change", (e) => act(async () => {
    const repo = e.target.value;  // read before re-rendering resets the select
    S.speech.switching = true;
    S.speech.auto = repo === "auto";
    if (repo !== "auto") S.speech.model = repo;
    renderLights();
    await api("/api/model", { repo });
  }));
  $("quit").addEventListener("click", () => act(async () => {
    quitting = true;
    await api("/api/quit", {});
    document.body.innerHTML = '<main><h1 style="margin-top:3rem">The translator has stopped.</h1>' +
      "<p>You can close this tab.</p></main>";
  }));

  $("type-form").addEventListener("submit", (e) => {
    e.preventDefault();
    const text = $("type-text").value.trim();
    if (!text) return;
    act(async () => { await api("/api/speak", { text }); $("type-text").value = ""; });
  });
  $("type-text").addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); $("type-form").requestSubmit(); }
  });

  $("clear-log").addEventListener("click", () => act(async () => {
    if (!confirm("Clear the transcript? This cannot be undone.")) return;
    await api("/api/transcript/clear", {});
  }));
  document.querySelectorAll("[data-copy]").forEach((b) => b.addEventListener("click", () => act(async () => {
    const text = await api(`/api/transcript/${b.dataset.copy}?fmt=${$("save-fmt").value}`);
    await navigator.clipboard.writeText(text);
    confirmOn(b, "Copied");
  })));
  document.querySelectorAll("[data-save]").forEach((b) => b.addEventListener("click", () => {
    location.href = `/api/transcript/${b.dataset.save}?fmt=${$("save-fmt").value}&download=true`;
  }));

  for (const k of SLIDERS) {
    $(k).addEventListener("input", () => showSlider(k));
    $(k).addEventListener("change", () => {
      const v = Number($(k).value);
      setConfig({ [k]: isSpeed(k) ? Math.round(1000 / v) / 1000 : v });
    });
  }
  document.querySelectorAll('input[name="gender"]').forEach((r) => r.addEventListener("change", () => {
    setConfig({ voice_gender: r.value }).then(loadVoices);
  }));
  $("phrases-edit").addEventListener("change", (e) => setConfig({
    quick_phrases: e.target.value.split("\n").map((s) => s.trim()).filter(Boolean),
  }));
  let qTimer = 0;
  $("voice-q").addEventListener("input", () => { clearTimeout(qTimer); qTimer = setTimeout(() => act(loadVoices), 200); });

  $("setup-recheck").addEventListener("click", () => act(async () => {
    S.hardware = await api("/api/hardware/recheck", {});
    openSetup();
  }));
  $("setup-form").addEventListener("submit", (e) => {
    e.preventDefault();
    act(async () => {
      await api("/api/setup/finish", {
        user_language: $("setup-lang").value,
        voice_gender: document.querySelector('input[name="setup-gender"]:checked').value,
        target_language: $("setup-target").value || null,
      });
      $("setup").close();
      await refresh();
    });
  });
}

init().catch((e) => toast(`Could not reach the translator: ${e.message}`));
