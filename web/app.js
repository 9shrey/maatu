// maatu browser client: microphone -> WebSocket -> speaker, with the latency of every turn drawn under it.
const $ = (id) => document.getElementById(id);
const callBtn = $("call");
const statusEl = $("status");
const logEl = $("log");

let ws = null;
let micCtx = null;
let micStream = null;
let playCtx = null;
let playHead = 0;
let sources = [];
let outRate = 16000;
const dropped = new Set();     // turns we were told to interrupt: ignore their late audio
const turns = new Map();       // turn id -> {li, you, gap, bot, text}
let pending = null;            // the turn for speech that has no turn id yet
const e2eHistory = [];
let refQueue = [];             // recorded calls: the test-set text of each utterance, in order
let autoScroll = true;         // off while a recorded call is drawn at once, so the page doesn't jump
let live = false;              // a speech server answers behind this page

function setStatus(text, state = "") {
  statusEl.textContent = text;
  statusEl.dataset.state = state;
}

function scriptLang(text) {
  if (/[\u0C80-\u0CFF]/.test(text)) return "kn";
  if (/[\u0900-\u097F]/.test(text)) return "hi";
  return "en";
}

// A turn is three lines: what the caller said, the measured pause, and the reply.
function line(kind, who) {
  const div = document.createElement("div");
  div.className = `line ${kind}`;
  const w = document.createElement("span");
  w.className = "who";
  w.textContent = who;
  const body = document.createElement("div");
  body.className = "body";
  div.append(w, body);
  return div;
}

function newTurn() {
  $("empty").textContent = "";
  const li = document.createElement("li");
  li.className = "turn";
  const t = { li, you: line("you", live ? "You" : "Caller"), gap: line("gap", ""), bot: line("bot", "maatu"), text: "" };
  t.gap.hidden = true;
  t.bot.hidden = true;
  li.append(t.you, t.gap, t.bot);
  logEl.append(li);
  if (autoScroll) li.scrollIntoView({ block: "nearest" });
  return t;
}

function setText(el, text) {
  let p = el.querySelector(".text");
  if (!p) { p = document.createElement("p"); p.className = "text"; el.querySelector(".body").prepend(p); }
  p.textContent = text;
  p.lang = scriptLang(text);
}

function setWhoNote(el, text) {
  let s = el.querySelector(".who small");
  if (!s) { s = document.createElement("small"); el.querySelector(".who").append(s); }
  s.textContent = text;
}

function setMeta(el, text) {
  let m = el.querySelector(".meta");
  if (!m) { m = document.createElement("span"); m.className = "meta"; el.querySelector(".body").append(m); }
  m.textContent = text;
}

function setRef(el, text) {
  // what the caller actually read, as the test set writes it (English words often in Latin script)
  const r = document.createElement("p");
  r.className = "ref";
  const lab = document.createElement("span");
  lab.className = "ref-lab";
  lab.textContent = "Test-set text";
  const body = document.createElement("span");
  body.textContent = text;
  body.lang = scriptLang(text);
  r.append(lab, body);
  el.querySelector(".body").append(r);
}

function resetCall() {
  logEl.replaceChildren();
  turns.clear();
  dropped.clear();
  pending = null;
  e2eHistory.length = 0;
  for (const id of ["p50", "p95", "under1"]) $(id).textContent = "–";
  $("n-turns").textContent = "0";
  document.querySelector(".summary").hidden = true;
}

// ---------------------------------------------------------------- playback
function stopPlayback() {
  for (const s of sources) { try { s.stop(); } catch { /* already stopped */ } }
  sources = [];
  playHead = 0;
}

function botSpeaking() {
  return playCtx && playHead > playCtx.currentTime;
}

function playPcm(turn, int16) {
  if (dropped.has(turn) || !playCtx) return;
  const f = new Float32Array(int16.length);
  for (let i = 0; i < int16.length; i++) f[i] = int16[i] / 32768;
  const buf = playCtx.createBuffer(1, f.length, outRate);
  buf.copyToChannel(f, 0);
  const src = playCtx.createBufferSource();
  src.buffer = buf;
  src.connect(playCtx.destination);
  const t = Math.max(playCtx.currentTime + 0.01, playHead);
  src.start(t);
  playHead = t + buf.duration;
  sources.push(src);
  src.onended = () => {
    sources = sources.filter((s) => s !== src);
    if (!botSpeaking() && ws) setStatus("Listening", "listening");
  };
  setStatus("Speaking", "speaking");
}

// ---------------------------------------------------------------- events
function onEvent(ev) {
  switch (ev.type) {
    case "ready":
      outRate = ev.sample_rate_out || 16000;
      setStatus("Listening", "listening");
      break;
    case "vad":
      if (ev.state === "speech_start") {
        if (!pending) { pending = newTurn(); pending.you.classList.add("partial"); setText(pending.you, "…"); }
        setStatus("Hearing you", "listening");
      } else {
        setStatus("Thinking");
      }
      break;
    case "partial":
      if (!pending) { pending = newTurn(); pending.you.classList.add("partial"); }
      setText(pending.you, ev.text);
      break;
    case "final": {
      const t = pending || newTurn();
      pending = null;
      t.you.classList.remove("partial");
      setText(t.you, ev.text || "(nothing recognised)");
      setWhoNote(t.you, { kn: "Kannada", hi: "Hindi" }[ev.lang] || ev.lang);
      if (refQueue.length) setRef(t.you, refQueue.shift());
      turns.set(ev.turn, t);
      break;
    }
    case "assistant_delta": {
      const t = turns.get(ev.turn);
      if (!t) break;
      t.bot.hidden = false;
      t.text += ev.text;
      setText(t.bot, t.text);
      break;
    }
    case "interrupt": {
      dropped.add(ev.turn);
      stopPlayback();
      const t = turns.get(ev.turn);
      if (t && !t.bot.hidden) { t.bot.classList.add("interrupted"); setMeta(t.bot, "Interrupted"); }
      break;
    }
    case "turn_metrics":
      showMetrics(ev);
      break;
    case "error": {
      const li = document.createElement("li");
      li.className = "turn error";
      li.setAttribute("role", "alert");
      li.textContent = `Something failed in this answer: ${ev.message}`;
      logEl.append(li);
      break;
    }
  }
}

// ---------------------------------------------------------------- latency lanes
const NS = "http://www.w3.org/2000/svg";
function el(name, attrs, text) {
  const n = document.createElementNS(NS, name);
  for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v);
  if (text !== undefined) n.textContent = text;
  return n;
}

// The pause between the caller's last word and maatu's first sound, drawn as four lanes on a shared time axis.
// Lanes, not one stacked bar: transcription starts at the 160 ms pause, before the end of turn is confirmed.
const LANES = [
  ["Wait for silence", "speech_end", "endpoint", "var(--k-wait)"],
  ["Transcribe", "stt_start", "stt_end", "var(--k-stt)"],
  ["Write the first words", "llm_request", "first_chunk", "var(--k-llm)"],
  ["Make the first sound", "first_chunk", "tts_first_audio", "var(--k-tts)"],
];

function drawLanes(svg, tl, e2e, width) {
  const W = Math.max(240, Math.round(width)), laneH = 5, laneGap = 4, axisY = LANES.length * (laneH + laneGap) + 2;
  const H = axisY + 16;
  const span = Math.max(2500, Math.ceil((e2e + 100) / 500) * 500);
  const lo = Math.min(0, tl.stt_start ?? 0);
  const x = (ms) => ((ms - lo) / (span - lo)) * (W - 2) + 1;
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  svg.replaceChildren();
  for (let ms = 0; ms <= span; ms += 500) {
    svg.append(el("line", { class: "tick", x1: x(ms), x2: x(ms), y1: 0, y2: axisY - 2 }));
    if (ms % 1000 === 0) svg.append(el("text", { x: x(ms), y: H - 2, "text-anchor": ms ? "middle" : "start" }, ms ? `${ms / 1000} s` : "0"));
  }
  svg.append(el("line", { class: "target", x1: x(1000), x2: x(1000), y1: -3, y2: axisY }));
  const parts = [];
  LANES.forEach(([label, a, b, color], i) => {
    if (tl[a] == null || tl[b] == null) return;
    const y = i * (laneH + laneGap);
    svg.append(el("rect", { x: x(tl[a]), y, width: Math.max(2, x(tl[b]) - x(tl[a])), height: laneH, rx: 1.5, fill: color }));
    parts.push(`${label} ${Math.round(tl[b] - tl[a])} ms`);
  });
  svg.setAttribute("aria-label", `${parts.join(", ")}. First sound at ${e2e} ms.`);
}

function showMetrics(m) {
  const tl = m.timeline_ms || {};
  if (m.e2e_ms == null) return;
  const e2e = Math.round(m.e2e_ms);
  e2eHistory.push(e2e);
  const t = turns.get(m.turn);
  if (t) {
    t.gap.hidden = false;
    const who = t.gap.querySelector(".who");
    who.textContent = `${e2e.toLocaleString("en-US")} ms`;
    setWhoNote(t.gap, "to first sound");
    let svg = t.gap.querySelector("svg");
    if (!svg) { svg = el("svg", { class: "lanes", role: "img" }); t.gap.querySelector(".body").append(svg); }
    drawLanes(svg, tl, e2e, t.gap.querySelector(".body").clientWidth || 600);
  }
  const s = [...e2eHistory].sort((a, b) => a - b);
  const q = (p) => s[Math.min(s.length - 1, Math.floor(p * s.length))];
  document.querySelector(".summary").hidden = false;
  $("n-turns").textContent = s.length;
  $("p50").textContent = `${q(0.5).toLocaleString("en-US")} ms`;
  $("p95").textContent = s.length >= 5 ? `${q(0.95).toLocaleString("en-US")} ms` : "–";
  $("p95").parentElement.hidden = s.length < 5;
  $("under1").textContent = `${s.filter((x) => x < 1000).length} of ${s.length}`;
}

// ---------------------------------------------------------------- call
async function start() {
  callBtn.disabled = true;
  try {
    micStream = await navigator.mediaDevices.getUserMedia({
      audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true, autoGainControl: true },
    });
  } catch (err) {
    setStatus("Microphone blocked: allow it in the address bar and try again");
    callBtn.disabled = false;
    return;
  }
  micCtx = new AudioContext();
  playCtx = new AudioContext();
  await micCtx.audioWorklet.addModule("static/mic-worklet.js");
  const src = micCtx.createMediaStreamSource(micStream);
  const node = new AudioWorkletNode(micCtx, "mic-processor");
  src.connect(node);

  const proto = location.protocol === "https:" ? "wss" : "ws";
  ws = new WebSocket(`${proto}://${location.host}/ws`);
  ws.binaryType = "arraybuffer";
  ws.onopen = () => {
    ws.send(JSON.stringify({
      type: "start",
      lang: $("lang").value,
      speculative: $("speculative").checked,
      hangover_ms: Number($("hangover").value),
    }));
  };
  ws.onmessage = (msg) => {
    if (typeof msg.data === "string") { onEvent(JSON.parse(msg.data)); return; }
    const turn = new DataView(msg.data).getUint32(0, true);
    playPcm(turn, new Int16Array(msg.data, 4));
  };
  ws.onclose = () => { if (callBtn.getAttribute("aria-pressed") === "true") stop("Connection closed"); };

  const level = $("level");
  const silence = new Int16Array(320).buffer;
  node.port.onmessage = ({ data }) => {
    level.style.width = `${Math.min(100, data.level * 400)}%`;
    if (!ws || ws.readyState !== WebSocket.OPEN) return;
    // without barge-in, keep the stream's timing but send silence while the assistant talks
    const halfDuplex = !$("bargein").checked && botSpeaking();
    ws.send(halfDuplex ? silence : data.pcm);
  };

  callBtn.setAttribute("aria-pressed", "true");
  $("call-label").textContent = "Stop";
  callBtn.disabled = false;
  setStatus("Connecting");
}

function stop(reason = "Microphone off") {
  if (ws) { ws.onclose = null; ws.close(); ws = null; }
  if (micStream) micStream.getTracks().forEach((t) => t.stop());
  if (micCtx) micCtx.close();
  stopPlayback();
  if (playCtx) playCtx.close();
  micCtx = playCtx = micStream = null;
  pending = null;
  $("level").style.width = "0";
  callBtn.setAttribute("aria-pressed", "false");
  $("call-label").textContent = "Start talking";
  setStatus(reason);
}

callBtn.addEventListener("click", () => {
  if (callBtn.getAttribute("aria-pressed") === "true") stop(); else start();
});

// ---------------------------------------------------------------- replay
// Plays back a recorded real call (scripts/record_session.py): the caller's audio, and every
// server event and reply frame at the moment it originally arrived. Lets the page work on
// static hosting, where there is no server and no GPU.
const replayBtn = $("replay");
let replayTimers = [];
let callerSrc = null;

function b64ToInt16(b64) {
  const bin = atob(b64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return new Int16Array(bytes.buffer);
}

function stopReplay(reason = "", redraw = true) {
  replayTimers.forEach(clearTimeout);
  replayTimers = [];
  if (callerSrc) { try { callerSrc.stop(); } catch { /* ended */ } callerSrc = null; }
  stopPlayback();
  replayBtn.setAttribute("aria-pressed", "false");
  $("replay-label").textContent = "Play with sound";
  // stopped halfway: put the whole call back on screen
  if (redraw && (transcript || recording)) drawRecording(transcript || recording);
  setStatus(reason);
}

let recording = null;
async function loadRecording() {
  recording ||= await (await fetch("static/replay/session.json")).json();
  return recording;
}

// The transcript and timings of the recorded call without its audio (call.json is written by the Pages
// build from session.json: ~16 KB instead of 2.4 MB). Falls back to the full recording.
let transcript = null;
async function loadTranscript() {
  if (transcript) return transcript;
  try {
    const r = await fetch("static/replay/call.json");
    if (r.ok) return (transcript = await r.json());
  } catch { /* not published */ }
  return (transcript = await loadRecording());
}

// Draw a recorded call's final state at once, without audio.
function drawRecording(rec) {
  resetCall();
  refQueue = (rec.utterances || []).map((u) => u.reference);
  autoScroll = false;
  for (const { ev } of rec.events) onEvent(ev);
  autoScroll = true;
  refQueue = [];
  setStatus("");
}

async function startReplay() {
  replayBtn.disabled = true;
  const rec = await loadRecording();
  playCtx = playCtx || new AudioContext();
  await playCtx.resume();
  resetCall();
  refQueue = (rec.utterances || []).map((u) => u.reference);
  const caller = b64ToInt16(rec.caller_pcm16);
  const buf = playCtx.createBuffer(1, caller.length, rec.sample_rate);
  const f = new Float32Array(caller.length);
  for (let i = 0; i < caller.length; i++) f[i] = caller[i] / 32768;
  buf.copyToChannel(f, 0);
  callerSrc = playCtx.createBufferSource();
  callerSrc.buffer = buf;
  callerSrc.connect(playCtx.destination);
  const lead = 0.2;
  callerSrc.start(playCtx.currentTime + lead);
  for (const { t, ev } of rec.events) {
    replayTimers.push(setTimeout(() => onEvent(ev), (t + lead) * 1000));
  }
  for (const fr of rec.frames) {
    replayTimers.push(setTimeout(() => playPcm(fr.turn, b64ToInt16(fr.pcm16)), (fr.t + lead) * 1000));
  }
  const end = Math.max(...rec.frames.map((x) => x.t), caller.length / rec.sample_rate) + 4;
  replayTimers.push(setTimeout(() => stopReplay("", false), end * 1000));
  replayBtn.setAttribute("aria-pressed", "true");
  $("replay-label").textContent = "Stop";
  replayBtn.disabled = false;
  setStatus("Playing", "listening");
}


const SET_LANG = { csfleurs_hien: "Hindi-English", mucs_hien: "Hindi-English", fleurs_kn: "Kannada", csfleurs_kaen: "Kannada-English" };

replayBtn.addEventListener("click", () => {
  if (replayBtn.getAttribute("aria-pressed") === "true") stopReplay(); else startReplay();
});

(async () => {
  // The page starts as the static copy: a recorded call, drawn at once. The microphone controls appear only
  // when a speech server answers behind the page (running maatu locally).
  let hasRecording = false;
  try {
    const r = await fetch("static/replay/session.json", { method: "HEAD" });
    hasRecording = r.ok;
  } catch { /* no recording */ }
  try {
    const h = await fetch("health");
    live = h.ok;
  } catch { /* static hosting */ }
  replayBtn.hidden = !hasRecording;
  if (live) {
    callBtn.hidden = false;
    document.querySelector(".settings").hidden = false;
    document.querySelector(".meter").hidden = false;
    replayBtn.classList.add("ghost");
    $("call-title").textContent = "Talk to it";
    $("call-note").hidden = true;
    const empty = $("empty");
    empty.replaceChildren("Press ", Object.assign(document.createElement("b"), { textContent: "Start talking" }),
      " and say something like ", Object.assign(document.createElement("span"), { lang: "kn", textContent: "“ನಾಳೆ ಬೆಂಗಳೂರಿನಲ್ಲಿ ಮಳೆ ಬರುತ್ತಾ?”" }),
      " or ", Object.assign(document.createElement("span"), { lang: "hi", textContent: "“मुझे कल का weather बताओ”" }), ".");
    setStatus("Microphone off");
    return;
  }
  if (!hasRecording) {
    $("empty").textContent = "No recorded call is published with this copy of the page. Run maatu locally to talk to it.";
    return;
  }
  const rec = await loadTranscript();
  drawRecording(rec);
  const sets = [...new Set((rec.utterances || []).map((u) => SET_LANG[u.set] || u.set))];
  const n = rec.utterances.length;
  $("call-note").textContent = `A real call recorded on the laptop GPU: the caller reads ${["no", "one", "two", "three", "four", "five", "six"][n] || n} ` +
    `test-set sentences (${sets.join(" and ")}) and the 0.5B model mostly repeats them back, so it shows the pipeline and ` +
    "its timing, not conversation. To talk to maatu, run it locally.";
})();

// exposed for tests and screenshots: replay recorded server events without a microphone
window.maatuDebug = { onEvent };
