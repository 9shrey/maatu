// maatu browser client: microphone -> WebSocket -> speaker, plus the latency waterfall.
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
const turns = new Map();       // turn id -> {user, bot} bubbles
let pendingUser = null;        // bubble for speech that has no turn id yet
const e2eHistory = [];
let refQueue = [];             // recorded calls: the test-set text of each utterance, in order
let autoScroll = true;         // off while a recorded call is drawn at once, so the page doesn't jump

function setStatus(text, state = "") {
  statusEl.textContent = text;
  statusEl.dataset.state = state;
}

function scriptLang(text) {
  if (/[ಀ-೿]/.test(text)) return "kn";
  if (/[ऀ-ॿ]/.test(text)) return "hi";
  return "en";
}

function bubble(kind, text = "") {
  $("empty").hidden = true;
  const li = document.createElement("li");
  li.className = `msg ${kind}`;
  const body = document.createElement("span");
  body.className = "body";
  body.textContent = text;
  li.append(body);
  logEl.append(li);
  if (autoScroll) li.scrollIntoView({ block: "nearest" });
  return li;
}

function setText(li, text) {
  const body = li.querySelector(".body");
  body.textContent = text;
  body.lang = scriptLang(text);
}

function setMeta(li, text) {
  let m = li.querySelector(".meta");
  if (!m) { m = document.createElement("span"); m.className = "meta"; li.append(m); }
  m.textContent = text;
}

function setRef(li, text) {
  // what the caller actually read, as the test set writes it (English words often in Latin script)
  const r = document.createElement("span");
  r.className = "ref";
  const lab = document.createElement("span");
  lab.className = "ref-lab";
  lab.textContent = "Test-set text";
  const body = document.createElement("span");
  body.textContent = text;
  body.lang = scriptLang(text);
  r.append(lab, body);
  li.append(r);
}

function resetCall() {
  logEl.replaceChildren();
  turns.clear();
  dropped.clear();
  pendingUser = null;
  e2eHistory.length = 0;
  $("e2e").textContent = "–";
  $("waterfall").replaceChildren();
  for (const id of ["p50", "p95", "under1"]) $(id).textContent = "–";
  $("n-turns").textContent = "0";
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
        if (!pendingUser) { pendingUser = bubble("user partial", "…"); }
        setStatus("Hearing you", "listening");
      } else {
        setStatus("Thinking");
      }
      break;
    case "partial":
      if (!pendingUser) pendingUser = bubble("user partial");
      setText(pendingUser, ev.text);
      break;
    case "final": {
      const li = pendingUser || bubble("user");
      pendingUser = null;
      li.classList.remove("partial");
      setText(li, ev.text || "(nothing recognised)");
      setMeta(li, { kn: "Kannada", hi: "Hindi" }[ev.lang] || ev.lang);
      if (refQueue.length) setRef(li, refQueue.shift());
      turns.set(ev.turn, { user: li, bot: null, text: "" });
      break;
    }
    case "assistant_delta": {
      const t = turns.get(ev.turn);
      if (!t) break;
      if (!t.bot) t.bot = bubble("bot");
      t.text += ev.text;
      setText(t.bot, t.text);
      break;
    }
    case "interrupt": {
      dropped.add(ev.turn);
      stopPlayback();
      const t = turns.get(ev.turn);
      if (t && t.bot) { t.bot.classList.add("interrupted"); setMeta(t.bot, "Interrupted"); }
      break;
    }
    case "turn_metrics":
      showMetrics(ev);
      break;
    case "error": {
      const li = bubble("error", `Something failed in this answer: ${ev.message}`);
      li.setAttribute("role", "alert");
      break;
    }
  }
}

// ---------------------------------------------------------------- waterfall
const NS = "http://www.w3.org/2000/svg";
function el(name, attrs, text) {
  const n = document.createElementNS(NS, name);
  for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v);
  if (text !== undefined) n.textContent = text;
  return n;
}

function showMetrics(m) {
  const tl = m.timeline_ms || {};
  if (m.e2e_ms == null) return;
  const e2e = Math.round(m.e2e_ms);
  $("e2e").textContent = e2e;
  e2eHistory.push(e2e);
  const t = turns.get(m.turn);
  if (t && t.bot) setMeta(t.bot, `${e2e} ms to first sound`);
  const s = [...e2eHistory].sort((a, b) => a - b);
  const q = (p) => s[Math.min(s.length - 1, Math.floor(p * s.length))];
  $("n-turns").textContent = s.length;
  $("p50").textContent = `${q(0.5)} ms`;
  $("p95").textContent = s.length >= 5 ? `${q(0.95)} ms` : "–";
  $("under1").textContent = `${Math.round((100 * s.filter((x) => x < 1000).length) / s.length)}%`;

  const svg = $("waterfall");
  svg.replaceChildren();
  const W = 420, left = 112, right = 30, top = 8, rowH = 28;
  const span = Math.max(1200, Math.ceil((e2e + 150) / 200) * 200);
  const lo = Math.min(0, tl.stt_start ?? 0);
  const x = (ms) => left + ((ms - lo) / (span - lo)) * (W - left - right);
  const rows = [
    ["Wait for silence", 0, tl.endpoint, "var(--kumkum)"],
    ["Transcribe", tl.stt_start, tl.stt_end, "var(--sky)"],
    ["Write first words", tl.llm_request, tl.first_chunk, "var(--sky)"],
    ["Make first sound", tl.first_chunk, tl.tts_first_audio, "var(--leaf)"],
  ];
  const axis = el("g", { class: "axis" });
  const step = span <= 1600 ? 200 : span <= 4000 ? 500 : 1000;
  for (let ms = 0; ms <= span; ms += step) {
    axis.append(el("line", { x1: x(ms), x2: x(ms), y1: top, y2: top + rows.length * rowH + 6, stroke: "var(--rule)" }));
    axis.append(el("text", { x: x(ms), y: top + rows.length * rowH + 22, "text-anchor": "middle" }, `${ms}`));
  }
  svg.append(axis);
  svg.append(el("line", { x1: x(1000), x2: x(1000), y1: top - 4, y2: top + rows.length * rowH + 8,
    stroke: "var(--kumkum)", "stroke-dasharray": "4 3", "stroke-width": 1.5 }));
  rows.forEach(([label, a, b, color], i) => {
    const y = top + i * rowH;
    svg.append(el("text", { x: 0, y: y + 18 }, label));
    if (a == null || b == null) return;
    const w = Math.max(2, x(b) - x(a));
    svg.append(el("rect", { x: x(a), y: y + 6, width: w, height: 16, rx: 3, fill: color, opacity: 0.9 }));
    svg.append(el("text", { x: Math.min(x(a) + w + 4, W - 26), y: y + 18, fill: "var(--muted)" }, `${Math.round(b - a)}`));
  });
  const yo = top + rows.length * rowH + 40;
  svg.append(el("path", { d: `M${x(e2e)} ${yo - 10} l5 -8 h-10 z`, fill: "var(--leaf)" }));
  svg.append(el("text", { x: x(e2e), y: yo + 6, "text-anchor": "middle" }, `first sound ${e2e} ms`));
  svg.append(el("text", { x: 0, y: yo + 6, fill: "var(--muted)" }, "0 = you stopped"));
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
  pendingUser = null;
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

function stopReplay(reason = "Replay stopped", redraw = true) {
  replayTimers.forEach(clearTimeout);
  replayTimers = [];
  if (callerSrc) { try { callerSrc.stop(); } catch { /* ended */ } callerSrc = null; }
  stopPlayback();
  replayBtn.setAttribute("aria-pressed", "false");
  $("replay-label").textContent = "Play the call with sound";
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
  replayTimers.push(setTimeout(() => stopReplay("Replay finished", false), end * 1000));
  replayBtn.setAttribute("aria-pressed", "true");
  $("replay-label").textContent = "Stop";
  replayBtn.disabled = false;
  setStatus("Replaying a recorded call", "listening");
}

// #replay-instant: draw a recorded call's final state at once, without audio (static preview)
async function replayInstant() {
  drawRecording(await loadTranscript());
  setStatus("Recorded call, shown without sound");
}
if (location.hash === "#replay-instant") replayInstant();

const SET_LANG = { csfleurs_hien: "Hindi-English", mucs_hien: "Hindi-English", fleurs_kn: "Kannada", csfleurs_kaen: "Kannada-English" };

replayBtn.addEventListener("click", () => {
  if (replayBtn.getAttribute("aria-pressed") === "true") stopReplay(); else startReplay();
});

(async () => {
  // offer replay when a recording is published next to the page; hide the live button when
  // there is no server behind the page (static hosting)
  let hasRecording = false;
  try {
    const r = await fetch("static/replay/session.json", { method: "HEAD" });
    hasRecording = r.ok;
    if (r.ok) replayBtn.hidden = false;
  } catch { /* no recording */ }
  try {
    const h = await fetch("health");
    if (!h.ok) throw new Error();
  } catch {
    // static hosting: no speech server, so show the recorded call straight away
    document.body.classList.add("static");
    callBtn.hidden = true;
    document.querySelector(".settings").hidden = true;
    document.querySelector(".meter").hidden = true;
    const note = document.createElement("p");
    note.className = "replay-note";
    note.textContent = "No speech server runs behind this copy of the page. Run maatu locally to talk to it.";
    document.querySelector(".controls").append(note);
    if (!hasRecording) return;
    $("empty").textContent = "Loading the recorded call…";
    const rec = await loadTranscript();
    if (location.hash !== "#replay-instant") drawRecording(rec);
    const sets = [...new Set((rec.utterances || []).map((u) => SET_LANG[u.set] || u.set))];
    const n = rec.utterances.length;
    const callNote = $("call-note");
    callNote.textContent = `A real call, recorded on the laptop GPU. The caller reads ${["no", "one", "two", "three", "four", "five", "six"][n] || n} sentences from public ` +
      `${sets.join(" and ")} test sets, and the 0.5B language model mostly repeats them back: this shows the pipeline ` +
      "and its timing, not the model's conversation.";
    callNote.hidden = false;
    $("timing-title").textContent = "Last answer in the recording";
    setStatus("Recorded call, shown without sound");
  }
})();

// exposed for tests and screenshots: replay recorded server events without a microphone
window.maatuDebug = { onEvent };
