// maatu browser client: microphone -> WebSocket -> speaker, with the latency of every reply drawn stage by stage.
// On the static copy (GitHub Pages) there is no speech server, so the page shows a recorded real call instead.
const $ = (id) => document.getElementById(id);
const callBtn = $("call");
const replayBtn = $("replay");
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
const turns = new Map();       // turn id -> caption view
let pending = null;            // the caption for speech that has no turn id yet
let refQueue = [];             // recorded calls: the test-set text of each utterance, in order
let live = false;              // a speech server answers behind this page
let replaying = false;
let skeleton = [];             // during playback, the recorded call's captions are filled again in order
const metrics = [];            // every reply's timings, in order: the stage-by-stage figure reads these
let picked = 0;                // the reply that figure shows
let lastSpeechEndT = null;     // event time of the last end-of-speech, to place pauses on the timeline

const LANG_NAME = { kn: "Kannada", hi: "Hindi" };
const SET_LANG = { csfleurs_hien: "Hindi-English", mucs_hien: "Hindi-English", fleurs_kn: "Kannada", csfleurs_kaen: "Kannada-English" };

function setStatus(text, state = "") {
  statusEl.textContent = text;
  statusEl.dataset.state = state;
}

function scriptLang(text) {
  if (/[ಀ-೿]/.test(text)) return "kn";
  if (/[ऀ-ॿ]/.test(text)) return "hi";
  return "en";
}

const fmtS = (ms) => `${(ms / 1000).toFixed(2)} s`;
const clock = (s) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}`;

// ---------------------------------------------------------------- captions
function turnView() {
  const li = document.createElement("li");
  li.className = "turn";
  li.innerHTML = `<p class="lat"></p>
    <div class="said"><p class="who">${live ? "You" : "Caller"}<span class="lang"></span></p><p class="text"></p></div>
    <div class="reply" hidden><p class="who">maatu</p><p class="text"></p><p class="meta" hidden></p></div>`;
  return { li, you: li.querySelector(".said"), bot: li.querySelector(".reply"), lat: li.querySelector(".lat"), text: "" };
}

function clearTurn(t) {
  t.lat.textContent = "";
  t.you.classList.remove("partial");
  t.you.querySelector(".text").textContent = "";
  t.you.querySelector(".lang").textContent = "";
  t.you.querySelector(".ref")?.remove();
  t.bot.querySelector(".text").textContent = "";
  t.bot.classList.remove("interrupted");
  t.text = "";
}

function newTurn() {
  $("empty").hidden = true;
  let t;
  if (skeleton.length) {
    t = skeleton.shift();
    clearTurn(t);
  } else {
    t = turnView();
    logEl.append(t.li);
    if (live) t.li.scrollIntoView({ block: "nearest" });
  }
  logEl.querySelectorAll(".turn.active").forEach((el) => el.classList.remove("active"));
  t.li.classList.add("active");
  return t;
}

function setText(el, text) {
  const p = el.querySelector(".text");
  p.textContent = text;
  p.lang = scriptLang(text);
}

function setRef(t, text) {
  // what the caller actually read, as the test set writes it (English words often in Latin script)
  const r = document.createElement("p");
  r.className = "ref";
  r.innerHTML = "<b>Test set</b>";
  const body = document.createElement("span");
  body.textContent = text;
  body.lang = scriptLang(text);
  r.append(body);
  t.you.append(r);
}

function resetCall() {
  logEl.replaceChildren();
  turns.clear();
  dropped.clear();
  pending = null;
  metrics.length = 0;
  lastSpeechEndT = null;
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
function onEvent(ev, t = null) {
  switch (ev.type) {
    case "ready":
      outRate = ev.sample_rate_out || 16000;
      if (live) setStatus("Listening", "listening");
      break;
    case "vad":
      if (ev.state === "speech_start") {
        if (!pending) { pending = newTurn(); pending.you.classList.add("partial"); setText(pending.you, "…"); }
        setStatus(live ? "Hearing you" : "The caller is speaking", "listening");
      } else {
        if (t != null) lastSpeechEndT = t;
        setStatus("Thinking");
      }
      break;
    case "partial":
      if (!pending) { pending = newTurn(); pending.you.classList.add("partial"); }
      setText(pending.you, ev.text);
      break;
    case "final": {
      const v = pending || newTurn();
      pending = null;
      v.you.classList.remove("partial");
      setText(v.you, ev.text || "(nothing recognised)");
      v.you.querySelector(".lang").textContent = `, ${LANG_NAME[ev.lang] || ev.lang}`;
      if (refQueue.length) setRef(v, refQueue.shift());
      turns.set(ev.turn, v);
      break;
    }
    case "assistant_delta": {
      const v = turns.get(ev.turn);
      if (!v) break;
      v.bot.hidden = false;
      v.text += ev.text;
      setText(v.bot, v.text);
      break;
    }
    case "interrupt": {
      dropped.add(ev.turn);
      stopPlayback();
      const v = turns.get(ev.turn);
      if (v && !v.bot.hidden) {
        v.bot.classList.add("interrupted");
        const m = v.bot.querySelector(".meta");
        m.textContent = "Interrupted";
        m.hidden = false;
      }
      break;
    }
    case "turn_metrics":
      onMetrics(ev);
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

function onMetrics(m) {
  if (m.e2e_ms == null) return;
  const v = turns.get(m.turn);
  if (v) v.lat.innerHTML = `<b>${fmtS(m.e2e_ms)}</b> from the end of speech to the first sound`;
  if (replaying) return;  // the figures already show this call
  const endT = lastSpeechEndT != null && m.endpoint_ms != null ? lastSpeechEndT - m.endpoint_ms / 1000 : null;
  metrics.push({ ...m, endT });
  if (live) picked = metrics.length - 1;
  drawAnatomy();
}

// ---------------------------------------------------------------- one reply, stage by stage
const STAGES = [
  ["Hear the pause", "Silero VAD, on the CPU", "speech_end", "endpoint", "var(--k-wait)", "var(--ink)"],
  ["Transcribe", "IndicConformer-600M, on the CPU", "stt_start", "stt_end", "var(--k-stt)", "#fff"],
  ["Write the first words", "Qwen2.5-0.5B on nanoserve, on the GPU", "llm_request", "first_chunk", "var(--k-llm)", "#fff"],
  ["Make the first sound", "MMS-TTS, on the GPU", "first_chunk", "tts_first_audio", "var(--k-tts)", "var(--ink)"],
];

function drawAnatomy() {
  const box = $("anatomy");
  const pick = $("turn-pick");
  if (!metrics.length) {
    pick.replaceChildren();
    box.innerHTML = `<p class="an-note" style="grid-column:1/-1">${live ? "Talk to maatu and each reply's timings appear here." : "No reply has been timed yet."}</p>`;
    return;
  }
  picked = Math.min(picked, metrics.length - 1);
  pick.innerHTML = metrics.map((m, i) => `<button type="button" data-i="${i}" aria-pressed="${i === picked}">Reply ${i + 1}<span>${
    LANG_NAME[m.lang] || m.lang || ""}, ${fmtS(m.e2e_ms)}</span></button>`).join("");
  const m = metrics[picked];
  const tl = m.timeline_ms || {};
  const e2e = Math.round(m.e2e_ms);
  const span = Math.max(2500, Math.ceil((e2e + 150) / 500) * 500);
  const lo = Math.min(0, tl.stt_start ?? 0);
  const x = (ms) => ((ms - lo) / (span - lo)) * 100;
  box.style.setProperty("--t", `${x(1000)}%`);
  let ticks = "";
  for (let ms = 0; ms <= span; ms += 500) {
    ticks += `<span class="${ms === 1000 ? "t1" : ""}" style="left:${x(ms)}%">${ms === 0 ? "0" : ms === 1000 ? "1 s target" : `${ms / 1000} s`}</span>`;
  }
  let rows = "";
  for (const [name, who, a, b, color, fg] of STAGES) {
    const ok = tl[a] != null && tl[b] != null;
    rows += `<div class="an-lab" style="--sc:${color};--sf:${fg}"><b>${name}</b><small>${who}</small></div>
      <div class="an-track">${ok ? `<span class="an-bar" style="--sc:${color};left:${x(tl[a])}%;width:${Math.max(0.6, x(tl[b]) - x(tl[a]))}%"></span>` : ""}</div>
      <div class="an-v">${ok ? `${Math.round(tl[b] - tl[a])} ms` : "–"}</div>`;
  }
  box.innerHTML = `<span class="an-axis-pad"></span><div class="an-axis">${ticks}</div><span class="an-axis-end"></span>
    ${rows}
    <span class="an-end-pad"></span><div class="an-end"><span style="left:${x(e2e)}%">First sound at ${e2e.toLocaleString("en-US")} ms</span></div><span class="an-end-pad"></span>
    <p class="an-note">Time runs from the end of speech. Transcription starts at ${Math.round(tl.stt_start ?? 0)} ms, during the pause,
      before the wait for silence ends at ${Math.round(tl.endpoint ?? 0)} ms.</p>`;
}

$("turn-pick").addEventListener("click", (e) => {
  const b = e.target.closest("button");
  if (!b) return;
  picked = Number(b.dataset.i);
  drawAnatomy();
});

// ---------------------------------------------------------------- the recorded call drawn as sound
let tlGeom = null;  // seconds -> px of the drawn timeline, for the playhead

function b64ToInt16(b64) {
  const bin = atob(b64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return new Int16Array(bytes.buffer);
}

// The same envelope scripts/pages_call.py writes, for when only the full recording is at hand (a local server).
function computeWave(rec) {
  const DT = 0.05, sr = rec.sample_rate;
  const caller = b64ToInt16(rec.caller_pcm16);
  const byTurn = new Map();
  for (const fr of [...rec.frames].sort((a, b) => a.t - b.t)) {
    if (!byTurn.has(fr.turn)) byTurn.set(fr.turn, []);
    byTurn.get(fr.turn).push(fr);
  }
  let len = caller.length;
  const placed = [];
  for (const frames of byTurn.values()) {
    let pos = Math.round(frames[0].t * sr);
    for (const fr of frames) { const pcm = b64ToInt16(fr.pcm16); placed.push([pos, pcm]); pos += pcm.length; len = Math.max(len, pos); }
  }
  const reply = new Int16Array(len);
  for (const [pos, pcm] of placed) reply.set(pcm, pos);
  const n = Math.floor(len / sr / DT) + 1, step = Math.floor(sr * DT);
  const env = (s) => {
    const out = [];
    for (let i = 0; i < n; i++) {
      let p = 0;
      for (let j = i * step, end = Math.min(s.length, (i + 1) * step); j < end; j++) { const v = Math.abs(s[j]); if (v > p) p = v; }
      const db = p ? 20 * Math.log10(p / 32768) : -120;
      out.push(Math.round(100 * Math.min(1, Math.max(0, (db + 60) / 57))));
    }
    return out;
  };
  return { dt: DT, duration: len / sr, caller: env(caller), reply: env(reply) };
}

function drawTimeline(rec) {
  const box = $("timeline");
  const wave = rec.wave || (rec.caller_pcm16 ? computeWave(rec) : null);
  if (!wave) return;
  box.hidden = false;
  box.innerHTML = `<div class="tl-labels"><span class="tl-caller">Caller</span><span class="tl-maatu">maatu</span></div><div class="tl-plot"></div>`;
  const plot = box.querySelector(".tl-plot");
  const W = Math.max(280, plot.clientWidth);
  const narrow = W < 520;
  const amp = narrow ? 24 : 28, mid = narrow ? 18 : 22;
  const yC = amp + 6, yGap = yC + amp + mid, yM = yGap + mid + amp, yAxis = yM + amp + 18;
  const H = yAxis + 10;
  const dur = wave.duration;
  const x = (s) => (s / dur) * W;
  const pitch = narrow ? 3 : 4, bw = narrow ? 2 : 2.5;
  const nb = Math.floor(W / pitch);
  const bars = (env, cls, cy) => {
    let s = "";
    for (let i = 0; i < nb; i++) {
      const a = Math.floor((i / nb) * env.length), b = Math.max(a + 1, Math.floor(((i + 1) / nb) * env.length));
      let v = 0;
      for (let j = a; j < b; j++) v = Math.max(v, env[j]);
      const h = Math.max(1.5, (v / 100) * amp * 2);
      s += `<rect class="${cls}" x="${(i * pitch).toFixed(1)}" y="${(cy - h / 2).toFixed(1)}" width="${bw}" height="${h.toFixed(1)}" rx="${bw / 2}"/>`;
    }
    return s;
  };
  const waves = bars(wave.caller, "w-c", yC) + bars(wave.reply, "w-m", yM);
  let gaps = "";
  for (const m of metrics) {
    if (m.endT == null) continue;
    const x1 = x(m.endT), x2 = x(m.endT + m.e2e_ms / 1000);
    gaps += `<line class="gap-line" x1="${x1}" x2="${x1}" y1="${yC + 4}" y2="${yGap + 4}"/><line class="gap-line" x1="${x2}" x2="${x2}" y1="${yGap - 4}" y2="${yM - 4}"/>
      <line class="gap-line" x1="${x1}" x2="${x2}" y1="${yGap}" y2="${yGap}"/>
      <text class="gap-lab" x="${x2 + 6}" y="${yGap + 4.5}">${fmtS(m.e2e_ms)}</text>`;
  }
  let axis = "";
  for (let s = 0; s <= dur; s += 10) {
    axis += `<line x1="${x(s)}" x2="${x(s)}" y1="${yAxis - 12}" y2="${yAxis - 6}"/><text x="${x(s)}" y="${yAxis + 6}" text-anchor="${s ? "middle" : "start"}">${s ? `${s} s` : "0"}</text>`;
  }
  plot.innerHTML = `<svg viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" role="img" aria-label="${metrics.length} replies; each pause from the end of the caller's speech to maatu's first sound: ${metrics.map((m) => fmtS(m.e2e_ms)).join(", ")}">
    <defs><clipPath id="played"><rect id="played-rect" x="0" y="0" width="0" height="${H}"/></clipPath></defs>
    <g class="base">${waves}</g><g clip-path="url(#played)">${waves}</g>
    <g>${gaps}</g><g class="tl-axis">${axis}</g>
    <line class="playhead" id="playhead" x1="0" x2="0" y1="0" y2="${yAxis - 8}" visibility="hidden"/></svg>`;
  box.querySelector(".tl-caller").style.top = `${yC}px`;
  box.querySelector(".tl-maatu").style.top = `${yM}px`;
  tlGeom = { x, dur };
  $("clock").textContent = clock(dur);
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
// Plays back a recorded real call (scripts/record_session.py): the caller's audio, and every server event and
// reply frame at the moment it originally arrived.
let replayTimers = [];
let callerSrc = null;
let raf = 0;
let replayStart = 0;
const LEAD = 0.2;

let recording = null;
async function loadRecording() {
  recording ||= await (await fetch("static/replay/session.json")).json();
  return recording;
}

// The transcript, timings and waveform without the audio (call.json, written by scripts/pages_call.py for the Pages
// build: ~30 KB instead of 2.4 MB). Falls back to the full recording.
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
  for (const { t, ev } of rec.events) onEvent(ev, t);
  refQueue = [];
  logEl.querySelectorAll(".turn.active").forEach((el) => el.classList.remove("active"));
  setStatus("");
  drawTimeline(rec);
  drawAnatomy();
}

function tick() {
  if (!replaying || !playCtx || !tlGeom) return;
  const s = Math.max(0, playCtx.currentTime - replayStart);
  const px = tlGeom.x(Math.min(s, tlGeom.dur));
  $("played-rect")?.setAttribute("width", px);
  const ph = $("playhead");
  if (ph) { ph.setAttribute("x1", px); ph.setAttribute("x2", px); ph.setAttribute("visibility", "visible"); }
  $("clock").textContent = `${clock(Math.min(s, tlGeom.dur))} / ${clock(tlGeom.dur)}`;
  raf = requestAnimationFrame(tick);
}

function stopReplay(redraw = true) {
  replayTimers.forEach(clearTimeout);
  replayTimers = [];
  cancelAnimationFrame(raf);
  if (callerSrc) { try { callerSrc.stop(); } catch { /* ended */ } callerSrc = null; }
  stopPlayback();
  replaying = false;
  skeleton = [];
  replayBtn.setAttribute("aria-pressed", "false");
  $("replay-label").textContent = "Play the recorded call";
  logEl.classList.remove("playing");
  logEl.querySelectorAll(".turn").forEach((li) => { li.style.minHeight = ""; });
  $("timeline").classList.remove("playing");
  if (redraw && (transcript || recording)) drawRecording(transcript || recording);
  setStatus("");
}

async function startReplay() {
  replayBtn.disabled = true;
  setStatus("Loading the audio");
  const rec = await loadRecording();
  playCtx = playCtx || new AudioContext();
  await playCtx.resume();
  // keep every caption's box while it is filled again, so the page doesn't jump as the text streams in
  const views = [...turns.values()];
  for (const v of views) v.li.style.minHeight = `${v.li.offsetHeight}px`;
  skeleton = views;
  turns.clear();
  dropped.clear();
  pending = null;
  replaying = true;
  refQueue = (rec.utterances || []).map((u) => u.reference);
  logEl.classList.add("playing");
  $("timeline").classList.add("playing");
  const caller = b64ToInt16(rec.caller_pcm16);
  const buf = playCtx.createBuffer(1, caller.length, rec.sample_rate);
  const f = new Float32Array(caller.length);
  for (let i = 0; i < caller.length; i++) f[i] = caller[i] / 32768;
  buf.copyToChannel(f, 0);
  callerSrc = playCtx.createBufferSource();
  callerSrc.buffer = buf;
  callerSrc.connect(playCtx.destination);
  replayStart = playCtx.currentTime + LEAD;
  callerSrc.start(replayStart);
  for (const { t, ev } of rec.events) replayTimers.push(setTimeout(() => onEvent(ev, t), (t + LEAD) * 1000));
  for (const fr of rec.frames) replayTimers.push(setTimeout(() => playPcm(fr.turn, b64ToInt16(fr.pcm16)), (fr.t + LEAD) * 1000));
  const end = Math.max(...rec.frames.map((x) => x.t), caller.length / rec.sample_rate) + 4;
  replayTimers.push(setTimeout(() => stopReplay(true), end * 1000));
  replayBtn.setAttribute("aria-pressed", "true");
  $("replay-label").textContent = "Stop";
  replayBtn.disabled = false;
  setStatus("");
  raf = requestAnimationFrame(tick);
}

replayBtn.addEventListener("click", () => {
  if (replayBtn.getAttribute("aria-pressed") === "true") stopReplay(); else startReplay();
});

let resizeTimer;
let lastW = window.innerWidth;
window.addEventListener("resize", () => {
  if (Math.abs(window.innerWidth - lastW) < 40 || replaying) return;
  lastW = window.innerWidth;
  clearTimeout(resizeTimer);
  resizeTimer = setTimeout(() => { if (!live && (transcript || recording)) drawTimeline(transcript || recording); }, 200);
});

(async () => {
  // The page starts as the static copy. The microphone controls appear only when a speech server answers behind it
  // (maatu running locally); #replay keeps the recorded call even then.
  let hasRecording = false;
  try {
    const r = await fetch("static/replay/call.json", { method: "HEAD" });
    hasRecording = r.ok || (await fetch("static/replay/session.json", { method: "HEAD" })).ok;
  } catch { /* no recording */ }
  if (location.hash !== "#replay") {
    try {
      const h = await fetch("health");
      live = h.ok;
    } catch { /* static hosting */ }
  }
  if (live) {
    callBtn.hidden = false;
    document.querySelector(".settings").hidden = false;
    document.querySelector(".meter").hidden = false;
    logEl.classList.add("live");
    $("call-title").textContent = "Talk to maatu";
    const empty = $("empty");
    empty.replaceChildren("Press ", Object.assign(document.createElement("b"), { textContent: "Start talking" }),
      " and say something like ", Object.assign(document.createElement("span"), { lang: "kn", textContent: "“ನಾಳೆ ಬೆಂಗಳೂರಿನಲ್ಲಿ ಮಳೆ ಬರುತ್ತಾ?”" }),
      " or ", Object.assign(document.createElement("span"), { lang: "hi", textContent: "“मुझे कल का weather बताओ”" }), ".");
    setStatus("Microphone off");
    document.querySelector(".fig-title").textContent = "Where the time went in each reply";
    drawAnatomy();
    return;
  }
  if (!hasRecording) {
    $("empty").textContent = "No recorded call is published with this copy of the page. Run maatu locally to talk to it.";
    drawAnatomy();
    return;
  }
  const rec = await loadTranscript();
  drawRecording(rec);
  replayBtn.hidden = false;
  const sets = [...new Set((rec.utterances || []).map((u) => SET_LANG[u.set] || u.set))];
  const n = (rec.utterances || []).length;
  const note = $("call-note");
  note.textContent = `A real call, recorded on the laptop GPU. The caller reads ${["no", "one", "two", "three", "four", "five", "six"][n] || n} ` +
    `sentences from public ${sets.join(" and ")} test sets, and the 0.5B model mostly repeats them back, so this shows ` +
    "the pipeline and its timing, not conversation. To talk to maatu yourself, run it locally.";
  note.hidden = false;
})();

// exposed for tests and screenshots: replay recorded server events without a microphone
window.maatuDebug = { onEvent };
