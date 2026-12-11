// Browser client: captures mic + webcam and streams them to the server over one WebSocket.
// Binary message = [1 byte type][8 byte float64 LE timestamp ms][payload]  (see server/app/protocol.py)

const CONFIG = {
  wsUrl: `${location.protocol === 'https:' ? 'wss' : 'ws'}://${location.host}/ws`,
  videoFps: 5,                  // frames/second sent to the server (Phase 2 filters further)
  videoWidth: 640,              // frames are scaled to this width before JPEG encoding
  jpegQuality: 0.7,
  maxBufferedBytes: 256 * 1024, // skip video frames if the socket is backed up (audio always goes)
  pingMs: 2000,
};

const MSG_AUDIO_IN = 0x01, MSG_VIDEO_IN = 0x02, MSG_AUDIO_OUT = 0x03;
const $ = (id) => document.getElementById(id);

// ---------------------------------------------------------------- transport
class Transport {
  constructor(url, onMessage, onStatus) {
    this.url = url; this.onMessage = onMessage; this.onStatus = onStatus;
    this.ws = null; this.backoff = 500; this.reconnects = 0; this.closedByUser = false;
    this.pingTimer = null;
  }
  connect() {
    this.closedByUser = false;
    this.onStatus('wait', 'connecting…');
    const ws = new WebSocket(this.url);
    ws.binaryType = 'arraybuffer';
    ws.onopen = () => {
      this.backoff = 500;
      this.onStatus('on', 'connected');
      this.sendJson({ type: 'hello', userAgent: navigator.userAgent, videoFps: CONFIG.videoFps });
      this.pingTimer = setInterval(() => this.sendJson({ type: 'ping', t: performance.now() }), CONFIG.pingMs);
    };
    ws.onmessage = (e) => this.onMessage(e.data);
    ws.onclose = () => {
      clearInterval(this.pingTimer);
      if (this.closedByUser) { this.onStatus('off', 'disconnected'); return; }
      // automatic reconnect with exponential backoff (0.5s, 1s, 2s … max 8s)
      this.reconnects++;
      $('sRecon').textContent = this.reconnects;
      this.onStatus('wait', `reconnecting in ${this.backoff} ms…`);
      setTimeout(() => this.connect(), this.backoff);
      this.backoff = Math.min(this.backoff * 2, 8000);
    };
    ws.onerror = () => ws.close();
    this.ws = ws;
  }
  get open() { return this.ws && this.ws.readyState === WebSocket.OPEN; }
  sendJson(obj) { if (this.open) this.ws.send(JSON.stringify(obj)); }
  sendBinary(type, payload) {
    if (!this.open) return false;
    const buf = new ArrayBuffer(9 + payload.byteLength);
    const dv = new DataView(buf);
    dv.setUint8(0, type);
    dv.setFloat64(1, Date.now(), true);
    new Uint8Array(buf, 9).set(new Uint8Array(payload));
    this.ws.send(buf);
    return true;
  }
  close() { this.closedByUser = true; if (this.ws) this.ws.close(); }
}

// ---------------------------------------------------------------- audio playback
// Gapless playback of streamed PCM16 chunks: each chunk is scheduled right after the previous one.
class Player {
  constructor() { this.ctx = null; this.next = 0; this.sources = new Set(); this.cancelled = new Set(); }
  init() { if (!this.ctx) this.ctx = new AudioContext(); }
  play(turnId, sampleRate, pcm16) {
    if (!this.ctx || this.cancelled.has(turnId)) return null;
    const f32 = new Float32Array(pcm16.length);
    for (let i = 0; i < pcm16.length; i++) f32[i] = pcm16[i] / 32768;
    const buf = this.ctx.createBuffer(1, f32.length, sampleRate);
    buf.copyToChannel(f32, 0);
    const src = this.ctx.createBufferSource();
    src.buffer = buf;
    src.connect(this.ctx.destination);
    const now = this.ctx.currentTime;
    if (this.next < now + 0.02) this.next = now + 0.02;      // 20 ms jitter buffer
    const startIn = this.next - now;
    src.start(this.next);
    this.next += buf.duration;
    this.sources.add(src);
    setAgentSpeaking(true);
    src.onended = () => { this.sources.delete(src); if (!this.sources.size) setAgentSpeaking(false); };
    return startIn;
  }
  stopAll(turnId) {                                          // used for cancellation / barge-in
    if (turnId != null) this.cancelled.add(turnId);
    for (const src of this.sources) { try { src.stop(); } catch (e) {} }
    this.sources.clear();
    this.next = 0;
    setAgentSpeaking(false);
  }
  get speaking() { return this.sources.size > 0; }
}
const player = new Player();

// ---------------------------------------------------------------- UI helpers
function setStatus(kind, text) { $('connDot').className = `dot ${kind}`; $('connText').textContent = text; }
function logEvent(text, cls = '') {
  const li = document.createElement('li');
  li.className = cls;
  li.textContent = `${new Date().toLocaleTimeString()}  ${text}`;
  $('log').prepend(li);
  while ($('log').children.length > 200) $('log').lastChild.remove();
}

let clientSkipped = 0;
let speechEndAt = 0;                       // performance.now() when speech_end arrived
const firstAudioSeen = new Set();
const bubbles = new Map();                 // turn id -> assistant bubble element

function setAgentSpeaking(on) {
  $('agentBadge').textContent = on ? 'agent speaking' : 'agent idle';
  $('agentBadge').classList.toggle('agent', on);
}
function addMsg(cls, text) {
  const chat = $('chat');
  if (chat.firstElementChild && chat.firstElementChild.classList.contains('label')) chat.replaceChildren();
  const d = document.createElement('div');
  d.className = `msg ${cls}`;
  d.textContent = text;
  chat.append(d);
  chat.scrollTop = chat.scrollHeight;
  return d;
}
const ms = (v) => (v == null ? '–' : `${Math.round(v)} ms`);

function onAudioFrame(buf) {
  const dv = new DataView(buf);
  const turnId = dv.getUint32(9, true), sr = dv.getUint32(13, true);
  const pcm = new Int16Array(buf.slice(17));
  const startIn = player.play(turnId, sr, pcm);
  if (startIn !== null && !firstAudioSeen.has(turnId)) {
    firstAudioSeen.add(turnId);
    const clientTtfab = performance.now() - speechEndAt;
    $('lClient').textContent = ms(clientTtfab);
    transport.sendJson({ type: 'client_metric', turn_id: turnId, ttfab_client_ms: clientTtfab,
                         playback_starts_in_ms: startIn * 1000 });
  }
}

const keyframeThumbs = new Map();   // id -> base64 thumbnail

function kfElement(id, caption, cls) {
  const div = document.createElement('div');
  div.className = `kf ${cls}`;
  const img = document.createElement('img');
  img.src = `data:image/jpeg;base64,${keyframeThumbs.get(id) || ''}`;
  div.append(img, document.createTextNode(caption));
  return div;
}

let lastBarge = null;

function onBargeIn(m) {
  // FAST PATH: stop playback first, everything else afterwards
  const t0 = performance.now();
  player.stopAll(m.turn_id);
  const stopMs = performance.now() - t0;
  const outMs = player.ctx ? ((player.ctx.outputLatency || 0) + (player.ctx.baseLatency || 0)) * 1000 : 0;
  const oneWay = Date.now() - m.decision_wall_ms;          // valid when server and browser share a clock (localhost)
  lastBarge = { turn_id: m.turn_id, stopMs, outMs, oneWay };
  const b = bubbles.get(m.turn_id);
  if (b) { b.classList.add('cancelled'); b.textContent += '  ⏹ interrupted'; }
  $('bDetect').textContent = ms(m.detect_ms);
  $('bStop').textContent = `${stopMs.toFixed(2)} ms`;
  $('bOut').textContent = ms(outMs);
  logEvent(`BARGE-IN: stopped turn ${m.turn_id} after ${m.played_s}s of playback`, 'err');
  transport.sendJson({ type: 'client_metric', kind: 'barge_in', turn_id: m.turn_id, client_stop_ms: stopMs,
                       output_latency_ms: outMs, one_way_ms: oneWay });
}

function onServerMessage(data) {
  if (typeof data !== 'string') {
    if (new DataView(data).getUint8(0) === MSG_AUDIO_OUT) onAudioFrame(data);
    return;
  }
  const m = JSON.parse(data);
  if (m.type === 'barge_in') { onBargeIn(m); return; }
  switch (m.type) {
    case 'pong':
      $('sRtt').textContent = `${(performance.now() - m.t).toFixed(1)} ms`;
      break;
    case 'vad_prob':
      $('vadBar').style.width = `${Math.round(m.p * 100)}%`;
      break;
    case 'speech_start':
      $('speakBadge').textContent = 'speaking'; $('speakBadge').classList.add('speaking');
      logEvent(`speech_start  @${m.audio_ms} ms  (confirmed after ${m.detect_delay_ms} ms)`, 'start');
      break;
    case 'speech_end':
      speechEndAt = performance.now();
      $('speakBadge').textContent = 'silent'; $('speakBadge').classList.remove('speaking');
      logEvent(`speech_end    utterance ${m.duration_ms} ms, end detected after ${m.detect_delay_ms} ms silence${m.forced ? ' (forced)' : ''}`, 'end');
      break;
    case 'stats':
      $('sAfps').textContent = m.audio_fps;
      $('sAkbps').textContent = m.audio_kbps;
      $('sVfps').textContent = m.video_fps;
      $('sVkbps').textContent = m.video_kbps;
      $('sDrop').textContent = `${m.audio_dropped} / ${m.video_dropped} / ${clientSkipped}`;
      $('sVad').textContent = `${m.vad_ms_mean} / ${m.vad_ms_max} ms`;
      $('sFpsT').textContent = m.fps_target;
      $('sKeep').textContent = `${m.kept_total} / ${m.frames_total} (${(m.keep_rate * 100).toFixed(1)}%)`;
      $('sFilt').textContent = `${m.filter_ms_mean} / ${m.filter_ms_max} ms`;
      $('kfSummary').textContent = `${m.kept_total} of ${m.frames_total} frames`;
      clientSkipped = 0;
      break;
    case 'keyframe': {
      keyframeThumbs.set(m.id, m.thumb);
      if (keyframeThumbs.size > 40) keyframeThumbs.delete(keyframeThumbs.keys().next().value);
      const strip = $('kfStrip');
      strip.prepend(kfElement(m.id, `#${m.id} ${m.reason}`, m.reason));
      while (strip.children.length > 8) strip.lastChild.remove();
      break;
    }
    case 'visual_context': {
      const box = $('ctxImgs');
      box.replaceChildren(...m.ids.map((id, i) => kfElement(id, `#${id} ${(m.ages_ms[i] / 1000).toFixed(1)}s ago`, 'new')));
      const saved = m.naive_tokens ? (100 * (1 - m.tokens / m.naive_tokens)).toFixed(0) : 0;
      $('ctxInfo').textContent = `${m.ids.length} image(s), ~${m.tokens} tokens vs ~${m.naive_tokens} for all ` +
        `${m.frames_in_turn} frames in the turn (${saved}% saved) · selected in ${m.select_ms} ms`;
      logEvent(`visual_context  ${m.ids.length} keyframes, ~${m.tokens} tokens (naive ${m.naive_tokens})`, 'end');
      break;
    }
    case 'video_rate':
      setVideoFps(m.fps);
      logEvent(`server asked for ${m.fps} fps video`);
      break;
    case 'turn_start':
      logEvent(`turn ${m.turn_id} confirmed${m.speculative ? ` (speculative, ${m.spec_lead_ms} ms head start)` : ''}`);
      break;
    case 'transcript':
      addMsg('user', m.text);
      break;
    case 'assistant_text': {
      let b = bubbles.get(m.turn_id);
      if (!b) { b = addMsg('bot', ''); bubbles.set(m.turn_id, b); }
      b.textContent = (b.textContent + ' ' + m.text).trim();
      $('chat').scrollTop = $('chat').scrollHeight;
      break;
    }
    case 'ttfab':
      $('lTtfab').textContent = ms(m.ttfab_ms);
      $('lVoice').textContent = ms(m.ttfab_from_voice_end_ms);
      $('lSpec').textContent = m.speculative ? ms(m.spec_lead_ms) : 'no';
      $('lStt').textContent = ms(m.stt_ms);
      $('lVis').textContent = `${ms(m.vision_ms)} (${m.images})`;
      $('lTtft').textContent = ms(m.llm_ttft_ms);
      $('lTts').textContent = ms(m.tts_first_ms);
      logEvent(`TTFAB ${ms(m.ttfab_ms)} (stt ${ms(m.stt_ms)}, vlm ${ms(m.llm_ttft_ms)}, tts ${ms(m.tts_first_ms)})`, 'start');
      break;
    case 'turn_metrics':
      $('lTok').textContent = `${m.prompt_tokens ?? '–'} / ${m.image_tokens_est}`;
      break;
    case 'turn_cancelled': {
      player.stopAll(m.turn_id);
      const b = bubbles.get(m.turn_id);
      if (b) b.classList.add('cancelled');
      logEvent(`turn ${m.turn_id} cancelled: ${m.reason}`, 'err');
      break;
    }
    case 'barge_metrics': {
      $('bSent').textContent = ms(m.decision_to_sent_ms);
      $('bGen').textContent = `${ms(m.generation_cancelled_ms)}${m.was_generating ? '' : ' (was done)'} / ${m.frames_purged}`;
      if (lastBarge && lastBarge.turn_id === m.turn_id) {
        const net = lastBarge.oneWay >= 0 && lastBarge.oneWay < 1000 ? lastBarge.oneWay : 0;
        const total = (m.decision_to_sent_ms || 0) + net + lastBarge.stopMs + lastBarge.outMs;
        $('bTotal').textContent = `${Math.round(total)} ms`;
      }
      break;
    }
    case 'echo_ignored':
      logEvent(`ignored ${m.duration_ms} ms of speech during agent playback (echo guard)`);
      break;
    case 'turn_skipped':
      logEvent(`turn ${m.turn_id} skipped (transcript: "${m.transcript}")`);
      break;
    case 'session':
      $('modeBadge').textContent = m.llm === 'mock' ? 'MOCK MODE (no API key)' : `${m.llm} · tts ${m.tts}`;
      $('modeBadge').classList.toggle('mock', m.llm === 'mock');
      logEvent(`session ${m.id} started`);
      $('vadThresh').style.left = `${m.vad.start_threshold * 100}%`;
      break;
    case 'error':
      logEvent(`server error: ${m.reason}`, 'err');
      break;
  }
}

// ---------------------------------------------------------------- media capture
let transport, stream, audioCtx, workletNode, videoTimer, captureFrame = null;

function setVideoFps(fps) {            // dynamic downsampling requested by the server
  CONFIG.videoFps = fps;
  clearInterval(videoTimer);
  if (captureFrame) videoTimer = setInterval(captureFrame, 1000 / fps);
}

async function start() {
  $('startBtn').disabled = true;
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true, autoGainControl: true },
      video: { width: { ideal: 640 }, height: { ideal: 480 }, frameRate: { ideal: 15 } },
    });
  } catch (err) {
    logEvent(`camera/mic permission failed: ${err.message}`, 'err');
    $('startBtn').disabled = false;
    return;
  }
  $('preview').srcObject = stream;
  player.init();                   // must be created inside the click handler (autoplay policy)

  transport = new Transport(CONFIG.wsUrl, onServerMessage, setStatus);
  transport.connect();

  // --- audio: mic -> AudioWorklet (16 kHz PCM16, 512-sample frames) -> socket
  audioCtx = new AudioContext();
  await audioCtx.audioWorklet.addModule('audio-worklet.js');
  const src = audioCtx.createMediaStreamSource(stream);
  workletNode = new AudioWorkletNode(audioCtx, 'pcm-capture', {
    processorOptions: { targetRate: 16000, frameSize: 512 },
  });
  workletNode.port.onmessage = (e) => transport.sendBinary(MSG_AUDIO_IN, e.data);
  src.connect(workletNode);   // not connected to speakers: we don't want to hear ourselves
  logEvent(`audio capture at ${audioCtx.sampleRate} Hz -> 16000 Hz`);

  // --- video: draw to canvas at CONFIG.videoFps, JPEG-encode, send
  const video = $('preview');
  const canvas = document.createElement('canvas');
  const ctx = canvas.getContext('2d');
  let encoding = false;
  captureFrame = () => {
    if (!video.videoWidth || encoding || !transport.open) return;
    if (transport.ws.bufferedAmount > CONFIG.maxBufferedBytes) { clientSkipped++; return; } // backpressure
    const scale = CONFIG.videoWidth / video.videoWidth;
    canvas.width = CONFIG.videoWidth;
    canvas.height = Math.round(video.videoHeight * scale);
    ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
    encoding = true;
    canvas.toBlob(async (blob) => {
      encoding = false;
      if (blob) transport.sendBinary(MSG_VIDEO_IN, await blob.arrayBuffer());
    }, 'image/jpeg', CONFIG.jpegQuality);
  };
  setVideoFps(CONFIG.videoFps);

  $('stopBtn').disabled = false;
}

function stop() {
  player.stopAll();
  clearInterval(videoTimer);
  captureFrame = null;
  if (workletNode) workletNode.disconnect();
  if (audioCtx) audioCtx.close();
  if (stream) stream.getTracks().forEach((t) => t.stop());
  if (transport) transport.close();
  $('startBtn').disabled = false;
  $('stopBtn').disabled = true;
  logEvent('stopped');
}

$('startBtn').onclick = start;
$('stopBtn').onclick = stop;
