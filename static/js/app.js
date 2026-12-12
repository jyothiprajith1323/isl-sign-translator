// SignBridge client. Inference runs in the cloud; translation and speech run here.
(function () {
  const $ = (id) => document.getElementById(id);
  const video = $("video"), still = $("still"), transcript = $("transcript");
  const canvas = document.createElement("canvas");
  canvas.width = canvas.height = 64;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  const stabilizer = createStabilizer();
  const SPEECH = { en: "en-IN", hi: "hi-IN", te: "te-IN" };

  let stream = null, timer = null, facing = "user";
  let paused = false, inFlight = false, session = 0, frames = 0, last = null;
  let gestures = [];
  const history = [], log = [];

  const lang = () => $("lang").value;
  const phrase = (key, l = lang()) => (SIGNS[key] ? SIGNS[key][l] : key.replace(/_/g, " "));
  const notice = (text) => { $("notice").textContent = text; };

  // ---------- cloud ----------
  function setStatus(online, ms) {
    $("status").dataset.state = online ? "on" : "off";
    $("statusText").textContent = `CLOUD ENGINE: ${online ? "ONLINE" : "OFFLINE"}`;
    $("statusMs").textContent = online ? `${ms} ms` : "";
  }

  async function api(path, options) {
    const start = performance.now();
    const res = await fetch(path, { signal: AbortSignal.timeout(20000), ...options });
    const data = await res.json();
    const ms = Math.round(performance.now() - start);
    setStatus(true, ms);
    if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
    return { data, ms };
  }

  const ping = () => api("/health").catch(() => setStatus(false));

  // ---------- prediction ----------
  function render(result, ms) {
    last = result;
    $("sign").textContent = phrase(result.key);
    $("signSub").textContent = result.confidence >= +$("threshold").value
      ? result.gesture : `${result.gesture}: below the confidence threshold`;
    $("hudSign").textContent = result.gesture;
    $("hudConf").textContent = `${result.confidence}%`;
    $("top3").replaceChildren(...result.top_k.map((item) => {
      const li = document.createElement("li");
      const name = document.createElement("span"), bar = document.createElement("span"), fill = document.createElement("i"), pct = document.createElement("span");
      name.textContent = item.gesture;
      bar.className = "bar"; fill.style.width = `${item.confidence}%`; bar.append(fill);
      pct.className = "mono"; pct.textContent = `${item.confidence}%`;
      li.append(name, bar, pct);
      return li;
    }));
    $("tLatency").textContent = `${ms} ms`;
    $("tInference").textContent = `${result.inference_ms} ms`;
    $("tConf").textContent = `${result.confidence}%`;
    $("tFrames").textContent = ++frames;
  }

  function showIdle(text) {
    $("sign").textContent = "Waiting";
    $("signSub").textContent = text;
    $("hudSign").textContent = "No sign";
    $("hudConf").textContent = "";
    $("top3").replaceChildren();
    setHold(0);
  }

  function setHold(progress) {
    $("holdFill").style.transform = `scaleX(${progress})`;
    $("holdBar").setAttribute("aria-valuenow", Math.round(progress * 100));
  }

  function lockStep(key) {
    const { progress, commit } = stabilizer.update(key, performance.now(), {
      mode: $("lockMode").value, holdMs: 900, frames: 4, cooldown: $("cooldown").checked,
    });
    setHold(progress);
    if (commit) commitSign(commit);
  }

  // Centre square of the video, the same region the brackets show.
  function grabFrame() {
    const w = video.videoWidth, h = video.videoHeight, size = Math.min(w, h) * 0.55;
    ctx.drawImage(video, (w - size) / 2, (h - size) / 2, size, size, 0, 0, 64, 64);
    // A flat frame (bare wall, covered lens) has no hand; the model would still
    // pick a class, so do not send it.
    const px = ctx.getImageData(0, 0, 64, 64).data;
    let sum = 0, squares = 0;
    for (let i = 0; i < px.length; i += 4) {
      const y = 0.299 * px[i] + 0.587 * px[i + 1] + 0.114 * px[i + 2];
      sum += y; squares += y * y;
    }
    const n = px.length / 4, deviation = Math.sqrt(Math.max(0, squares / n - (sum / n) ** 2));
    return deviation < 12 ? null : canvas.toDataURL("image/jpeg", 0.85);
  }

  async function tick() {
    if (paused || inFlight || !stream || video.readyState < 2 || document.hidden) return;
    const image = grabFrame();
    if (!image) { showIdle("No hand in view"); lockStep(null); return; }
    const mine = session;
    inFlight = true;
    try {
      const { data, ms } = await api("/predict_frame", {
        method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ image }),
      });
      if (mine !== session || paused) return;
      render(data, ms);
      lockStep(data.confidence >= +$("threshold").value ? data.key : null);
    } catch (err) {
      if (err.name === "TimeoutError" || err.name === "TypeError") setStatus(false);
    } finally {
      inFlight = false;
    }
  }

  function schedule() {
    clearInterval(timer);
    if (stream) timer = setInterval(tick, 1000 / +$("speed").value);
  }

  // ---------- camera ----------
  function stopCamera() {
    session++;
    clearInterval(timer);
    if (stream) stream.getTracks().forEach((t) => t.stop());
    stream = null;
    video.srcObject = null;
    paused = false;
    stabilizer.reset();
    setHold(0);
    $("roi").hidden = $("live").hidden = true;
    $("camLabel").textContent = "Start Camera";
  }

  async function startCamera() {
    stopCamera();
    still.hidden = true;
    video.hidden = false;
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      return notice("Camera needs HTTPS and a current Chrome or Edge.");
    }
    const mine = session;
    notice("Waiting for camera permission.");
    try {
      const next = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: { ideal: facing } }, audio: false,
      });
      if (mine !== session) return next.getTracks().forEach((t) => t.stop());
      stream = next;
      video.srcObject = stream;
      await video.play();
    } catch (err) {
      stopCamera();
      const reasons = {
        NotAllowedError: "Camera blocked. Allow it from the icon in the address bar, then press Start.",
        NotFoundError: "No camera found. Use the sample gallery or upload an image.",
        NotReadableError: "Camera is in use by another app. Close it, then press Start.",
      };
      $("gallery").open = true;
      return notice(reasons[err.name] || `Camera error: ${err.name}`);
    }
    notice("");
    $("roi").hidden = $("live").hidden = false;
    $("camLabel").textContent = "Stop Camera";
    layout();
    schedule();
  }

  // Match the viewport to the camera so the brackets mark exactly what is sent.
  function layout() {
    const w = video.videoWidth, h = video.videoHeight;
    if (!w || !h) return;
    const view = $("viewport");
    view.style.aspectRatio = `${w} / ${h}`;
    view.style.maxWidth = `calc(70vh * ${w / h})`;
    const size = Math.min(w, h) * 0.55;
    $("roi").style.width = `${(size / w) * 100}%`;
    $("roi").style.height = `${(size / h) * 100}%`;
  }

  function togglePause() {
    if (!stream) return;
    paused = !paused;
    session++;
    stabilizer.reset();
    setHold(0);
    $("live").hidden = paused;
    notice(paused ? "Capture paused. Press Space to resume." : "");
    if (paused) video.pause(); else video.play();
  }

  // ---------- image test ----------
  async function testImage(blob) {
    stopCamera();
    URL.revokeObjectURL(still.src);
    still.src = URL.createObjectURL(blob);
    video.hidden = true;
    still.hidden = false;
    notice("Sending image to the cloud.");
    const form = new FormData();
    form.append("image", blob, "test.png");
    const mine = session;
    try {
      const { data, ms } = await api("/predict_image", { method: "POST", body: form });
      if (mine !== session) return;
      render(data, ms);
      notice("");
      if (data.confidence >= +$("threshold").value) commitSign(data.key);
    } catch (err) {
      notice(`Prediction failed: ${err.message}`);
    }
  }

  async function testSample(key) {
    const res = await fetch(`/static/samples/${key}.png`);
    if (res.ok) testImage(await res.blob());
  }

  // ---------- transcript, speech, bridge ----------
  function edit(next) {
    history.push(transcript.value);
    transcript.value = next;
    transcript.scrollTop = transcript.scrollHeight;
  }

  function addChat(who, text) {
    const entry = { who, text, at: new Date() };
    log.push(entry);
    const li = document.createElement("li"), body = document.createElement("span"), time = document.createElement("time");
    li.className = who;
    body.textContent = text;
    time.textContent = `${who === "signer" ? "Signed" : "Reply"} ${entry.at.toLocaleTimeString()}`;
    li.append(body, time);
    $("chat").append(li);
    $("chat").scrollTop = $("chat").scrollHeight;
  }

  function commitSign(key) {
    const text = phrase(key);
    const current = transcript.value;
    edit(current && !/\s$/.test(current) ? `${current} ${text}` : current + text);
    addChat("signer", text);
    if ($("autoSpeak").checked) speak(text);
  }

  function speak(text) {
    if (!text.trim() || !window.speechSynthesis) return;
    // Pick the voice from the script actually written, not the current selector.
    const code = /[ఀ-౿]/.test(text) ? "te" : /[ऀ-ॿ]/.test(text) ? "hi" : "en";
    const voices = speechSynthesis.getVoices();
    const voice = voices.find((v) => v.lang.replace("_", "-") === SPEECH[code])
      || voices.find((v) => v.lang.startsWith(code));
    if (!voice && voices.length && code !== "en") {
      return notice(`No ${code === "hi" ? "Hindi" : "Telugu"} voice on this device. The text is still shown.`);
    }
    speechSynthesis.cancel();
    const utterance = new SpeechSynthesisUtterance(text);
    utterance.lang = SPEECH[code];
    if (voice) utterance.voice = voice;
    speechSynthesis.speak(utterance);
  }

  function download() {
    const lines = ["SignBridge transcript", "", transcript.value, "", "Conversation"].concat(
      log.map((e) => `[${e.at.toLocaleTimeString()}] ${e.who === "signer" ? "Signer" : "Hearing"}: ${e.text}`));
    const a = document.createElement("a");
    a.href = URL.createObjectURL(new Blob([lines.join("\n")], { type: "text/plain;charset=utf-8" }));
    a.download = "signbridge-transcript.txt";
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  }

  function sendReply(text) {
    const clean = text.trim();
    if (!clean) return;
    $("replyBig").textContent = clean;
    addChat("hearing", clean);
    $("reply").value = "";
  }

  function setupMic() {
    const Recognition = window.SpeechRecognition || window.webkitSpeechRecognition;
    if (!Recognition) return;
    const mic = $("micBtn");
    let active = null;
    mic.hidden = false;
    mic.onclick = () => {
      if (active) return active.stop();
      active = new Recognition();
      active.lang = SPEECH[lang()];
      active.onresult = (e) => sendReply(e.results[0][0].transcript);
      active.onerror = (e) => { $("replyBig").textContent = `Microphone error: ${e.error}. Type the reply instead.`; };
      active.onend = () => { active = null; mic.setAttribute("aria-pressed", "false"); };
      mic.setAttribute("aria-pressed", "true");
      active.start();
    };
  }

  // ---------- guide and gallery ----------
  function sampleImage(key) {
    const img = new Image(64, 64);
    img.src = `/static/samples/${key}.png`;
    img.alt = "";
    img.loading = "lazy";
    return img;
  }

  function button(label, onClick) {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "btn";
    b.textContent = label;
    b.onclick = onClick;
    return b;
  }

  function renderGuide() {
    $("guideList").replaceChildren(...gestures.map(({ key, label }) => {
      const li = document.createElement("li"), body = document.createElement("div");
      const title = document.createElement("strong"), say = document.createElement("p"), hand = document.createElement("p");
      title.textContent = label;
      say.textContent = `${phrase(key, "en")} / ${phrase(key, "hi")} / ${phrase(key, "te")}`;
      hand.className = "sub";
      hand.textContent = SIGNS[key] ? SIGNS[key].hand : "";
      body.append(title, say, hand, button("Test in cloud", () => { $("guide").close(); testSample(key); }));
      li.append(sampleImage(key), body);
      return li;
    }));
    $("samples").replaceChildren(...gestures.map(({ key, label }) => {
      const b = button(label, () => testSample(key));
      b.prepend(sampleImage(key));
      b.dataset.key = key;
      return b;
    }));
  }

  async function loadGestures() {
    try {
      gestures = (await api("/api/gestures")).data.gestures;
      renderGuide();
    } catch (err) {
      setStatus(false);
      setTimeout(loadGestures, 5000); // the free instance may still be waking
    }
  }

  // ---------- wiring ----------
  $("camBtn").onclick = () => (stream ? (stopCamera(), showIdle("Camera stopped")) : startCamera());
  $("switchBtn").onclick = () => { facing = facing === "user" ? "environment" : "user"; setMirror(facing === "user"); startCamera(); };
  const setMirror = (on) => { video.classList.toggle("mirrored", on); $("mirrorBtn").setAttribute("aria-pressed", String(on)); };
  $("mirrorBtn").onclick = () => setMirror(!video.classList.contains("mirrored"));
  setMirror(true);
  video.addEventListener("resize", layout);
  $("speed").onchange = schedule;
  $("file").onchange = (e) => { if (e.target.files[0]) testImage(e.target.files[0]); e.target.value = ""; };
  $("threshold").oninput = (e) => { $("thresholdOut").textContent = `${e.target.value}%`; };
  $("lockMode").onchange = () => stabilizer.reset();
  $("lang").onchange = () => { if (last) $("sign").textContent = phrase(last.key); };

  $("speakBtn").onclick = () => speak(transcript.value);
  $("spaceBtn").onclick = () => edit(`${transcript.value} `);
  $("backBtn").onclick = () => edit(Array.from(transcript.value).slice(0, -1).join(""));
  $("undoBtn").onclick = () => { if (history.length) transcript.value = history.pop(); };
  $("clearBtn").onclick = () => edit("");
  $("copyBtn").onclick = () => navigator.clipboard.writeText(transcript.value)
    .then(() => notice("Copied."), () => notice("Copy blocked by the browser. Select the text instead."));
  $("exportBtn").onclick = download;
  transcript.addEventListener("beforeinput", () => history.push(transcript.value));
  $("replyForm").onsubmit = (e) => { e.preventDefault(); sendReply($("reply").value); };

  for (const [tab, pane] of [["tabSentence", "paneSentence"], ["tabBridge", "paneBridge"]]) {
    $(tab).onclick = () => {
      for (const [t, p] of [["tabSentence", "paneSentence"], ["tabBridge", "paneBridge"]]) {
        $(t).setAttribute("aria-selected", String(t === tab));
        $(p).hidden = p !== pane;
      }
    };
  }

  $("guideBtn").onclick = () => $("guide").showModal();
  $("guideClose").onclick = () => $("guide").close();
  $("guide").addEventListener("click", (e) => { if (e.target === $("guide")) $("guide").close(); });

  $("themeBtn").onclick = () => {
    const next = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
    document.documentElement.dataset.theme = next;
    try { localStorage.setItem("theme", next); } catch (e) { /* private mode */ }
  };

  // Mouse clicks must not leave focus on a button, or Space would press it again.
  document.addEventListener("click", (e) => { if (e.detail) e.target.closest("button, summary")?.blur(); });
  document.addEventListener("keydown", (e) => {
    if ($("guide").open || e.repeat || e.ctrlKey || e.metaKey || e.altKey) return;
    if (e.target.closest("input, textarea, select, button, summary, label")) return;
    if (e.code === "Space") { e.preventDefault(); togglePause(); }
    else if (e.key === "Enter") speak(transcript.value);
    else if (e.key === "Escape") edit("");
  });

  window.speechSynthesis?.getVoices();
  setupMic();
  loadGestures();
  setInterval(() => { if (!stream && !document.hidden) ping(); }, 30000);
})();
