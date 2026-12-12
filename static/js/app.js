// SignBridge client. Inference runs in the cloud; translation and speech run here.
(function () {
  const $ = (id) => document.getElementById(id);
  const video = $("video"), still = $("still"), transcript = $("transcript");
  const canvas = document.createElement("canvas");
  const ctx = canvas.getContext("2d");
  const skeleton = $("skeleton");
  const stabilizer = createStabilizer();
  const SPEECH = { en: "en-IN", hi: "hi-IN", te: "te-IN" };

  let stream = null, timer = null, facing = "user";
  let paused = false, inFlight = false, session = 0, frames = 0, last = null;
  let modes = [], guideMode = "phrases", mode = "phrases", lastMode = null, recording = null;
  const catalog = {};
  const history = [], log = [];
  const BONES = [[0,1],[1,2],[2,3],[3,4],[0,5],[5,6],[6,7],[7,8],[5,9],[9,10],[10,11],[11,12],
                 [9,13],[13,14],[14,15],[15,16],[13,17],[0,17],[17,18],[18,19],[19,20]];

  const lang = () => $("lang").value;
  // Text to show, commit and speak. Taught signs have one phrase for every language.
  const phrase = (result, l = lang()) => {
    const entry = catalog[result.gesture];
    return entry ? entry[l === "en" ? "phrase" : `phrase_${l}`] : result.phrase;
  };
  const notice = (text) => { $("notice").textContent = text; };

  function loadCustom() {
    try {
      const saved = JSON.parse(localStorage.getItem("customSigns"));
      return Array.isArray(saved) ? saved.filter((s) => s && typeof s.name === "string" && Array.isArray(s.vector)) : [];
    } catch (e) { return []; }
  }
  let custom = loadCustom();
  const sendCustom = () => (mode === "phrases" ? custom.map(({ name, vector }) => ({ name, vector })) : []);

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
  function drawSkeleton(points, width, height) {
    skeleton.width = width;
    skeleton.height = height;
    const g = skeleton.getContext("2d"), unit = Math.max(width, height) / 160;
    for (let start = 0; start + 21 <= points.length; start += 21) {
      const hand = points.slice(start, start + 21).map(([x, y]) => [x * width, y * height]);
      g.strokeStyle = "rgba(245,245,245,.9)";
      g.lineWidth = unit * 0.6;
      g.beginPath();
      for (const [a, b] of BONES) { g.moveTo(...hand[a]); g.lineTo(...hand[b]); }
      g.stroke();
      hand.forEach(([x, y], i) => {
        const tip = i && i % 4 === 0;
        g.fillStyle = tip ? "#D71921" : "#F5F5F5";
        g.beginPath();
        g.arc(x, y, unit * (tip ? 1.2 : 0.7), 0, Math.PI * 2);
        g.fill();
      });
    }
  }
  const clearSkeleton = () => skeleton.getContext("2d").clearRect(0, 0, skeleton.width, skeleton.height);
  const percent = (confidence) => Math.round(confidence * 100);

  function render(result, ms, width, height) {
    last = result;
    drawSkeleton(result.landmarks, width, height);
    $("tLatency").textContent = `${ms} ms`;
    $("tInference").textContent = `${result.inference_ms} ms`;
    $("tConf").textContent = `${percent(result.confidence)}%`;
    $("tFrames").textContent = ++frames;
    if (!result.hand_detected) return showIdle("No hand in view");
    if (!result.gesture) return showIdle("Hand detected: no sign matched", "Hand in view");
    $("sign").textContent = phrase(result);
    $("signSub").textContent = percent(result.confidence) >= +$("threshold").value
      ? result.display_name : `${result.display_name}: below the confidence threshold`;
    $("hudSign").textContent = result.display_name;
    $("hudConf").textContent = `${percent(result.confidence)}%`;
    $("top3").replaceChildren(...result.top_k.map((item) => {
      const li = document.createElement("li");
      const name = document.createElement("span"), bar = document.createElement("span"), fill = document.createElement("i"), pct = document.createElement("span");
      name.textContent = item.display_name;
      bar.className = "bar"; fill.style.width = `${percent(item.confidence)}%`; bar.append(fill);
      pct.className = "mono"; pct.textContent = `${percent(item.confidence)}%`;
      li.append(name, bar, pct);
      return li;
    }));
  }

  function showIdle(text, title = "Waiting") {
    $("sign").textContent = title;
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

  // Only a detected hand with a confident sign may fill the bar.
  function lockStep(result) {
    const ready = result.hand_detected && result.gesture && percent(result.confidence) >= +$("threshold").value;
    const { progress, commit } = stabilizer.update(ready ? result.gesture : null, performance.now(), {
      mode: $("lockMode").value, holdMs: 900, frames: 4, cooldown: $("cooldown").checked,
    });
    setHold(progress);
    if (commit) commitSign(result);
  }

  // The whole frame, aspect ratio kept, longest side at most 480 px.
  function grabFrame() {
    const w = video.videoWidth, h = video.videoHeight, scale = Math.min(1, 480 / Math.max(w, h));
    canvas.width = Math.round(w * scale);
    canvas.height = Math.round(h * scale);
    ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
    return canvas.toDataURL("image/jpeg", 0.8);
  }

  async function tick() {
    if (paused || inFlight || !stream || video.readyState < 2 || document.hidden) return;
    const image = grabFrame(), width = canvas.width, height = canvas.height, mine = session;
    inFlight = true;
    try {
      const { data, ms } = await api("/predict_frame", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ image, mode, custom_signs: recording ? [] : sendCustom() }),
      });
      if (mine !== session || paused) return;
      render(data, ms, width, height);
      if (recording) recordStep(data); else lockStep(data);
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
    $("live").hidden = true;
    clearSkeleton();
    if (recording) endRecording("Recording cancelled: camera stopped.");
    $("camLabel").textContent = "Start Camera";
  }

  async function startCamera() {
    stopCamera();
    still.hidden = true;
    video.hidden = false;
    skeleton.classList.toggle("mirrored", video.classList.contains("mirrored"));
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
    $("live").hidden = false;
    $("camLabel").textContent = "Stop Camera";
    layout();
    schedule();
  }

  // Match the viewport to the picture so the skeleton lines up with it.
  function layout(w = video.videoWidth, h = video.videoHeight) {
    if (!w || !h) return;
    const view = $("viewport");
    view.style.aspectRatio = `${w} / ${h}`;
    view.style.maxWidth = `calc(70vh * ${w / h})`;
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
    skeleton.classList.remove("mirrored");
    notice("Sending image to the cloud.");
    const form = new FormData();
    form.append("image", blob, "test.jpg");
    form.append("mode", mode);
    form.append("custom_signs", JSON.stringify(sendCustom()));
    const mine = session;
    try {
      await still.decode();
      const { data, ms } = await api("/predict_image", { method: "POST", body: form });
      if (mine !== session) return;
      layout(still.naturalWidth, still.naturalHeight);
      render(data, ms, still.naturalWidth, still.naturalHeight);
      notice("");
      if (data.gesture && percent(data.confidence) >= +$("threshold").value) commitSign(data);
    } catch (err) {
      notice(`Prediction failed: ${err.message}`);
    }
  }

  async function testSample(url) {
    const res = await fetch(url);
    if (res.ok) testImage(await res.blob());
  }

  // ---------- teach a custom sign ----------
  function renderCustom() {
    $("customList").replaceChildren(...custom.map((sign) => {
      const li = document.createElement("li"), name = document.createElement("span");
      name.textContent = sign.name;
      li.append(name, button("Delete", () => { custom = custom.filter((s) => s !== sign); saveCustom(); }));
      return li;
    }));
  }

  function saveCustom() {
    try { localStorage.setItem("customSigns", JSON.stringify(custom)); }
    catch (e) { $("teachStatus").textContent = "This browser blocks storage: the sign lasts until the page closes."; }
    renderCustom();
  }

  function endRecording(message) {
    clearInterval(recording.countdown);
    clearTimeout(recording.timeout);
    recording = null;
    $("recordBtn").disabled = false;
    $("teachStatus").textContent = message;
  }

  function startRecording(name) {
    const status = $("teachStatus");
    if (!stream || paused) { status.textContent = "Start the camera first."; return; }
    if (custom.length >= 20 && !custom.some((s) => s.name === name)) { status.textContent = "20 signs saved. Delete one first."; return; }
    recording = { name, samples: null };
    $("recordBtn").disabled = true;
    stabilizer.reset();
    setHold(0);
    let left = 3;
    status.textContent = `Get your pose ready: ${left}`;
    recording.countdown = setInterval(() => {
      if (--left > 0) { status.textContent = `Get your pose ready: ${left}`; return; }
      clearInterval(recording.countdown);
      recording.samples = [];
      status.textContent = "Hold still.";
      recording.timeout = setTimeout(() => endRecording("No steady hand seen. Try again."), 12000);
    }, 1000);
  }

  // Five steady frames of one hand, averaged into the template.
  function recordStep(data) {
    if (!recording.samples) return;
    if (data.hands !== 1) { recording.samples = []; $("teachStatus").textContent = "Show exactly one hand."; return; }
    const next = data.normalized_landmarks[0], first = recording.samples[0];
    if (first && next.reduce((sum, v, i) => sum + Math.abs(v - first[i]), 0) / next.length > 0.12) recording.samples = [];
    recording.samples.push(next);
    setHold(recording.samples.length / 5);
    $("teachStatus").textContent = `Hold still: ${recording.samples.length} of 5`;
    if (recording.samples.length < 5) return;
    const { name, samples } = recording;
    const vector = samples[0].map((_, i) => Number((samples.reduce((sum, s) => sum + s[i], 0) / samples.length).toFixed(4)));
    custom = custom.filter((s) => s.name !== name).concat({ id: Date.now(), name, vector });
    endRecording(`Saved "${name}". Lower your hand, then sign it again to try it.`);
    saveCustom();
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

  // Letters join into words; everything else is separated by spaces.
  function commitSign(result) {
    const text = phrase(result), current = transcript.value;
    const joins = mode === "alphabet" && lastMode === "alphabet";
    edit(!joins && current && !/\s$/.test(current) ? `${current} ${text}` : current + text);
    lastMode = mode;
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
  function sampleImage(url) {
    const img = new Image(64, 64);
    img.src = url;
    img.alt = "";
    img.loading = "lazy";
    img.style.objectFit = "cover";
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
    $("guideTabs").replaceChildren(...modes.map((m) => {
      const tab = button(m.title, () => { guideMode = m.mode; renderGuide(); });
      tab.className = "";
      tab.setAttribute("role", "tab");
      tab.setAttribute("aria-selected", String(m.mode === guideMode));
      return tab;
    }));
    const current = modes.find((m) => m.mode === guideMode);
    $("guideList").replaceChildren(...(current ? current.gestures : []).map((g) => {
      const li = document.createElement("li"), body = document.createElement("div");
      const title = document.createElement("strong"), badge = document.createElement("span");
      const say = document.createElement("p"), hand = document.createElement("p");
      title.textContent = g.display_name;
      badge.className = "badge";
      badge.textContent = `${g.hands}-Hand`;
      say.textContent = [...new Set([g.phrase, g.phrase_hi, g.phrase_te])].join(" / ");
      hand.className = "sub";
      hand.textContent = g.hand;
      body.append(title, badge, say, hand);
      if (g.sample) {
        body.append(button("Test in cloud", () => { $("guide").close(); setMode("phrases"); testSample(g.sample); }));
        li.append(sampleImage(g.sample));
      } else li.className = "no-sample";
      li.append(body);
      return li;
    }));
  }

  function renderSamples() {
    $("samples").replaceChildren(...modes.flatMap((m) => m.gestures).filter((g) => g.sample).map((g) => {
      const b = button(g.display_name, () => { setMode("phrases"); testSample(g.sample); });
      b.prepend(sampleImage(g.sample));
      b.dataset.key = g.gesture;
      return b;
    }));
  }

  async function loadGestures() {
    try {
      modes = (await api("/api/gestures")).data.modes;
      for (const m of modes) for (const g of m.gestures) catalog[g.gesture] = g;
      renderGuide();
      renderSamples();
    } catch (err) {
      setStatus(false);
      setTimeout(loadGestures, 5000); // the free instance may still be waking
    }
  }

  function setMode(next) {
    if (next === mode) return;
    mode = guideMode = next;
    session++; // drop replies still in flight from the old mode
    stabilizer.reset();
    last = null;
    showIdle(next === "alphabet" ? "Spell a word letter by letter. Use Space between words." : "No prediction yet");
    for (const b of $("modes").children) b.setAttribute("aria-checked", String(b.dataset.mode === next));
    renderGuide();
  }

  // ---------- wiring ----------
  $("camBtn").onclick = () => (stream ? (stopCamera(), showIdle("Camera stopped")) : startCamera());
  $("switchBtn").onclick = () => { facing = facing === "user" ? "environment" : "user"; setMirror(facing === "user"); startCamera(); };
  const setMirror = (on) => {
    video.classList.toggle("mirrored", on);
    skeleton.classList.toggle("mirrored", on && still.hidden);
    $("mirrorBtn").setAttribute("aria-pressed", String(on));
  };
  $("mirrorBtn").onclick = () => setMirror(!video.classList.contains("mirrored"));
  setMirror(true);
  video.addEventListener("resize", () => layout());
  $("skelBtn").onclick = () => {
    skeleton.hidden = !skeleton.hidden;
    $("skelBtn").textContent = skeleton.hidden ? "Skeleton Off" : "Skeleton On";
    $("skelBtn").setAttribute("aria-pressed", String(!skeleton.hidden));
  };
  for (const b of $("modes").children) b.onclick = () => setMode(b.dataset.mode);
  $("teachBtn").onclick = () => {
    $("teach").hidden = !$("teach").hidden;
    $("teachBtn").setAttribute("aria-expanded", String(!$("teach").hidden));
    if (!$("teach").hidden) { setMode("phrases"); $("teachName").focus(); }
  };
  $("teachForm").onsubmit = (e) => {
    e.preventDefault();
    const name = $("teachName").value.trim();
    if (name && !recording) startRecording(name);
  };
  renderCustom();
  $("speed").onchange = schedule;
  $("file").onchange = (e) => { if (e.target.files[0]) testImage(e.target.files[0]); e.target.value = ""; };
  $("threshold").oninput = (e) => { $("thresholdOut").textContent = `${e.target.value}%`; };
  $("lockMode").onchange = () => stabilizer.reset();
  $("lang").onchange = () => { if (last && last.gesture) $("sign").textContent = phrase(last); };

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
