const PRESETS = {
  podcast: `سلام رفقا! خوش اومدید به یه اپیزود دیگه از پادکستِ ما.
امروز می‌خوایم درباره یه موضوعِ خیلی جذاب صحبت کنیم: چطور هوش مصنوعی داره دنیای ساختِ محتوا و یوتیوب رو توی سالِ ۱۴۰۵ زیر و رو می‌کنه؟

راستش رو بخواید، دیگه برای شروع کردن نیاز به استودیوی میلیونی نیست؛ فقط کافیه ایدهٔ خوب و سیستمِ درست داشته باشید!`,
  youtube: `بچه‌ها سلام! اگه فقط ده دقیقه وقت بذارید، امروز یکی از مهم‌ترین ویدیوهای یوتیوبِ انگلیسی رو براتون خلاصه کردم که دیدتون رو به کار و درآمد عوض می‌کنه.
بزن بریم سراغِ اصلِ ماجرا!`,
  story: `در دلِ شب، وقتی شهر در سکوتِ کامل فرو رفته بود، صدایِ یک پیامِ کوتاه همه چیز رو تغییر داد. هیچ‌کس فکرش رو نمی‌کرد این تصمیمِ ساده، نقطهٔ شروعِ بزرگ‌ترین ماجراجویی زندگی‌اش باشه!`,
};

const state = {
  voices: [],
  selectedVoiceId: null,
  mode: "chatterbox",
  draftBlob: null,
  draftFilename: "recording.webm",
  mediaRecorder: null,
  recStream: null,
  recStart: 0,
  recInterval: null,
  audioCtx: null,
  rafId: null,
  pollTimer: null,
  activeJobId: null,
  modelStatus: { chatterbox: {}, higgs: {} },
};

const $ = (id) => document.getElementById(id);

function showToast(msg) {
  const t = $("toast");
  t.textContent = msg;
  t.classList.remove("hidden");
  clearTimeout(t._timer);
  t._timer = setTimeout(() => t.classList.add("hidden"), 3200);
}

function updateStats() {
  const txt = $("scriptInput").value.trim();
  const chars = txt.length;
  const words = txt ? txt.split(/\s+/).length : 0;
  const sec = Math.round(words / 2.3);
  $("charCount").textContent = `${chars.toLocaleString("fa-IR")} کاراکتر`;
  $("wordCount").textContent = `${words.toLocaleString("fa-IR")} کلمه`;
  $("estDuration").textContent = `زمان تقریبی: ~${sec.toLocaleString("fa-IR")} ثانیه`;
}

function exagLabel(v) {
  if (v <= 0.43) return `${v.toFixed(2)} (رسمی)`;
  if (v <= 0.60) return `${v.toFixed(2)} (پادکستی)`;
  return `${v.toFixed(2)} (پرانرژی)`;
}

function updateModeUI() {
  document.querySelectorAll(".seg-btn").forEach((b) => {
    b.classList.toggle("active", b.dataset.mode === state.mode);
  });
  $("chatExagWrap").style.opacity = state.mode === "higgs" ? "0.4" : "1";
  $("higgsTempWrap").style.opacity = state.mode === "chatterbox" ? "0.4" : "1";
}

async function fetchStatus() {
  try {
    const res = await fetch("/api/status");
    const data = await res.json();
    state.modelStatus = data;
    setPill($("pillChat"), data.chatterbox);
    setPill($("pillHiggs"), data.higgs);
    if (data.active_job && !state.activeJobId) {
      $("btnGenerate").disabled = true;
      $("btnGenText").textContent = "در حال تولید صدا...";
      $("liveBadge").classList.remove("hidden");
      $("progressPanel").classList.remove("hidden");
      pollJob(data.active_job);
    }
  } catch (_) {}
}

function setPill(el, info) {
  el.classList.remove("ready", "downloading");
  const s = el.querySelector(".pill-state");
  if (info.ready) {
    el.classList.add("ready");
    s.textContent = info.mlx ? "آماده (MLX)" : "آماده";
  } else if (info.downloading) {
    el.classList.add("downloading");
    s.textContent = "در حال دانلود...";
  } else {
    s.textContent = "دانلود در اولین اجرا";
  }
}

async function loadVoices() {
  const res = await fetch("/api/voices");
  const { voices } = await res.json();
  state.voices = voices;
  if (!voices.find((v) => v.id === state.selectedVoiceId)) {
    state.selectedVoiceId = voices[0]?.id || null;
  }
  renderVoices();
}

function renderVoices() {
  const box = $("voicesList");
  if (!state.voices.length) {
    box.innerHTML = `<div class="empty-mini">هنوز صدایی ذخیره نشده — با میکروفون ضبط کن یا فایل آپلود کن.</div>`;
    return;
  }
  box.innerHTML = "";
  for (const v of state.voices) {
    const row = document.createElement("div");
    row.className = `voice-item ${v.id === state.selectedVoiceId ? "selected" : ""}`;
    row.onclick = (e) => {
      if (e.target.closest("button, audio")) return;
      state.selectedVoiceId = v.id;
      renderVoices();
    };
    row.innerHTML = `
      <div class="voice-info">
        <span class="voice-name">${escapeHtml(v.name)}</span>
        <span class="voice-sub">${v.duration_s} ثانیه${v.ref_text ? " • " + escapeHtml(v.ref_text) : ""}</span>
      </div>
      <div class="voice-actions">
        <audio controls src="${v.url}"></audio>
        <button type="button" class="btn-ghost btn-xs" data-del="${v.id}">حذف</button>
      </div>
    `;
    row.querySelector("[data-del]").onclick = async (e) => {
      e.stopPropagation();
      await fetch(`/api/voices/${v.id}`, { method: "DELETE" });
      await loadVoices();
      showToast("صدا حذف شد.");
    };
    box.appendChild(row);
  }
}

function setDraftAudio(blob, filename) {
  state.draftBlob = blob;
  state.draftFilename = filename;
  $("draftFileName").textContent = filename;
  $("draftAudio").src = URL.createObjectURL(blob);
  $("draftVoiceBox").classList.remove("hidden");
}

function clearDraft() {
  state.draftBlob = null;
  $("draftAudio").removeAttribute("src");
  $("draftVoiceBox").classList.add("hidden");
  $("fileInput").value = "";
}

async function toggleRecording() {
  if (state.mediaRecorder && state.mediaRecorder.state === "recording") {
    state.mediaRecorder.stop();
    return;
  }
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    state.recStream = stream;
    const chunks = [];
    const mr = new MediaRecorder(stream);
    state.mediaRecorder = mr;

    mr.ondataavailable = (e) => e.data.size && chunks.push(e.data);
    mr.onstop = () => {
      clearInterval(state.recInterval);
      cancelAnimationFrame(state.rafId);
      state.recStream?.getTracks().forEach((t) => t.stop());
      state.audioCtx?.close();
      $("btnRecord").classList.remove("recording");
      $("recordLabel").textContent = "شروع ضبط با میکروفون";
      const mime = mr.mimeType || "audio/webm";
      const ext = mime.includes("mp4") ? "m4a" : mime.includes("ogg") ? "ogg" : "webm";
      const blob = new Blob(chunks, { type: mime });
      setDraftAudio(blob, `ضبط_میکروفون_${new Date().toLocaleTimeString("fa-IR")}.${ext}`);
    };

    // Live level meter
    state.audioCtx = new AudioContext();
    const src = state.audioCtx.createMediaStreamSource(stream);
    const analyser = state.audioCtx.createAnalyser();
    analyser.fftSize = 256;
    src.connect(analyser);
    const buf = new Uint8Array(analyser.frequencyBinCount);
    const ctx = $("levelCanvas").getContext("2d");
    const draw = () => {
      analyser.getByteTimeDomainData(buf);
      let peak = 0;
      for (let i = 0; i < buf.length; i++) peak = Math.max(peak, Math.abs(buf[i] - 128) / 128);
      ctx.clearRect(0, 0, 160, 28);
      ctx.fillStyle = peak > 0.85 ? "#ef4444" : "#f59e0b";
      ctx.fillRect(0, 6, Math.min(160, peak * 220), 16);
      state.rafId = requestAnimationFrame(draw);
    };
    draw();

    mr.start();
    state.recStart = Date.now();
    $("btnRecord").classList.add("recording");
    $("recordLabel").textContent = "توقف ضبط (پیشنهاد: ۱۰ ثانیه)";
    state.recInterval = setInterval(() => {
      const s = Math.floor((Date.now() - state.recStart) / 1000);
      $("recTimer").textContent = `00:${String(s).padStart(2, "0")}`;
      if (s >= 15 && mr.state === "recording") mr.stop();
    }, 250);
  } catch (err) {
    showToast("دسترسی به میکروفون رد شد یا در دسترس نیست.");
  }
}

async function saveDraftVoice() {
  if (!state.draftBlob) return;
  const fd = new FormData();
  fd.append("file", state.draftBlob, state.draftFilename);
  fd.append("name", $("voiceNameInput").value || "صدای من");
  fd.append("ref_text", $("voiceRefTextInput").value || "");
  $("btnSaveVoice").disabled = true;
  try {
    const res = await fetch("/api/voices", { method: "POST", body: fd });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "خطا در ذخیره صدا");
    state.selectedVoiceId = data.id;
    clearDraft();
    await loadVoices();
    showToast(`صدای «${data.name}» (${data.duration_s} ثانیه) ذخیره شد.`);
  } catch (e) {
    showToast(e.message);
  } finally {
    $("btnSaveVoice").disabled = false;
  }
}

function licenseHint(model) {
  // Short summaries of each model card's licence. Not legal advice: check the model card before publishing.
  if (model === "chatterbox") return "لایسنس MIT (طبق کارت مدل) — قبل از انتشار کارت مدل را چک کن";
  if (model === "higgs") return "برای محتوای کریتورها (حتی درآمدزا) آزاد است، به شرط ذکر واضح «Boson AI's Higgs Audio»؛ بقیهٔ کاربردها غیرتجاری";
  return "لایسنس Apache-2.0 (طبق کارت مدل mlx-community) — قبل از انتشار کارت مدل را چک کن";
}

function renderResultCards(results) {
  return results.map((r) => `
    <div class="result-card">
      <div class="result-top">
        <span class="result-title">${escapeHtml(r.label)}</span>
        <div class="result-meta">
          <span>مدت صدا: ${r.duration_s}s</span>
          <span>زمان ساخت: ${r.elapsed_s}s</span>
          <span>RTF: ${r.rtf}x</span>
        </div>
      </div>
      <audio controls src="${r.url}"></audio>
      <div class="result-foot">
        <span class="hint">${licenseHint(r.model)}</span>
        <a class="dl-link" href="${r.url}" download="${r.filename}">دانلود WAV ⬇</a>
      </div>
    </div>
  `).join("");
}

async function loadHistory() {
  const res = await fetch("/api/history");
  const { history } = await res.json();
  $("historyCount").textContent = `${history.length.toLocaleString("fa-IR")} مورد`;
  const box = $("historyList");
  if (!history.length) {
    box.innerHTML = `<div class="empty-mini">هنوز تستی ذخیره نشده است.</div>`;
    return;
  }
  box.innerHTML = "";
  for (const h of history) {
    const el = document.createElement("div");
    el.className = "history-item";
    el.innerHTML = `
      <div class="result-top">
        <strong>${escapeHtml(h.voice_name)}</strong>
        <button type="button" class="btn-ghost btn-xs" data-del="${h.id}">حذف</button>
      </div>
      <div class="history-text">${escapeHtml(h.text)}</div>
      ${h.results.map((r) => `
        <div class="result-meta"><strong>${escapeHtml(r.label)}</strong> • ${r.duration_s}s (${r.elapsed_s}s) • <a class="dl-link" href="${r.url}" download="${r.filename}">دانلود</a></div>
        <audio controls src="${r.url}"></audio>
      `).join("")}
    `;
    el.querySelector("[data-del]").onclick = async () => {
      await fetch(`/api/history/${h.id}`, { method: "DELETE" });
      await loadHistory();
    };
    box.appendChild(el);
  }
}

async function startGenerate() {
  if (!state.selectedVoiceId) {
    showToast("اول یک صدای مرجع ضبط یا آپلود و ذخیره کن!");
    return;
  }
  const text = $("scriptInput").value.trim();
  if (!text) {
    showToast("متن فارسی رو بنویس!");
    return;
  }
  if ((state.mode === "higgs" || state.mode === "both") && state.modelStatus.higgs?.downloading) {
    showToast("Higgs v3 هنوز در حال دانلوده — الان می‌تونی فقط Chatterbox رو تست کنی!");
  }

  $("btnGenerate").disabled = true;
  $("btnGenText").textContent = "در حال تولید صدا...";
  $("liveBadge").classList.remove("hidden");
  $("progressPanel").classList.remove("hidden");
  $("logBox").textContent = "";

  try {
    const res = await fetch("/api/generate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        voice_id: state.selectedVoiceId,
        text,
        mode: state.mode,
        exaggeration: parseFloat($("chatExag").value),
        higgs_temp: parseFloat($("higgsTemp").value),
      }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "خطا در شروع تولید");
    pollJob(data.job_id);
  } catch (e) {
    showToast(e.message);
    resetGenButton();
  }
}

function pollJob(jobId) {
  state.activeJobId = jobId;
  clearInterval(state.pollTimer);
  const tick = async () => {
    try {
      const res = await fetch(`/api/jobs/${jobId}`);
      if (!res.ok) {
        clearInterval(state.pollTimer);
        state.activeJobId = null;
        resetGenButton();
        $("progressPanel").classList.add("hidden");
        return;
      }
      const job = await res.json();
      $("progressModel").textContent = job.current_model ? `در حال اجرا: ${job.current_model}` : "در صف / نهایی‌سازی...";
      $("logBox").textContent = (job.logs || []).join("\n");
      $("logBox").scrollTop = $("logBox").scrollHeight;
      if (job.results?.length) {
        $("currentResults").innerHTML = renderResultCards(job.results);
      }
      if (job.state === "done" || job.state === "error" || job.state === "cancelled") {
        clearInterval(state.pollTimer);
        state.activeJobId = null;
        resetGenButton();
        $("progressPanel").classList.add("hidden");
        if (job.state === "done") {
          showToast("تولید صدا با موفقیت انجام شد!");
          await loadHistory();
        } else if (job.state === "cancelled") {
          showToast("تولید صدا متوقف شد.");
          await loadHistory();
        } else {
          showToast(job.error || "خطا در تولید صدا");
        }
      }
    } catch (_) {}
  };
  tick();
  state.pollTimer = setInterval(tick, 1000);
}

async function cancelActiveJob() {
  if (!state.activeJobId) return;
  try {
    await fetch(`/api/jobs/${state.activeJobId}/cancel`, { method: "POST" });
    showToast("در حال توقف...");
  } catch (_) {}
}

function resetGenButton() {
  $("btnGenerate").disabled = false;
  $("btnGenText").textContent = "ساخت صدای کلون‌شده";
  $("liveBadge").classList.add("hidden");
}

function escapeHtml(s) {
  return String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

// Wire up events
$("scriptInput").value = PRESETS.podcast;
updateStats();
updateModeUI();
$("scriptInput").addEventListener("input", updateStats);
$("btnRecord").addEventListener("click", toggleRecording);
$("btnCancelDraft").addEventListener("click", clearDraft);
$("btnSaveVoice").addEventListener("click", saveDraftVoice);
$("btnGenerate").addEventListener("click", startGenerate);
$("btnCancelJob").addEventListener("click", cancelActiveJob);

$("higgsTemp").addEventListener("input", (e) => { $("higgsTempVal").textContent = parseFloat(e.target.value).toFixed(2); });
$("chatExag").addEventListener("input", (e) => { $("chatExagVal").textContent = exagLabel(parseFloat(e.target.value)); });

document.querySelectorAll(".seg-btn").forEach((b) => {
  b.addEventListener("click", () => { state.mode = b.dataset.mode; updateModeUI(); });
});

document.querySelectorAll(".chip").forEach((c) => {
  c.addEventListener("click", () => {
    $("scriptInput").value = PRESETS[c.dataset.preset] || "";
    updateStats();
  });
});

document.querySelectorAll(".dia-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    const ta = $("scriptInput");
    const pos = ta.selectionStart ?? ta.value.length;
    const ch = btn.dataset.char;
    ta.value = ta.value.slice(0, pos) + ch + ta.value.slice(ta.selectionEnd ?? pos);
    ta.focus();
    ta.selectionStart = ta.selectionEnd = pos + ch.length;
    updateStats();
  });
});

$("fileInput").addEventListener("change", (e) => {
  const f = e.target.files?.[0];
  if (f) setDraftAudio(f, f.name);
});
const dz = $("dropzone");
dz.addEventListener("dragover", (e) => { e.preventDefault(); dz.classList.add("dragover"); });
dz.addEventListener("dragleave", () => dz.classList.remove("dragover"));
dz.addEventListener("drop", (e) => {
  e.preventDefault();
  dz.classList.remove("dragover");
  const f = e.dataTransfer.files?.[0];
  if (f) setDraftAudio(f, f.name);
});

fetchStatus();
setInterval(fetchStatus, 6000);
loadVoices();
loadHistory();
