const state = {
  sessionId: `sess_${Math.random().toString(36).slice(2, 10)}`,
  mode: "advanced",
  isRecording: false,
  cancelRequested: false,
  mediaRecorder: null,
  audioChunks: [],
  timerHandle: null,
  seconds: 0,
  currentAudio: null,
  abortController: null,
};

const EMOTION_MAP = {
  sad: "低落",
  nervous: "紧张",
  angry: "愤怒",
  happy: "开心",
  tired: "疲惫",
  neutral: "平静",
  calm: "平静",
  surprised: "惊讶",
  fear: "担忧",
};

const RATE_MAP = {
  slow_with_hesitation: "偏慢（带停顿）",
  slow: "偏慢",
  normal: "适中",
  fast: "偏快",
};

const SCENARIO_MAP = {
  emotional_companion: "情感陪伴与疏导",
  pressure_interview: "压力面试模拟",
  dorm_communication: "寝室非暴力沟通",
};

function translateScenario(val) {
  if (!val) return "情感陪伴与疏导";
  return SCENARIO_MAP[String(val).trim()] || val;
}

function translateEmotion(val) {
  if (!val) return "平静";
  const key = String(val).trim().toLowerCase();
  return EMOTION_MAP[key] || val;
}

function translateRate(val) {
  if (!val) return "适中";
  const key = String(val).trim().toLowerCase();
  return RATE_MAP[key] || val;
}

const els = {
  statusBadge: document.getElementById("statusBadge"),
  modeBtns: document.querySelectorAll(".mode-btn"),
  resetBtn: document.getElementById("resetBtn"),
  chatMessages: document.getElementById("chatMessages"),
  recordBtn: document.getElementById("recordBtn"),
  recordBtnText: document.getElementById("recordBtnText"),
  bargeInBtn: document.getElementById("bargeInBtn"),
  cancelRecordBtn: document.getElementById("cancelRecordBtn"),
  recordTimer: document.getElementById("recordTimer"),
  textForm: document.getElementById("textForm"),
  textInput: document.getElementById("textInput"),
  inspEmotion: document.getElementById("inspEmotion"),
  inspIntensity: document.getElementById("inspIntensity"),
  inspRate: document.getElementById("inspRate"),
  inspDuration: document.getElementById("inspDuration"),
  inspCues: document.getElementById("inspCues"),
  inspScenario: document.getElementById("inspScenario"),
  inspMode: document.getElementById("inspMode"),
  inspStrategy: document.getElementById("inspStrategy"),
  inspInstruct: document.getElementById("inspInstruct"),
  latAsr: document.getElementById("latAsr"),
  latLlm: document.getElementById("latLlm"),
  latTts: document.getElementById("latTts"),
  latTotal: document.getElementById("latTotal"),
};

async function checkHealth() {
  try {
    const resp = await fetch("/api/health");
    const data = await resp.json();
    if (data.is_demo_mode) {
      els.statusBadge.textContent = "演示模式（未配置密钥）";
      els.statusBadge.className = "badge badge-demo";
    } else {
      els.statusBadge.textContent = "实时模式";
      els.statusBadge.className = "badge badge-live";
    }
  } catch {
    els.statusBadge.textContent = "服务未连接";
    els.statusBadge.className = "badge badge-demo";
  }
}

function clearEmptyState() {
  const empty = els.chatMessages.querySelector(".empty-state");
  if (empty) empty.remove();
}

function appendUserMessage(asr) {
  clearEmptyState();
  const div = document.createElement("div");
  div.className = "msg msg-user";
  const emotionZh = asr.emotion ? translateEmotion(asr.emotion) : "";
  const rateZh = asr.speech_rate ? translateRate(asr.speech_rate) : "";
  const emotionTag = emotionZh ? `<span class="pill">情绪：${escapeHtml(emotionZh)}（${asr.emotion_intensity || 5}/10）</span>` : "";
  const rateTag = rateZh ? `<span class="pill">语速：${escapeHtml(rateZh)}</span>` : "";
  div.innerHTML = `
    ${emotionTag || rateTag ? `<div class="msg-meta">${emotionTag}${rateTag}</div>` : ""}
    <div>${escapeHtml(asr.text)}</div>
  `;
  els.chatMessages.appendChild(div);
  els.chatMessages.scrollTop = els.chatMessages.scrollHeight;
  return div;
}

function stopAssistantSpeech(markInterrupted = true) {
  if (state.abortController) {
    state.abortController.abort();
    state.abortController = null;
  }
  if (state.currentAudio) {
    const wasPlaying = !state.currentAudio.paused && !state.currentAudio.ended;
    state.currentAudio.pause();
    state.currentAudio.currentTime = 0;
    if (markInterrupted && wasPlaying) {
      const meta = state.currentAudio.closest(".msg-ai")?.querySelector(".msg-meta");
      if (meta && !meta.querySelector(".pill-interrupted")) {
        const tag = document.createElement("span");
        tag.className = "pill pill-interrupted";
        tag.textContent = "已被打断";
        meta.appendChild(tag);
      }
    }
    state.currentAudio = null;
  }
  els.bargeInBtn.hidden = true;
}

function appendAssistantMessage(data) {
  clearEmptyState();
  stopAssistantSpeech(false);

  const div = document.createElement("div");
  div.className = "msg msg-ai";
  const modeLabel = data.llm.mode === "advanced" ? "高情商模式" : "基础对照模式";
  const scenarioLabel = translateScenario(data.llm.scenario);
  div.innerHTML = `
    <div class="msg-meta">
      <span class="pill">${modeLabel}</span>
      <span class="pill">场景：${escapeHtml(scenarioLabel)}</span>
      <span class="pill">策略：${escapeHtml(data.llm.strategy)}</span>
    </div>
    <div>${escapeHtml(data.llm.reply_text)}</div>
    <audio controls autoplay src="${data.tts.audio_url}"></audio>
  `;
  els.chatMessages.appendChild(div);
  els.chatMessages.scrollTop = els.chatMessages.scrollHeight;

  const audioEl = div.querySelector("audio");
  state.currentAudio = audioEl;
  audioEl.addEventListener("play", () => {
    if (state.currentAudio === audioEl) els.bargeInBtn.hidden = false;
  });
  audioEl.addEventListener("ended", () => {
    if (state.currentAudio === audioEl) els.bargeInBtn.hidden = true;
  });
  audioEl.addEventListener("pause", () => {
    if (state.currentAudio === audioEl) els.bargeInBtn.hidden = true;
  });
}

function updateInspector(data) {
  els.inspEmotion.textContent = translateEmotion(data.asr.emotion);
  els.inspIntensity.textContent = `${data.asr.emotion_intensity ?? 5} / 10`;
  els.inspRate.textContent = translateRate(data.asr.speech_rate);
  els.inspDuration.textContent = `${data.asr.duration_sec} 秒`;
  els.inspCues.textContent = data.asr.paralinguistic_cues || "--";

  els.inspScenario.textContent = translateScenario(data.llm.scenario);
  els.inspMode.textContent = data.llm.mode === "advanced" ? "高情商模式" : "基础对照模式";
  els.inspStrategy.textContent = data.llm.strategy;
  els.inspInstruct.textContent = data.llm.tts_instruct;

  els.latAsr.textContent = `${data.latency.asr_ms} 毫秒`;
  els.latLlm.textContent = `${data.latency.llm_ms} 毫秒`;
  els.latTts.textContent = `${data.latency.tts_ms} 毫秒`;
  els.latTotal.textContent = `${data.latency.total_ms} 毫秒`;
}

function escapeHtml(str) {
  return String(str)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;");
}

async function sendVoiceBlob(blob) {
  const formData = new FormData();
  formData.append("audio", blob, "recording.webm");
  formData.append("session_id", state.sessionId);
  formData.append("mode", state.mode);
  formData.append("scenario", "auto");

  els.recordBtnText.textContent = "处理中...";
  els.recordBtn.disabled = true;
  state.abortController = new AbortController();
  try {
    const resp = await fetch("/api/chat/voice", {
      method: "POST",
      body: formData,
      signal: state.abortController.signal,
    });
    if (!resp.ok) throw new Error(await resp.text());
    const data = await resp.json();
    appendUserMessage(data.asr);
    appendAssistantMessage(data);
    updateInspector(data);
  } catch (err) {
    if (err.name !== "AbortError") {
      alert(`语音处理失败：${err.message}`);
    }
  } finally {
    state.abortController = null;
    els.recordBtn.disabled = false;
    els.recordBtnText.textContent = "点击开始录音";
  }
}

function resetRecordingUI() {
  state.isRecording = false;
  clearInterval(state.timerHandle);
  els.recordBtn.classList.remove("recording");
  els.recordBtnText.textContent = "点击开始录音";
  els.cancelRecordBtn.hidden = true;
  els.recordTimer.textContent = "00:00";
}

async function toggleRecording() {
  if (!state.isRecording) {
    // 若 AI 正在说话或处理上轮请求，点击录音直接插嘴打断
    stopAssistantSpeech(true);
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      state.audioChunks = [];
      state.cancelRequested = false;
      state.mediaRecorder = new MediaRecorder(stream);
      state.mediaRecorder.ondataavailable = (e) => {
        if (e.data.size > 0) state.audioChunks.push(e.data);
      };
      state.mediaRecorder.onstop = async () => {
        stream.getTracks().forEach((t) => t.stop());
        if (state.cancelRequested) {
          state.audioChunks = [];
          state.cancelRequested = false;
          return;
        }
        const blob = new Blob(state.audioChunks, { type: "audio/webm" });
        await sendVoiceBlob(blob);
      };
      state.mediaRecorder.start();
      state.isRecording = true;
      state.seconds = 0;
      els.recordBtn.classList.add("recording");
      els.recordBtnText.textContent = "点击停止并发送";
      els.cancelRecordBtn.hidden = false;
      state.timerHandle = setInterval(() => {
        state.seconds += 1;
        const m = String(Math.floor(state.seconds / 60)).padStart(2, "0");
        const s = String(state.seconds % 60).padStart(2, "0");
        els.recordTimer.textContent = `${m}:${s}`;
      }, 1000);
    } catch (err) {
      alert(`无法访问麦克风，请检查浏览器权限：${err.message}`);
    }
  } else {
    resetRecordingUI();
    state.mediaRecorder.stop();
  }
}

els.recordBtn.addEventListener("click", toggleRecording);

els.bargeInBtn.addEventListener("click", () => {
  stopAssistantSpeech(true);
  if (!state.isRecording) {
    toggleRecording();
  }
});

els.cancelRecordBtn.addEventListener("click", () => {
  if (!state.isRecording || !state.mediaRecorder) return;
  state.cancelRequested = true;
  resetRecordingUI();
  state.mediaRecorder.stop();
});

els.modeBtns.forEach((btn) => {
  btn.addEventListener("click", () => {
    els.modeBtns.forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    state.mode = btn.dataset.mode;
  });
});

els.resetBtn.addEventListener("click", async () => {
  stopAssistantSpeech(false);
  await fetch(`/api/session/reset?session_id=${encodeURIComponent(state.sessionId)}`, { method: "POST" });
  els.chatMessages.innerHTML = `<div class="empty-state"><h2>会话记忆已重置</h2><p>可以开始新一轮对话，或切换不同模式进行对比。</p></div>`;
});

els.textForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  const text = els.textInput.value.trim();
  if (!text) return;

  els.textInput.value = "";
  const payload = {
    session_id: state.sessionId,
    text,
    mode: state.mode,
    scenario: "auto",
  };
  const userBubble = appendUserMessage({ text });

  try {
    const resp = await fetch("/api/chat/text", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (!resp.ok) throw new Error(await resp.text());
    const data = await resp.json();
    const emotionZh = translateEmotion(data.asr.emotion);
    const rateZh = translateRate(data.asr.speech_rate);
    const metaHtml = `<div class="msg-meta"><span class="pill">情绪：${escapeHtml(emotionZh)}（${data.asr.emotion_intensity}/10）</span><span class="pill">语速：${escapeHtml(rateZh)}</span></div>`;
    userBubble.innerHTML = `${metaHtml}<div>${escapeHtml(data.asr.text)}</div>`;
    appendAssistantMessage(data);
    updateInspector(data);
  } catch (err) {
    alert(`请求失败：${err.message}`);
  }
});

checkHealth();
