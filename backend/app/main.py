"""FastAPI 网关入口：提供端到端语音对话、纯文本调试、会话重置及前端静态资源托管。"""

import time
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .config import AUDIO_OUT_DIR, BASE_DIR, settings
from .schemas import ASRResult, ChatResponse, DialogueMode, LatencyMetrics, ScenarioType, TextChatRequest
from .services.asr_service import transcribe_audio
from .services.llm_service import clear_session, generate_reply, generate_text_turn, get_session_turns
from .services.tts_service import synthesize_speech

app = FastAPI(
    title="高情商端对端语音对话模型",
    description="基于阿里云百炼 qwen3-asr-flash → qwen-plus → qwen3-tts-instruct-flash 的全链路系统",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# 挂载合成音频目录与前端静态资源
app.mount("/audio", StaticFiles(directory=str(AUDIO_OUT_DIR)), name="audio")

FRONTEND_DIR = BASE_DIR / "frontend"
if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


@app.get("/")
async def index():
    """返回前端交互首页。"""
    index_file = FRONTEND_DIR / "index.html"
    if not index_file.exists():
        return {"message": "前端页面尚未创建，请先访问 /docs 查看 API 文档"}
    return FileResponse(str(index_file))


@app.get("/api/health")
async def health():
    """健康检查与当前运行模式状态。"""
    return {
        "status": "ok",
        "is_demo_mode": settings.is_demo_mode,
        "models": {
            "asr": settings.ASR_MODEL,
            "llm": settings.LLM_MODEL,
            "tts": settings.TTS_MODEL,
        },
    }


@app.post("/api/chat/voice", response_model=ChatResponse)
async def chat_voice(
    audio: UploadFile = File(...),
    session_id: str = Form("default"),
    mode: DialogueMode = Form("advanced"),
    scenario: ScenarioType = Form("emotional_companion"),
):
    """端到端语音对话接口：接收音频文件，串联 ASR → LLM → TTS 并返回全链路结果。"""
    t0 = time.perf_counter()
    raw_bytes = await audio.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="上传的音频文件为空")

    try:
        t_asr_start = time.perf_counter()
        asr_res = transcribe_audio(raw_bytes, filename=audio.filename or "recording.webm")
        asr_ms = int((time.perf_counter() - t_asr_start) * 1000)

        t_llm_start = time.perf_counter()
        llm_res = generate_reply(session_id=session_id, asr=asr_res, mode=mode, scenario=scenario)
        llm_ms = int((time.perf_counter() - t_llm_start) * 1000)

        t_tts_start = time.perf_counter()
        tts_res = synthesize_speech(llm_res)
        tts_ms = int((time.perf_counter() - t_tts_start) * 1000)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"语音链路处理失败: {exc}") from exc

    total_ms = int((time.perf_counter() - t0) * 1000)
    return ChatResponse(
        session_id=session_id,
        is_demo_mode=settings.is_demo_mode,
        asr=asr_res,
        llm=llm_res,
        tts=tts_res,
        latency=LatencyMetrics(asr_ms=asr_ms, llm_ms=llm_ms, tts_ms=tts_ms, total_ms=total_ms),
    )


@app.post("/api/chat/text", response_model=ChatResponse)
async def chat_text(req: TextChatRequest):
    """纯文本调试接口：单次调用完成文本情绪衡量与高情商回复，再合成语音。"""
    t0 = time.perf_counter()
    try:
        t_llm_start = time.perf_counter()
        if req.emotion:
            asr_res = ASRResult(
                text=req.text,
                emotion=req.emotion,
                emotion_intensity=7 if req.emotion != "neutral" else 5,
                speech_rate=req.speech_rate or "normal",
                paralinguistic_cues=f"指定情绪测试: {req.emotion}",
                duration_sec=0.0,
            )
            llm_res = generate_reply(session_id=req.session_id, asr=asr_res, mode=req.mode, scenario=req.scenario)
        else:
            asr_res, llm_res = generate_text_turn(session_id=req.session_id, text=req.text, mode=req.mode, scenario=req.scenario)
        llm_ms = int((time.perf_counter() - t_llm_start) * 1000)

        t_tts_start = time.perf_counter()
        tts_res = synthesize_speech(llm_res)
        tts_ms = int((time.perf_counter() - t_tts_start) * 1000)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"文本调试链路失败: {exc}") from exc

    total_ms = int((time.perf_counter() - t0) * 1000)
    return ChatResponse(
        session_id=req.session_id,
        is_demo_mode=settings.is_demo_mode,
        asr=asr_res,
        llm=llm_res,
        tts=tts_res,
        latency=LatencyMetrics(asr_ms=0, llm_ms=llm_ms, tts_ms=tts_ms, total_ms=total_ms),
    )


@app.post("/api/session/reset")
async def reset_session(session_id: str = "default"):
    """清空指定会话的多轮记忆。"""
    clear_session(session_id)
    return {"status": "reset", "session_id": session_id, "turns": get_session_turns(session_id)}
