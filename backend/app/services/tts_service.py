"""TTS 服务：调用 qwen3-tts-instruct-flash 进行语气指令可控的情感语音合成。"""

import math
import struct
import uuid
import wave
from pathlib import Path

import dashscope
import httpx

from ..config import AUDIO_OUT_DIR, settings
from ..schemas import LLMResult, TTSResult

# 复用持久 HTTP 连接池并绕过本地代理，大幅降低音频下载延迟
_HTTP_CLIENT = httpx.Client(trust_env=False, timeout=30.0)


def _generate_demo_chime_wav(out_path: Path, is_advanced: bool) -> None:
    """在未配置真实 API Key 的演示模式下生成可正常播放的提示音 WAV。"""
    sample_rate = 16000
    duration = 0.55
    freq = 523.25 if is_advanced else 392.0  # C5 vs G4 区分模式
    num_samples = int(sample_rate * duration)

    with wave.open(str(out_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        frames = bytearray()
        for i in range(num_samples):
            t = i / sample_rate
            envelope = math.exp(-4.0 * t)
            sample = int(12000 * envelope * math.sin(2 * math.pi * freq * t))
            frames.extend(struct.pack("<h", sample))
        wf.writeframes(bytes(frames))


def synthesize_speech(llm: LLMResult) -> TTSResult:
    """根据 LLM 生成的文本与语气指令合成语音并保存到本地 runtime/audio_out/。"""
    file_id = uuid.uuid4().hex[:12]

    if settings.is_demo_mode:
        filename = f"tts_{file_id}.wav"
        out_path = AUDIO_OUT_DIR / filename
        _generate_demo_chime_wav(out_path, is_advanced=(llm.mode == "advanced"))
        return TTSResult(
            audio_url=f"/audio/{filename}",
            file_path=str(out_path),
        )

    client = dashscope.Client(api_key=settings.DASHSCOPE_API_KEY)
    tts_kwargs = dict(
        text=llm.reply_text,
        voice=llm.voice or settings.TTS_VOICE,
        language_type="Chinese",
        extra_input={"instructions": llm.tts_instruct, "optimize_instructions": False},
    )
    try:
        result = client.audio.tts.http.synthesize(model=settings.TTS_MODEL, **tts_kwargs)
    except dashscope.errors.BadRequestError as exc:
        if "Model not exist" in str(exc) and settings.TTS_MODEL != "qwen3-tts-flash":
            result = client.audio.tts.http.synthesize(model="qwen3-tts-flash", **tts_kwargs)
        else:
            raise

    audio_url_remote = getattr(result, "audio_url", None)
    if not audio_url_remote:
        raise RuntimeError(f"TTS 合成未返回有效音频 URL: {result}")

    filename = f"tts_{file_id}.wav"
    out_path = AUDIO_OUT_DIR / filename
    resp = _HTTP_CLIENT.get(audio_url_remote)
    resp.raise_for_status()
    out_path.write_bytes(resp.content)

    return TTSResult(
        audio_url=f"/audio/{filename}",
        file_path=str(out_path),
    )
