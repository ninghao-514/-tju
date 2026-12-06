"""ASR 与副语言情绪感知服务：使用千问原生音频模型自动识别文本、情绪、强度与声学副语言特征。"""

import json
import re
import subprocess
import tempfile
import wave
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, Tuple

import dashscope

from ..config import settings
from ..schemas import ASRResult


def convert_to_wav_16k(raw_bytes: bytes, suffix: str = ".webm") -> Tuple[bytes, float]:
    """使用 ffmpeg 将任意前端录音格式转换为 16kHz 单声道 PCM WAV，并计算时长。"""
    with tempfile.TemporaryDirectory() as tmpdir:
        in_path = Path(tmpdir) / f"input{suffix}"
        out_path = Path(tmpdir) / "output.wav"
        in_path.write_bytes(raw_bytes)

        cmd = [
            "ffmpeg",
            "-y",
            "-i",
            str(in_path),
            "-ar",
            "16000",
            "-ac",
            "1",
            "-c:a",
            "pcm_s16le",
            str(out_path),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0 or not out_path.exists():
            raise RuntimeError(f"FFmpeg 音频转码失败: {proc.stderr[-300:]}")

        wav_bytes = out_path.read_bytes()
        with wave.open(str(out_path), "rb") as wf:
            frames = wf.getnframes()
            rate = wf.getframerate() or 16000
            duration_sec = round(frames / float(rate), 2)

        return wav_bytes, duration_sec


def _safe_parse_json(raw_text: str) -> Dict[str, Any]:
    """容错解析模型返回的 JSON 文本（兼容字段末尾偶发多余字符）。"""
    cleaned = raw_text.removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        # 修复偶发的数字后带字母（如 5q -> 5）
        fixed = re.sub(r'(:\s*\d+)[a-zA-Z]+', r'\1', cleaned)
        try:
            return json.loads(fixed)
        except json.JSONDecodeError:
            return {}


def _analyze_paralinguistics(wav_path: Path) -> Dict[str, Any]:
    """调用 qwen-audio-turbo-latest 直接聆听音频，衡量情绪、强度与声学副语言特征。"""
    prompt = (
        "请仔细聆听这段语音的语调、语速、停顿、气息和情绪状态，严格只输出一个 JSON 对象："
        '{"emotion":"sad/nervous/angry/happy/tired/neutral之一",'
        '"emotion_intensity":1到10的整数,'
        '"speech_rate":"slow_with_hesitation/normal/fast之一",'
        '"paralinguistic_cues":"用15~30字描述声音中的语气、停顿、颤抖或情绪起伏"}'
    )
    resp = dashscope.MultiModalConversation.call(
        model="qwen-audio-turbo-latest",
        messages=[
            {
                "role": "user",
                "content": [
                    {"audio": f"file://{wav_path.resolve()}"},
                    {"text": prompt},
                ],
            }
        ],
    )
    if getattr(resp, "status_code", 200) != 200:
        return {}
    choices = (resp.output or {}).get("choices") or []
    if not choices:
        return {}
    contents = choices[0].get("message", {}).get("content") or []
    raw_text = "".join(item.get("text", "") for item in contents if isinstance(item, dict))
    return _safe_parse_json(raw_text)


def transcribe_audio(raw_bytes: bytes, filename: str = "recording.webm") -> ASRResult:
    """将用户语音转写为文本，并由千问音频模型自动衡量情绪、强度与副语言特征。"""
    suffix = Path(filename).suffix or ".webm"
    wav_bytes, duration_sec = convert_to_wav_16k(raw_bytes, suffix=suffix)

    if settings.is_demo_mode:
        return ASRResult(
            text="其实我今天真的有点撑不住了，忙了一整天感觉什么都没搞定，心里特别慌。",
            emotion="nervous",
            emotion_intensity=7,
            speech_rate="slow_with_hesitation",
            paralinguistic_cues="语速偏慢且伴随明显停顿，声线略显紧绷低沉",
            duration_sec=duration_sec or 3.8,
        )

    dashscope.api_key = settings.DASHSCOPE_API_KEY

    with tempfile.TemporaryDirectory() as tmpdir:
        wav_path = Path(tmpdir) / "norm_16k.wav"
        wav_path.write_bytes(wav_bytes)
        file_uri = f"file://{wav_path.resolve()}"

        def _call_asr():
            return dashscope.MultiModalConversation.call(
                model=settings.ASR_MODEL,
                messages=[{"role": "user", "content": [{"audio": file_uri}]}],
                asr_options={"enable_itn": True},
            )

        def _call_para():
            try:
                return _analyze_paralinguistics(wav_path)
            except Exception:
                return {}

        # 并行执行语音转写与声学副语言情绪分析，将 ASR 阶段耗时减半
        with ThreadPoolExecutor(max_workers=2) as pool:
            asr_future = pool.submit(_call_asr)
            para_future = pool.submit(_call_para)
            asr_resp = asr_future.result()
            para = para_future.result()

        if getattr(asr_resp, "status_code", 200) != 200:
            raise RuntimeError(f"ASR 调用失败: {getattr(asr_resp, 'message', asr_resp)}")

        choices = (asr_resp.output or {}).get("choices") or []
        msg = choices[0].get("message", {}) if choices else {}
        contents = msg.get("content") or []
        text = "".join(item.get("text", "") for item in contents if isinstance(item, dict)).strip()

        annotations = msg.get("annotations") or []
        native_emotion = "neutral"
        for ann in annotations:
            if isinstance(ann, dict) and ann.get("emotion"):
                native_emotion = ann["emotion"]
                break

    emotion = str(para.get("emotion") or native_emotion or "neutral").strip()
    try:
        intensity = max(1, min(10, int(para.get("emotion_intensity", 5 if emotion == "neutral" else 7))))
    except (TypeError, ValueError):
        intensity = 5 if emotion == "neutral" else 7

    speech_rate = str(para.get("speech_rate") or "normal").strip()
    paralinguistic_cues = str(
        para.get("paralinguistic_cues") or f"千问原生情绪感知: {emotion}"
    ).strip()

    return ASRResult(
        text=text or "（未检测到清晰语音内容）",
        emotion=emotion,
        emotion_intensity=intensity,
        speech_rate=speech_rate,
        paralinguistic_cues=paralinguistic_cues,
        duration_sec=duration_sec,
    )
