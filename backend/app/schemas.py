"""Pydantic 数据契约定义，严格对应 ASR → LLM → TTS 三段式接口协议。"""

from typing import Literal, Optional
from pydantic import BaseModel, Field


DialogueMode = Literal["baseline", "advanced"]
ScenarioType = Literal["emotional_companion", "pressure_interview", "dorm_communication"]


class ASRResult(BaseModel):
    """ASR 与副语言感知模块输出：转写文本、模型原生情绪标签、情绪强度与声学副语言特征。"""

    text: str = Field(..., description="识别出的用户文本")
    emotion: str = Field(default="neutral", description="模型识别的情绪标签，如 sad/nervous/angry/happy/tired/neutral")
    emotion_intensity: int = Field(default=5, ge=1, le=10, description="情绪强度评分（1~10）")
    speech_rate: str = Field(default="normal", description="语速与停顿特征")
    paralinguistic_cues: str = Field(default="语气平稳", description="千问音频模型提取的语气、停顿、气息等副语言特征")
    duration_sec: float = Field(default=0.0, description="音频时长（秒）")


class LLMResult(BaseModel):
    """LLM 模块输出：高情商回复文本与 TTS 语气控制指令。"""

    mode: DialogueMode
    scenario: ScenarioType
    strategy: str = Field(..., description="当前采用的对话策略标签")
    reply_text: str = Field(..., description="生成给用户的回复文本")
    tts_instruct: str = Field(..., description="驱动 TTS 的自然语言语气控制指令")
    voice: str = Field(..., description="目标说话人音色")


class TTSResult(BaseModel):
    """TTS 模块输出：本地音频访问路径。"""

    audio_url: str = Field(..., description="合成音频的 HTTP 访问路径")
    file_path: str = Field(..., description="音频在本地磁盘的保存路径")


class LatencyMetrics(BaseModel):
    """各阶段耗时统计（毫秒）。"""

    asr_ms: int
    llm_ms: int
    tts_ms: int
    total_ms: int


class ChatResponse(BaseModel):
    """端到端对话完整响应。"""

    session_id: str
    is_demo_mode: bool
    asr: ASRResult
    llm: LLMResult
    tts: TTSResult
    latency: LatencyMetrics


class TextChatRequest(BaseModel):
    """纯文本调试请求：跳过录音，由千问模型自动分析文本情绪并串联 LLM + TTS 链路。"""

    session_id: str = "default"
    text: str
    emotion: Optional[str] = None
    speech_rate: Optional[str] = None
    mode: DialogueMode = "advanced"
    scenario: ScenarioType = "emotional_companion"
