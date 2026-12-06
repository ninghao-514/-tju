"""应用配置管理：从根目录 .env 加载阿里云百炼 API Key 与模型参数。"""

from pathlib import Path
import os
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parents[2]
ENV_PATH = BASE_DIR / ".env"
RUNTIME_DIR = BASE_DIR / "runtime"
AUDIO_OUT_DIR = RUNTIME_DIR / "audio_out"
LOG_DIR = RUNTIME_DIR / "logs"

# 加载 .env（若不存在则回退到系统环境变量）
load_dotenv(dotenv_path=ENV_PATH, override=False)

AUDIO_OUT_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)


class Settings:
    """集中管理应用运行时配置。"""

    DASHSCOPE_API_KEY: str = os.getenv("DASHSCOPE_API_KEY", "").strip()
    DASHSCOPE_BASE_URL: str = os.getenv(
        "DASHSCOPE_BASE_URL",
        "https://dashscope.aliyuncs.com/compatible-mode/v1",
    )
    ASR_MODEL: str = os.getenv("ASR_MODEL", "qwen3-asr-flash")
    LLM_MODEL: str = os.getenv("LLM_MODEL", "qwen-plus")
    TTS_MODEL: str = os.getenv("TTS_MODEL", "qwen3-tts-flash")
    TTS_VOICE: str = os.getenv("TTS_VOICE", "Cherry")

    APP_HOST: str = os.getenv("APP_HOST", "127.0.0.1")
    APP_PORT: int = int(os.getenv("APP_PORT", "8000"))
    DEMO_MODE: str = os.getenv("DEMO_MODE", "auto").lower()

    @property
    def is_demo_mode(self) -> bool:
        """判断是否启用本地模拟模式（未配置有效 API Key 时自动开启）。"""
        if self.DEMO_MODE == "true":
            return True
        if self.DEMO_MODE == "false":
            return False
        return (
            not self.DASHSCOPE_API_KEY
            or self.DASHSCOPE_API_KEY == "your_dashscope_api_key_here"
        )


settings = Settings()
