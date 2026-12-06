FROM python:3.12-slim

# 安装 ffmpeg（用于浏览器录音转码为 16kHz 单声道 WAV）
RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# 先安装依赖以利用 Docker 构建缓存
COPY backend/requirements.txt /app/backend/requirements.txt
RUN pip install --no-cache-dir -r /app/backend/requirements.txt

# 复制后端、前端与评测代码（.env 已由 .dockerignore 排除）
COPY backend /app/backend
COPY frontend /app/frontend
COPY eval /app/eval

# 运行时目录
RUN mkdir -p /app/runtime/audio_out /app/runtime/logs

ENV PYTHONUNBUFFERED=1

# 兼容云平台动态注入的 PORT（如 Render/Railway/HF Spaces），默认 8000
EXPOSE 8000
CMD ["sh", "-c", "uvicorn app.main:app --app-dir backend --host 0.0.0.0 --port ${PORT:-8000}"]
