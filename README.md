# 高情商端对端语音对话模型

基于阿里云百炼 `qwen3-asr-flash` → `qwen-plus` → `qwen3-tts-instruct-flash` 构建的端到端语音交互系统，支持副语言情绪感知、多轮对话记忆、可控语气语音合成以及 **Baseline vs 高情商进阶版** 一键切换对比。

## 1. 环境准备

- Python 3.10+
- FFmpeg（用于将浏览器录音转码为 `16kHz` 单声道 `WAV`）
- 阿里云百炼 API Key

安装依赖：

```bash
pip install -r backend/requirements.txt
```

## 2. 配置阿里云百炼 API Key

复制环境变量模板：

```bash
copy .env.example .env
```

编辑 `.env`，将 `DASHSCOPE_API_KEY` 替换为你在阿里云百炼控制台申请的真实 Key。
> **安全提示**：`.env` 已加入 `.gitignore`，严禁将真实 API Key 提交至 Git 仓库或写入汇报材料。
> 若暂未配置真实 Key，系统会自动进入 **本地演示模式（Demo Mode）**，可完整体验前端交互、情绪模拟与评测流程。

## 3. 启动系统

在项目根目录执行：

```bash
uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8000 --reload
```

启动后访问：`http://127.0.0.1:8000`

- **语音输入**：点击“点击开始录音”（需在浏览器中允许麦克风权限），停止后自动走完 `ASR → LLM → TTS` 链路并播放合成语音。
- **快捷文本调试**：可直接在底部输入框选择模拟情绪并发送文本，快速验证不同场景下的策略与语气指令差异。
- **接口文档**：`http://127.0.0.1:8000/docs`

## 4. 运行批量对比评测

```bash
python eval/run_benchmark.py
```

脚本会读取 `eval/test_cases.json`，自动对比 Baseline 与高情商进阶模式，并将结果导出至 `runtime/eval_out/comparison_results.csv` 供盲测打分（MOS 评分）与图表绘制使用。

## 5. 云端部署（长期公开访问与手机扫码）

本项目已内置 `Dockerfile`、`.dockerignore` 与 `render.yaml`，支持直接部署到任意支持 Docker 的云平台（如阿里云 ECS / 轻量应用服务器、Render、Railway、Hugging Face Spaces）：

1. **上传代码到 GitHub / Gitee**（`.gitignore` 已屏蔽 `.env`，切勿上传真实密钥）。
2. **在云平台创建 Docker Web 服务**，并在平台后台的 **环境变量（Environment Variables）** 中配置：
   - `DASHSCOPE_API_KEY`：你的阿里云百炼 API Key
   - `ASR_MODEL`：`qwen3-asr-flash`
   - `LLM_MODEL`：`qwen-flash`
   - `TTS_MODEL`：`qwen3-tts-flash`
3. **阿里云服务器本地 Docker 启动示例**：
   ```bash
   docker build -t high-eq-voice .
   docker run -d -p 8000:8000 --env-file .env --name high-eq-voice high-eq-voice
   ```
   配合 Nginx 配置 HTTPS 域名证书后，即可将 `https://你的域名` 生成二维码，供手机扫码直接录音使用。

