"""LLM 服务：多轮记忆管理、Baseline/高情商进阶模式切换与 TTS 语气指令生成。"""

import json
from typing import Dict, List

from openai import OpenAI

from ..config import settings
from ..schemas import ASRResult, DialogueMode, LLMResult, ScenarioType

# 内存级多轮对话历史：{ session_id: [ {"role": ..., "content": ...}, ... ] }
_SESSION_HISTORY: Dict[str, List[dict]] = {}
MAX_HISTORY_TURNS = 12

SCENARIO_PROMPTS: Dict[str, str] = {
    "emotional_companion": (
        "【情感陪伴与实际问题解决】你是一位高情商且极度务实的学长/学姐伙伴。"
        "严禁空洞鸡汤和打太极（禁止只说“别慌”“慢慢来”“深呼吸”“相信自己”等无效安慰）。"
        "你的回复必须遵循『1 句精准共情（不超过 20 字，直击对方卡点）+ 2 条立即可执行的硬核解决办法』：\n"
        "- 例如英语阅读错得多：直接给出“今晚只精翻错题里长难句最多的 1 篇，把生词标出来明天早上背”的具体动作；\n"
        "- 例如答辩 PPT 没做完：直接按优先级帮他砍掉次要页面，给出“先保住核心结论和实验数据页，用一页三点法速成”的救急方案。\n"
        "语言口语化但干货满满，控制在 3~5 句话。"
    ),
    "pressure_interview": (
        "【压力面试模拟与硬核指正】你是一位严厉且专业的资深技术面试官。"
        "不要敷衍夸奖或打太极。如果用户回答空泛（如“抗压能力还可以”）、或声音紧张犹豫，"
        "你要一针见血地指出他回答的致命漏洞，并直接给出『1 个犀利追问 + 1 句高分回答示范思路（如用数据/STAR 法则具体怎么改）』。"
    ),
    "dorm_communication": (
        "【寝室与团队沟通实战】你是一位擅长解决宿舍/小组冲突的沟通教练。"
        "不要只说“理解你很委屈”，必须直接给出：\n"
        "1. 一句不到 15 字的情绪承接；\n"
        "2. 一段可以直接复制发微信或当面开口的高情商话术（既有明确底线和截止时间，又给对方留台阶）；\n"
        "3. 如果对方不配合时的备选推进动作（如直接拉表分工或找宿管/老师协调）。"
    ),
}

AUTO_SCENARIO_GUIDE = (
    "首先根据用户当前话语及上下文情境，自动判断最匹配的场景标签（scenario 字段，三选一）：\n"
    "- pressure_interview：用户在练习面试、自我介绍、回答技术/项目/实习问题，或明确要求模拟面试。\n"
    "- dorm_communication：用户提到室友、宿舍、寝室作息/卫生/噪音摩擦或同学人际沟通冲突。\n"
    "- emotional_companion：除上述两类外的所有日常倾诉、学习/答辩焦虑、情绪低落或通用高情商陪伴。\n"
    "然后严格扮演该场景对应的角色与高情商策略进行回复：\n"
    + "\n".join(SCENARIO_PROMPTS.values())
)


def _infer_demo_scenario(text: str) -> str:
    """演示模式下根据文本关键词自动推断场景。"""
    if any(k in text for k in ["面试", "实习", "项目", "抗压", "hr", "HR", "自我介绍"]):
        return "pressure_interview"
    if any(k in text for k in ["室友", "宿舍", "寝室", "早八", "开麦", "垃圾"]):
        return "dorm_communication"
    return "emotional_companion"


def clear_session(session_id: str) -> None:
    """清空指定会话的多轮记忆。"""
    _SESSION_HISTORY.pop(session_id, None)


def get_session_turns(session_id: str) -> int:
    """返回当前会话已累积的消息条数。"""
    return len(_SESSION_HISTORY.get(session_id, []))


def analyze_text_emotion(text: str) -> ASRResult:
    """当使用纯文本输入时，由千问模型自动分析话语中的心情、情绪强度与语气特征（无需用户手动选择）。"""
    if settings.is_demo_mode:
        return ASRResult(
            text=text,
            emotion="nervous",
            emotion_intensity=7,
            speech_rate="normal",
            paralinguistic_cues="文本语义透出明显紧绷与焦虑感（演示模式）",
            duration_sec=0.0,
        )

    client = OpenAI(
        api_key=settings.DASHSCOPE_API_KEY,
        base_url=settings.DASHSCOPE_BASE_URL,
    )
    completion = client.chat.completions.create(
        model=settings.LLM_MODEL,
        messages=[
            {
                "role": "system",
                "content": (
                    "你是情绪感知分析器。请根据用户这句话的用词、标点与语境，衡量说话人的真实心情，"
                    "严格只输出 JSON："
                    '{"emotion":"sad/nervous/angry/happy/tired/neutral之一",'
                    '"emotion_intensity":1到10的整数,'
                    '"speech_rate":"slow_with_hesitation/normal/fast之一",'
                    '"paralinguistic_cues":"用12~25字概括隐含的语气与心理状态"}'
                ),
            },
            {"role": "user", "content": text},
        ],
        temperature=0.2,
    )
    raw = (completion.choices[0].message.content or "").strip()
    cleaned = raw.removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        parsed = {}

    emotion = str(parsed.get("emotion") or "neutral")
    try:
        intensity = max(1, min(10, int(parsed.get("emotion_intensity", 5))))
    except (TypeError, ValueError):
        intensity = 5
    speech_rate = str(parsed.get("speech_rate") or "normal")
    cues = str(parsed.get("paralinguistic_cues") or f"千问文本情绪分析: {emotion}")

    return ASRResult(
        text=text,
        emotion=emotion,
        emotion_intensity=intensity,
        speech_rate=speech_rate,
        paralinguistic_cues=cues,
        duration_sec=0.0,
    )


def _build_demo_reply(
    asr: ASRResult,
    mode: DialogueMode,
    scenario: ScenarioType,
) -> LLMResult:
    """本地演示模式下生成高区分度的 Baseline vs 进阶版模拟输出。"""
    resolved_scenario = _infer_demo_scenario(asr.text) if scenario == "auto" else scenario
    if mode == "baseline":
        return LLMResult(
            mode="baseline",
            scenario=resolved_scenario,
            strategy="基础常规问答",
            reply_text=f"收到你的内容：「{asr.text}」。建议你先列出待办事项，按优先级逐项完成，保持规律作息。",
            tts_instruct="语速适中，语气平稳客观，无明显情绪起伏",
            voice=settings.TTS_VOICE,
        )

    if resolved_scenario == "pressure_interview":
        return LLMResult(
            mode="advanced",
            scenario=resolved_scenario,
            strategy="高压追问引导",
            reply_text="我注意到你刚才停顿了很久，抗压能力不能只靠口头表态。请直接告诉我一个具体项目里，你在截止前两小时遇到线上故障是怎么处理的？",
            tts_instruct="语气冷静严肃、语速偏快、带有明显的质疑与追问压迫感",
            voice="Ryan",
        )
    if resolved_scenario == "dorm_communication":
        return LLMResult(
            mode="advanced",
            scenario=resolved_scenario,
            strategy="非暴力沟通重构",
            reply_text="先深呼吸消消气，直接冲过去说肯定伤感情。你可以试着这样笑着开口：『哥们，我明早有早八现在实在有点顶不住了，咱们这局打完能不能先开静音呀？』",
            tts_instruct="语气温和友善、略带轻松幽默感、示范委婉沟通的口吻",
            voice=settings.TTS_VOICE,
        )

    return LLMResult(
        mode="advanced",
        scenario=resolved_scenario,
        strategy="共情安抚与陪伴",
        reply_text="听得出你今天真的扛了很大压力，声音里都有点紧绷了。先别急着否定自己，允许自己今晚先喘口气，哪怕只解决眼前最小的一件事就够了。",
        tts_instruct="语气温柔舒缓、语速偏慢、充满真诚的理解与安抚感",
        voice=settings.TTS_VOICE,
    )


# 复用 OpenAI 兼容客户端连接池，减少 TLS 握手耗时
_OPENAI_CLIENT: OpenAI | None = None
_GEMINI_CLIENT: OpenAI | None = None


def _get_llm_client_and_model() -> tuple[OpenAI, str]:
    """若配置了 GEMINI_API_KEY 则优先使用 Gemini 智能体，否则使用阿里云百炼模型。"""
    global _OPENAI_CLIENT, _GEMINI_CLIENT
    if settings.has_gemini_key:
        if _GEMINI_CLIENT is None:
            _GEMINI_CLIENT = OpenAI(
                api_key=settings.GEMINI_API_KEY,
                base_url=settings.GEMINI_BASE_URL,
            )
        return _GEMINI_CLIENT, settings.GEMINI_MODEL

    if _OPENAI_CLIENT is None:
        _OPENAI_CLIENT = OpenAI(
            api_key=settings.DASHSCOPE_API_KEY,
            base_url=settings.DASHSCOPE_BASE_URL,
        )
    return _OPENAI_CLIENT, settings.LLM_MODEL


def _get_openai_client() -> OpenAI:
    client, _ = _get_llm_client_and_model()
    return client


def generate_text_turn(
    session_id: str,
    text: str,
    mode: DialogueMode = "advanced",
    scenario: ScenarioType = "emotional_companion",
) -> tuple[ASRResult, LLMResult]:
    """单次 LLM 调用同时完成文本情绪衡量与高情商回复生成，消除多余往返延迟。"""
    history = _SESSION_HISTORY.setdefault(session_id, [])

    if settings.is_demo_mode:
        asr = analyze_text_emotion(text)
        llm = _build_demo_reply(asr, mode, scenario)
        history.append({"role": "user", "content": text})
        history.append({"role": "assistant", "content": llm.reply_text})
        return asr, llm

    client, active_model = _get_llm_client_and_model()

    if mode == "baseline":
        resolved_base_scenario = _infer_demo_scenario(text) if scenario == "auto" else scenario
        completion = client.chat.completions.create(
            model=active_model,
            messages=[
                {"role": "system", "content": "你是一个普通的语音助手，请用简短、客观、平铺直叙的语言回答用户的问题。"},
                {"role": "user", "content": text},
            ],
            temperature=0.7,
        )
        reply_text = (completion.choices[0].message.content or "").strip()
        asr = ASRResult(text=text, emotion="neutral", emotion_intensity=5, speech_rate="normal", paralinguistic_cues="基础模式未启用情绪感知", duration_sec=0.0)
        llm = LLMResult(mode="baseline", scenario=resolved_base_scenario, strategy="基础单轮问答", reply_text=reply_text, tts_instruct="语速适中，语气平稳客观", voice=settings.TTS_VOICE)
        return asr, llm

    scenario_instruction = AUTO_SCENARIO_GUIDE if scenario == "auto" else SCENARIO_PROMPTS[scenario]
    system_prompt = (
        f"{scenario_instruction}\n"
        "请先判断情境场景并衡量用户心情与强度，再给出真正能解决问题的务实高情商回复（严禁空洞打太极），严格只输出 JSON（不要 Markdown 代码块）：\n"
        '{"scenario":"emotional_companion/pressure_interview/dorm_communication之一",'
        '"emotion":"sad/nervous/angry/happy/tired/neutral之一","emotion_intensity":1到10的整数,'
        '"speech_rate":"slow_with_hesitation/normal/fast之一","paralinguistic_cues":"12~24字概括隐含语气",'
        '"strategy":"4~8字中文策略名","reply_text":"务实有干货的口语化回复(3~5句)",'
        f'"tts_instruct":"中文自然语言语气指令","voice":"{settings.TTS_VOICE}"}}'
    )
    messages = [{"role": "system", "content": system_prompt}]
    messages.extend(history[-(MAX_HISTORY_TURNS * 2):])
    messages.append({"role": "user", "content": text})

    completion = client.chat.completions.create(model=active_model, messages=messages, temperature=0.7)
    raw = (completion.choices[0].message.content or "").strip()
    cleaned = raw.removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    try:
        p = json.loads(cleaned)
    except json.JSONDecodeError:
        p = {}

    detected_scenario = str(p.get("scenario") or "").strip()
    if detected_scenario not in SCENARIO_PROMPTS:
        detected_scenario = _infer_demo_scenario(text) if scenario == "auto" else scenario

    emotion = str(p.get("emotion") or "neutral")
    try:
        intensity = max(1, min(10, int(p.get("emotion_intensity", 5))))
    except (TypeError, ValueError):
        intensity = 5
    speech_rate = str(p.get("speech_rate") or "normal")
    cues = str(p.get("paralinguistic_cues") or f"语义情绪感知：{emotion}")
    reply_text = str(p.get("reply_text") or raw)
    strategy = str(p.get("strategy") or "共情安抚")
    tts_instruct = str(p.get("tts_instruct") or "语气温和自然，富有同理心")
    voice = str(p.get("voice") or settings.TTS_VOICE)

    history.append({"role": "user", "content": text})
    history.append({"role": "assistant", "content": reply_text})
    if len(history) > MAX_HISTORY_TURNS * 2:
        _SESSION_HISTORY[session_id] = history[-(MAX_HISTORY_TURNS * 2):]

    return (
        ASRResult(text=text, emotion=emotion, emotion_intensity=intensity, speech_rate=speech_rate, paralinguistic_cues=cues, duration_sec=0.0),
        LLMResult(mode="advanced", scenario=detected_scenario, strategy=strategy, reply_text=reply_text, tts_instruct=tts_instruct, voice=voice),
    )


def generate_reply(
    session_id: str,
    asr: ASRResult,
    mode: DialogueMode = "advanced",
    scenario: ScenarioType = "auto",
) -> LLMResult:
    """结合多轮记忆与副语言情绪特征生成回复及 TTS 语气指令。"""
    history = _SESSION_HISTORY.setdefault(session_id, [])

    if settings.is_demo_mode:
        result = _build_demo_reply(asr, mode, scenario)
        history.append({"role": "user", "content": asr.text})
        history.append({"role": "assistant", "content": result.reply_text})
        if len(history) > MAX_HISTORY_TURNS * 2:
            _SESSION_HISTORY[session_id] = history[-(MAX_HISTORY_TURNS * 2):]
        return result

    client, active_model = _get_llm_client_and_model()

    if mode == "baseline":
        resolved_base_scenario = _infer_demo_scenario(asr.text) if scenario == "auto" else scenario
        system_prompt = (
            "你是一个普通的语音助手，请用简短、客观、平铺直叙的语言回答用户的问题，不需要特别的情感安抚或语气变化。"
        )
        user_content = asr.text
        messages = [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_content}]
        completion = client.chat.completions.create(
            model=active_model,
            messages=messages,
            temperature=0.7,
        )
        reply_text = (completion.choices[0].message.content or "").strip()
        return LLMResult(
            mode="baseline",
            scenario=resolved_base_scenario,
            strategy="基础单轮问答",
            reply_text=reply_text,
            tts_instruct="语速适中，语气平稳客观",
            voice=settings.TTS_VOICE,
        )

    # 进阶模式：自动情境识别 + 多轮记忆 + 副语言情绪感知 + 务实解决方案输出
    scenario_instruction = AUTO_SCENARIO_GUIDE if scenario == "auto" else SCENARIO_PROMPTS[scenario]
    system_prompt = (
        f"{scenario_instruction}\n"
        "请严格以 JSON 格式输出（禁止空洞打太极，必须给出具体行动或可复制话术），不要包含多余的 Markdown 代码块标记，字段如下：\n"
        '{"scenario": "emotional_companion/pressure_interview/dorm_communication之一", '
        '"strategy": "简短中文策略名称（4~8个字，如共情拆解、话术重构）", "reply_text": "务实有干货的口语化回复(3~5句)", '
        '"tts_instruct": "给语音合成模型的中文自然语言语气指令(如语速/情绪/停顿)", '
        f'"voice": "{settings.TTS_VOICE}"}}'
    )
    enriched_user_input = (
        f"【用户语音转写】{asr.text}\n"
        f"【副语言感知】情绪={asr.emotion}（强度 {asr.emotion_intensity}/10）, "
        f"语速={asr.speech_rate}, 声学特征={asr.paralinguistic_cues}, 时长={asr.duration_sec}s"
    )

    messages = [{"role": "system", "content": system_prompt}]
    messages.extend(history[-(MAX_HISTORY_TURNS * 2):])
    messages.append({"role": "user", "content": enriched_user_input})

    completion = client.chat.completions.create(
        model=active_model,
        messages=messages,
        temperature=0.7,
    )
    raw_content = (completion.choices[0].message.content or "").strip()

    # 清理可能包裹的 ```json ... ```
    cleaned = raw_content.removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    try:
        parsed = json.loads(cleaned)
        detected_scenario = str(parsed.get("scenario") or "").strip()
        if detected_scenario not in SCENARIO_PROMPTS:
            detected_scenario = _infer_demo_scenario(asr.text) if scenario == "auto" else scenario
        reply_text = parsed.get("reply_text", raw_content)
        strategy = parsed.get("strategy", "共情安抚")
        tts_instruct = parsed.get("tts_instruct", "语气温和自然，富有同理心")
        voice = parsed.get("voice", settings.TTS_VOICE)
    except json.JSONDecodeError:
        detected_scenario = _infer_demo_scenario(asr.text) if scenario == "auto" else scenario
        reply_text = raw_content
        strategy = "共情安抚"
        tts_instruct = "语气温和自然，语速适中"
        voice = settings.TTS_VOICE

    history.append({"role": "user", "content": enriched_user_input})
    history.append({"role": "assistant", "content": reply_text})
    if len(history) > MAX_HISTORY_TURNS * 2:
        _SESSION_HISTORY[session_id] = history[-(MAX_HISTORY_TURNS * 2):]

    return LLMResult(
        mode="advanced",
        scenario=detected_scenario,
        strategy=strategy,
        reply_text=reply_text,
        tts_instruct=tts_instruct,
        voice=voice,
    )
