"""自动化批量对比评测脚本：对比 Baseline 与高情商进阶模式在相同语料下的输出差异。"""

import csv
import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR / "backend"))

from app.config import RUNTIME_DIR, settings  # noqa: E402
from app.schemas import ASRResult  # noqa: E402
from app.services.llm_service import clear_session, generate_reply  # noqa: E402
from app.services.tts_service import synthesize_speech  # noqa: E402


def main() -> None:
    cases_path = Path(__file__).parent / "test_cases.json"
    cases = json.loads(cases_path.read_text(encoding="utf-8"))

    out_dir = RUNTIME_DIR / "eval_out"
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "comparison_results.csv"

    print(f"当前运行模式: {'演示模式 (Demo)' if settings.is_demo_mode else '百炼实时模式 (Live)'}")
    print(f"共加载 {len(cases)} 条评测用例，开始批量对比...\n")

    rows = []
    for case in cases:
        asr = ASRResult(
            text=case["text"],
            emotion=case["emotion"],
            speech_rate=case["speech_rate"],
            duration_sec=3.5,
        )

        # 1. Baseline 对照组
        clear_session(f"eval_base_{case['id']}")
        base_llm = generate_reply(
            session_id=f"eval_base_{case['id']}",
            asr=asr,
            mode="baseline",
            scenario=case["scenario"],
        )
        base_tts = synthesize_speech(base_llm)

        # 2. 高情商进阶组
        clear_session(f"eval_adv_{case['id']}")
        adv_llm = generate_reply(
            session_id=f"eval_adv_{case['id']}",
            asr=asr,
            mode="advanced",
            scenario=case["scenario"],
        )
        adv_tts = synthesize_speech(adv_llm)

        rows.append({
            "id": case["id"],
            "scenario": case["scenario"],
            "emotion": case["emotion"],
            "input_text": case["text"],
            "baseline_reply": base_llm.reply_text,
            "baseline_audio": base_tts.file_path,
            "advanced_strategy": adv_llm.strategy,
            "advanced_reply": adv_llm.reply_text,
            "advanced_tts_instruct": adv_llm.tts_instruct,
            "advanced_audio": adv_tts.file_path,
        })
        print(f"[{case['id']}] ({case['emotion']}) 对比完成 -> 策略: {adv_llm.strategy}")

    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"\n评测结果已保存至: {csv_path}")


if __name__ == "__main__":
    main()
