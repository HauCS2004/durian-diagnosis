"""Lấy 3 câu hỏi cố định (đúng câu VLM đã được fine-tune) từ test.jsonl -> data/vlm_questions.json.

    python scripts/extract_vlm_questions.py path/to/data_new/test.jsonl
"""
import json
import sys
from pathlib import Path

src = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data_new/test.jsonl")
rows = [json.loads(l) for l in src.open(encoding="utf-8") if l.strip()]
questions = {t: next(r["question"] for r in rows if r["task"] == t) for t in ("disease", "attributes", "description")}
out = Path(__file__).resolve().parent.parent / "data" / "vlm_questions.json"
out.write_text(json.dumps(questions, ensure_ascii=False, indent=2), encoding="utf-8")
print("Đã ghi", out)
print(json.dumps(questions, ensure_ascii=False, indent=2))
