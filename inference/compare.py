"""So các file report_*.json: tốc độ, độ dài, trích nguồn và lỗi chữ.

    python inference/compare.py report_t4_hf.json report_l4_vllm.json
"""
import json
import re
import statistics
import sys

sys.stdout.reconfigure(encoding="utf-8")
ID_RE = re.compile(r"\b[a-z]+_\d{3}\b")
ODD_RE = re.compile(r"Triển hiện|Triển khai các đốm|\b(?:CONDITIONS|SYMPTOMS|CAUSES|TREATMENT|PREVENTION)\b")

for path in sys.argv[1:] or sys.exit(__doc__):
    with open(path, encoding="utf-8") as f:
        rows = json.load(f)
    first = list({r["class_id"]: r for r in reversed(rows)}.values())   # lần đầu của mỗi bệnh
    secs = [(r["class_id"], key, "\n".join(items)) for r in first for key, items in r["sections"].items()]
    no_cite = [s for s in secs if not ID_RE.search(s[2])]
    treat = [s for s in secs if s[1] == "dieu_tri"]
    odd = [(c, k, ODD_RE.search(t).group()) for c, k, t in secs if ODD_RE.search(t)]
    print(f"\n=== {path}")
    print(f"LLM p50, mọi lần          : {statistics.median(r['llm_sec'] for r in rows):.2f} s")
    print(f"LLM p50, lần đầu mỗi bệnh : {statistics.median(r['llm_sec'] for r in first):.2f} s")
    print(f"Tổng độ dài {len(first)} báo cáo    : {sum(len(t) for *_, t in secs)} ký tự")
    print(f"Mục không có mã nguồn     : {len(no_cite)}/{len(secs)}")
    print(f"  riêng mục điều trị      : {sum(s in no_cite for s in treat)}/{len(treat)}")
    print(f"Mục có chữ lỗi            : {len(odd)} {odd or ''}")
