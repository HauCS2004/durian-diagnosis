"""Đo thời gian viết báo cáo (/api/report) của web đã deploy và lưu câu trả lời để so chất lượng.

    python inference/bench_report.py https://...modal.run ten-cau-hinh
Dùng kết quả nhận diện mẫu, nên KHÔNG gồm thời gian VLM đọc ảnh.
"""
import json
import statistics
import sys
import time
import urllib.request

CLASSES = ["Leaf_Algal", "Leaf_Blight", "Leaf_Phomopsis", "Leaf_Rhizoctonia", "Leaf_Colletotrichum"]
ROUNDS = 4


def report(url, cls):
    body = {"question": "", "vlm": {
        "class_id": cls, "attributes": {"mức độ": "trung bình"},
        "description": "Trên lá có nhiều vết tổn thương màu nâu, phân bố rải rác."}}
    req = urllib.request.Request(url + "/api/report", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=900) as r:
        out = json.load(r)
    out["client_sec"] = time.perf_counter() - t0
    return out


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    url, name = sys.argv[1].rstrip("/"), sys.argv[2]
    print("Làm nóng (không tính vào kết quả)...")
    report(url, CLASSES[0])
    rows = []
    for i in range(ROUNDS):
        for cls in CLASSES:
            r = report(url, cls)
            rows.append({"class_id": cls, **r})
            print(f"  {len(rows):>2}/{ROUNDS * len(CLASSES)} {cls:<20} LLM {r['llm_sec']:.1f} s")
    print(f"\n{name}: {len(rows)} báo cáo")
    for key in ("llm_sec", "retrieval_sec", "client_sec"):
        v = [r[key] for r in rows]
        print(f"  {key:<14} p50 {statistics.median(v):6.2f} s | "
              f"p95 {statistics.quantiles(v, n=100, method='inclusive')[94]:6.2f} s")
    path = f"report_{name}.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=1)
    print("Đã lưu câu trả lời vào", path)


if __name__ == "__main__":
    main()
