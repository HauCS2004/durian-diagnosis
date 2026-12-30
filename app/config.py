"""Cấu hình chung. File này KHÔNG import torch để phần web (không có GPU) dùng được."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# ---------- Đường dẫn ----------
KB_PATH = Path(os.environ.get("KB_PATH", ROOT / "data" / "RAG_v9.json"))
VLM_QUESTIONS_PATH = Path(os.environ.get("VLM_QUESTIONS_PATH", ROOT / "data" / "vlm_questions.json"))
ADAPTER_PATH = os.environ.get("ADAPTER_PATH", str(ROOT / "models" / "qwen2.5-vl-durian-neutral"))
STATIC_DIR = Path(os.environ.get("STATIC_DIR", ROOT / "static"))

# ---------- Mô hình (giữ nguyên như notebook đánh giá) ----------
VLM_BASE = "Qwen/Qwen2.5-VL-3B-Instruct"
EMB_NAME = "BAAI/bge-m3"
RERANK_NAME = "BAAI/bge-reranker-v2-m3"
LLM_NAME = "Qwen/Qwen2.5-7B-Instruct"

# ---------- Cách chạy LLM ----------
# "hf": model.generate() trong cùng GPU (mặc định, như bài báo) | "vllm": gọi server ở inference/vllm_server.py
LLM_BACKEND = os.environ.get("LLM_BACKEND", "hf")
VLLM_URL = os.environ.get("VLLM_URL", "")

# ---------- Tham số (cấu hình C3: dense + reranker) ----------
TOP_K = 5                 # số đoạn đưa vào LLM
N_CAND = 20               # số ứng viên đưa vào reranker
USE_DISEASE_FILTER = True  # chỉ tìm trong đoạn của bệnh mà VLM nhận ra
OFFICIAL_FIRST = True      # câu hỏi điều trị: đưa đoạn nguồn chính thống lên trước
TAU = 0.87                 # ngưỡng cảnh báo độ tin cậy (chọn trên tập validation)
IMAGE_SIZE = 400           # ảnh huấn luyện là 400 x 400
VLM_MAXTOK = {"disease": 32, "attributes": 160, "description": 160}
LLM_MAX_NEW_TOKENS = 500
SECTION_MAX_NEW_TOKENS = 320   # mỗi mục trong báo cáo chẩn đoán (ngắn để nhanh)
SECTION_STYLE = " (Trả lời ngắn gọn, tối đa 4 gạch đầu dòng.)"   # chỉ thêm vào câu lệnh cho LLM, không dùng để truy xuất

# Các mục của báo cáo chẩn đoán: (khóa, câu hỏi dùng để truy xuất + viết mục đó)
SECTIONS_DISEASE = [
    ("trieu_chung", "Triệu chứng nhận biết bệnh này trên lá là gì?"),
    ("nguyen_nhan", "Bệnh này do đâu gây ra và phát sinh trong điều kiện nào?"),
    ("dieu_tri", "Cách điều trị bệnh này, dùng hoạt chất thuốc gì?"),
    ("phong_ngua", "Cần làm gì để phòng ngừa bệnh này?"),
]
SECTIONS_HEALTHY = [
    ("trieu_chung", "Lá sầu riêng khỏe mạnh có đặc điểm gì để nhận biết?"),
    ("phong_ngua", "Cần chăm sóc thế nào để lá luôn khỏe và phòng bệnh?"),
]

DEFAULT_QUESTION = "Bệnh này là gì và nên xử lý thế nào?"
MAX_UPLOAD_BYTES = 8 * 1024 * 1024
MAX_QUESTION_CHARS = 500

# Nhãn VLM (đúng như đáp án trong jsonl) -> class_id
CLASS_ID = {
    "Bệnh tảo lá (Algal Leaf Spot)": "Leaf_Algal",
    "Bệnh cháy lá (Leaf Blight)": "Leaf_Blight",
    "Bệnh Phomopsis (Phomopsis Leaf Blight)": "Leaf_Phomopsis",
    "Bệnh Rhizoctonia (Web Blight)": "Leaf_Rhizoctonia",
    "Bệnh thán thư (Colletotrichum / Anthracnose)": "Leaf_Colletotrichum",
    "Lá khỏe mạnh (Healthy)": "Leaf_Healthy",
}
# class_id -> tên bệnh trong RAG_v9.json
RAG_NAME = {
    "Leaf_Algal": "Bệnh đốm rong (Algal Leaf Spot)",
    "Leaf_Blight": "Bệnh cháy lá (Blight)",
    "Leaf_Phomopsis": "Bệnh đốm lá (Phomopsis Leaf Spot)",
    "Leaf_Rhizoctonia": "Bệnh Rhizoctonia (Web Blight)",
    "Leaf_Colletotrichum": "Bệnh thán thư (Colletotrichum sp.)",
    "Leaf_Healthy": "Lá khỏe mạnh (Healthy)",
}
