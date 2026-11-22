"""Các hàm xử lý chuỗi thuần Python (không cần GPU) - lấy nguyên logic từ notebook rag-c1-c4-test.
Tách riêng để chạy unit test trong CI mà không phải cài torch."""
import re
import unicodedata

from .config import CLASS_ID

KEYWORDS = [
    ("Leaf_Rhizoctonia", [r"rhizoctonia", r"web blight"]),
    ("Leaf_Colletotrichum", [r"thán thư", r"colletotrichum", r"anthracnose"]),
    ("Leaf_Phomopsis", [r"phomopsis"]),
    ("Leaf_Algal", [r"tảo", r"đốm rong", r"algal"]),
    ("Leaf_Healthy", [r"khỏe", r"khoẻ", r"healthy"]),
    ("Leaf_Blight", [r"cháy lá", r"\bblight\b"]),
]
SYMPTOM_PAT = r"nhận biết|nhận diện|triệu chứng|biểu hiện|dấu hiệu|trông|có phải|giống bệnh"
TREAT_PAT = r"thuốc|hoạt chất|điều trị|\btrị\b|xử lý"
ID_RE = r"\b[a-z]+_\d{3}\b"   # mã đoạn, ví dụ algal_001
OFFICIAL = {
    "Sổ tay VietGAP – Cục Trồng trọt",
    "Kỷ yếu ĐH Cần Thơ – Viện CAQ miền Nam 2024",
    "Tạp chí KH-CN Nông nghiệp VN 2016",
    "Data in Brief 2025",
    "Viện Cây ăn quả miền Nam (SOFRI)",
}


def nfc(s):
    return unicodedata.normalize("NFC", str(s)).lower().strip()


def vlm_label_to_class(text):
    """Câu trả lời phân loại của VLM -> class_id (None nếu không xác định được)."""
    t = nfc(text)
    for name, cid in CLASS_ID.items():
        if nfc(name) in t:
            return cid
    t2 = t.replace("web blight", " rhizoctonia ")
    hits = [c for c, pats in KEYWORDS if any(re.search(p, t2) for p in pats)]
    if "Leaf_Blight" in hits and len(hits) > 1:
        hits.remove("Leaf_Blight")
    return hits[0] if len(hits) == 1 else None


def use_desc_for(question):
    """Chỉ thêm mô tả của VLM vào truy vấn khi câu hỏi về triệu chứng (chế độ 'auto' trong bài)."""
    return bool(re.search(SYMPTOM_PAT, str(question).lower()))


def build_query(disease_name, description, question):
    parts = [f"Bệnh: {disease_name}"]
    if description and use_desc_for(question):
        parts.append(f"Mô tả: {description}")
    parts.append(f"Câu hỏi: {question}")
    return "\n".join(parts)


def is_treatment(question):
    return bool(re.search(TREAT_PAT, str(question).lower()))


def doc_text(d):
    """Văn bản dùng để embed / rerank: có tên bệnh + nhóm nội dung."""
    return f"{d['disease']} | {d['section']}: {d['content']}"


def short_source(src):
    """Nhãn nguồn ngắn đưa vào ngữ cảnh để LLM biết nguồn nào chính thống."""
    src = str(src)
    if "Cục Trồng trọt" in src:
        return "Sổ tay VietGAP – Cục Trồng trọt"
    if "Kỷ yếu" in src:
        return "Kỷ yếu ĐH Cần Thơ – Viện CAQ miền Nam 2024"
    if "Tạp chí Khoa học Công nghệ Nông nghiệp" in src:
        return "Tạp chí KH-CN Nông nghiệp VN 2016"
    if "Data in Brief" in src:
        return "Data in Brief 2025"
    if "sofri" in src.lower():
        return "Viện Cây ăn quả miền Nam (SOFRI)"
    return "Trang thông tin doanh nghiệp/khác"


def official_first(ranked, question):
    """Câu hỏi điều trị: đoạn điều trị/phòng ngừa từ nguồn chính thống lên trước, giữ thứ tự trong mỗi nhóm."""
    if not is_treatment(question):
        return ranked
    return sorted(ranked, key=lambda t: not (t[0].get("nguon_chinh_thong")
                                             and t[0]["section"] in ("treatment", "prevention")))


def build_context(hits):
    if not hits:
        return "(không có)"
    return "\n\n".join(
        f"[{p['id']}] ({p['section']} | nguồn: {short_source(p['source'])}"
        f"{' – chính thống' if p.get('nguon_chinh_thong') else ''})\n{p['content']}"
        for p, _ in hits)


def citation_check(answer, hits):
    """Đếm trích dẫn và kiểm tra mã có nằm trong ngữ cảnh không (để báo cáo, không sửa câu trả lời)."""
    cited = re.findall(ID_RE, answer)
    valid = {p["id"] for p, _ in hits}
    return {
        "n_cited": len(cited),
        "n_invalid": sum(c not in valid for c in cited),
        "invalid_ids": sorted({c for c in cited if c not in valid}),
        "unused_ids": sorted(valid - set(cited)),
        "says_not_found": "không đề cập" in answer.lower(),
    }


def to_items(answer):
    """Câu trả lời dạng gạch đầu dòng -> danh sách ý (để giao diện hiển thị từng dòng)."""
    lines = [l.strip() for l in str(answer).splitlines() if l.strip()]
    items = [re.sub(r"^[-•*]\s*", "", l) for l in lines if re.match(r"^[-•*]", l)]
    return items or lines


def cited_ids(texts):
    """Các mã đoạn được trích trong danh sách câu trả lời, giữ thứ tự xuất hiện."""
    seen = []
    for t in texts:
        for c in re.findall(ID_RE, t):
            if c not in seen:
                seen.append(c)
    return seen
