"""Unit test cho phần xử lý chuỗi - chạy trong CI, không cần GPU."""
from app.text_utils import (build_context, build_query, citation_check, is_treatment, official_first,
                            short_source, use_desc_for, vlm_label_to_class)


def test_label_exact():
    assert vlm_label_to_class("Bệnh thán thư (Colletotrichum / Anthracnose)") == "Leaf_Colletotrichum"
    assert vlm_label_to_class("Lá khỏe mạnh (Healthy)") == "Leaf_Healthy"


def test_label_keywords():
    assert vlm_label_to_class("Có vẻ là bệnh web blight") == "Leaf_Rhizoctonia"
    assert vlm_label_to_class("phomopsis leaf blight") == "Leaf_Phomopsis"
    assert vlm_label_to_class("cháy lá") == "Leaf_Blight"


def test_label_unknown():
    assert vlm_label_to_class("không rõ") is None


def test_desc_only_for_symptom_questions():
    assert use_desc_for("Làm sao nhận biết bệnh này trên lá?")
    assert not use_desc_for("Phun thuốc gì để trị bệnh này?")
    q = build_query("Bệnh X", "đốm nâu", "Phun thuốc gì để trị bệnh này?")
    assert "Mô tả" not in q and q.startswith("Bệnh: Bệnh X")


def test_is_treatment():
    assert is_treatment("Phun thuốc gì để trị bệnh này?")
    assert not is_treatment("Bệnh này lây lan qua đường nào?")


def test_official_first_only_for_treatment():
    a = ({"id": "a_001", "section": "treatment", "nguon_chinh_thong": False}, 0.9)
    b = ({"id": "b_002", "section": "treatment", "nguon_chinh_thong": True}, 0.5)
    assert [p["id"] for p, _ in official_first([a, b], "Dùng thuốc gì?")] == ["b_002", "a_001"]
    assert [p["id"] for p, _ in official_first([a, b], "Bệnh lây thế nào?")] == ["a_001", "b_002"]


def test_citation_check():
    hits = [({"id": "algal_001"}, 1.0), ({"id": "algal_002"}, 0.5)]
    r = citation_check("- Do tảo gây ra [algal_001].\n- Ý khác [algal_999].", hits)
    assert r["n_cited"] == 2 and r["n_invalid"] == 1
    assert r["invalid_ids"] == ["algal_999"] and r["unused_ids"] == ["algal_002"]


def test_short_source_and_context():
    assert short_source("Sổ tay ... Cục Trồng trọt") == "Sổ tay VietGAP – Cục Trồng trọt"
    assert short_source("https://congty.vn") == "Trang thông tin doanh nghiệp/khác"
    ctx = build_context([({"id": "x_001", "section": "symptoms", "source": "abc",
                           "nguon_chinh_thong": False, "content": "Nội dung"}, 1.0)])
    assert ctx.startswith("[x_001] (symptoms")
    assert build_context([]) == "(không có)"


def test_to_items_and_cited_ids():
    from app.text_utils import cited_ids, to_items
    assert to_items("- Ý một [a_001].\n- Ý hai.\n") == ["Ý một [a_001].", "Ý hai."]
    assert to_items("Chỉ một câu.") == ["Chỉ một câu."]
    assert cited_ids(["x [b_002] y [a_001]", "z [b_002]"]) == ["b_002", "a_001"]
