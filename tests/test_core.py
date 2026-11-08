"""Kiểm thử các quy tắc cốt lõi của pipeline (chạy: pytest -q)."""
from vigri.common import is_substring, parse_disclosures, parse_evidence, to_standard
from vigri.d4_retrieve import TfidfBackend, build_query, retrieve, retrieval_metrics
from vigri.d5_classify import validate_output
from vigri.evaluate import multilabel_scores

REC = {"sample_id": "X_2025_1", "document_id": "X_2025_AR", "page": 1, "content_type": "paragraph",
       "section_title": "Thông tin chung", "subsection_title": "Sử dụng nước",
       "previous_text": "Phát thải KNK (tấn CO2/1 tỷ đồng doanh thu)",
       "target_text": "An Cường sử dụng nguồn nước cấp do Ban quản lý Khu công nghiệp cung cấp.",
       "next_text": "Hệ thống đạt ISO 14001.", "labels": ["GRI 303-3"]}
CANDS = [{"gri_code": "GRI 303-3"}, {"gri_code": "GRI 303-1"}]


# ---- D2: parse nhãn & evidence
def test_parse_disclosures_dedup_and_order():
    assert parse_disclosures("GRI 303-3; GRI 303-1; GRI 303-3") == ["GRI 303-3", "GRI 303-1"]
    assert parse_disclosures(None) == []


def test_parse_evidence_multiline():
    ev = parse_evidence("GRI 303-3: «nước cấp» | «KCN»\nGRI 305: «khí nhà kính»")
    assert ev == {"GRI 303-3": ["nước cấp", "KCN"], "GRI 305": ["khí nhà kính"]}


def test_to_standard():
    assert to_standard("GRI 302-4") == "GRI 302"


# ---- mục 9.1: evidence ⊆ target
def test_evidence_substring_normalizes_space_and_case():
    assert is_substring("NGUỒN  nước cấp", REC["target_text"])
    assert not is_substring("nước ngầm", REC["target_text"])
    assert not is_substring("", REC["target_text"])


# ---- mục 4: query có tag, Q1/Q2/Q3
def test_build_query_tags():
    assert "[SECTION]" not in build_query(REC, "Q1") and "[TARGET]" in build_query(REC, "Q1")
    q2 = build_query(REC, "Q2")
    assert "[SECTION]" in q2 and "[PREVIOUS]" not in q2
    q3 = build_query(REC, "Q3")
    assert all(t in q3 for t in ["[SECTION]", "[PREVIOUS]", "[TARGET]", "[NEXT]"])


# ---- mục 7.1: điểm nhãn = max điểm chunk
def test_retrieve_aggregates_max_over_chunks():
    kb = [{"knowledge_id": "A_STD", "knowledge_type": "standard", "gri_code": "GRI 303-3",
           "title_vi": "Lượng nước khai thác", "title_en": "Water withdrawal", "description": "nước cấp, nước ngầm",
           "reporting_requirements": ["Tổng nước khai thác"], "inclusion_cues": ["nước cấp", "khu công nghiệp"]},
          {"knowledge_id": "B_STD", "knowledge_type": "standard", "gri_code": "GRI 302-1",
           "title_vi": "Tiêu thụ năng lượng", "title_en": "Energy", "description": "điện kWh",
           "reporting_requirements": ["Tổng năng lượng"], "inclusion_cues": ["điện tiêu thụ"]},
          {"knowledge_id": "B_NEG", "knowledge_type": "hard_negative", "gri_code": "GRI 302-1",
           "text": REC["target_text"]}]
    res = retrieve([REC], kb, "Q1", 2, TfidfBackend())[0]
    assert res["candidates"][0]["gri_code"] == "GRI 303-3"
    assert all(c["knowledge_id"] != "B_NEG" for c in res["candidates"])  # hard negative không cộng điểm
    m = retrieval_metrics([res], {REC["sample_id"]: REC["labels"]})
    assert m["Recall@1"] == 1.0 and m["MRR"] == 1.0


# ---- mục 8, 9: hậu kiểm output LLM
def test_validate_drops_out_of_candidate_labels():
    out = {"predicted_labels": [{"gri_code": "GRI 305-1", "decision": "YES", "evidence": ["nước cấp"]}]}
    res = validate_output(out, REC, CANDS)
    assert res["final_labels"] == [] and "out_of_candidates:GRI 305-1" in res["validation_issues"]


def test_validate_demotes_yes_without_valid_evidence():
    out = {"predicted_labels": [{"gri_code": "GRI 303-3", "decision": "YES", "evidence": ["bịa ra"]}]}
    res = validate_output(out, REC, CANDS)
    assert res["final_labels"] == []
    assert res["predicted_labels"][0]["decision"] == "UNCERTAIN"
    assert any(i.startswith("evidence_not_in_target") for i in res["validation_issues"])


def test_validate_keeps_valid_yes_and_fixes_abstain():
    out = {"abstain": True, "predicted_labels": [
        {"gri_code": "GRI 303-3", "decision": "YES", "evidence": ["nguồn nước cấp"]},
        {"gri_code": "GRI 303-1", "decision": "UNCERTAIN", "evidence": []}]}
    res = validate_output(out, REC, CANDS)
    assert res["final_labels"] == ["GRI 303-3"]
    assert res["abstain"] is False and "abstain_but_has_yes" in res["validation_issues"]


def test_validate_empty_is_abstain():
    res = validate_output({"predicted_labels": [], "abstain": True}, REC, CANDS)
    assert res["abstain"] and res["final_labels"] == []


# ---- đánh giá đa nhãn (mục 16)
def test_multilabel_scores_example_from_doc():
    s, _ = multilabel_scores([({"GRI_X", "GRI_Y"}, {"GRI_X", "GRI_Y"})])
    assert (s["TP"], s["FP"], s["FN"]) == (2, 0, 0) and s["micro_F1"] == 1.0
    s, _ = multilabel_scores([({"A", "B"}, {"A"}), (set(), {"C"})])
    assert (s["TP"], s["FP"], s["FN"]) == (1, 1, 1)


# ---- D2: nhập JSONL có sẵn của nhóm
def test_load_external_jsonl(tmp_path):
    import json
    from vigri.d2_dataset import load_external_jsonl
    f = tmp_path / "d2.jsonl"
    rows = [{"block_id": "TNG_2025_AR_p3_b2", "text": "Câu sau.", "gri_disclosure": "", "is_environmental": False},
            {"block_id": "TNG_2025_AR_p3_b1", "text": "Điện tiêu thụ 5 triệu kWh.", "gri_disclosure": "GRI 302-1",
             "is_environmental": True, "evidence": "Điện tiêu thụ 5 triệu kWh", "section": "Năng lượng"}]
    f.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
    recs = {r["sample_id"]: r for r in load_external_jsonl(f)}
    a, b = recs["TNG_2025_AR_p3_b1"], recs["TNG_2025_AR_p3_b2"]
    assert a["labels"] == ["GRI 302-1"] and a["page"] == 3 and a["company_id"] == "TNG"
    assert a["evidence"] == {"GRI 302-1": ["Điện tiêu thụ 5 triệu kWh"]} and a["section_title"] == "Năng lượng"
    assert a["next_text"] == "Câu sau." and b["previous_text"] == "Điện tiêu thụ 5 triệu kWh."
    assert b["labels"] == [] and not b["is_environmental"]


# ---- D2: đọc sheet Blocks (định dạng gán nhãn hiện tại)
def test_blocks_to_records():
    import unicodedata
    import pandas as pd
    from vigri.d2_dataset import blocks_to_records
    nfd = unicodedata.normalize("NFD", "Công ty sử dụng nguồn nước cấp của KCN.")   # OCR không ở dạng NFC
    df = pd.DataFrame([
        {"document_id": "BSR_2024_BCTN", "block_id": "BSR_2024_BCTN_block_000003", "reading_order": 3, "page": 5,
         "content_type": "text", "chapter": "PTBV", "section": "Nước", "subsection": None, "heading": None,
         "text": nfd, "table_json": None, "is_environmental": True, "gri_standard": "GRI 303",
         "gri_disclosure": "GRI 303-3", "evidence": "GRI 303-3: «sử dụng nguồn nước cấp»", "needs_review": None,
         "note": None},
        {"document_id": "BSR_2024_BCTN", "block_id": "BSR_2024_BCTN_block_000001", "reading_order": 1, "page": 5,
         "content_type": "heading_level_2", "chapter": "PTBV", "section": "Nước", "subsection": None, "heading": None,
         "text": "Sử dụng nước", "table_json": None, "is_environmental": None, "gri_standard": None,
         "gri_disclosure": None, "evidence": None, "needs_review": None, "note": None},
        {"document_id": "BSR_2024_BCTN", "block_id": "BSR_2024_BCTN_block_000002", "reading_order": 2, "page": 5,
         "content_type": "text", "chapter": "PTBV", "section": "Nước", "subsection": None, "heading": None,
         "text": "Công ty thành lập tổ công tác ESG.", "table_json": None, "is_environmental": True,
         "gri_standard": None, "gri_disclosure": None, "evidence": "ENV: «thành lập tổ công tác ESG»",
         "needs_review": True, "note": "quản trị"},
        {"document_id": "BSR_2024_BCTN", "block_id": "BSR_2024_BCTN_block_000004", "reading_order": 4, "page": 6,
         "content_type": "table", "chapter": "PTBV", "section": "Nước", "subsection": None, "heading": None,
         "text": None, "table_json": '{"columns": ["Chỉ tiêu", "2024"], "rows": [["Nước (m3)", "120"]]}',
         "is_environmental": False, "gri_standard": None, "gri_disclosure": None, "evidence": None,
         "needs_review": None, "note": None},
    ])
    recs = {r["sample_id"]: r for r in blocks_to_records(df)}
    assert set(recs) == {"BSR_2024_BCTN_block_000002", "BSR_2024_BCTN_block_000003", "BSR_2024_BCTN_block_000004"}
    w, g, t = (recs[f"BSR_2024_BCTN_block_00000{i}"] for i in (3, 2, 4))
    assert w["labels"] == ["GRI 303-3"] and w["company_id"] == "BSR" and w["report_year"] == 2024
    assert w["previous_text"] == g["target_text"] and w["next_text"].startswith("Chỉ tiêu | 2024")
    assert is_substring(w["evidence"]["GRI 303-3"][0], w["target_text"])          # chịu được NFD
    assert g["is_environmental"] and g["labels"] == [] and g["evidence"] == {"ENV": ["thành lập tổ công tác ESG"]}
    assert g["needs_review"] and t["content_type"] == "table" and "Nước (m3) | 120" in t["target_text"]


# ---- Cải tiến ①: kết hợp candidate retriever + baseline
def test_fuse_candidates_order_and_limit():
    from vigri.d5_classify import fuse_candidates
    retr = [{"gri_code": "GRI 306-2", "rank": 1}, {"gri_code": "GRI 302-4", "rank": 2}, {"gri_code": "GRI 301-1", "rank": 3}]
    scores = {"GRI 302-4": 0.9, "GRI 305-1": 0.6, "GRI 303-2": 0.4, "GRI 307-1": 0.35, "GRI 308-2": 0.1}
    f = fuse_candidates(retr, scores, n_extra=2, min_score=0.3)
    codes = [c["gri_code"] for c in f]
    assert codes == ["GRI 302-4", "GRI 306-2", "GRI 301-1", "GRI 305-1", "GRI 303-2"]   # cả hai -> retriever -> baseline
    assert f[0]["source"] == "retriever+baseline" and f[-1]["source"] == "baseline"
    assert "GRI 308-2" not in codes                                                    # dưới ngưỡng
    assert [c["gri_code"] for c in fuse_candidates(retr, None)] == [c["gri_code"] for c in retr]


# ---- Cải tiến ②: prompt có ví dụ môi trường chung, ví dụ giống TARGET nhất, danh sách mã được phép
def test_build_prompt_has_conventions():
    from vigri.d5_classify import build_prompt, nearest
    card = {"gri_code": "GRI 303-3", "title_en": "Water withdrawal", "title_vi": "Nước khai thác",
            "description": "d", "reporting_requirements": ["r"], "inclusion_cues": ["nước cấp"], "exclusion_notes": []}
    ex_near = {"knowledge_id": "E1", "text": "Công ty sử dụng nguồn nước cấp của khu công nghiệp."}
    ex_far = {"knowledge_id": "E2", "text": "Doanh thu năm 2024 tăng mạnh nhờ xuất khẩu."}
    gen = {"knowledge_id": "G1", "text": "Công ty luôn tuân thủ các quy định bảo vệ môi trường."}
    kb = {"cards": {"GRI 303-3": card}, "examples": {"GRI 303-3": [ex_far, ex_near]}, "hardneg": {}, "general": [gen]}
    assert nearest(REC["target_text"], [ex_far, ex_near], 1) == [ex_near]
    p = build_prompt(REC, [{"gri_code": "GRI 303-3"}], kb)
    assert "VÍ DỤ MÔI TRƯỜNG CHUNG" in p and gen["text"] in p
    assert f"Ví dụ đã gán GRI 303-3: {ex_near['text']}" in p
    assert "DANH SÁCH MÃ ĐƯỢC PHÉP: GRI 303-3." in p
    assert REC["target_text"] in p and "QUY TẮC GÁN NHÃN" in p


# ---- Gán nhãn file Excel mới theo câu (vigri.label_excel)
def test_split_sentences_vietnamese():
    from vigri.label_excel import split_sentences
    t = ("Năm 2025, Công ty củng cố vùng nguyên liệu bền vững. Nhà máy tại TP. Hồ Chí Minh tiêu thụ 18,2 triệu kWh, "
         "tăng 1.5% so với năm trước. Chỉ số phát thải khí nhà kính giảm 7% so với năm 2024.")
    s = split_sentences(t)
    assert len(s) == 3 and s[1].startswith("Nhà máy tại TP. Hồ Chí Minh") and "1.5%" in s[1]
    assert split_sentences("• Kiểm soát chất thải rắn;\n• Tiết kiệm điện năng tại các nhà máy.") == \
        ["Kiểm soát chất thải rắn;", "Tiết kiệm điện năng tại các nhà máy."]
    assert split_sentences("Ngắn. Đây là một câu đủ dài để đứng riêng một mình.") == \
        ["Ngắn. Đây là một câu đủ dài để đứng riêng một mình."]


def test_validate_sentence_levels():
    from vigri.label_excel import validate_sentence
    std = {f"GRI 30{i}" for i in range(1, 9)}
    ok = validate_sentence({"level": "DISCLOSURE", "gri_code": "GRI 302-1", "confidence": 0.9}, {"GRI 302-1"}, std)
    assert ok[:2] == ("DISCLOSURE", "GRI 302-1") and not ok[5]
    out = validate_sentence({"level": "DISCLOSURE", "gri_code": "GRI 305-1"}, {"GRI 302-1"}, std)
    assert out[:2] == ("STANDARD", "GRI 305") and "ngoài candidate" in out[5][0]   # hạ về mức nhánh + cần duyệt
    assert validate_sentence({"level": "STANDARD", "gri_code": "GRI 301"}, set(), std)[:2] == ("STANDARD", "GRI 301")
    assert validate_sentence({"level": "ENV", "gri_code": "GRI 305-5"}, set(), std)[:2] == ("ENV", None)
    assert validate_sentence({"level": "NONE"}, set(), std)[:2] == ("NONE", None)


def test_sentences_roundtrip_to_records():
    import pandas as pd
    from vigri.d2_dataset import sentences_to_records
    df = pd.DataFrame([
        {"document_id": "VNM_2025_BCTN", "block_id": "B1", "sentence_id": "B1_s02", "page": 5, "chapter": "PTBV",
         "section": "Phát thải", "subsection": None, "content_type": "text", "text": "Phát thải giảm 7%.",
         "is_environmental": True, "label_level": "DISCLOSURE", "gri_standard": "GRI 305",
         "gri_disclosure": "GRI 305-5", "evidence": "GRI 305-5: «Phát thải giảm 7%.»", "needs_review": False, "note": ""},
        {"document_id": "VNM_2025_BCTN", "block_id": "B1", "sentence_id": "B1_s01", "page": 5, "chapter": "PTBV",
         "section": "Phát thải", "subsection": None, "content_type": "text", "text": "Vinamilk cam kết Net Zero.",
         "is_environmental": True, "label_level": "ENV", "gri_standard": "", "gri_disclosure": "",
         "evidence": "ENV: «Vinamilk cam kết Net Zero.»", "needs_review": True, "note": ""}])
    r = {x["sample_id"]: x for x in sentences_to_records(df)}
    assert r["B1_s02"]["labels"] == ["GRI 305-5"] and r["B1_s02"]["previous_text"] == "Vinamilk cam kết Net Zero."
    assert r["B1_s01"]["labels"] == [] and r["B1_s01"]["is_environmental"] and r["B1_s01"]["needs_review"]
    assert r["B1_s02"]["company_id"] == "VNM" and r["B1_s02"]["granularity"] == "sentence"


# ---- Lý do của LLM phải là tiếng Việt; lý do "chung chung" mà gán mã -> cần duyệt
def test_reason_language_and_contradiction():
    from vigri.common import clean_reason
    from vigri.label_excel import validate_sentence
    assert clean_reason("提到可持续发展，属于通用声明。") == ("(model viết lý do bằng tiếng Trung - đã ẩn)", True)
    assert clean_reason("Câu nêu số liệu điện tiêu thụ") == ("Câu nêu số liệu điện tiêu thụ", False)
    std = {f"GRI 30{i}" for i in range(1, 9)}
    out = validate_sentence({"level": "STANDARD", "gri_code": "GRI 301", "reason": "提到ESG"}, set(), std)
    assert out[4].startswith("(model viết lý do bằng tiếng Trung") and "lý do không phải tiếng Việt" in out[5]
    out = validate_sentence({"level": "STANDARD", "gri_code": "GRI 301",
                             "reason": "Câu chỉ là tuyên bố chung về phát triển bền vững"}, set(), std)
    assert any("chung chung" in i for i in out[5])


# ---- Câu gán nhánh/mã phải có từ khóa của nhánh đó
def test_topic_mismatch():
    from vigri.label_excel import topic_mismatch
    assert topic_mismatch("Vinamilk có nhà máy được chứng nhận trung hòa carbon theo PAS 2060.", "GRI 301")
    assert not topic_mismatch("Vinamilk có nhà máy được chứng nhận trung hòa carbon theo PAS 2060.", "GRI 305-5")
    assert topic_mismatch("Nhà máy vận hành theo tiêu chuẩn quốc tế về chất lượng, an toàn thực phẩm.", "GRI 301")
    assert not topic_mismatch("Tổng lượng điện tiêu thụ đạt 18,2 triệu kWh.", "GRI 302-1")
    assert not topic_mismatch("Câu bất kỳ", None)


# ---- Luật hậu kiểm: cam kết/mục tiêu -> ENV; nguyên liệu có khối lượng -> gợi ý 301-1
def test_commitment_and_material_rules():
    from vigri.label_excel import is_commitment, mentions_material_quantity
    assert is_commitment("Vinamilk cam kết thực hiện chương trình Net Zero 2050 với lộ trình cụ thể.")
    assert is_commitment("Công ty đặt mục tiêu cắt giảm 15% phát thải khí nhà kính vào 2027.")
    assert not is_commitment("Nhà máy được chứng nhận trung hòa carbon theo chuẩn PAS 2060:2014.")
    assert not is_commitment("Phát thải giảm 7% so với năm 2024.")
    assert not is_commitment("Năm 2025, Công ty đã hoàn thành kế hoạch giảm 5% điện năng tiêu thụ.")
    assert mentions_material_quantity("Cung cấp khoảng 410.000 tấn sữa tươi nguyên liệu cho các nhà máy.")
    assert not mentions_material_quantity("Doanh thu đạt 60.000 tỷ đồng.")


# ---- Luồng block (D5): áp luật cây quyết định lên evidence
def test_d5_rules_on_evidence():
    rec = {**REC, "target_text": "Tập đoàn luôn tuân thủ các quy định pháp luật về bảo vệ môi trường. "
                                 "Năm 2022, nhà máy tiêu thụ 19 triệu kWh điện."}
    cands = [{"gri_code": "GRI 307-1"}, {"gri_code": "GRI 302-1"}, {"gri_code": "GRI 301-1"}]
    out = {"predicted_labels": [
        {"gri_code": "GRI 307-1", "decision": "YES", "evidence": ["Tập đoàn luôn tuân thủ các quy định pháp luật về bảo vệ môi trường"]},
        {"gri_code": "GRI 302-1", "decision": "YES", "evidence": ["nhà máy tiêu thụ 19 triệu kWh điện"]},
        {"gri_code": "GRI 301-1", "decision": "YES", "evidence": ["nhà máy tiêu thụ 19 triệu kWh điện"]}]}
    res = validate_output(out, rec, cands)
    assert res["final_labels"] == ["GRI 302-1"]                       # 307-1: khẳng định chung; 301-1: sai nhánh
    assert "evidence_is_commitment_only:GRI 307-1" in res["validation_issues"]
    assert "topic_mismatch:GRI 301-1" in res["validation_issues"]
