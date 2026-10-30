"""Kiểm thử các quy tắc cốt lõi của pipeline (chạy: pytest -q)."""
from pathlib import Path

import pytest

from vigri.common import is_substring, parse_disclosures, parse_evidence, to_standard
from vigri.d1_extract import extract, quality_flags, split_sentences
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


# ---- D1
def test_split_sentences_max_five():
    text = " ".join(f"Câu số {i} nói về điện." for i in range(12))
    parts = split_sentences(text)
    assert len(parts) == 3 and all(p.count(".") <= 5 for p in parts)


def test_quality_flags_detect_missing_diacritics():
    assert quality_flags("Cong ty su dung nguon nuoc cap do Ban quan ly khu cong nghiep cung cap")["low_diacritics"]
    assert not quality_flags("Công ty sử dụng nguồn nước cấp do Ban quản lý khu công nghiệp cung cấp")["low_diacritics"]


FIXTURE = Path(__file__).parent / "fixtures" / "sample_report.pdf"


@pytest.mark.skipif(not FIXTURE.exists(), reason="chạy tests/make_fixture_pdf.py trước")
def test_d1_extract_fixture():
    df = extract(FIXTURE, "DEMO", "2025")
    assert df.block_id.iloc[0] == "DEMO_2025_AR_p1_b1"
    assert (df.content_type == "table").sum() == 1
    water = df[df.section_title == "Sử dụng nước"].iloc[0]
    assert water.chapter == "BÁO CÁO PHÁT TRIỂN BỀN VỮNG" and "nước cấp" in water.text
    assert "Chỉ tiêu | 2024 | 2025" in df[df.content_type == "table"].text.iloc[0]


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
