"""Kiểm thử các quy tắc cốt lõi và luồng gán nhãn file Excel (chạy: pytest -q)."""
import json
import re
import unicodedata

import pandas as pd
import pytest
from openpyxl import load_workbook

from vigri.common import (active_baseline_report_path, is_substring, parse_disclosures,
                          parse_evidence, read_jsonl, to_standard, write_jsonl)

TARGET = "An Cường sử dụng nguồn nước cấp do Ban quản lý Khu công nghiệp cung cấp."
BLOCK_COLS = ["document_id", "block_id", "reading_order", "page", "content_type", "chapter", "section", "subsection",
              "heading", "text", "table_json", "is_environmental", "gri_standard", "gri_disclosure", "evidence",
              "needs_review", "note"]


# ---- đọc nhãn & evidence
def test_parse_disclosures_dedup_and_order():
    assert parse_disclosures("GRI 303-3; GRI 303-1; GRI 303-3") == ["GRI 303-3", "GRI 303-1"]
    assert parse_disclosures(None) == []


def test_parse_evidence_multiline():
    ev = parse_evidence("GRI 303-3: «nước cấp» | «KCN»\nGRI 305: «khí nhà kính»")
    assert ev == {"GRI 303-3": ["nước cấp", "KCN"], "GRI 305": ["khí nhà kính"]}


def test_to_standard():
    assert to_standard("GRI 302-4") == "GRI 302"


def test_active_baseline_report_matches_release_and_sample_hash(tmp_path):
    reports = tmp_path / "reports"
    reports.mkdir()
    release = tmp_path / "corpus_release.json"
    manifest = tmp_path / "corpus_manifest.json"
    release.write_text(json.dumps({"release_id": "release-v2"}), encoding="utf-8")
    manifest.write_text(json.dumps({"artifact": {"sha256": "samples-v2"},
                                   "taxonomy": {"sha256": "taxonomy-v2",
                                                "canonical_library_sha256": "library-v2"}}), encoding="utf-8")
    (reports / "baseline_report.json").write_text(json.dumps({
        "corpus_provenance": {"release_id": "release-v1", "samples_sha256": "samples-v1",
                              "taxonomy_sha256": "taxonomy-v1",
                              "canonical_library_sha256": "library-v1"}
    }), encoding="utf-8")
    active = reports / "baseline_report_release_v2.json"
    active.write_text(json.dumps({
        "corpus_provenance": {"release_id": "release-v2", "samples_sha256": "samples-v2",
                              "taxonomy_sha256": "taxonomy-v2",
                              "canonical_library_sha256": "library-v2"}
    }), encoding="utf-8")

    assert active_baseline_report_path(reports, release, manifest) == active

    manifest.write_text(json.dumps({"artifact": {"sha256": "other-samples"}}), encoding="utf-8")
    assert active_baseline_report_path(reports, release, manifest) == reports / "baseline_report_current.json"
    manifest.write_text(json.dumps({"artifact": {"sha256": "samples-v2"},
                                   "taxonomy": {"sha256": "other-taxonomy",
                                                "canonical_library_sha256": "library-v2"}}), encoding="utf-8")
    assert active_baseline_report_path(reports, release, manifest) == reports / "baseline_report_current.json"


def test_project_report_rejects_stale_quality_artifact():
    from scripts.build_project_results_report import assert_quality_report_matches_release

    release = {"release_id": "release-v2"}
    corpus = {"artifact": {"sha256": "samples-v2"},
              "taxonomy": {"sha256": "taxonomy-v2", "canonical_library_sha256": "library-v2"}}
    quality = {"corpus_release_id": "release-v1", "samples_sha256": "samples-v1",
               "taxonomy_sha256": "taxonomy-v1", "canonical_library_sha256": "library-v1"}

    with pytest.raises(ValueError, match="không khớp corpus release/hash"):
        assert_quality_report_matches_release(quality, release, corpus)

    quality.update({"corpus_release_id": "release-v2", "samples_sha256": "samples-v2",
                    "taxonomy_sha256": "taxonomy-v2", "canonical_library_sha256": "library-v2"})
    assert_quality_report_matches_release(quality, release, corpus)


def test_baseline_feature_modes_have_consistent_sparse_shapes():
    from vigri.d4_baseline import Features

    texts = ["Báo cáo tiêu thụ điện năng", "Nước thải được xử lý", "Điện năng và nước"]
    for mode in ("word", "char", "word_char"):
        features = Features(mode)
        train_matrix = features.fit(texts)
        predicted_matrix = features.transform(texts[:1])
        assert train_matrix.shape[0] == len(texts)
        assert predicted_matrix.shape == (1, train_matrix.shape[1])
    with pytest.raises(ValueError, match="feature_mode không hỗ trợ"):
        Features("dense_magic")


def test_group_cv_keeps_unseen_labels_in_scoring_vocabulary():
    import numpy as np
    from vigri.cross_validate import align_multilabel_predictions
    from vigri.evaluate import multilabel_metrics

    pred = align_multilabel_predictions(
        np.asarray([[0.9]]), ["GRI 302-1"], ["GRI 302-1", "GRI 304-3"],
        {"GRI 302-1": 0.5},
    )
    gold = np.asarray([[False, True]])
    metrics = multilabel_metrics(gold, pred, ["GRI 302-1", "GRI 304-3"])

    assert pred.tolist() == [[True, False]]
    assert metrics["per_label"]["GRI 304-3"]["support"] == 1
    assert metrics["per_label"]["GRI 304-3"]["recall"] == 0.0


def test_evidence_substring_normalizes_space_and_case():
    assert is_substring("NGUỒN  nước cấp", TARGET)
    assert not is_substring("nước ngầm", TARGET)
    assert not is_substring("", TARGET)


def test_jsonl_gz_roundtrip(tmp_path):
    rows = [{"sample_id": "A", "target_text": "Nước thải được xử lý đạt QCVN."}, {"sample_id": "B", "labels": []}]
    for name in ("x.jsonl", "x.jsonl.gz"):
        write_jsonl(tmp_path / name, rows)
        assert read_jsonl(tmp_path / name) == rows
    assert (tmp_path / "x.jsonl.gz").read_bytes()[:2] == b"\x1f\x8b"          # đúng là file gzip


def test_extract_json_rejects_duplicate_keys_at_any_depth():
    from vigri.llm import extract_json

    assert extract_json('{"candidate_assessments":{"GRI 302-1":{"status":"SUPPORTED"}}}') == {
        "candidate_assessments": {"GRI 302-1": {"status": "SUPPORTED"}}}
    with pytest.raises(ValueError, match="Duplicate JSON key: GRI 302-1"):
        extract_json('{"candidate_assessments":{"GRI 302-1":{"status":"SUPPORTED"},'
                     '"GRI 302-1":{"status":"INSUFFICIENT"}}}')


# ---- D2: đọc sheet Blocks (định dạng gán nhãn của nhóm)
def test_blocks_to_records():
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


def test_schema_alias_and_label_confidence():
    from vigri.d2_dataset import blocks_to_records
    row = _block_row("VNM_2025_BCTN", 1, "Tổng điện tiêu thụ là 12 MWh.", True, "GRI 302-1")
    row["o"] = row.pop("document_id")
    row["needs_review"] = True
    row["note"] = 'confidence_per_label={"GRI 302-1":"HIGH"}'
    rec = blocks_to_records(pd.DataFrame([row]))[0]
    assert rec["document_id"] == "VNM_2025_BCTN"
    assert rec["label_confidence"] == {"GRI 302-1": "HIGH"} and rec["needs_review"]


def test_company_group_split_is_disjoint_and_deterministic():
    from vigri.d2_split import split_records
    rows = []
    for company in "ABCDEFGHIJ":
        for year in (2023, 2024):
            rows.append({"company_id": company, "document_id": f"{company}_{year}", "sample_id": f"{company}_{year}",
                         "is_environmental": company < "F", "labels": ["GRI 302-1"] if company < "F" else []})
    a, assign_a = split_records(rows, seed=7, trials=50)
    b, assign_b = split_records(rows, seed=7, trials=50)
    assert assign_a == assign_b
    groups = [{r["company_id"] for r in a[s]} for s in ("train", "validation", "calibration", "test")]
    assert all(not left & right for i, left in enumerate(groups) for right in groups[i + 1:])
    assert sum(map(len, a.values())) == len(rows)
    anchored, assignment = split_records(rows, seed=7, trials=20,
                                         fixed_assignment={"A": "test", "B": "validation"})
    assert assignment["A"] == "test" and assignment["B"] == "validation"
    assert {r["company_id"] for r in anchored["test"]} >= {"A"}


def test_taxonomy_audit_distinguishes_zero_shot_and_supervised():
    from vigri.taxonomy_audit import audit, support_tier
    standards = [
        {"gri_code": "GRI 301-1", "standard": "GRI 301", "version": "GRI 301: Materials 2016",
         "topic": "Materials", "title_en": "Materials", "title_vi": "Vật liệu", "description": "d",
         "reporting_requirements": [], "inclusion_cues": [], "exclusion_notes": []},
        {"gri_code": "GRI 301-3", "standard": "GRI 301", "version": "GRI 301: Materials 2016",
         "topic": "Materials", "title_en": "Reclaimed", "title_vi": "Thu hồi", "description": "d",
         "reporting_requirements": [], "inclusion_cues": [], "exclusion_notes": []},
    ]
    row = {"labels": ["GRI 301-1"], "company_id": "A", "document_id": "A_2024",
           "label_confidence": {"GRI 301-1": "HIGH"}}
    report = audit(standards, [row, row], {"train": [row, row], "validation": [], "test": []})
    assert report["labels"]["GRI 301-1"]["baseline_mode"] == "supervised"
    assert report["labels"]["GRI 301-3"]["rag_mode"] == "normative_zero_shot"
    assert report["lists"]["zero_positive"] == ["GRI 301-3"]
    assert support_tier(0) == "zero_shot_only" and support_tier(50) == "supported"


def test_multilabel_metrics_report_honest_disclosure_subset():
    import numpy as np
    from vigri.evaluate import multilabel_metrics
    y = np.asarray([[0, 0], [1, 0], [0, 1]])
    pred = np.asarray([[0, 0], [1, 0], [0, 0]])
    m = multilabel_metrics(y, pred, ["A", "B"])
    assert m["exact_match"] == 2 / 3
    assert m["exact_match_disclosure_blocks"] == 0.5
    assert m["disclosure_blocks"] == 2 and m["hamming_loss"] == 1 / 6


def test_per_label_thresholds_and_calibration_metrics_are_validation_only_helpers():
    import numpy as np
    from vigri.evaluate import apply_label_thresholds, calibration_metrics, tune_per_label_thresholds
    y = np.asarray([[1, 0], [1, 0], [0, 1], [0, 1], [0, 0], [0, 0]])
    p = np.asarray([[.9, .1], [.8, .2], [.4, .75], [.3, .7], [.2, .1], [.1, .2]])
    thresholds = tune_per_label_thresholds(y, p, ["GRI 301-1", "GRI 302-1"], .5, min_support=2)
    pred = apply_label_thresholds(p, ["GRI 301-1", "GRI 302-1"], thresholds)
    assert pred.shape == y.shape and np.all(pred == y)
    metrics = calibration_metrics(y, p)
    assert 0 <= metrics["ece"] <= 1 and 0 <= metrics["brier"] <= 1


def test_llm_evaluator_handles_sample_without_disclosures(monkeypatch):
    import vigri.evaluate_llm as ev
    monkeypatch.setattr(ev, "filter_blocks", lambda blocks, know, threshold: [])
    rows = [{"sample_id": "N", "document_id": "A", "is_environmental": False, "labels": []}]
    report = ev.evaluate(rows, {}, "fake", 0.5)
    assert report["multilabel"]["micro_f1"] == 0.0
    assert report["multilabel"]["exact_match"] == 1.0


def test_llm_evaluator_attributes_gold_code_failure_to_pipeline_stage():
    from vigri.evaluate_llm import attribute_gold_code_outcome

    code = "GRI 303-5"
    assert attribute_gold_code_outcome(code, set(), set(), set(), "environment_filter") == "environment_gate_miss"
    assert attribute_gold_code_outcome(code, set(), set(), set(), "llm_output") == "retrieval_miss"
    assert attribute_gold_code_outcome(code, {code}, set(), set(), "llm_output") == "llm_decision_miss"
    assert attribute_gold_code_outcome(code, {code}, {code}, set(), "llm_output") == "postprocessor_removed"
    assert attribute_gold_code_outcome(code, {code}, set(), set(), "deterministic_or_baseline") == "baseline_or_fallback_miss"
    assert attribute_gold_code_outcome(code, {code}, {code}, {code}, "llm_output") == "final_correct"


# ---- D4: điểm nhãn = max điểm chunk; hard negative không được index
def test_retrieve_aggregates_max_over_chunks():
    from vigri.d4_retrieve import retrieve
    kb = [{"knowledge_id": "A_STD", "knowledge_type": "standard", "gri_code": "GRI 303-3",
           "title_vi": "Lượng nước khai thác", "title_en": "Water withdrawal", "description": "nước cấp, nước ngầm",
           "reporting_requirements": ["Tổng nước khai thác"], "inclusion_cues": ["nước cấp", "khu công nghiệp"]},
          {"knowledge_id": "B_STD", "knowledge_type": "standard", "gri_code": "GRI 302-1",
           "title_vi": "Tiêu thụ năng lượng", "title_en": "Energy", "description": "điện kWh",
           "reporting_requirements": ["Tổng năng lượng"], "inclusion_cues": ["điện tiêu thụ"]},
          {"knowledge_id": "B_NEG", "knowledge_type": "hard_negative", "gri_code": "GRI 302-1", "text": TARGET}]
    res = retrieve([{"sample_id": "X", "target_text": TARGET}], kb, 2)[0]
    assert res["candidates"][0]["gri_code"] == "GRI 303-3"
    assert all(c["knowledge_id"] != "B_NEG" for c in res["candidates"])


# ---- D5: kết hợp candidate retriever + baseline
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


def test_nearest_picks_most_similar_example():
    from vigri.d5_classify import nearest
    ex_near = {"knowledge_id": "E1", "text": "Công ty sử dụng nguồn nước cấp của khu công nghiệp."}
    ex_far = {"knowledge_id": "E2", "text": "Doanh thu năm 2024 tăng mạnh nhờ xuất khẩu."}
    assert nearest(TARGET, [ex_far, ex_near], 1) == [ex_near]
    assert nearest(TARGET, [], 3) == []


# ---- hậu kiểm nhãn mức block (vigri.label_excel)
def test_validate_block_levels():
    from vigri.label_excel import validate_block
    std = {f"GRI 30{i}" for i in range(1, 9)}
    ok = validate_block({"level": "DISCLOSURE", "gri_codes": ["GRI 302-1", "GRI 303-2"], "confidence": 0.9},
                        {"GRI 302-1", "GRI 303-2"}, std)
    assert ok[:2] == ("DISCLOSURE", ["GRI 302-1", "GRI 303-2"]) and not ok[5]            # nhiều mã cho một block
    out = validate_block({"level": "DISCLOSURE", "gri_codes": ["GRI 305-1"]}, {"GRI 302-1"}, std)
    assert out[:2] == ("STANDARD", ["GRI 305"]) and "ngoài candidate" in out[5][0]       # hạ về mức nhánh + cần duyệt
    mix = validate_block({"level": "DISCLOSURE", "gri_codes": ["GRI 302", "GRI 302-1", "GRI 306"]}, {"GRI 302-1"}, std)
    assert mix[:2] == ("DISCLOSURE", ["GRI 302-1", "GRI 306"])                           # nhánh đã có mã con thì bỏ
    assert validate_block({"level": "STANDARD", "gri_codes": "GRI 301"}, set(), std)[:2] == ("STANDARD", ["GRI 301"])
    assert validate_block({"level": "ENV", "gri_codes": ["GRI 305-5"]}, set(), std)[:2] == ("ENV", [])
    assert validate_block({"level": "NONE"}, set(), std)[:2] == ("NONE", [])
    empty = validate_block({"level": "DISCLOSURE", "gri_codes": []}, set(), std)
    assert empty[:2] == ("ENV", []) and empty[5]
    profile = {"GRI 302-1", "GRI 303-2"}
    outside = validate_block({"level": "DISCLOSURE", "gri_codes": ["GRI 305-4"]},
                             {"GRI 305-4"}, std, profile)
    assert outside[:2] == ("ENV", [])
    assert any("ngoài taxonomy runtime ViGRI" in issue for issue in outside[5])


def test_runtime_taxonomy_matches_library_profile():
    from vigri.common import F_GRI_LIBRARY, F_STANDARDS
    from vigri.sync_gri_library import read_library
    runtime = json.loads(F_STANDARDS.read_text(encoding="utf-8"))
    active = [entry["Mã GRI"] for entry in read_library(F_GRI_LIBRARY)]
    assert len(active) == len(set(active)) == 32
    assert [row["gri_code"] for row in runtime] == active
    assert {"GRI 302-2", "GRI 304-1", "GRI 304-4", "GRI 305-6", "GRI 308-2"} <= set(active)


def test_operational_confidence_is_conservative():
    from vigri.label_excel import operational_confidence, review_priority
    record = {"_p_env": 0.92, "_scores": {"GRI 302-1": 0.76, "GRI 305-1": 0.12}}
    score, raw = operational_confidence("DISCLOSURE", ["GRI 302-1"], 1.0, record, "llm:x", "YES", True, [])
    assert raw == 1.0 and 0.0 < score <= 0.89
    flagged, _ = operational_confidence("DISCLOSURE", ["GRI 302-1"], 1.0, record, "llm:x", "YES", True,
                                        ["baseline không đồng thuận"])
    uncertain, _ = operational_confidence("ENV", [], 0.95, record, "llm:x", "UNCERTAIN", True, [])
    assert flagged > 0.59 and uncertain <= 0.49
    assert review_priority(0.89) == "Thấp"
    assert review_priority(0.71) == "Trung bình"
    assert review_priority(0.59) == "Cao"
    assert review_priority(0.89, needs_review=True) == "Cao"
    assert review_priority(0.89, zero_shot=True) == "Cao"


def test_review_triage_separates_required_from_recommended():
    from vigri.label_excel import block_labels, review_tier

    assert review_tier(["độ tin cậy thô thấp (0.42)"], 0.42) == "RECOMMENDED"
    assert review_tier(["model không chắc chắn"], 0.49) == "RECOMMENDED"
    assert review_tier(["LLM không trả kết quả block này"], 0.40) == "REQUIRED"
    assert review_tier(["nhãn ít positive sample trong knowledge pool: GRI 304-3"], 0.82) == "REQUIRED"
    assert review_tier(["cổng heuristic chưa xác nhận GRI 302-1"], 0.82) == "REQUIRED"
    assert review_tier([], 0.82, zero_shot=True) == "REQUIRED"
    assert review_tier([], 0.82) == "NOT_FLAGGED"
    row = {"block_id": "X", "is_environmental": True, "gri_standard": "GRI 302",
           "gri_disclosure": "GRI 302-1", "evidence": "evidence", "needs_review": True,
           "review_tier": "RECOMMENDED", "review_required": False,
           "review_recommended": True, "review_codes": "", "rejected_codes": "", "review_reason": "low score"}
    mapped = block_labels([{"sample_id": "X", "block_id": "X", "_env": True}], pd.DataFrame([row]), "test")
    assert mapped["X"]["needs_review"] is True  # downstream dataset quality gate remains conservative
    assert mapped["X"]["review_tier"] == "RECOMMENDED"


def test_runtime_retrieval_policy_matches_validation_selected_artifact():
    from vigri.label_excel import RETRIEVAL_POLICY

    assert RETRIEVAL_POLICY["retrieval_type"] == "flat_top_k"
    assert RETRIEVAL_POLICY["retriever_k"] == 5
    assert RETRIEVAL_POLICY["max_candidates"] == 8


def test_candidate_metrics_reports_retriever_rescue_on_baseline_misses(monkeypatch):
    import numpy as np
    import vigri.evaluate as ev

    monkeypatch.setattr(ev, "retrieve", lambda rows, cards, top_k=5: [
        {"candidates": [{"gri_code": "GRI 302-1"}]}
    ])
    rows = [{"sample_id": "S", "labels": ["GRI 301-1", "GRI 302-1"]}]
    model = {"classes": ["GRI 301-1", "GRI 302-1"]}
    metrics = ev.candidate_metrics(
        rows, [], model, {"retrieval_type": "flat_top_k", "retriever_k": 1,
                          "max_candidates": 8},
        baseline_predictions=np.asarray([[.8, .01]]))
    assert metrics["baseline_missed_labels"] == 1
    assert metrics["retriever_rescued_baseline_misses"] == 1
    assert metrics["retriever_rescue_recall_on_baseline_misses"] == 1.0


def test_tlg_short_block_guard_regressions():
    """Các semantic heading/OCR fragment đã gây false positive trên giao diện TLG 2021."""
    from vigri.label_excel import deterministic_short_block_level

    cases = [
        ("Hệ thống quản trị tích hợp", "list_item", "NONE"),
        ("Các vấn đề về môi trường", "list_item", "ENV"),
        ("Phát triển bền vững", "text", "ENV"),
        ("Các vấn đề về xã hội", "list_item", "NONE"),
        ("221", "text", "NONE"),
    ]
    for text, block_type, expected in cases:
        got, reason = deterministic_short_block_level(
            {"target_text": text, "content_type": "paragraph", "block_type": block_type})
        assert got == expected and reason

    # Một block ngắn nhưng có kết quả định lượng thật không được chặn.
    assert deterministic_short_block_level(
        {"target_text": "Đã giảm 12% điện năng.", "content_type": "paragraph", "block_type": "list_item"}) == (None, None)
    # Table linearized được giữ vì số phải được hiểu cùng header trong target.
    assert deterministic_short_block_level(
        {"target_text": "Nước thải | 221", "content_type": "table", "block_type": "table"}) == (None, None)
    assert deterministic_short_block_level(
        {"target_text": "Bảng 3 - Nước thải", "content_type": "paragraph", "block_type": "caption"})[0] == "ENV"
    assert deterministic_short_block_level(
        {"target_text": "Bảng 4 - Chất thải thông thường", "content_type": "paragraph", "block_type": "text"})[0] == "ENV"


def test_mixed_topic_table_gets_review_reason_without_forcing_label():
    from vigri.label_excel import mixed_table_review_issue, review_tier

    text = ("Nguyên, nhiên liệu và điện, nước tiêu thụ | Khối lượng năm 2024\n"
            "Dầu DO | Tấn | 59,925\nNước mặt | m3 | 33.160.813")
    issue = mixed_table_review_issue("table", text, ["GRI 302-1"])
    assert issue and "GRI 302" in issue and "GRI 303" in issue
    assert review_tier([issue], 0.92) == "RECOMMENDED"
    assert mixed_table_review_issue("paragraph", text, ["GRI 302-1"]) is None
    assert mixed_table_review_issue("table", "Điện tiêu thụ | kWh | 100", ["GRI 302-1"]) is None
    assert mixed_table_review_issue("table", text, []) is None


def test_evidence_gate_downgrades_hallucinated_tlg_labels(monkeypatch, tmp_path):
    import vigri.label_excel as le

    cards = {
        "GRI 303-2": {"gri_code": "GRI 303-2", "title_vi": "Nước thải", "description": "d",
                      "inclusion_cues": ["xử lý nước thải", "qcvn nước thải"], "exclusion_notes": []},
        "GRI 304-2": {"gri_code": "GRI 304-2", "title_vi": "Đa dạng sinh học", "description": "d",
                      "inclusion_cues": ["đa dạng sinh học", "bảo tồn"], "exclusion_notes": []},
        "GRI 307-1": {"gri_code": "GRI 307-1", "title_vi": "Tuân thủ môi trường", "description": "d",
                      "inclusion_cues": ["xử phạt về môi trường", "vi phạm pháp luật môi trường"],
                      "exclusion_notes": []},
    }
    know = {"kb": {"cards": cards, "examples": {}, "hardneg": {}, "general": []},
            "valid_standards": {f"GRI 30{i}" for i in range(1, 9)}, "valid_codes": set(cards),
            "zero_shot_codes": set()}
    cases = [
        ("Các vấn đề về môi trường", "DISCLOSURE", ["GRI 303-2"],
         {"GRI 303-2": ["Nước thải được xử lý đạt quy chuẩn."]}, "ENV"),
        ("Các vấn đề về xã hội", "DISCLOSURE", ["GRI 304-2"],
         {"GRI 304-2": ["Công ty tham gia trồng rừng và bảo tồn đa dạng sinh học."]}, "NONE"),
        ("221", "STANDARD", ["GRI 307"],
         {"GRI 307": ["Công ty không bị xử phạt về môi trường."]}, "NONE"),
    ]
    outputs = iter(cases)

    def fake_call(prompt, cache_path, model, prompt_path=None, json_mode=False):
        text, level, codes, evidence, _ = next(outputs)
        assert text in prompt
        return json.dumps({"level": level, "gri_codes": codes, "evidence": evidence,
                           "decision": "YES", "confidence": 1.0, "reason": "lý do do model sinh"})

    monkeypatch.setattr(le, "cached_call", fake_call)
    for i, (text, _, _, _, expected) in enumerate(cases):
        candidates = [{"gri_code": code} for code in cards]
        r = {"sample_id": f"TLG_{i}", "block_id": f"TLG_{i}", "document_id": "TLG_2021_BCTN", "page": 5,
             "chapter": "", "section_title": "", "subsection_title": "", "content_type": "paragraph",
             "target_text": text, "_p_env": 0.95, "_scores": {code: 0.1 for code in cards}, "_cands": candidates}
        b = {"sample_id": f"TLG_{i}", "document_id": "TLG_2021_BCTN", "page": 5, "target_text": text}
        out = le.label_block(b, r, know, cache_dir=tmp_path / f"case_{i}")
        assert out["label_level"] == expected
        assert not out["gri_codes"]
        assert "đã loại nhãn không có evidence hợp lệ" in out["review_reason"]
        assert out["confidence"] <= 0.59


def test_evidence_cue_matching_tolerates_word_order_without_accepting_generic_text():
    from vigri.label_excel import evidence_supported

    kb = {"cards": {
        "GRI 306-4": {"inclusion_cues": ["tái sử dụng phế liệu"]},
        "GRI 307-1": {"inclusion_cues": ["không có vi phạm về môi trường"]},
    }}
    assert evidence_supported("Lượng nhựa phế liệu được tái sử dụng trong năm", "GRI 306-4", kb)
    assert evidence_supported("Công ty không có vi phạm về môi trường trong năm", "GRI 307-1", kb)
    assert not evidence_supported("Công ty tuân thủ tất cả quy định về bảo vệ môi trường", "GRI 307-1", kb)
    assert not evidence_supported("Công ty được cấp giấy phép môi trường", "GRI 307-1", kb)
    assert not evidence_supported("Các vấn đề về môi trường", "GRI 307-1", kb)
    assert not evidence_supported("221", "GRI 306-4", kb)


def test_canonical_gri_307_1_gate_rejects_generic_compliance_language():
    from vigri.rules import library_evidence_gate

    accepted, _ = library_evidence_gate("Công ty tuân thủ tất cả quy định về bảo vệ môi trường", "GRI 307-1")
    assert not accepted
    accepted, _ = library_evidence_gate("Công ty không có vi phạm về môi trường trong năm", "GRI 307-1")
    assert accepted
    accepted, _ = library_evidence_gate(
        "Trong năm 2022, Công ty không vi phạm bất kỳ lỗi nào liên quan đến môi trường.", "GRI 307-1")
    assert accepted
    accepted, _ = library_evidence_gate("Công ty chịu khoản phạt đáng kể do vi phạm pháp luật môi trường", "GRI 307-1")
    assert accepted


def test_strong_baseline_and_target_cue_can_recover_inconsistent_llm_env(monkeypatch, tmp_path):
    import vigri.label_excel as le

    text = "Công ty áp dụng hệ thống xử lý nước thải đúng quy chuẩn trước khi xả ra môi trường."
    card = {"gri_code": "GRI 303-2", "title_vi": "Nước thải", "description": "d",
            "inclusion_cues": ["hệ thống xử lý nước thải"], "exclusion_notes": []}
    know = {"kb": {"cards": {"GRI 303-2": card}, "examples": {}, "hardneg": {}, "general": []},
            "valid_standards": {f"GRI 30{i}" for i in range(1, 9)}, "valid_codes": {"GRI 303-2"},
            "zero_shot_codes": set()}

    def fake_call(*args, **kwargs):
        # Lỗi thực tế của Gemma: level ENV nhưng lại trả nhánh và evidence của nhánh.
        return json.dumps({"level": "ENV", "gri_codes": ["GRI 303"],
                           "evidence": {"GRI 303": ["hệ thống xử lý nước thải đúng quy chuẩn"]},
                           "candidate_assessments": [{"code": "GRI 303-2", "status": "SUPPORTED",
                                                       "evidence": ["hệ thống xử lý nước thải đúng quy chuẩn"]}],
                           "decision": "YES", "confidence": 0.95, "reason": "không có số liệu nên ENV"})

    monkeypatch.setattr(le, "cached_call", fake_call)
    r = {"sample_id": "B", "block_id": "B", "document_id": "X", "page": 1, "chapter": "",
         "section_title": "", "subsection_title": "", "content_type": "paragraph", "target_text": text,
         "_p_env": 0.99, "_scores": {"GRI 303-2": 0.95}, "_cands": [{"gri_code": "GRI 303-2"}]}
    b = {"sample_id": "B", "document_id": "X", "page": 1, "target_text": text}
    out = le.label_block(b, r, know, cache_dir=tmp_path)
    assert out["label_level"] == "ENV" and out["gri_disclosure"] == ""
    assert "GRI 303-2" in out["review_codes"]
    assert "GRI 303-2:" not in out["evidence"]
    assert out["needs_review"] and "candidate-wise verifier" in out["review_reason"]
    assert out["confidence"] <= 0.59


def test_very_strong_baseline_recovers_one_missing_disclosure_branch(monkeypatch, tmp_path):
    import vigri.label_excel as le

    text = ("Theo dõi định mức sử dụng nước và đã giảm 12% điện năng tiêu thụ; "
            "sử dụng nước tuần hoàn trong sản xuất.")
    cards = {
        "GRI 302-4": {"gri_code": "GRI 302-4", "title_vi": "Giảm năng lượng", "description": "d",
                      "inclusion_cues": ["giảm 12% điện năng tiêu thụ"], "exclusion_notes": []},
        "GRI 303-1": {"gri_code": "GRI 303-1", "title_vi": "Quản lý nước", "description": "d",
                      "inclusion_cues": ["theo dõi định mức sử dụng nước", "nước tuần hoàn"],
                      "exclusion_notes": []},
    }
    know = {"kb": {"cards": cards, "examples": {}, "hardneg": {}, "general": []},
            "valid_standards": {f"GRI 30{i}" for i in range(1, 9)}, "valid_codes": set(cards),
            "zero_shot_codes": set()}

    monkeypatch.setattr(le, "cached_call", lambda *args, **kwargs: json.dumps({
        "level": "DISCLOSURE", "gri_codes": ["GRI 302-4"],
        "evidence": {"GRI 302-4": ["đã giảm 12% điện năng tiêu thụ"]},
        "candidate_assessments": [
            {"code": "GRI 302-4", "status": "SUPPORTED", "evidence": ["đã giảm 12% điện năng tiêu thụ"]},
            {"code": "GRI 303-1", "status": "SUPPORTED", "evidence": ["Theo dõi định mức sử dụng nước"]}],
        "decision": "YES", "confidence": 0.95, "reason": "Có kết quả giảm điện"
    }))
    r = {"sample_id": "W", "block_id": "W", "document_id": "X", "page": 1, "chapter": "",
         "section_title": "", "subsection_title": "", "content_type": "paragraph", "target_text": text,
         "_p_env": 0.99, "_scores": {"GRI 303-1": 0.94, "GRI 302-4": 0.60},
         "_cands": [{"gri_code": "GRI 303-1"}, {"gri_code": "GRI 302-4"}]}
    b = {"sample_id": "W", "document_id": "X", "page": 1, "target_text": text}
    out = le.label_block(b, r, know, cache_dir=tmp_path)

    assert out["gri_disclosure"] == "GRI 302-4"
    assert "GRI 303-1" in out["review_codes"]
    assert "candidate-wise verifier đề xuất GRI 303-1" in out["review_reason"]
    assert out["review_priority"] == "Cao"


def test_recovery_checks_multiple_candidates_including_same_standard(monkeypatch, tmp_path):
    """Không dừng ở top-1 và không loại mã chỉ vì cùng nhánh GRI 302."""
    import vigri.label_excel as le

    text = ("Tổng điện năng tiêu thụ là 10.000 kWh; chương trình đã giảm 15% điện năng tiêu thụ. "
            "Nước thải được xử lý đạt QCVN trước khi xả.")
    cards = {
        "GRI 302-1": {"gri_code": "GRI 302-1", "title_vi": "Năng lượng tiêu thụ", "description": "d",
                      "inclusion_cues": ["điện năng tiêu thụ"], "exclusion_notes": []},
        "GRI 302-4": {"gri_code": "GRI 302-4", "title_vi": "Giảm năng lượng", "description": "d",
                      "inclusion_cues": ["giảm 15% điện năng"], "exclusion_notes": []},
        "GRI 303-2": {"gri_code": "GRI 303-2", "title_vi": "Nước thải", "description": "d",
                      "inclusion_cues": ["nước thải được xử lý đạt QCVN"], "exclusion_notes": []},
    }
    know = {"kb": {"cards": cards, "examples": {}, "hardneg": {}, "general": []},
            "valid_standards": {f"GRI 30{i}" for i in range(1, 9)}, "valid_codes": set(cards),
            "zero_shot_codes": set()}
    monkeypatch.setattr(le, "cached_call", lambda *args, **kwargs: json.dumps({
        "level": "DISCLOSURE", "gri_codes": ["GRI 303-2"],
        "evidence": {"GRI 303-2": ["Nước thải được xử lý đạt QCVN trước khi xả"]},
        "candidate_assessments": [
            {"code": "GRI 302-1", "status": "SUPPORTED", "evidence": ["Tổng điện năng tiêu thụ là 10.000 kWh"]},
            {"code": "GRI 302-4", "status": "SUPPORTED", "evidence": ["đã giảm 15% điện năng tiêu thụ"]},
            {"code": "GRI 303-2", "status": "SUPPORTED", "evidence": ["Nước thải được xử lý đạt QCVN trước khi xả"]}],
        "decision": "YES", "confidence": 0.9, "reason": "Có xử lý nước thải"
    }))
    r = {"sample_id": "M", "block_id": "M", "document_id": "X", "page": 1, "chapter": "",
         "section_title": "", "subsection_title": "", "content_type": "paragraph", "target_text": text,
         "_p_env": 0.99, "_scores": {"GRI 302-1": 0.96, "GRI 302-4": 0.93, "GRI 303-2": 0.70},
         "_label_thresholds": {c: 0.7 for c in cards},
         "_cands": [{"gri_code": c} for c in cards]}
    b = {"sample_id": "M", "document_id": "X", "page": 1, "target_text": text}

    out = le.label_block(b, r, know, cache_dir=tmp_path)

    assert out["gri_disclosure"] == "GRI 303-2"
    assert set(out["review_codes"].split("; ")) == {"GRI 302-1", "GRI 302-4"}
    assert "candidate-wise verifier đề xuất GRI 302-1" in out["review_reason"]
    assert "candidate-wise verifier đề xuất GRI 302-4" in out["review_reason"]
    assert out["needs_review"] and out["review_priority"] == "Cao"


def test_baseline_recovery_cannot_bypass_candidate_assessment(monkeypatch, tmp_path):
    """Điểm baseline cao không tự phục hồi mã thiếu xác nhận độc lập từ LLM."""
    import vigri.label_excel as le

    text = "Tổng điện năng tiêu thụ là 10.000 kWh. Nước thải được xử lý đạt QCVN trước khi xả."
    cards = {
        "GRI 302-1": {"gri_code": "GRI 302-1", "title_vi": "Năng lượng", "description": "d",
                      "inclusion_cues": ["điện năng tiêu thụ"], "exclusion_notes": []},
        "GRI 303-2": {"gri_code": "GRI 303-2", "title_vi": "Nước thải", "description": "d",
                      "inclusion_cues": ["nước thải được xử lý"], "exclusion_notes": []},
    }
    know = {"kb": {"cards": cards, "examples": {}, "hardneg": {}, "general": []},
            "valid_standards": {f"GRI 30{i}" for i in range(1, 9)}, "valid_codes": set(cards),
            "zero_shot_codes": set()}
    monkeypatch.setattr(le, "cached_call", lambda *args, **kwargs: json.dumps({
        "level": "DISCLOSURE", "gri_codes": ["GRI 303-2"],
        "evidence": {"GRI 303-2": ["Nước thải được xử lý đạt QCVN trước khi xả"]},
        "candidate_assessments": [
            {"code": "GRI 302-1", "status": "INSUFFICIENT", "evidence": []},
            {"code": "GRI 303-2", "status": "SUPPORTED",
             "evidence": ["Nước thải được xử lý đạt QCVN trước khi xả"]}],
        "decision": "YES", "confidence": 0.9, "reason": "Có dữ liệu nước thải"
    }))
    r = {"sample_id": "RECOVERY-GATE", "block_id": "RECOVERY-GATE", "document_id": "X", "page": 1,
         "chapter": "", "section_title": "", "subsection_title": "", "content_type": "paragraph",
         "target_text": text, "_p_env": 0.99,
         "_scores": {"GRI 302-1": 0.99, "GRI 303-2": 0.70},
         "_label_thresholds": {"GRI 302-1": 0.70, "GRI 303-2": 0.70},
         "_cands": [{"gri_code": code} for code in cards]}
    b = {"sample_id": "RECOVERY-GATE", "document_id": "X", "page": 1, "target_text": text}

    out = le.label_block(b, r, know, cache_dir=tmp_path)

    assert out["gri_disclosure"] == "GRI 303-2"
    assert "GRI 302-1" not in out["review_codes"]
    assert "GRI 302-1" not in out["gri_codes"]
    assert "GRI 302-1" not in out["review_codes"]  # not proposed by the LLM; baseline alone cannot add it


def test_candidate_wise_assessment_recovers_supported_code_in_same_llm_call(monkeypatch, tmp_path):
    import vigri.label_excel as le

    text = "Nước thải được xử lý đạt QCVN trước khi xả ra môi trường."
    card = {"gri_code": "GRI 303-2", "title_vi": "Quản lý nước thải", "description": "d",
            "inclusion_cues": ["nước thải được xử lý đạt QCVN"], "exclusion_notes": []}
    know = {"kb": {"cards": {"GRI 303-2": card}, "examples": {}, "hardneg": {}, "general": []},
            "valid_standards": {f"GRI 30{i}" for i in range(1, 9)}, "valid_codes": {"GRI 303-2"},
            "zero_shot_codes": set(), "label_support": {"GRI 303-2": 50}}
    monkeypatch.setattr(le, "cached_call", lambda *args, **kwargs: json.dumps({
        "level": "ENV", "gri_codes": [], "evidence": {"ENV": [text]},
        "candidate_assessments": [{"code": "GRI 303-2", "status": "SUPPORTED",
                                    "evidence": ["Nước thải được xử lý đạt QCVN"]}],
        "decision": "YES", "confidence": 0.8, "reason": "Nội dung môi trường"
    }))
    r = {"sample_id": "CW", "block_id": "CW", "document_id": "X", "page": 1, "chapter": "",
         "section_title": "", "subsection_title": "", "content_type": "paragraph", "target_text": text,
         "_p_env": 0.9, "_scores": {"GRI 303-2": 0.1}, "_cands": [{"gri_code": "GRI 303-2"}]}
    b = {"sample_id": "CW", "document_id": "X", "page": 1, "target_text": text}

    out = le.label_block(b, r, know, cache_dir=tmp_path)

    assert out["gri_disclosure"] == ""
    assert out["review_codes"] == "GRI 303-2"
    assert "candidate-wise verifier" in out["review_reason"]
    assert out["needs_review"] and out["review_priority"] == "Cao"


# ---- Lý do của LLM phải là tiếng Việt; lý do "chung chung" mà gán mã -> cần duyệt
def test_reason_language_and_contradiction():
    from vigri.common import clean_reason
    from vigri.label_excel import validate_block
    assert clean_reason("提到可持续发展，属于通用声明。") == ("(model viết lý do bằng tiếng Trung - đã ẩn)", True)
    assert clean_reason("Câu nêu số liệu điện tiêu thụ") == ("Câu nêu số liệu điện tiêu thụ", False)
    std = {f"GRI 30{i}" for i in range(1, 9)}
    out = validate_block({"level": "STANDARD", "gri_codes": ["GRI 301"], "reason": "提到ESG"}, set(), std)
    assert out[4].startswith("(model viết lý do bằng tiếng Trung") and "lý do không phải tiếng Việt" in out[5]
    out = validate_block({"level": "STANDARD", "gri_codes": ["GRI 301"],
                          "reason": "Đoạn chỉ là tuyên bố chung về phát triển bền vững"}, set(), std)
    assert any("chung chung" in i for i in out[5])


# ---- luật cây quyết định (vigri.rules)
def test_topic_mismatch():
    from vigri.rules import topic_mismatch
    assert topic_mismatch("Vinamilk có nhà máy được chứng nhận trung hòa carbon theo PAS 2060.", "GRI 301")
    assert not topic_mismatch("Vinamilk có nhà máy được chứng nhận trung hòa carbon theo PAS 2060.", "GRI 305-5")
    assert topic_mismatch("Nhà máy vận hành theo tiêu chuẩn quốc tế về chất lượng, an toàn thực phẩm.", "GRI 301")
    assert not topic_mismatch("Tổng lượng điện tiêu thụ đạt 18,2 triệu kWh.", "GRI 302-1")
    assert not topic_mismatch("Câu bất kỳ", None)


def test_topic_mismatch_fragments_and_context():
    from vigri.rules import topic_mismatch
    assert not topic_mismatch("209.559", "GRI 302-1")                       # mảnh số từ bảng: không kết luận
    assert not topic_mismatch("Tổng lượng khí thiên nhiên sử dụng để sản xuất đạt 541,63 triệu Nm3 trong năm.", "GRI 302-1")
    assert not topic_mismatch("Hệ thống được vận hành ổn định và truyền dữ liệu liên tục về Sở theo quy định.",
                              "GRI 305-7", "Quản lý khí thải ống khói")      # từ khóa nằm ở tiêu đề mục
    assert topic_mismatch("Tập đoàn tuân thủ các quy định và tổ chức họp cổ đông thường niên đúng hạn.", "GRI 301-1")


def test_commitment_and_material_rules():
    from vigri.rules import is_commitment, mentions_material_quantity
    assert is_commitment("Vinamilk cam kết thực hiện chương trình Net Zero 2050 với lộ trình cụ thể.")
    assert is_commitment("Công ty đặt mục tiêu cắt giảm 15% phát thải khí nhà kính vào 2027.")
    assert not is_commitment("Nhà máy được chứng nhận trung hòa carbon theo chuẩn PAS 2060:2014.")
    assert not is_commitment("Phát thải giảm 7% so với năm 2024.")
    assert not is_commitment("Năm 2025, Công ty đã hoàn thành kế hoạch giảm 5% điện năng tiêu thụ.")
    assert mentions_material_quantity("Cung cấp khoảng 410.000 tấn sữa tươi nguyên liệu cho các nhà máy.")
    assert mentions_material_quantity("Tổng lượng tôm nguyên liệu sản xuất trong năm: 5.915 tấn")
    assert not mentions_material_quantity("Doanh thu đạt 60.000 tỷ đồng.")


def test_precision_first_disclosure_requirements():
    from vigri.common import load_standards
    from vigri.rules import library_evidence_gate

    library = {row["gri_code"]: row for row in load_standards()}
    code = "GRI 306-1"
    cue = library[code]["inclusion_cues"][0]
    assert library_evidence_gate(cue, code)[0]
    assert not library_evidence_gate("Nội dung không liên quan đến chủ đề báo cáo.", code)[0]
    assert not library_evidence_gate(cue, "GRI 306-999")[0]
    ok, reason = library_evidence_gate(cue, code)
    assert ok and "cue thư viện" in reason
    # Card supplied by caller cannot override canonical GRI meaning or cues.
    forged = {code: {"description": "fake", "reporting_requirements": ["fake"],
                     "inclusion_cues": ["fake cue"]}}
    assert library_evidence_gate(cue, code, forged)[0]
    assert not library_evidence_gate("fake cue", code, forged)[0]


def test_water_and_energy_gate_follows_library_cues():
    from vigri.common import load_standards
    from vigri.rules import library_evidence_gate

    cards = {row["gri_code"]: row for row in load_standards()}
    for code in ("GRI 303-1", "GRI 303-2", "GRI 302-1", "GRI 302-4"):
        card = cards[code]
        cue = card["inclusion_cues"][0]
        assert library_evidence_gate(cue, code, cards)[0]
        assert not library_evidence_gate("Ti?u ?? chung kh?ng n?u th?ng tin ch? ??.", code, cards)[0]


def test_gri_306_prompt_uses_canonical_library_card():
    from vigri.common import load_standards
    from vigri.label_excel import build_block_prompt

    cards = {row["gri_code"]: row for row in load_standards()}
    block = {"document_id": "D", "page": 1, "chapter": "", "section_title": "",
             "subsection_title": "", "target_text": "Ho?t ??ng t?o ra ch?t th?i", "sample_id": "S"}
    prompt = build_block_prompt(block, ["GRI 306-1", "GRI 306-2"],
                                {"cards": cards, "examples": {}, "hardneg": {}, "general": []})
    for code in ("GRI 306-1", "GRI 306-2"):
        card = cards[code]
        assert card["description"] in prompt
        assert all(item in prompt for item in card.get("reporting_requirements", []))
        assert card.get("library_anti_confusion_note", "") in prompt


def test_baseline_heading_cue_requires_human_review_for_missing_evidence():
    from vigri.label_excel import route_baseline_disclosure_codes

    accepted, pending, issues = route_baseline_disclosure_codes(
        "Bảng 3 - Nước thải", ["GRI 303-2"], {"GRI 303-2": []})
    assert accepted == [] and pending == ["GRI 303-2"]
    assert "evidence" in issues[0]


def test_rare_label_discovery_queue_requires_multiple_target_cues():
    from scripts.build_rare_label_review_queue import rare_label_matches

    assert "GRI 304-3" not in rare_label_matches("Chúng tôi bảo vệ môi trường.")
    assert "GRI 304-3" not in rare_label_matches(
        "Tối ưu kinh tế tuần hoàn để mỗi trang trại trở thành một hệ sinh thái xanh.")
    assert "GRI 304-3" in rare_label_matches("Phục hồi 12 ha sinh cảnh rừng ngập mặn.")
    assert "GRI 308-2" not in rare_label_matches("Chúng tôi đánh giá nhà cung cấp.")
    assert "GRI 308-2" in rare_label_matches(
        "Đánh giá nhà cung cấp ghi nhận tác động môi trường tiêu cực và yêu cầu khắc phục.")
    assert "GRI 308-2" not in rare_label_matches(
        "Đánh giá lựa chọn nhà cung cấp được thực hiện, kiểm tra và kiểm soát bởi phòng quản lý chất lượng.")
    assert "GRI 304-4" not in rare_label_matches(
        "Công bố danh sách doanh nghiệp đạt chuẩn công bố thông tin của năm.")


def test_adjudicated_queue_adds_only_train_rejected_hard_negatives(tmp_path):
    import csv
    from vigri.d3_kb import adjudicated_hard_negative_cards

    text = "Mục tiêu trồng cây trong tương lai."
    queue = tmp_path / "queue.csv"
    fields = ["sample_id", "gri_code_candidate", "review_status", "source_split",
              "target_text", "reason"]
    with queue.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerow({"sample_id": "TRAIN1", "gri_code_candidate": "GRI 304-3",
                         "review_status": "REJECTED", "source_split": "train",
                         "target_text": text, "reason": "Chỉ là mục tiêu."})
        writer.writerow({"sample_id": "TEST1", "gri_code_candidate": "GRI 304-3",
                         "review_status": "REJECTED", "source_split": "test",
                         "target_text": text, "reason": "Không được dùng test."})
    cards = adjudicated_hard_negative_cards(
        [{"sample_id": "TRAIN1", "target_text": text, "labels": []}], queue)
    assert len(cards) == 1
    assert cards[0]["source_type"] == "expert_adjudication"
    assert cards[0]["gri_code"] == "GRI 304-3"
    assert cards[0]["adjudication_reason"] == "Chỉ là mục tiêu."


def test_3043_prompt_uses_canonical_library_card():
    from vigri.common import load_standards
    from vigri.label_excel import build_block_prompt

    card = next(row for row in load_standards() if row["gri_code"] == "GRI 304-3")
    kb = {"cards": {"GRI 304-3": card}, "examples": {}, "hardneg": {}, "general": []}
    block = {"document_id": "D", "page": 1, "sample_id": "S", "chapter": "",
             "section_title": "", "subsection_title": "",
             "target_text": "Ph?c h?i khu v?c r?ng ng?p m?n ?? ho?n th?nh."}
    prompt = build_block_prompt(block, ["GRI 304-3"], kb)
    assert card["description"] in prompt
    assert all(item in prompt for item in card.get("reporting_requirements", []))
    assert card.get("library_anti_confusion_note", "") in prompt


def test_context_evidence_is_source_linked_and_never_auto_accepted():
    from vigri.label_excel import route_disclosure_codes, validated_candidate_assessments

    target = "221 tấn CO2/năm"
    adjacent_id = "DOC_block_000442"
    adjacent_text = "Hệ thống điện mặt trời đã giúp giảm phát thải 221 tấn CO2 mỗi năm."
    card = {"gri_code": "GRI 305-5", "title_vi": "Giảm phát thải", "description": "d",
            "inclusion_cues": ["giảm phát thải", "CO2"], "exclusion_notes": []}
    kb = {"cards": {"GRI 305-5": card}, "examples": {}, "hardneg": {}, "general": []}
    item = {"candidate_assessments": [{
        "code": "GRI 305-5", "status": "SUPPORTED", "evidence": [],
        "context_evidence": [{"source_block_id": adjacent_id, "quote": adjacent_text}],
    }]}
    assessments = validated_candidate_assessments(
        item, {"GRI 305-5"}, target, kb, {adjacent_id: adjacent_text})
    assert assessments["GRI 305-5"]["model_status"] == "SUPPORTED"
    assert assessments["GRI 305-5"]["status"] == "INSUFFICIENT"
    assert assessments["GRI 305-5"]["context_evidence"] == [
        {"source_block_id": adjacent_id, "quote": adjacent_text}]

    accepted, pending, rejected, issues = route_disclosure_codes(
        target, ["GRI 305-5"], {}, assessments)
    assert accepted == [] and pending == ["GRI 305-5"] and rejected == []
    assert any(adjacent_id in issue for issue in issues)


def test_candidate_assessment_duplicates_and_omissions_fail_closed():
    from vigri.label_excel import route_disclosure_codes, validated_candidate_assessments

    code = "GRI 302-1"
    text = "Tổng điện năng tiêu thụ là 8.050.570 kWh."
    kb = {"cards": {code: {"inclusion_cues": ["điện năng tiêu thụ"]}}}
    supported = {"code": code, "status": "SUPPORTED", "evidence": [text],
                 "context_evidence": []}
    duplicate = {"code": code, "status": "INSUFFICIENT", "evidence": [],
                 "context_evidence": []}

    result = validated_candidate_assessments(
        {"candidate_assessments": [supported, duplicate]}, {code}, text, kb)
    assert result[code]["status"] == "INSUFFICIENT"
    assert result[code]["model_status"] == "DUPLICATE"
    assert not result[code]["supported"] and not result[code]["evidence"]
    assert "duplicate" in result[code]["assessment_issue"]
    accepted, pending, rejected, _ = route_disclosure_codes(
        text, [code], {code: [text]}, {code: result[code]})
    assert accepted == [] and pending == [code] and rejected == []

    missing = validated_candidate_assessments({"candidate_assessments": []}, {code}, text, kb)
    assert missing[code]["status"] == "INSUFFICIENT"
    assert missing[code]["model_status"] == "MISSING"
    assert "missing" in missing[code]["assessment_issue"]
    accepted, pending, rejected, _ = route_disclosure_codes(
        text, [code], {code: [text]}, {code: missing[code]})
    assert accepted == [] and pending == [code] and rejected == []


def test_keyed_candidate_assessments_validate_and_legacy_lists_remain_supported():
    from vigri.label_excel import validated_candidate_assessments

    code = "GRI 302-1"
    quote = "Tổng điện năng tiêu thụ là 8.050.570 kWh."
    kb = {"cards": {code: {"inclusion_cues": ["điện năng tiêu thụ"]}}}
    assessment = {"code": code, "status": "SUPPORTED", "evidence": [quote],
                  "context_evidence": []}
    keyed = validated_candidate_assessments(
        {"candidate_assessments": {code: assessment}}, {code}, quote, kb)
    legacy = validated_candidate_assessments(
        {"candidate_assessments": [assessment]}, {code}, quote, kb)
    assert keyed[code]["status"] == "SUPPORTED" and keyed[code]["evidence"] == [quote]
    assert legacy[code]["status"] == "SUPPORTED" and legacy[code]["evidence"] == [quote]


def test_disclosure_route_separates_pending_and_contradicted_candidates():
    from vigri.label_excel import route_disclosure_codes

    quote = "Công trình bể chứa nước rửa bụi đang xây dựng, dự kiến nghiệm thu trong tháng 5/2025."
    accepted, pending, rejected, issues = route_disclosure_codes(
        quote, ["GRI 303-2"], {"GRI 303-2": [quote]},
        {"GRI 303-2": {"status": "INSUFFICIENT", "evidence": [quote]}})
    assert accepted == [] and pending == ["GRI 303-2"] and rejected == []
    accepted, pending, rejected, _ = route_disclosure_codes(
        quote, ["GRI 303-2"], {"GRI 303-2": [quote]},
        {"GRI 303-2": {"status": "CONTRADICTED", "evidence": [quote]}})
    assert accepted == [] and pending == [] and rejected == ["GRI 303-2"]


def test_future_targets_and_work_environment_are_not_disclosures():
    from vigri.rules import is_future_only, social_work_environment_only

    target = "Công ty đặt mục tiêu giảm 15% phát thải khí nhà kính vào năm 2030."
    assert is_future_only(target)
    assert social_work_environment_only("Cải thiện môi trường làm việc và điều kiện lao động cho nhân viên.")
    assert not social_work_environment_only("Cải thiện môi trường làm việc và giảm 20 tấn CO2 phát thải.")


def test_external_interface_holdout_is_rejected_from_corpus():
    from vigri.common import assert_no_external_holdout_records

    assert_no_external_holdout_records([{"document_id": "AAA_2024_BCTN"}], "unit-test")
    with pytest.raises(ValueError, match="external interface holdout"):
        assert_no_external_holdout_records([{"document_id": "DPM_2024_BCTN"}], "unit-test")


def test_apply_manifest_split_keeps_company_boundaries():
    from vigri.evaluate import apply_manifest_split

    records = [{"company_id": "A", "sample_id": "1"}, {"company_id": "B", "sample_id": "2"}]
    rows = apply_manifest_split(records, {"assignment": {"A": "train", "B": "test"}})
    assert rows["train"][0]["split"] == "train" and rows["test"][0]["split"] == "test"
    assert not rows["validation"] and not rows["calibration"]


def test_release_gate_separates_non_regression_from_readiness():
    from vigri.release_gate import assess_release

    def report(env_f1=.81, env_recall=.86, micro=.55, exact=.47, candidate=.96):
        return {"test": {"environment_filter": {"f1": env_f1, "recall": env_recall},
                         "multilabel_on_true_environmental": {
                             "micro_f1": micro, "exact_match_disclosure_blocks": exact},
                         "candidate": {"fused_label_recall": candidate}}}

    result = assess_release(report(), report(env_f1=.80, env_recall=.85, micro=.54, exact=.46, candidate=.95))
    assert result["non_regression_pass"] is True
    assert result["readiness_pass"] is False


def test_block_output_schema_locks_candidates_and_required_contract():
    from vigri.label_excel import block_output_schema

    schema = block_output_schema("BLOCK_1", ["GRI 302-1", "GRI 303-2"], ["BLOCK_0", "BLOCK_2"])
    assert schema["properties"]["block_id"]["const"] == "BLOCK_1"
    assessments = schema["properties"]["candidate_assessments"]
    assert assessments["type"] == "object"
    assert assessments["required"] == ["GRI 302-1", "GRI 303-2"]
    assert assessments["additionalProperties"] is False
    assert assessments["properties"]["GRI 302-1"]["properties"]["code"]["const"] == "GRI 302-1"
    assert set(assessments["properties"]["GRI 302-1"]["required"]) == {
        "code", "status", "evidence", "context_evidence"}
    context_schema = assessments["properties"]["GRI 302-1"]["properties"]["context_evidence"]["items"]
    assert context_schema["properties"]["source_block_id"]["enum"] == ["BLOCK_0", "BLOCK_2"]
    assert assessments["properties"]["GRI 302-1"]["properties"]["status"]["enum"] == [
        "SUPPORTED", "PARTIAL", "INSUFFICIENT", "CONTRADICTED"]
    assert "candidate_assessments" in schema["required"] and schema["additionalProperties"] is False


def test_llm_cache_invalidates_when_output_schema_changes(monkeypatch, tmp_path):
    import vigri.llm as llm

    calls = []
    monkeypatch.setattr(llm, "call_llm", lambda prompt, model, json_mode=False:
                        calls.append(json_mode) or '{"level":"ENV"}')
    cache = tmp_path / "response.json"
    schema_a = {"type": "object", "required": ["level"]}
    schema_b = {"type": "object", "required": ["level", "reason"]}
    llm.cached_call("prompt", cache, model="fake", json_mode=schema_a)
    llm.cached_call("prompt", cache, model="fake", json_mode=schema_a)
    llm.cached_call("prompt", cache, model="fake", json_mode=schema_b)
    assert calls == [schema_a, schema_b]


def test_llm_cache_invalidates_when_runtime_profile_changes(monkeypatch, tmp_path):
    import vigri.llm as llm

    calls = []
    monkeypatch.setattr(
        llm, "call_llm",
        lambda prompt, model, json_mode=False, runtime_config=None:
            calls.append(runtime_config) or '{"level":"ENV"}')
    cache = tmp_path / "response.json"
    llm.cached_call("prompt", cache, model="fake", runtime_config={"think": False})
    llm.cached_call("prompt", cache, model="fake", runtime_config={"think": False})
    llm.cached_call("prompt", cache, model="fake", runtime_config={"think": True})
    assert calls == [{"think": False}, {"think": True}]


def test_filter_guards_business_context_and_keeps_short_measurements():
    from vigri.rules import business_only_non_environmental, has_environmental_measurement

    assert business_only_non_environmental(
        "Giá nguyên vật liệu tăng mạnh, ảnh hưởng đến giá thành sản xuất.")
    assert business_only_non_environmental(
        "Công ty giảm tồn kho và chủ động nguyên liệu khi chuỗi cung ứng đứt gãy.")
    assert not business_only_non_environmental(
        "Công ty tái sử dụng 461.794 kg nhựa phế liệu để giảm chất thải.")
    assert has_environmental_measurement("Nước (m3): 41.435")
    assert has_environmental_measurement("Dầu DO (lít): 800")
    assert not has_environmental_measurement("Giá nguyên liệu tăng 15%.")


def test_llm_disclosure_gate_downgrades_ambiguous_co2_scope(monkeypatch, tmp_path):
    import vigri.label_excel as le

    text = "221 tấn CO2/năm"
    card = {"gri_code": "GRI 305-2", "title_vi": "Phát thải Scope 2", "description": "d",
            "inclusion_cues": ["CO2", "phát thải"], "exclusion_notes": []}
    know = {"kb": {"cards": {"GRI 305-2": card}, "examples": {}, "hardneg": {}, "general": []},
            "valid_standards": {f"GRI 30{i}" for i in range(1, 9)}, "valid_codes": {"GRI 305-2"},
            "zero_shot_codes": set()}

    monkeypatch.setattr(le, "cached_call", lambda *args, **kwargs: json.dumps({
        "level": "DISCLOSURE", "gri_codes": ["GRI 305-2"],
        "evidence": {"GRI 305-2": [text]},
        "candidate_assessments": [{"code": "GRI 305-2", "status": "SUPPORTED", "evidence": [text]}],
        "decision": "YES", "confidence": 1.0,
        "reason": "Bằng chứng có số liệu CO2"
    }))
    r = {"sample_id": "CO2", "block_id": "CO2", "document_id": "X", "page": 1, "chapter": "",
         "section_title": "", "subsection_title": "", "content_type": "paragraph", "target_text": text,
         "_p_env": 0.99, "_scores": {"GRI 305-2": 0.4}, "_cands": [{"gri_code": "GRI 305-2"}]}
    b = {"sample_id": "CO2", "document_id": "X", "page": 1, "target_text": text}
    out = le.label_block(b, r, know, cache_dir=tmp_path)

    assert out["label_level"] == "ENV"
    assert out["gri_codes"] == "" and out["review_codes"] == "GRI 305-2"
    assert out["needs_review"] and "thiếu" in out["review_reason"]


# ---- gán nhãn cả block bằng LLM (LLM được giả lập)
def test_label_block_whole_block(monkeypatch):
    import vigri.label_excel as le
    calls = []

    def fake_call(prompt, cache_path, model, prompt_path=None, json_mode=False):
        calls.append(prompt)
        if len(calls) == 1:                    # lượt đầu: model trả JSON hỏng -> phải hỏi lại một lần
            return "xin lỗi, tôi không chắc"
        return json.dumps({"level": "DISCLOSURE", "gri_codes": ["GRI 302-1", "GRI 303-2"],
                           "evidence": {"GRI 302-1": ["18,2 triệu kWh điện"],
                                            "GRI 303-2": ["Nước thải được xử lý đạt QCVN 40:2011/BTNMT"]},
                               "candidate_assessments": [
                                   {"code": "GRI 302-1", "status": "SUPPORTED", "evidence": ["18,2 triệu kWh điện"]},
                                   {"code": "GRI 303-2", "status": "SUPPORTED", "evidence": ["Nước thải được xử lý đạt QCVN 40:2011/BTNMT"]}],
                               "decision": "YES",
                           "confidence": 0.9, "reason": "đoạn nêu số liệu điện và xử lý nước thải"})
    monkeypatch.setattr(le, "cached_call", fake_call)
    std = {f"GRI 30{i}" for i in range(1, 9)}
    cards = {c: {"gri_code": c, "title_vi": "t", "description": "d", "inclusion_cues": [], "exclusion_notes": []}
             for c in ["GRI 302-1", "GRI 303-2"]}
    know = {"kb": {"cards": cards, "examples": {}, "general": []}, "valid_standards": std,
            "valid_codes": set(cards),
            "zero_shot_codes": {"GRI 303-2"}}
    text = ("Năm 2024 nhà máy tiêu thụ 18,2 triệu kWh điện. "
            "Nước thải được xử lý đạt QCVN 40:2011/BTNMT trước khi xả ra môi trường.")
    r = {"sample_id": "B", "block_id": "B", "document_id": "X", "page": 1, "chapter": "", "section_title": "",
         "subsection_title": "", "content_type": "paragraph", "target_text": text, "_p_env": 0.9, "_scores": {},
         "_cands": [{"gri_code": "GRI 302-1"}, {"gri_code": "GRI 303-2"}]}
    b = {"sample_id": "B", "document_id": "X", "page": 1, "target_text": text}
    out = le.label_block(b, r, know, cache_dir="/tmp/_unused")
    assert len(calls) == 2 and calls[0] == calls[1] and text in calls[0]   # cả đoạn trong MỘT prompt, hỏi lại 1 lần
    assert not re.search(r"^S\d+: ", calls[0], re.M)                       # không chia câu
    assert out["source"] == "llm:gemma4:e2b" and out["label_level"] == "DISCLOSURE"
    assert out["gri_disclosure"] == "GRI 302-1; GRI 303-2" and out["gri_standard"] == "GRI 302; GRI 303"
    assert out["text"] == text
    assert "18,2 triệu kWh điện" in out["evidence"] and "Nước thải được xử lý" in out["evidence"]
    assert out["needs_review"] and "nhãn zero-shot" in out["review_reason"]
    assert out["confidence"] < 0.6 and "điểm tin cậy vận hành thấp" in out["review_reason"]


# ---- toàn bộ luồng của app, không cần LLM: Excel -> lọc -> candidate -> nhãn -> Excel kết quả
def _block_row(doc, i, text, env=None, disc=None):
    return {"document_id": doc, "block_id": f"{doc}_block_{i:06d}", "reading_order": i, "page": 1 + i // 4,
            "content_type": "text", "chapter": "Phát triển bền vững", "section": "Môi trường", "subsection": None,
            "heading": None, "text": text, "table_json": None, "is_environmental": env,
            "gri_standard": disc.split("-")[0] if disc else None, "gri_disclosure": disc, "evidence": None,
            "needs_review": None, "note": None}


ENERGY = ["Tổng lượng điện tiêu thụ năm {y} đạt {n} triệu kWh tại các nhà máy.",
          "Điện năng tiêu thụ của nhà máy trong năm {y} là {n} triệu kWh."]
WATER = ["Lượng nước khai thác năm {y} đạt {n} nghìn m3 từ nguồn nước cấp của khu công nghiệp.",
         "Nhà máy sử dụng {n} nghìn m3 nước cấp trong năm {y}."]
OTHER = ["Doanh thu thuần năm {y} đạt {n} tỷ đồng, lợi nhuận sau thuế tăng so với năm trước.",
         "Đại hội đồng cổ đông thường niên năm {y} đã thông qua phương án chia cổ tức {n}%."]


def test_label_excel_end_to_end_without_llm(tmp_path, monkeypatch):
    import vigri.label_excel as le
    from vigri.d2_dataset import blocks_to_records

    rows, i = [], 0
    for y in (2021, 2022, 2023):
        for n in (12, 15):
            for tpl, env, disc in [(t, True, "GRI 302-1") for t in ENERGY] + [(t, True, "GRI 303-3") for t in WATER] \
                    + [(t, False, None) for t in OTHER]:
                rows.append(_block_row(f"AAA_{y}_BCTN", i, tpl.format(y=y, n=n), env, disc))
                i += 1
    pool = blocks_to_records(pd.DataFrame(rows, columns=BLOCK_COLS), "pool.xlsx")
    f_samples = tmp_path / "samples.jsonl.gz"
    write_jsonl(f_samples, pool)

    new = [_block_row("NEW_2024_BCTN", 1, "Tổng lượng điện tiêu thụ năm 2024 đạt 18 triệu kWh tại các nhà máy."),
           _block_row("NEW_2024_BCTN", 2, "Doanh thu thuần năm 2024 đạt 900 tỷ đồng, lợi nhuận sau thuế tăng."),
           _block_row("NEW_2024_BCTN", 3, "Nhà máy sử dụng 40 nghìn m3 nước cấp trong năm 2024.")]
    src = tmp_path / "NEW_2024_BCTN.xlsx"
    with pd.ExcelWriter(src) as w:
        pd.DataFrame([{"Key": "document_id", "Value": "NEW_2024_BCTN"}]).to_excel(w, sheet_name="Document", index=False)
        pd.DataFrame(new, columns=BLOCK_COLS).to_excel(w, sheet_name="Blocks", index=False)

    blocks = le.read_blocks(src, src.name)
    first_block = next(b for b in blocks if b["sample_id"].endswith("000001"))
    assert first_block["_next_block_id"].endswith("000002")
    assert first_block["_next_page"] == 1
    know = le.prepare_knowledge({b["document_id"] for b in blocks}, cache_dir=tmp_path / "cache",
                                samples_path=f_samples)
    assert know["pool_size"] == len(pool) and "GRI 302-1" in know["model"]["classes"]
    assert len(list((tmp_path / "cache").glob("knowledge_*.pkl"))) == 1
    again = le.prepare_knowledge({"OTHER_2024_BCTN"}, cache_dir=tmp_path / "cache",
                                 samples_path=f_samples)  # id không có trong pool -> cùng cache
    assert again["cards"] == know["cards"] and len(list((tmp_path / "cache").glob("knowledge_*.pkl"))) == 1
    kept = le.filter_blocks(blocks, know, 0.3)
    by_block = le.prepare_blocks(kept, know)
    labels = [le.label_block(b, by_block[b["sample_id"]], know, use_llm=False) for b in kept]
    assert {b["sample_id"] for b in kept} >= {"NEW_2024_BCTN_block_000001", "NEW_2024_BCTN_block_000003"}
    assert all(r["source"] == "baseline" for r in labels)
    audit = json.loads(le.code_assessment_report(
        ["GRI 302-1"], {}, "Điện năng tiêu thụ 18 triệu kWh.", {"GRI 302-1": 0.42},
        ["GRI 302-1"], [], []))
    assert audit and all({"code", "baseline_score_not_probability", "target_evidence",
                          "context_evidence", "minimum_gate_passed", "final_disposition"} <= set(row)
                         for row in audit)

    f_blocks, f_details = le.save_excel(src, src.name, blocks, pd.DataFrame(labels), "baseline", len(kept),
                                        tmp_path / "out")
    wb = load_workbook(f_blocks)
    assert wb.sheetnames == ["Document", "Blocks"]                          # giữ nguyên các sheet của file gốc
    ws = wb["Blocks"]
    header = [c.value for c in ws[1]]
    got = {ws.cell(row=k, column=header.index("block_id") + 1).value:
           ws.cell(row=k, column=header.index("is_environmental") + 1).value for k in range(2, ws.max_row + 1)}
    assert set(got) == {b["block_id"] for b in new} and all(v is not None for v in got.values())
    assert got["NEW_2024_BCTN_block_000001"] is True
    assert load_workbook(f_details).sheetnames == ["Labels", "Summary", "Info"]

    # Chạy thử 1 block: block qua lọc nhưng chưa gán phải để trống, không được ghi FALSE
    out = le.block_labels(blocks, pd.DataFrame(labels[:1]), "baseline")
    skipped = [b["sample_id"] for b in kept[1:]]
    assert skipped and all(out[s]["is_environmental"] is None for s in skipped)
    assert all(out[b["sample_id"]]["is_environmental"] is False for b in blocks if not b["_env"])
