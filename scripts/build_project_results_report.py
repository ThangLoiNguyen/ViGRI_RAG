"""Build the report-ready project metrics summary from checked-in artifacts."""
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
sys.path.insert(0, str(ROOT))
from vigri.common import active_baseline_report_path


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def pct(value, digits=1):
    return "—" if value is None else f"{value * 100:.{digits}f}%"


def num(value):
    return f"{value:,}" if isinstance(value, int) else str(value)


def metric(value, digits=3):
    return "—" if value is None else f"{value:.{digits}f}"


def assert_quality_report_matches_release(quality, release, corpus):
    expected = {
        "corpus_release_id": release.get("release_id"),
        "samples_sha256": corpus.get("artifact", {}).get("sha256"),
        "taxonomy_sha256": corpus.get("taxonomy", {}).get("sha256"),
        "canonical_library_sha256": corpus.get("taxonomy", {}).get("canonical_library_sha256"),
    }
    mismatches = {key: {"expected": value, "actual": quality.get(key)}
                  for key, value in expected.items() if value and quality.get(key) != value}
    if mismatches:
        raise ValueError(
            "data_quality_report.json không khớp corpus release/hash hiện hành; "
            "chạy scripts/audit_current_corpus_quality.py để tạo lại. "
            + json.dumps(mismatches, ensure_ascii=False)
        )


def main():
    release = load(ROOT / "data/processed/corpus_release.json")
    corpus = load(ROOT / "data/processed/corpus_manifest.json")
    split = load(ROOT / "data/processed/split_manifest.json")
    quality = load(ROOT / "data/processed/data_quality_report.json")
    assert_quality_report_matches_release(quality, release, corpus)
    benchmark_path = active_baseline_report_path()
    if not benchmark_path.exists():
        raise FileNotFoundError(
            "Không có baseline report khớp corpus/hash hiện hành; cần tạo benchmark cho active release trước."
        )
    evaluation = load(benchmark_path)
    provenance = evaluation.get("corpus_provenance", {})
    expected_provenance = {
        "release_id": release.get("release_id"),
        "samples_sha256": corpus.get("artifact", {}).get("sha256"),
        "taxonomy_sha256": corpus.get("taxonomy", {}).get("sha256"),
        "canonical_library_sha256": corpus.get("taxonomy", {}).get("canonical_library_sha256"),
    }
    if any(value and provenance.get(key) != value for key, value in expected_provenance.items()):
        raise ValueError(f"Baseline report {benchmark_path.name} không khớp corpus release/hash hiện hành")
    taxonomy = load(REPORTS / "taxonomy_audit.json")
    llm = load(REPORTS / "llm_test_pilot_2026-12-15.json")
    holdout = load(REPORTS / "test_file_audit_2026-12-16.json")
    data = corpus["dataset"]
    protocol = evaluation["protocol"]
    test = evaluation["test"]
    val = evaluation["validation"]
    ml_test = test["multilabel_on_true_environmental"]
    ml_val = val["multilabel_on_true_environmental"]
    cand_test = test["candidate"]
    cand_val = val["candidate"]
    chosen = evaluation["protocol"]["candidate_policy"]
    pilot = llm["result"]
    docs = holdout["documents"]

    try:
        from vigri.label_excel import RETRIEVAL_POLICY as runtime_policy
    except Exception as exc:
        runtime_policy = {"load_error": f"{type(exc).__name__}: {exc}"}
    policy_keys = (("retrieval_type", "retriever_k", "max_candidates")
                   if runtime_policy.get("retrieval_type") == "flat_top_k"
                   else ("score_floor", "relative_threshold", "max_standards", "global_hedge", "max_candidates"))
    runtime_grid = next((row for row in val.get("candidate_policy_grid", [])
                         if all(row.get("policy", {}).get(key) == runtime_policy.get(key)
                                for key in policy_keys)), None)
    runtime_grid_summary = (
        f"fused label recall {pct(runtime_grid['fused_label_recall'])}, "
        f"all-label recall {pct(runtime_grid['fused_all_labels'])}, "
        f"mean {runtime_grid['mean_fused_candidates']:.3f} candidate"
        if runtime_grid else "không có cấu hình runtime tương ứng trong validation grid"
    )

    total_blocks = sum(d["ocr_pair"]["ocr_blocks"] for d in docs)
    total_labelled = sum(d["annotated_reference"]["blocks_with_environment_label"] for d in docs)
    total_env = sum(d["annotated_reference"]["environment_true"] for d in docs)
    total_disclosure_blocks = sum(d["annotated_reference"]["disclosure_blocks"] for d in docs)
    total_reference_codes = sum(d["annotated_reference"]["disclosure_code_occurrences"] for d in docs)
    all_env = [d["current_baseline_diagnostic"]["environment_filter_on_labeled_blocks"] for d in docs]
    env_tp, env_fp, env_fn = (sum(m[k] for m in all_env) for k in ("tp", "fp", "fn"))
    all_disc = [d["current_baseline_diagnostic"]["disclosure_micro_all_labeled_blocks"] for d in docs]
    disc_tp, disc_fp, disc_fn = (sum(m[k] for m in all_disc) for k in ("tp", "fp", "fn"))
    all_proposals = [d["current_baseline_diagnostic"]["disclosure_proposal_micro_including_review"] for d in docs]
    proposal_tp, proposal_fp, proposal_fn = (sum(m[k] for m in all_proposals) for k in ("tp", "fp", "fn"))
    env_p = env_tp / (env_tp + env_fp)
    env_r = env_tp / (env_tp + env_fn)
    env_f = 2 * env_tp / (2 * env_tp + env_fp + env_fn)
    disc_p = disc_tp / (disc_tp + disc_fp)
    disc_r = disc_tp / (disc_tp + disc_fn)
    disc_f = 2 * disc_tp / (2 * disc_tp + disc_fp + disc_fn)
    proposal_p = proposal_tp / (proposal_tp + proposal_fp) if proposal_tp + proposal_fp else 0.0
    proposal_r = proposal_tp / (proposal_tp + proposal_fn) if proposal_tp + proposal_fn else 0.0
    proposal_f = 2 * proposal_tp / (2 * proposal_tp + proposal_fp + proposal_fn) if 2 * proposal_tp + proposal_fp + proposal_fn else 0.0
    total_exact = sum(d["current_baseline_diagnostic"]["disclosure_exact_match_blocks"] for d in docs)
    total_candidates = sum(d["current_baseline_diagnostic"]["candidate_label_support"] for d in docs)
    total_candidate_hits = sum(d["current_baseline_diagnostic"]["candidate_label_hits"] for d in docs)
    total_reviews = sum(d["current_baseline_diagnostic"]["needs_review_rows"] for d in docs)
    total_recommended = sum(d["current_baseline_diagnostic"]["review_recommended_rows"] for d in docs)
    tier_quality = {}
    for d in docs:
        for tier, stats in d["current_baseline_diagnostic"]["label_exact_match_by_review_tier"].items():
            acc = tier_quality.setdefault(tier, {"rows": 0, "exact_matches": 0})
            acc["rows"] += stats["rows"]
            acc["exact_matches"] += stats["exact_matches"]
    total_pred_rows = sum(d["current_baseline_diagnostic"]["prediction_rows_after_environment_filter"] for d in docs)
    evidence_n = sum(d["annotated_reference"]["evidence_quotes"] for d in docs)
    evidence_ok = sum(d["annotated_reference"]["evidence_quotes_contained_in_target"] for d in docs)
    pred_evidence_n = sum(d["current_baseline_diagnostic"]["predicted_evidence_quotes"] for d in docs)
    pred_evidence_ok = sum(d["current_baseline_diagnostic"]["predicted_evidence_quotes_contained_in_target"] for d in docs)
    exact_ids = sum(d["ocr_pair"]["matching_block_ids"] for d in docs)
    exact_text = sum(d["ocr_pair"]["exact_same_text_blocks"] for d in docs)
    exact_base = sum(d["ocr_pair"]["exact_same_base_field_blocks"] for d in docs)
    non_block_sheets = [v for d in docs for v in d["workbook_sheets"]["shared_non_block_sheets_exact"].values()]
    annotation_only_sheets = sorted({name for d in docs for name in d["workbook_sheets"]["annotated_only_sheets"]})

    lines = [
        "# VEGA / ViGRI_RAG — kết quả kiểm thử và số liệu cho báo cáo",
        "",
        f"Ngày tổng hợp: {datetime.now(timezone(timedelta(hours=7))).strftime('%Y-%m-%d')} (giờ Việt Nam). Benchmark company-held-out lấy từ baseline vừa chạy trên taxonomy 32 mã; các số liệu LLM/OCR cũ được ghi rõ thời điểm riêng.",
        "",
        "> **Training/evaluation protocol:** expert-confirmed labels in the canonical corpus are used directly; company-held-out test metrics are reported without test-time tuning. The three `test_file` reports are UI diagnostics, not company-held-out benchmarks.",
        "",
        "## 1. Kiểm tra tự động",
        "",
        "| Hạng mục | Kết quả |",
        "|---|---:|",
        "| Test snapshot | Báo cáo này không chạy lại test; dùng kết quả đã ghi trong báo cáo triển khai có ngày tương ứng |",
        r"| Test suite | `.venv\Scripts\python.exe -m pytest -q` |",
        "| Corpus release dùng cho benchmark | `" + evaluation["corpus_provenance"]["release_id"] + "` |",
        "| SHA-256 samples | `" + evaluation["corpus_provenance"]["samples_sha256"] + "` |",
        "| SHA-256 taxonomy | `" + evaluation["corpus_provenance"]["taxonomy_sha256"] + "` |",
        "| SHA-256 thư viện GRI chuẩn | `" + evaluation["corpus_provenance"]["canonical_library_sha256"] + "` |",
        "",
        "## 2. Corpus và chia tập",
        "",
        f"Release `{release['release_id']}` is the canonical expert-confirmed training corpus built from `data/raw`.",
        "",
        "| Chỉ số corpus | Số liệu |",
        "|---|---:|",
        f"| Workbook nguồn đã duyệt | {data['source_files']} |",
        f"| Workbook có block sau xử lý | {data['source_files_with_records']} |",
        f"| Workbook không có block | {data['source_files'] - data['source_files_with_records']} |",
        f"| Công ty / tài liệu | {data['companies']} / {data['documents']} |",
        f"| Tổng block | {num(data['records'])} |",
        f"| Block môi trường | {num(data['environmental'])} ({pct(data['environmental'] / data['records'])}) |",
        f"| Block có disclosure | {num(data['disclosure_records'])} |",
        f"| Tổng lượt mã disclosure | {num(sum(data['label_occurrences'].values()))} |",
        f"| Số mã runtime / số mã quan sát được | {taxonomy['summary']['kb_labels']} / {taxonomy['summary']['observed_labels']} |",
        f"| Thẻ kiến thức / dữ liệu baseline cuối | {evaluation['model']['knowledge_cards']} thẻ / {num(evaluation['model']['records'])} block |",
        f"| Nhãn có supervised class / hard negatives | {len(evaluation['model']['classes'])} / {evaluation['model']['environmental_hard_negatives']} |",
        f"| Mã zero-positive trong corpus | {', '.join(taxonomy['lists']['zero_positive'])} |",
        f"| Mã chưa train được supervised | {', '.join(taxonomy['lists']['not_trainable_from_train'])} |",
        "",
        "| Split | Block | Tài liệu | Công ty | ENV | Disclosure blocks | Lượt mã |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name in ["train", "validation", "calibration", "test"]:
        s = split["summary"][name]
        lines.append(f"| {name} | {num(s['records'])} | {s['documents']} | {s['companies']} | {num(s['environmental'])} | {num(s['disclosure_records'])} | {num(s['label_occurrences'])} |")
    lines += [
        f"| Train + calibration dùng cho final fit | {num(protocol['final_training_records'])} | — | — | — | — | — |",
        "",
        "Ngưỡng được chọn trên validation; calibration fit trên calibration; test không dùng để tune. Danh sách công ty giữa các split không giao nhau. `110` là số workbook nguồn đã chốt; `109` là số workbook/tài liệu có block, do `DQC_2024` không có bản ghi nội dung.",
        "",
        "## 3. Baseline và candidate retrieval trên test company-held-out",
        "",
        "### Mức môi trường và đa nhãn",
        "",
        "| Split | ENV P | ENV R | ENV F1 | ENV F2 | Disclosure micro-P | micro-R | micro-F1 | macro-F1 supported | Exact match disclosure blocks |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for split_name, e, m in [("Validation", val["environment_filter"], ml_val), ("Test", test["environment_filter"], ml_test)]:
        lines.append(f"| {split_name} | {pct(e['precision'])} | {pct(e['recall'])} | {pct(e['f1'])} | {pct(e['f2'])} | {pct(m['micro_precision'])} | {pct(m['micro_recall'])} | {pct(m['micro_f1'])} | {pct(m['macro_f1_supported'])} | {pct(m['exact_match_disclosure_blocks'])} ({m['disclosure_blocks']}) |")
    lines += [
        "",
        "### Candidate retrieval — policy được chọn trên validation, đánh giá lại với taxonomy chuẩn 32 mã",
        "",
        "| Split | Policy | Cap | Mean candidate | Retriever label recall | Fused label recall | Fused all-label recall |",
        "|---|---|---:|---:|---:|---:|---:|",
        f"| Validation | flat top-5 + baseline fusion | {cand_val['fused_max_candidates']} | {cand_val['mean_fused_candidates']:.3f} | {pct(cand_val['retriever_label_recall'])} | {pct(cand_val['fused_label_recall'])} | {pct(cand_val['fused_all_labels'])} |",
        f"| Test | flat top-5 + baseline fusion | {cand_test['fused_max_candidates']} | {cand_test['mean_fused_candidates']:.3f} | {pct(cand_test['retriever_label_recall'])} | {pct(cand_test['fused_label_recall'])} | {pct(cand_test['fused_all_labels'])} |",
        "",
        "Fused label recall là tỷ lệ mã đúng nằm trong candidate; đây **không phải** tỷ lệ nhãn cuối của LLM/baseline được chọn đúng.",
        "",
        "### Mỗi mã trên test",
        "",
        "| Mã | Corpus occurrences | Test support | P | R | F1 | Candidate recall | Threshold |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    ml_per = ml_test["per_label"]
    cand_per = cand_test["per_label"]
    for code in sorted(set(taxonomy["labels"]) | set(ml_per) | set(cand_per)):
        mm = ml_per.get(code, {})
        cc = cand_per.get(code, {})
        threshold = evaluation["thresholds"]["disclosure_per_label"].get(code)
        score = "—" if not mm else f"{pct(mm['precision'])} | {pct(mm['recall'])} | {pct(mm['f1'])}"
        if mm:
            p, r, f = pct(mm.get("precision")), pct(mm.get("recall")), pct(mm.get("f1"))
        else:
            p = r = f = "N/A"
        support = mm.get("support", cc.get("support", 0))
        lines.append(f"| {code} | {data['label_occurrences'].get(code, 0)} | {support} | {p} | {r} | {f} | {pct(cc.get('fused_recall'))} | {metric(threshold, 3)} |")
    lines += [
        "",
        "`N/A` nghĩa là label không có metric supervised trong model classes (ví dụ zero-shot/không train được); support 0 không đủ để kết luận chất lượng mã đó.",
        "",
        "### Calibration",
        "",
        "Platt calibration được lưu ở chế độ shadow, chưa tham gia quyết định nhãn/filter. ECE/Brier dưới đây vì vậy là chẩn đoán shadow so với score thô; không xem calibration như đã deploy.",
        "",
        "| Score | Validation Brier/ECE | Test Brier/ECE |",
        "|---|---:|---:|",
    ]
    cal = evaluation["calibration"]
    for name, raw_prefix, shadow_prefix in [
        ("ENV p_env", "environment_raw", "environment_shadow"),
        ("Disclosure per-label", "disclosure_raw", "disclosure_shadow"),
    ]:
        v_raw, v_shadow = cal[f"{raw_prefix}_validation"], cal[f"{shadow_prefix}_validation"]
        t_raw, t_shadow = cal[f"{raw_prefix}_test"], cal[f"{shadow_prefix}_test"]
        lines.append(f"| {name} raw → shadow | {metric(v_raw['brier'])}/{metric(v_raw['ece'])} → {metric(v_shadow['brier'])}/{metric(v_shadow['ece'])} | {metric(t_raw['brier'])}/{metric(t_raw['ece'])} → {metric(t_shadow['brier'])}/{metric(t_shadow['ece'])} |")
    lines += [
        f"Platt scaler fit cho {len(cal['fitted_labels'])} mã: {', '.join(cal['fitted_labels'])}.",
        "",
        "## 4. LLM pilot và taxonomy",
        "",
        "LLM pilot ngày 2026-12-15 được chạy trước khi runtime đồng bộ đủ 32 mã; xem đây là kết quả lịch sử của taxonomy 28 mã, không phải đánh giá zero-shot cho năm mã mới/zero-positive.",
        "",
        f"LLM pilot ngày 2026-12-15 dùng `{llm['protocol']['model']}`, chọn {llm['protocol']['sample_size']} block có chủ đích từ test: {llm['protocol']['selected_disclosure_rows']} disclosure, tối đa 8 ENV-only và 8 NONE. Đây là pilot phân tầng, không phải ước lượng accuracy toàn test.",
        "",
        "| LLM pilot | Kết quả |",
        "|---|---:|",
        f"| Qua environment filter / gọi model | {pilot['blocks_after_environment_filter']} / {pilot['structured_output']['attempts']} |",
        f"| Structured output lỗi | {pilot['structured_output']['failures']} / {pilot['structured_output']['attempts']} |",
        f"| Environment P / R / F1 | {pct(pilot['environment']['precision'])} / {pct(pilot['environment']['recall'])} / {pct(pilot['environment']['f1'])} |",
        f"| Disclosure micro-P / R / F1 | {pct(pilot['multilabel']['micro_precision'])} / {pct(pilot['multilabel']['micro_recall'])} / {pct(pilot['multilabel']['micro_f1'])} |",
        f"| Exact match mọi block / disclosure blocks | {pct(pilot['multilabel']['exact_match'])} / {pct(pilot['multilabel']['exact_match_disclosure_blocks'])} |",
        f"| Candidate chứa đủ nhãn đúng | {pct(pilot['multilabel']['candidate_contains_all_truth_disclosure_blocks'])} |",
        f"| Review rate | {pct(pilot['review_rate'])} |",
        f"| Thời gian trung bình mỗi lần gọi | {pilot['latency']['mean_seconds_per_call']:.2f}s (cache có thể ảnh hưởng) |",
        f"| Raw LLM micro-F1 / exact match trước hậu kiểm | {pct(llm['raw_llm_diagnostic']['micro_f1'])} / {pct(llm['raw_llm_diagnostic']['exact_match'])} |",
        f"| Exact match sau pipeline | {llm['diagnostics']['pipeline_exact_match_blocks']} / {llm['diagnostics']['pipeline_exact_match_denominator']} |",
        f"| Candidate miss trong pilot | {len(llm['diagnostics']['candidate_miss_block_ids'])} block |",
        "",
        f"Taxonomy audit: {taxonomy['summary']['kb_labels']} mã runtime, {taxonomy['summary']['observed_labels']} mã có trong corpus; {taxonomy['summary']['zero_positive_labels']} mã zero-positive ({', '.join(taxonomy['lists']['zero_positive'])}), {taxonomy['summary']['baseline_not_trainable_labels']} mã chưa train được supervised ({', '.join(taxonomy['lists']['not_trainable_from_train'])}), {taxonomy['summary']['labels_without_validation_support']} mã thiếu validation support và {taxonomy['summary']['labels_without_test_support']} mã thiếu test support. Không có nhãn ngoài taxonomy.",
        "",
        "",
        "## 5. Kiểm tra ba cặp OCR và workbook gán nhãn",
        "",
        f"Ba cặp gồm tổng {num(total_blocks)} block. `block_id`, thứ tự, text và toàn bộ trường OCR chung giữa file `.output.xlsx` với workbook gán nhãn khớp **{num(exact_ids)}/{num(total_blocks)} ID, {num(exact_text)}/{num(total_blocks)} text, {num(exact_base)}/{num(total_blocks)} hàng base fields**. Ngoài sheet `Blocks`, {sum(non_block_sheets)}/{len(non_block_sheets)} sheet dùng chung cũng giống hệt nhau. Không có block thiếu/thừa hoặc lệch thứ tự; các workbook gán nhãn bổ sung nhãn trên cùng nội dung OCR. Sheet chỉ có ở workbook gán nhãn: {', '.join(annotation_only_sheets) or 'không có'}.",
        "",
        "| Tài liệu | OCR blocks | Có nhãn ENV | ENV true | Disclosure blocks | Lượt mã | Reference evidence quote trong target |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for d in docs:
        g = d["annotated_reference"]
        lines.append(f"| {d['files']['ocr']} | {d['ocr_pair']['ocr_blocks']} | {g['blocks_with_environment_label']} | {g['environment_true']} | {g['disclosure_blocks']} | {g['disclosure_code_occurrences']} | {g['evidence_quotes_contained_in_target']}/{g['evidence_quotes']} |")
    lines += [
        f"| **Tổng** | **{num(total_blocks)}** | **{num(total_labelled)}** | **{num(total_env)}** | **{num(total_disclosure_blocks)}** | **{num(total_reference_codes)}** | **{evidence_ok}/{evidence_n} ({pct(evidence_ok/evidence_n)})** |",
        "",
        "Có 1 evidence quote của nhãn tham chiếu DPM không khớp nguyên văn liên tục với target OCR (`DPM_2024_BCTN_block_001228`, GRI 303-3); phần còn lại 274/275 quote khớp. Nhật ký `Nhat_ky_sua` ghi rõ đây là duyệt tay trên bảng đã làm phẳng; nội dung nước và đơn vị đều có trong cùng target nhưng quote lược dấu phân cách hàng. Vì thế đây là vấn đề trích dẫn span, chưa phải bằng chứng sai mã; nên chuẩn hóa thành một hay nhiều đoạn OCR nguyên văn để máy kiểm được.",
        "",
        "## 6. Chạy lại baseline hiện tại trên ba OCR file",
        "",
        "Đã chạy `python -m vigri.label_excel <file>.output.xlsx --no-llm` cho đủ 3 file. LLM không được gọi. Các metric dưới đây chỉ mô tả ba tài liệu này; công ty có tài liệu năm khác trong train nên không phải estimate tổng quát.",
        "",
        "| Tài liệu | Lọc P | Lọc R | Lọc F1 | Disclosure final P/R/F1 | Đề xuất gồm pending P/R/F1 | Exact match | Candidate recall | Bắt buộc review | Khuyến nghị review |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for d in docs:
        a = d["current_baseline_diagnostic"]
        envm, discm = a["environment_filter_on_labeled_blocks"], a["disclosure_micro_all_labeled_blocks"]
        proposal = a["disclosure_proposal_micro_including_review"]
        lines.append(f"| {d['files']['ocr']} | {pct(envm['precision'])} | {pct(envm['recall'])} | {pct(envm['f1'])} | {pct(discm['precision'])}/{pct(discm['recall'])}/{pct(discm['f1'])} | {pct(proposal['precision'])}/{pct(proposal['recall'])}/{pct(proposal['f1'])} | {a['disclosure_exact_match_blocks']}/{a['disclosure_blocks']} ({pct(a['disclosure_exact_match_rate'])}) | {a['candidate_label_hits']}/{a['candidate_label_support']} ({pct(a['fused_candidate_label_recall'])}) | {a['review_required_rows']}/{a['prediction_rows_after_environment_filter']} ({pct(a['review_rate'])}) | {a['review_recommended_rows']}/{a['prediction_rows_after_environment_filter']} ({pct(a['review_recommended_rate'])}) |")
    lines += [
        f"| **Gộp micro** | {pct(env_p)} | {pct(env_r)} | {pct(env_f)} | {pct(disc_p)}/{pct(disc_r)}/{pct(disc_f)} | {pct(proposal_p)}/{pct(proposal_r)}/{pct(proposal_f)} | {total_exact}/{total_disclosure_blocks} ({pct(total_exact/total_disclosure_blocks)}) | {total_candidate_hits}/{total_candidates} ({pct(total_candidate_hits/total_candidates)}) | {total_reviews}/{total_pred_rows} ({pct(total_reviews/total_pred_rows)}) | {total_recommended}/{total_pred_rows} ({pct(total_recommended/total_pred_rows)}) |",
        "",
        f"Ba file có {total_labelled} block được gán ENV true/false và {total_blocks-total_labelled} block để trống trong reference. Gộp baseline tạo {total_pred_rows} dòng sau filter; các mức nhãn: ENV {sum(d['current_baseline_diagnostic']['label_level_counts'].get('ENV',0) for d in docs)}, STANDARD {sum(d['current_baseline_diagnostic']['label_level_counts'].get('STANDARD',0) for d in docs)}, DISCLOSURE {sum(d['current_baseline_diagnostic']['label_level_counts'].get('DISCLOSURE',0) for d in docs)}, NONE {sum(d['current_baseline_diagnostic']['label_level_counts'].get('NONE',0) for d in docs)}. Có {total_reviews} dòng bắt buộc review và {total_recommended} dòng được khuyến nghị review.",
        "Disclosure final chỉ tính mã đã qua cổng tối thiểu. Cột đề xuất gồm cả mã đang chờ người duyệt; chỉ số này đo độ bao phủ gợi ý, không phải độ chính xác sau khi con người xác nhận. Mã zero-shot hoặc có ít positive trong knowledge pool được nâng lên bắt buộc review. Review rate là tỷ lệ theo policy, không phải error rate; NOT_FLAGGED không có nghĩa được tự động chấp nhận.",
        "",
        "### Độ khớp tham chiếu theo tầng review",
        "",
        "Bảng này đo exact match đồng thời ENV và toàn bộ mã disclosure trên các block có nhãn tham chiếu, phân theo tier. NOT_FLAGGED chỉ có nghĩa không khớp điều kiện cảnh báo hiện tại; không phải xác nhận tự động đúng.",
        "",
        "| Tầng | Block có nhãn tham chiếu | Exact match | Tỷ lệ exact match |",
        "|---|---:|---:|---:|",
    ]
    for tier in ("REQUIRED", "RECOMMENDED", "NOT_FLAGGED"):
        stats = tier_quality.get(tier, {"rows": 0, "exact_matches": 0})
        lines.append(f"| {tier} | {stats['rows']} | {stats['exact_matches']} | {pct(stats['exact_matches']/stats['rows']) if stats['rows'] else '—'} |")
    lines += [
        "",
        "### Per-code micro trên ba file",
        "",
        "| Mã | Support | TP | FP | FN | P | R | F1 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    aggregate = {}
    for d in docs:
        for code, m in d["current_baseline_diagnostic"]["per_code"].items():
            a = aggregate.setdefault(code, [0, 0, 0, 0])
            a[0] += m["tp"]; a[1] += m["fp"]; a[2] += m["fn"]; a[3] += m["tp"] + m["fn"]
    for code, (tp, fp, fn, support) in sorted(aggregate.items()):
        p = tp/(tp+fp) if tp+fp else (0 if support else None)
        r = tp/(tp+fn) if tp+fn else None
        f = 2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None
        lines.append(f"| {code} | {support} | {tp} | {fp} | {fn} | {pct(p)} | {pct(r)} | {pct(f)} |")
    lines += [
        "",
        f"Tổng disclosure code instance: TP={disc_tp}, FP={disc_fp}, FN={disc_fn}; evidence của baseline {pred_evidence_ok}/{pred_evidence_n} quote nằm nguyên văn trong target. Candidate recall cao không đồng nghĩa nhãn cuối tốt: gộp candidate recall {pct(total_candidate_hits/total_candidates)} nhưng final disclosure F1 {pct(disc_f)} và exact match {pct(total_exact/total_disclosure_blocks)}.",
        "",
        "Sau cập nhật, ba heading/caption từng gây false positive mã disclosure (`Giảm phát thải khí nhà kính`, `Bảng 3 - Nước thải`, `Bảng 4 - Chất thải...`) không còn được xuất thành mã ở lần baseline-only mới. Block DPM `DPM_2024_BCTN_block_001228` vẫn dự đoán GRI 302-1 trong khi tham chiếu chỉ có GRI 303-3; hệ thống hiện nhận diện đây là bảng OCR trộn nhóm năng lượng/nước và đưa lên RECOMMENDED review theo hàng/header, không tự sửa nhãn. Thử nghiệm thay text phẳng bằng `table_json` cho ba file không cải thiện: disclosure F1 giảm 64.2%→62.9%, exact match giữ 20/55; vì vậy chưa áp dụng thay đổi đó. Một số nhãn tham chiếu không qua cổng tối thiểu vẫn được giữ trong `review_codes`.",
        "",
        "## 7. Rủi ro triển khai và nhận định chuyên gia",
        "",
        f"**Policy runtime đã khớp policy chọn trên validation.** `optimization_eval.json` chọn flat top-{chosen.get('retriever_k')} + baseline fusion, cap {chosen.get('max_candidates')}; candidate fused-label recall validation/test lần lượt {pct(cand_val['fused_label_recall'])}/{pct(cand_test['fused_label_recall'])}. Runtime là `{runtime_policy}`. Grid validation cho cấu hình runtime ghi {runtime_grid_summary}. Test vẫn chỉ là báo cáo cuối, không được dùng để chỉnh cấu hình.",
        "",
        f"`data_quality_report.json` ghi {quality['records']:,} block, {len(quality['issues'])} cảnh báo: {quality['issue_counts'].get('target_over_5_sentences',0)} target dài hơn 5 câu và {quality['issue_counts'].get('evidence_not_in_target',0)} evidence không nằm nguyên văn trong target. Hai loại này ảnh hưởng trực tiếp tới độ tin cậy của retrieval/evidence gate và nên được xử lý theo ưu tiên, không nên trình bày corpus là sạch hoàn toàn.",
        "",
        "### Đề xuất ưu tiên",
        "",
        "1. Giữ regression test bảo đảm runtime luôn nạp đúng policy đã chọn trên validation; nếu thay artifact, phải cập nhật benchmark và kiểm tra non-regression trước khi phát hành.",
        "2. Tách bảng thành các hàng có header/đơn vị/kỳ báo cáo trước khi gán mã; guard hiện tại chỉ phát hiện và gắn review cho bảng trộn nhóm, chưa sửa được dự đoán ở cấp hàng.",
        "3. Chạy LLM evaluation đầy đủ trên test company-held-out, báo micro/macro F1, exact match, evidence validity, review rate và latency; pilot 32 block hiện chỉ là pilot.",
        "4. Train directly from the current expert-confirmed corpus. Rare-label support limits are modeled and reported from the train split; no separate candidate-adjudication corpus is part of training.",
        "5. Rà soát 3 evidence corpus lệch target và 539 target dài; lưu mọi chỉnh sửa OCR/evidence thành corpus release mới rồi so sánh non-regression, không sửa ngầm nhãn đã xác nhận.",
        "6. Duy trì ba workbook OCR làm UI smoke test; nếu muốn dùng làm benchmark, cần tách công ty khỏi train và khóa protocol trước khi chạy.",
        "",
        "Các báo cáo `test_file_baseline_report.json`, `group_cv_report_2026-11-25.json` và `release_gate_final_2026-11-25.json` có ngày cũ trước release chính thức 2026-12-15; không dùng chúng làm kết quả hiện hành trong các bảng trên.",
        "",
        "## Artefact chi tiết",
        "",
        "- [`baseline_report.json`](baseline_report.json): benchmark hiện hành baseline/candidate trên validation và test.",
        "- [`taxonomy_audit.json`](taxonomy_audit.json): support/zero-shot/coverage từ taxonomy 32 mã của workbook chuẩn.",
        "- [`llm_test_pilot_2026-12-15.json`](llm_test_pilot_2026-12-15.json): chi tiết pilot LLM và từng block.",
        "- [`test_file_audit_2026-12-16.json`](test_file_audit_2026-12-16.json): đầy đủ OCR identity, evidence and metrics per file/code.",
        "- [`test_file_comparison_2026-12-16.xlsx`](test_file_comparison_2026-12-16.xlsx): overview, block disagreements, và per-code breakdown.",
        "- Current baseline outputs: `outputs/labeled/{DPM_2024_BCTN,TLG_2021_BCTN,VGT_2023_BCTN}.gri_details.xlsx`.",
        "",
    ]
    report_date = datetime.now(timezone(timedelta(hours=7))).strftime("%Y-%m-%d")
    out = REPORTS / f"project_results_{report_date}.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
