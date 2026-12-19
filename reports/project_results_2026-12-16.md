# VEGA / ViGRI_RAG — kết quả kiểm thử và số liệu cho báo cáo

Ngày tổng hợp: 2026-12-16 (giờ Việt Nam). Benchmark company-held-out lấy từ baseline vừa chạy trên taxonomy 32 mã; các số liệu LLM/OCR cũ được ghi rõ thời điểm riêng.

> **Training/evaluation protocol:** expert-confirmed labels in the canonical corpus are used directly; company-held-out test metrics are reported without test-time tuning. The three `test_file` reports are UI diagnostics, not company-held-out benchmarks.

## 1. Kiểm tra tự động

| Hạng mục | Kết quả |
|---|---:|
| Test snapshot | 55 passed ở lần chạy trước; chưa chạy lại sau các thay đổi mới nhất |
| Test suite | `\.venv\Scripts\python.exe -m pytest -q` |
| Corpus release dùng cho benchmark | `official-2026-12-15-v1` |
| SHA-256 samples | `e6440c3e39d39eba65f299ecb4b680a6027031d53e2ee83bec5cb439cdbb3c74` |
| SHA-256 taxonomy | `45435073323a960491bbddef00e583525c98c8150867a181b822a75f4390914c` |
| SHA-256 thư viện GRI chuẩn | `e03ae61c86d94c2d7dc2c3821def8be7ebeafcc1e3252640f5fd927a35df0156` |

## 2. Corpus và chia tập

Release `official-2026-12-15-v1` is the canonical expert-confirmed training corpus built from `data/raw`.

| Chỉ số corpus | Số liệu |
|---|---:|
| Workbook nguồn đã duyệt | 110 |
| Workbook có block sau xử lý | 109 |
| Workbook không có block | 1 |
| Công ty / tài liệu | 24 / 109 |
| Tổng block | 140,029 |
| Block môi trường | 10,935 (7.8%) |
| Block có disclosure | 2,006 |
| Tổng lượt mã disclosure | 2,523 |
| Số mã runtime / số mã quan sát được | 32 / 27 |
| Thẻ kiến thức / dữ liệu baseline cuối | 871 thẻ / 100,658 block |
| Nhãn có supervised class / hard negatives | 26 / 0 |
| Mã zero-positive trong corpus | GRI 302-2, GRI 304-1, GRI 304-4, GRI 305-6, GRI 308-2 |
| Mã chưa train được supervised | GRI 302-2, GRI 304-1, GRI 304-3, GRI 304-4, GRI 305-6, GRI 308-2 |

| Split | Block | Tài liệu | Công ty | ENV | Disclosure blocks | Lượt mã |
|---|---:|---:|---:|---:|---:|---:|
| train | 84,815 | 61 | 14 | 6,647 | 1,185 | 1,472 |
| validation | 17,929 | 19 | 4 | 1,324 | 277 | 368 |
| calibration | 15,843 | 10 | 2 | 967 | 110 | 138 |
| test | 21,442 | 19 | 4 | 1,997 | 434 | 545 |
| Train + calibration dùng cho final fit | 100,658 | — | — | — | — | — |

Ngưỡng được chọn trên validation; calibration fit trên calibration; test không dùng để tune. Danh sách công ty giữa các split không giao nhau. `110` là số workbook nguồn đã chốt; `109` là số workbook/tài liệu có block, do `DQC_2024` không có bản ghi nội dung.

## 3. Baseline và candidate retrieval trên test company-held-out

### Mức môi trường và đa nhãn

| Split | ENV P | ENV R | ENV F1 | ENV F2 | Disclosure micro-P | micro-R | micro-F1 | macro-F1 supported | Exact match disclosure blocks |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Validation | 54.9% | 87.1% | 67.3% | 77.9% | 58.5% | 48.8% | 53.2% | 23.3% | 47.5% (276) |
| Test | 75.3% | 84.6% | 79.7% | 82.5% | 54.2% | 56.0% | 55.1% | 36.7% | 50.6% (429) |

### Candidate retrieval — policy được chọn trên validation, đánh giá lại với taxonomy chuẩn 32 mã

| Split | Policy | Cap | Mean candidate | Retriever label recall | Fused label recall | Fused all-label recall |
|---|---|---:|---:|---:|---:|---:|
| Validation | flat top-5 + baseline fusion | 8 | 6.722 | 89.9% | 96.2% | 94.9% |
| Test | flat top-5 + baseline fusion | 8 | 6.767 | 86.2% | 97.4% | 96.8% |

Fused label recall là tỷ lệ mã đúng nằm trong candidate; đây **không phải** tỷ lệ nhãn cuối của LLM/baseline được chọn đúng.

### Mỗi mã trên test

| Mã | Corpus occurrences | Test support | P | R | F1 | Candidate recall | Threshold |
|---|---:|---:|---:|---:|---:|---:|---:|
| GRI 301-1 | 24 | 4 | 100.0% | 75.0% | 85.7% | 100.0% | 0.700 |
| GRI 301-2 | 75 | 42 | 60.9% | 33.3% | 43.1% | 97.6% | 0.700 |
| GRI 301-3 | 10 | 3 | 0.0% | 0.0% | 0.0% | 100.0% | 0.700 |
| GRI 302-1 | 245 | 49 | 37.0% | 81.6% | 51.0% | 100.0% | 0.671 |
| GRI 302-2 | 0 | 0 | N/A | N/A | N/A | — | — |
| GRI 302-3 | 44 | 9 | 100.0% | 22.2% | 36.4% | 88.9% | 0.700 |
| GRI 302-4 | 118 | 19 | 28.6% | 42.1% | 34.0% | 100.0% | 0.700 |
| GRI 302-5 | 2 | 0 | 0.0% | 0.0% | 0.0% | — | 0.700 |
| GRI 303-1 | 182 | 19 | 44.4% | 21.1% | 28.6% | 100.0% | 0.673 |
| GRI 303-2 | 496 | 90 | 64.3% | 70.0% | 67.0% | 100.0% | 0.700 |
| GRI 303-3 | 87 | 18 | 80.0% | 22.2% | 34.8% | 100.0% | 0.700 |
| GRI 303-4 | 27 | 7 | 0.0% | 0.0% | 0.0% | 71.4% | 0.700 |
| GRI 303-5 | 48 | 14 | 16.7% | 7.1% | 10.0% | 57.1% | 0.700 |
| GRI 304-1 | 0 | 0 | N/A | N/A | N/A | — | — |
| GRI 304-2 | 56 | 5 | 66.7% | 80.0% | 72.7% | 100.0% | 0.700 |
| GRI 304-3 | 8 | 6 | N/A | N/A | N/A | 100.0% | — |
| GRI 304-4 | 0 | 0 | N/A | N/A | N/A | — | — |
| GRI 305-1 | 122 | 26 | 32.8% | 73.1% | 45.2% | 100.0% | 0.564 |
| GRI 305-2 | 78 | 25 | 69.0% | 80.0% | 74.1% | 96.0% | 0.505 |
| GRI 305-3 | 20 | 2 | 50.0% | 50.0% | 50.0% | 100.0% | 0.700 |
| GRI 305-4 | 14 | 1 | 0.0% | 0.0% | 0.0% | 100.0% | 0.700 |
| GRI 305-5 | 56 | 30 | 85.7% | 20.0% | 32.4% | 90.0% | 0.700 |
| GRI 305-6 | 0 | 0 | N/A | N/A | N/A | — | — |
| GRI 305-7 | 36 | 6 | 0.0% | 0.0% | 0.0% | 100.0% | 0.700 |
| GRI 306-1 | 69 | 12 | 25.0% | 16.7% | 20.0% | 100.0% | 0.700 |
| GRI 306-2 | 515 | 113 | 67.5% | 71.7% | 69.5% | 100.0% | 0.700 |
| GRI 306-3 | 28 | 2 | 0.0% | 0.0% | 0.0% | 100.0% | 0.700 |
| GRI 306-4 | 57 | 12 | 35.3% | 50.0% | 41.4% | 100.0% | 0.700 |
| GRI 306-5 | 14 | 1 | 0.0% | 0.0% | 0.0% | 100.0% | 0.700 |
| GRI 307-1 | 64 | 27 | 92.0% | 85.2% | 88.5% | 100.0% | 0.700 |
| GRI 308-1 | 28 | 3 | 33.3% | 33.3% | 33.3% | 100.0% | 0.700 |
| GRI 308-2 | 0 | 0 | N/A | N/A | N/A | — | — |

`N/A` nghĩa là label không có metric supervised trong model classes (ví dụ zero-shot/không train được); support 0 không đủ để kết luận chất lượng mã đó.

### Calibration

Platt calibration được lưu ở chế độ shadow, chưa tham gia quyết định nhãn/filter. ECE/Brier dưới đây vì vậy là chẩn đoán shadow so với score thô; không xem calibration như đã deploy.

| Score | Validation Brier/ECE | Test Brier/ECE |
|---|---:|---:|
| ENV p_env raw → shadow | 0.054/0.070 → 0.029/0.015 | 0.032/0.027 → 0.027/0.011 |
| Disclosure per-label raw → shadow | 0.014/0.043 → 0.009/0.018 | 0.014/0.045 → 0.009/0.021 |
Platt scaler fit cho 6 mã: GRI 301-2, GRI 302-1, GRI 302-4, GRI 303-1, GRI 303-2, GRI 306-2.

## 4. LLM pilot và taxonomy

LLM pilot ngày 2026-12-15 được chạy trước khi runtime đồng bộ đủ 32 mã; xem đây là kết quả lịch sử của taxonomy 28 mã, không phải đánh giá zero-shot cho năm mã mới/zero-positive.

LLM pilot ngày 2026-12-15 dùng `gemma4:e2b`, chọn 32 block có chủ đích từ test: 16 disclosure, tối đa 8 ENV-only và 8 NONE. Đây là pilot phân tầng, không phải ước lượng accuracy toàn test.

| LLM pilot | Kết quả |
|---|---:|
| Qua environment filter / gọi model | 22 / 22 |
| Structured output lỗi | 0 / 22 |
| Environment P / R / F1 | 100.0% / 79.2% / 88.4% |
| Disclosure micro-P / R / F1 | 72.2% / 74.3% / 73.2% |
| Exact match mọi block / disclosure blocks | 62.5% / 25.0% |
| Candidate chứa đủ nhãn đúng | 87.5% |
| Review rate | 59.4% |
| Thời gian trung bình mỗi lần gọi | 79.26s (cache có thể ảnh hưởng) |
| Raw LLM micro-F1 / exact match trước hậu kiểm | 66.7% / 6.2% |
| Exact match sau pipeline | 4 / 16 |
| Candidate miss trong pilot | 2 block |

Taxonomy audit: 32 mã runtime, 27 mã có trong corpus; 5 mã zero-positive (GRI 302-2, GRI 304-1, GRI 304-4, GRI 305-6, GRI 308-2), 6 mã chưa train được supervised (GRI 302-2, GRI 304-1, GRI 304-3, GRI 304-4, GRI 305-6, GRI 308-2), 6 mã thiếu validation support và 6 mã thiếu test support. Không có nhãn ngoài taxonomy.


## 5. Kiểm tra ba cặp OCR và workbook gán nhãn

Ba cặp gồm tổng 3,580 block. `block_id`, thứ tự, text và toàn bộ trường OCR chung giữa file `.output.xlsx` với workbook gán nhãn khớp **3,580/3,580 ID, 3,580/3,580 text, 3,580/3,580 hàng base fields**. Ngoài sheet `Blocks`, 24/24 sheet dùng chung cũng giống hệt nhau. Không có block thiếu/thừa hoặc lệch thứ tự; các workbook gán nhãn bổ sung nhãn trên cùng nội dung OCR. Sheet chỉ có ở workbook gán nhãn: Nhat_ky_sua.

| Tài liệu | OCR blocks | Có nhãn ENV | ENV true | Disclosure blocks | Lượt mã | Reference evidence quote trong target |
|---|---:|---:|---:|---:|---:|---:|
| DPM_2024_BCTN.output.xlsx | 1629 | 1195 | 174 | 23 | 29 | 177/178 |
| TLG_2021_BCTN.output.xlsx | 1359 | 1007 | 45 | 18 | 25 | 52/52 |
| VGT_2023_BCTN.output.xlsx | 592 | 454 | 41 | 14 | 17 | 45/45 |
| **Tổng** | **3,580** | **2,656** | **260** | **55** | **71** | **274/275 (99.6%)** |

Có 1 evidence quote của nhãn tham chiếu DPM không khớp nguyên văn liên tục với target OCR (`DPM_2024_BCTN_block_001228`, GRI 303-3); phần còn lại 274/275 quote khớp. Nhật ký `Nhat_ky_sua` ghi rõ đây là duyệt tay trên bảng đã làm phẳng; nội dung nước và đơn vị đều có trong cùng target nhưng quote lược dấu phân cách hàng. Vì thế đây là vấn đề trích dẫn span, chưa phải bằng chứng sai mã; nên chuẩn hóa thành một hay nhiều đoạn OCR nguyên văn để máy kiểm được.

## 6. Chạy lại baseline hiện tại trên ba OCR file

Đã chạy `python -m vigri.label_excel <file>.output.xlsx --no-llm` cho đủ 3 file. LLM không được gọi. Các metric dưới đây chỉ mô tả ba tài liệu này; công ty có tài liệu năm khác trong train nên không phải estimate tổng quát.

| Tài liệu | Lọc P | Lọc R | Lọc F1 | Disclosure final P/R/F1 | Đề xuất gồm pending P/R/F1 | Exact match | Candidate recall | Bắt buộc review | Khuyến nghị review |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| DPM_2024_BCTN.output.xlsx | 76.5% | 82.2% | 79.2% | 92.3%/41.4%/57.1% | 68.0%/58.6%/63.0% | 8/23 (34.8%) | 27/29 (93.1%) | 0/278 (0.0%) | 250/278 (89.9%) |
| TLG_2021_BCTN.output.xlsx | 97.1% | 73.3% | 83.5% | 100.0%/40.0%/57.1% | 92.3%/48.0%/63.2% | 3/18 (16.7%) | 24/25 (96.0%) | 0/54 (0.0%) | 35/54 (64.8%) |
| VGT_2023_BCTN.output.xlsx | 85.4% | 85.4% | 85.4% | 100.0%/70.6%/82.8% | 76.5%/76.5%/76.5% | 9/14 (64.3%) | 16/17 (94.1%) | 0/53 (0.0%) | 39/53 (73.6%) |
| **Gộp micro** | 80.5% | 81.2% | 80.8% | 97.1%/47.9%/64.2% | 76.4%/59.2%/66.7% | 20/55 (36.4%) | 67/71 (94.4%) | 0/385 (0.0%) | 324/385 (84.2%) |

Ba file có 2656 block được gán ENV true/false và 924 block để trống trong reference. Gộp baseline tạo 385 dòng sau filter; các mức nhãn: ENV 172, STANDARD 59, DISCLOSURE 31, NONE 123. Có 0 dòng bắt buộc review và 324 dòng được khuyến nghị review.
Disclosure final chỉ tính mã đã qua cổng tối thiểu. Cột đề xuất gồm cả mã đang chờ người duyệt; chỉ số này đo độ bao phủ gợi ý, không phải độ chính xác sau khi con người xác nhận. Mã zero-shot hoặc có ít positive trong knowledge pool được nâng lên bắt buộc review. Review rate là tỷ lệ theo policy, không phải error rate; NOT_FLAGGED không có nghĩa được tự động chấp nhận.

### Độ khớp tham chiếu theo tầng review

Bảng này đo exact match đồng thời ENV và toàn bộ mã disclosure trên các block có nhãn tham chiếu, phân theo tier. NOT_FLAGGED chỉ có nghĩa không khớp điều kiện cảnh báo hiện tại; không phải xác nhận tự động đúng.

| Tầng | Block có nhãn tham chiếu | Exact match | Tỷ lệ exact match |
|---|---:|---:|---:|
| REQUIRED | 0 | 0 | — |
| RECOMMENDED | 324 | 232 | 71.6% |
| NOT_FLAGGED | 61 | 42 | 68.9% |

### Per-code micro trên ba file

| Mã | Support | TP | FP | FN | P | R | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| GRI 301-1 | 1 | 0 | 0 | 1 | 0.0% | 0.0% | 0.0% |
| GRI 301-2 | 1 | 1 | 0 | 0 | 100.0% | 100.0% | 100.0% |
| GRI 301-3 | 2 | 0 | 0 | 2 | 0.0% | 0.0% | 0.0% |
| GRI 302-1 | 8 | 2 | 1 | 6 | 66.7% | 25.0% | 36.4% |
| GRI 302-4 | 8 | 2 | 0 | 6 | 100.0% | 25.0% | 40.0% |
| GRI 303-1 | 1 | 1 | 0 | 0 | 100.0% | 100.0% | 100.0% |
| GRI 303-2 | 13 | 8 | 0 | 5 | 100.0% | 61.5% | 76.2% |
| GRI 303-3 | 2 | 0 | 0 | 2 | 0.0% | 0.0% | 0.0% |
| GRI 303-4 | 1 | 0 | 0 | 1 | 0.0% | 0.0% | 0.0% |
| GRI 303-5 | 2 | 1 | 0 | 1 | 100.0% | 50.0% | 66.7% |
| GRI 304-2 | 3 | 1 | 0 | 2 | 100.0% | 33.3% | 50.0% |
| GRI 305-1 | 2 | 0 | 0 | 2 | 0.0% | 0.0% | 0.0% |
| GRI 305-5 | 2 | 2 | 0 | 0 | 100.0% | 100.0% | 100.0% |
| GRI 305-7 | 1 | 0 | 0 | 1 | 0.0% | 0.0% | 0.0% |
| GRI 306-1 | 2 | 2 | 0 | 0 | 100.0% | 100.0% | 100.0% |
| GRI 306-2 | 16 | 9 | 0 | 7 | 100.0% | 56.2% | 72.0% |
| GRI 306-4 | 1 | 1 | 0 | 0 | 100.0% | 100.0% | 100.0% |
| GRI 307-1 | 5 | 4 | 0 | 1 | 100.0% | 80.0% | 88.9% |

Tổng disclosure code instance: TP=34, FP=1, FN=37; evidence của baseline 168/168 quote nằm nguyên văn trong target. Candidate recall cao không đồng nghĩa nhãn cuối tốt: gộp candidate recall 94.4% nhưng final disclosure F1 64.2% và exact match 36.4%.

Sau cập nhật, ba heading/caption từng gây false positive mã disclosure (`Giảm phát thải khí nhà kính`, `Bảng 3 - Nước thải`, `Bảng 4 - Chất thải...`) không còn được xuất thành mã ở lần baseline-only mới. Block DPM `DPM_2024_BCTN_block_001228` vẫn dự đoán GRI 302-1 trong khi tham chiếu chỉ có GRI 303-3; hệ thống hiện nhận diện đây là bảng OCR trộn nhóm năng lượng/nước và đưa lên RECOMMENDED review theo hàng/header, không tự sửa nhãn. Thử nghiệm thay text phẳng bằng `table_json` cho ba file không cải thiện: disclosure F1 giảm 64.2%→62.9%, exact match giữ 20/55; vì vậy chưa áp dụng thay đổi đó. Một số nhãn tham chiếu không qua cổng tối thiểu vẫn được giữ trong `review_codes`.

## 7. Rủi ro triển khai và nhận định chuyên gia

**Policy runtime đã khớp policy chọn trên validation.** `optimization_eval.json` chọn flat top-5 + baseline fusion, cap 8; candidate fused-label recall validation/test lần lượt 96.2%/97.4%. Runtime là `{'score_floor': 0.015, 'relative_threshold': 0.55, 'max_standards': 4, 'global_hedge': 2, 'retrieval_type': 'flat_top_k', 'retriever_k': 5, 'max_candidates': 8}`. Grid validation cho cấu hình runtime ghi fused label recall 96.2%, all-label recall 94.9%, mean 6.722 candidate. Test vẫn chỉ là báo cáo cuối, không được dùng để chỉnh cấu hình.

`data_quality_report.json` ghi 140,029 block, 542 cảnh báo: 539 target dài hơn 5 câu và 3 evidence không nằm nguyên văn trong target. Hai loại này ảnh hưởng trực tiếp tới độ tin cậy của retrieval/evidence gate và nên được xử lý theo ưu tiên, không nên trình bày corpus là sạch hoàn toàn.

### Đề xuất ưu tiên

1. Giữ regression test bảo đảm runtime luôn nạp đúng policy đã chọn trên validation; nếu thay artifact, phải cập nhật benchmark và kiểm tra non-regression trước khi phát hành.
2. Tách bảng thành các hàng có header/đơn vị/kỳ báo cáo trước khi gán mã; guard hiện tại chỉ phát hiện và gắn review cho bảng trộn nhóm, chưa sửa được dự đoán ở cấp hàng.
3. Chạy LLM evaluation đầy đủ trên test company-held-out, báo micro/macro F1, exact match, evidence validity, review rate và latency; pilot 32 block hiện chỉ là pilot.
4. Train directly from the current expert-confirmed corpus. Rare-label support limits are modeled and reported from the train split; no separate candidate-adjudication corpus is part of training.
5. Rà soát 3 evidence corpus lệch target và 539 target dài; lưu mọi chỉnh sửa OCR/evidence thành corpus release mới rồi so sánh non-regression, không sửa ngầm nhãn đã xác nhận.
6. Duy trì ba workbook OCR làm UI smoke test; nếu muốn dùng làm benchmark, cần tách công ty khỏi train và khóa protocol trước khi chạy.

Các báo cáo `test_file_baseline_report.json`, `group_cv_report_2026-11-25.json` và `release_gate_final_2026-11-25.json` có ngày cũ trước release chính thức 2026-12-15; không dùng chúng làm kết quả hiện hành trong các bảng trên.

## Artefact chi tiết

- [`baseline_report.json`](baseline_report.json): benchmark hiện hành baseline/candidate trên validation và test.
- [`taxonomy_audit.json`](taxonomy_audit.json): support/zero-shot/coverage từ taxonomy 32 mã của workbook chuẩn.
- [`llm_test_pilot_2026-12-15.json`](llm_test_pilot_2026-12-15.json): chi tiết pilot LLM và từng block.
- [`test_file_audit_2026-12-16.json`](test_file_audit_2026-12-16.json): đầy đủ OCR identity, evidence and metrics per file/code.
- [`test_file_comparison_2026-12-16.xlsx`](test_file_comparison_2026-12-16.xlsx): overview, block disagreements, và per-code breakdown.
- Current baseline outputs: `outputs/labeled/{DPM_2024_BCTN,TLG_2021_BCTN,VGT_2023_BCTN}.gri_details.xlsx`.
