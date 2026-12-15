# VEGA / ViGRI_RAG — kết quả kiểm thử và số liệu cho báo cáo

Ngày tổng hợp: 2026-12-16 (giờ Việt Nam). Đây là bản trích số liệu từ artefact hiện có và lần chạy baseline-only mới trên 3 file OCR.

> **Ranh giới diễn giải:** nhãn corpus được chủ dự án xác nhận là nhãn chính thức dùng huấn luyện; corpus chưa phải bộ đánh giá gold được adjudicate độc lập. Các metric chính dưới đây đến từ test split company-held-out trong `optimization_eval.json`. Ba file `test_file` chỉ là chẩn đoán giao diện theo document; công ty của chúng có năm khác trong corpus, nên không gọi đây là company-held-out benchmark.

## 1. Kiểm tra tự động

| Hạng mục | Kết quả |
|---|---:|
| Toàn bộ pytest | **50 passed, 0 failed** |
| Test suite | `\.venv\Scripts\python.exe -m pytest -q` |
| Corpus release dùng cho benchmark | `official-2026-12-15-v1` |
| SHA-256 samples | `a9447e7e35b379c2463bfa65cafddbc1a04f0b8abdc91678be0d469a0048d256` |
| SHA-256 taxonomy | `4db3b0507eea4b805250db3f94119e647d80e9c2159ce01d8747a37dea2fd444` |

## 2. Corpus và chia tập

Release `official-2026-12-15-v1` có trạng thái `official_training_corpus`. Chủ dự án xác nhận nhãn chính thức; không ghi nhận adjudication độc lập và release không được tuyên bố là gold evaluation set.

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
| Số mã runtime / số mã quan sát được | 28 / 27 |
| Thẻ kiến thức / dữ liệu baseline cuối | 863 thẻ / 100,658 block |
| Nhãn có supervised class / hard negatives | 26 / 0 |
| Mã zero-shot trong model | GRI 304-3, GRI 308-2 |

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

### Candidate retrieval — policy trong `optimization_eval.json`

| Split | Policy | Cap | Mean candidate | Retriever label recall | Fused label recall | Fused all-label recall |
|---|---|---:|---:|---:|---:|---:|
| Validation | flat top-5 + baseline fusion | 8 | 6.711 | 89.9% | 96.2% | 94.9% |
| Test | flat top-5 + baseline fusion | 8 | 6.756 | 85.9% | 97.4% | 96.8% |

Fused label recall là tỷ lệ mã đúng nằm trong candidate; đây **không phải** tỷ lệ nhãn cuối của LLM/baseline được chọn đúng.

### Mỗi mã trên test

| Mã | Corpus occurrences | Test support | P | R | F1 | Candidate recall | Threshold |
|---|---:|---:|---:|---:|---:|---:|---:|
| GRI 301-1 | 24 | 4 | 100.0% | 75.0% | 85.7% | 100.0% | 0.700 |
| GRI 301-2 | 75 | 42 | 60.9% | 33.3% | 43.1% | 97.6% | 0.700 |
| GRI 301-3 | 10 | 3 | 0.0% | 0.0% | 0.0% | 100.0% | 0.700 |
| GRI 302-1 | 245 | 49 | 37.0% | 81.6% | 51.0% | 100.0% | 0.671 |
| GRI 302-3 | 44 | 9 | 100.0% | 22.2% | 36.4% | 88.9% | 0.700 |
| GRI 302-4 | 118 | 19 | 28.6% | 42.1% | 34.0% | 100.0% | 0.700 |
| GRI 302-5 | 2 | 0 | 0.0% | 0.0% | 0.0% | — | 0.700 |
| GRI 303-1 | 182 | 19 | 44.4% | 21.1% | 28.6% | 100.0% | 0.673 |
| GRI 303-2 | 496 | 90 | 64.3% | 70.0% | 67.0% | 100.0% | 0.700 |
| GRI 303-3 | 87 | 18 | 80.0% | 22.2% | 34.8% | 100.0% | 0.700 |
| GRI 303-4 | 27 | 7 | 0.0% | 0.0% | 0.0% | 71.4% | 0.700 |
| GRI 303-5 | 48 | 14 | 16.7% | 7.1% | 10.0% | 57.1% | 0.700 |
| GRI 304-2 | 56 | 5 | 66.7% | 80.0% | 72.7% | 100.0% | 0.700 |
| GRI 304-3 | 8 | 6 | N/A | N/A | N/A | 100.0% | — |
| GRI 305-1 | 122 | 26 | 32.8% | 73.1% | 45.2% | 100.0% | 0.564 |
| GRI 305-2 | 78 | 25 | 69.0% | 80.0% | 74.1% | 96.0% | 0.505 |
| GRI 305-3 | 20 | 2 | 50.0% | 50.0% | 50.0% | 100.0% | 0.700 |
| GRI 305-4 | 14 | 1 | 0.0% | 0.0% | 0.0% | 100.0% | 0.700 |
| GRI 305-5 | 56 | 30 | 85.7% | 20.0% | 32.4% | 90.0% | 0.700 |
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

Taxonomy audit: 28 mã runtime, 27 mã có trong corpus; 1 mã zero-positive (`GRI 308-2`), 2 mã không train được từ train (`GRI 308-2`, `GRI 304-3`), 2 mã thiếu validation support và 2 mã thiếu test support. Không có nhãn ngoài taxonomy.

## 5. Kiểm tra ba cặp OCR và workbook gán nhãn

Ba cặp gồm tổng 3,580 block. `block_id`, thứ tự, text và toàn bộ trường OCR chung giữa file `.output.xlsx` với workbook gán nhãn khớp **3,580/3,580 ID, 3,580/3,580 text, 3,580/3,580 hàng base fields**. Ngoài sheet `Blocks`, 24/24 sheet dùng chung cũng giống hệt nhau. Không có block thiếu/thừa hoặc lệch thứ tự; các workbook gán nhãn bổ sung nhãn trên cùng nội dung OCR. Sheet chỉ có ở workbook gán nhãn: Nhat_ky_sua.

| Tài liệu | OCR blocks | Có nhãn ENV | ENV true | Disclosure blocks | Lượt mã | Gold evidence quote trong target |
|---|---:|---:|---:|---:|---:|---:|
| DPM_2024_BCTN.output.xlsx | 1629 | 1195 | 174 | 23 | 29 | 177/178 |
| TLG_2021_BCTN.output.xlsx | 1359 | 1007 | 45 | 18 | 25 | 52/52 |
| VGT_2023_BCTN.output.xlsx | 592 | 454 | 41 | 14 | 17 | 45/45 |
| **Tổng** | **3,580** | **2,656** | **260** | **55** | **71** | **274/275 (99.6%)** |

Có 1 evidence quote của nhãn tham chiếu DPM không khớp nguyên văn liên tục với target OCR (`DPM_2024_BCTN_block_001228`, GRI 303-3); phần còn lại 274/275 quote khớp. Nhật ký `Nhat_ky_sua` ghi rõ đây là duyệt tay trên bảng đã làm phẳng; nội dung nước và đơn vị đều có trong cùng target nhưng quote lược dấu phân cách hàng. Vì thế đây là vấn đề trích dẫn span, chưa phải bằng chứng sai mã; nên chuẩn hóa thành một hay nhiều đoạn OCR nguyên văn để máy kiểm được.

## 6. Chạy lại baseline hiện tại trên ba OCR file

Đã chạy `python -m vigri.label_excel <file>.output.xlsx --no-llm` cho đủ 3 file. LLM không được gọi. Các metric dưới đây chỉ mô tả ba tài liệu này; công ty có tài liệu năm khác trong train nên không phải estimate tổng quát.

| Tài liệu | Lọc P | Lọc R | Lọc F1 | Disclosure micro-P | micro-R | micro-F1 | Exact match | Candidate recall | Bắt buộc review | Khuyến nghị review |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| DPM_2024_BCTN.output.xlsx | 78.9% | 81.6% | 80.2% | 68.0% | 58.6% | 63.0% | 13/23 (56.5%) | 29/29 (100.0%) | 0/272 (0.0%) | 239/272 (87.9%) |
| TLG_2021_BCTN.output.xlsx | 100.0% | 73.3% | 84.6% | 92.3% | 48.0% | 63.2% | 5/18 (27.8%) | 24/25 (96.0%) | 0/53 (0.0%) | 33/53 (62.3%) |
| VGT_2023_BCTN.output.xlsx | 87.5% | 85.4% | 86.4% | 68.4% | 76.5% | 72.2% | 9/14 (64.3%) | 17/17 (100.0%) | 0/52 (0.0%) | 38/52 (73.1%) |
| **Gộp micro** | 83.0% | 80.8% | 81.9% | 73.7% | 59.2% | 65.6% | 27/55 (49.1%) | 70/71 (98.6%) | 0/377 (0.0%) | 310/377 (82.2%) |

Ba file có 2656 block được gán ENV true/false và 924 block để trống trong reference. Gộp baseline tạo 377 dòng sau filter; các mức nhãn: ENV 143, STANDARD 61, DISCLOSURE 49, NONE 124. Có 0 dòng bắt buộc review và 310 dòng được khuyến nghị review.
Bắt buộc review chỉ dành cho rủi ro tính toàn vẹn nhãn (mâu thuẫn, sai phân cấp, disclosure còn thiếu cổng xác nhận, hoặc mã zero-shot). Điểm thấp, trạng thái chưa chắc chắn, OCR và đa nhãn được phân vào khuyến nghị. Review rate là tỷ lệ theo policy mới, không phải error rate; NOT_FLAGGED chỉ nói rằng chưa kích hoạt luật cảnh báo, không có nghĩa được tự động chấp nhận.

### Độ khớp tham chiếu theo tầng review

Bảng này đo exact match đồng thời ENV và toàn bộ mã disclosure trên các block có nhãn tham chiếu, phân theo tier. NOT_FLAGGED chỉ có nghĩa không khớp điều kiện cảnh báo hiện tại; không phải xác nhận tự động đúng.

| Tầng | Block có nhãn tham chiếu | Exact match | Tỷ lệ exact match |
|---|---:|---:|---:|
| REQUIRED | 0 | 0 | — |
| RECOMMENDED | 310 | 227 | 73.2% |
| NOT_FLAGGED | 67 | 41 | 61.2% |

### Per-code micro trên ba file

| Mã | Support | TP | FP | FN | P | R | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| GRI 301-1 | 1 | 0 | 0 | 1 | 0.0% | 0.0% | 0.0% |
| GRI 301-2 | 1 | 1 | 0 | 0 | 100.0% | 100.0% | 100.0% |
| GRI 301-3 | 2 | 1 | 0 | 1 | 100.0% | 50.0% | 66.7% |
| GRI 302-1 | 8 | 4 | 1 | 4 | 80.0% | 50.0% | 61.5% |
| GRI 302-4 | 8 | 3 | 1 | 5 | 75.0% | 37.5% | 50.0% |
| GRI 303-1 | 1 | 1 | 0 | 0 | 100.0% | 100.0% | 100.0% |
| GRI 303-2 | 13 | 9 | 4 | 4 | 69.2% | 69.2% | 69.2% |
| GRI 303-3 | 2 | 0 | 1 | 2 | 0.0% | 0.0% | 0.0% |
| GRI 303-4 | 1 | 1 | 0 | 0 | 100.0% | 100.0% | 100.0% |
| GRI 303-5 | 2 | 1 | 0 | 1 | 100.0% | 50.0% | 66.7% |
| GRI 304-2 | 3 | 1 | 0 | 2 | 100.0% | 33.3% | 50.0% |
| GRI 305-1 | 2 | 2 | 3 | 0 | 40.0% | 100.0% | 57.1% |
| GRI 305-5 | 2 | 2 | 0 | 0 | 100.0% | 100.0% | 100.0% |
| GRI 305-7 | 1 | 0 | 0 | 1 | 0.0% | 0.0% | 0.0% |
| GRI 306-1 | 2 | 2 | 0 | 0 | 100.0% | 100.0% | 100.0% |
| GRI 306-2 | 16 | 9 | 3 | 7 | 75.0% | 56.2% | 64.3% |
| GRI 306-3 | 0 | 0 | 1 | 0 | 0.0% | — | 0.0% |
| GRI 306-4 | 1 | 1 | 0 | 0 | 100.0% | 100.0% | 100.0% |
| GRI 307-1 | 5 | 4 | 1 | 1 | 80.0% | 80.0% | 80.0% |

Tổng disclosure code instance: TP=42, FP=15, FN=29; evidence của baseline 162/162 quote nằm nguyên văn trong target. Candidate recall cao không đồng nghĩa nhãn cuối tốt: gộp candidate recall 98.6% nhưng final disclosure F1 65.6% và exact match 49.1%.

Các sai số nổi bật trong file mismatch: hệ thống bỏ một số heading/list ngắn có nhãn disclosure; nhầm `GRI 302-1` với `GRI 303-3` ở bảng tiêu thụ; và tự đưa mã vào một số tiêu đề/chủ đề chưa phải bằng chứng disclosure (ví dụ `Giảm phát thải khí nhà kính`, `Bảng 3 - Nước thải`, `Bảng 4 - Chất thải...`). Một số false positive hiện không bị gắn cờ review, nên gate theo evidence/rule vẫn cần siết cho mảnh OCR và heading.

## 7. Rủi ro triển khai và nhận định chuyên gia

**Sai khác policy cần xử lý trước khi dùng candidate metric làm đại diện runtime.** `optimization_eval.json` ghi policy được chọn trên validation là flat top-5 + fusion, cap 8; candidate recall validation/test lần lượt 96.2%/97.4%. Nhưng policy thực nạp trong module hiện tại là `{'score_floor': 0.015, 'relative_threshold': 0.55, 'max_standards': 4, 'global_hedge': 2, 'retrieval_type': 'hierarchical_standard_threshold_with_global_hedge', 'retriever_k': 5, 'max_candidates': 7}`. Với đúng bộ tham số runtime, grid validation ghi fused label recall 89.4%, all-label recall 87.7%, mean 6.888 candidate; thấp hơn policy flat cap 8. Nguyên nhân là `_saved_retrieval_policy()` kiểm tra `candidate_caps_tested` ở `protocol`, trong khi artifact đặt khóa đó bên trong `protocol.candidate_policy`; do đó loader bỏ qua artifact tối ưu và rơi về default. Không gộp số candidate metric của artifact với số đo runtime cho đến khi policy loader được sửa và benchmark tái chạy.

`data_quality_report.json` ghi 140,029 block, 542 cảnh báo: 539 target dài hơn 5 câu và 3 evidence không nằm nguyên văn trong target. Hai loại này ảnh hưởng trực tiếp tới độ tin cậy của retrieval/evidence gate và nên được xử lý theo ưu tiên, không nên trình bày corpus là sạch hoàn toàn.

### Đề xuất ưu tiên

1. Sửa loader để đọc đúng `protocol.candidate_policy`, chạy lại benchmark end-to-end và ghi rõ policy runtime được khóa là flat hay hierarchical; thêm test đảm bảo report và runtime policy khớp nhau.
2. Cải thiện evidence gate cho heading/table fragment: mã cụ thể cần evidence có quan hệ ngữ nghĩa và nội dung định lượng/phạm vi phù hợp; cue chủ đề đơn như `nước thải`, `giảm phát thải` không đủ để tự động giữ mã.
3. Chạy LLM evaluation đầy đủ trên test company-held-out, báo micro/macro F1, exact match, evidence validity, review rate và latency; pilot 32 block hiện chỉ là pilot.
4. Rà soát 3 evidence corpus lệch target và 539 target dài; giữ nguyên nhãn đã xác nhận nhưng sửa evidence/OCR span ở shadow release rồi so sánh non-regression.
5. Duy trì ba workbook OCR làm UI smoke test; nếu muốn dùng làm benchmark, cần tách công ty khỏi train và khóa protocol trước khi chạy.

Các báo cáo `test_file_baseline_report.json`, `group_cv_report_2026-11-25.json` và `release_gate_final_2026-11-25.json` có ngày cũ trước release chính thức 2026-12-15; không dùng chúng làm kết quả hiện hành trong các bảng trên.

## Artefact chi tiết

- [`optimization_eval.json`](optimization_eval.json): benchmark baseline/candidate trên validation và test, provenance release `official-2026-12-15-v1`.
- [`optimization_taxonomy_audit.json`](optimization_taxonomy_audit.json): support/zero-shot/coverage từng mã.
- [`llm_test_pilot_2026-12-15.json`](llm_test_pilot_2026-12-15.json): chi tiết pilot LLM và từng block.
- [`test_file_audit_2026-12-16.json`](test_file_audit_2026-12-16.json): đầy đủ OCR identity, evidence and metrics per file/code.
- [`test_file_comparison_2026-12-16.xlsx`](test_file_comparison_2026-12-16.xlsx): overview, block disagreements, và per-code breakdown.
- Current baseline outputs: `outputs/labeled/{DPM_2024_BCTN,TLG_2021_BCTN,VGT_2023_BCTN}.gri_details.xlsx`.
