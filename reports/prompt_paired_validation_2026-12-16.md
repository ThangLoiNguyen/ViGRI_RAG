# So sánh paired prompt trên validation

Ngày: 2026-12-16

## Protocol

- Mô hình: `gemma4:e2b`, temperature 0.
- Dùng cùng 9 validation block đã lấy bằng quy tắc deterministic: 5 disclosure blocks, 2 ENV-only, 2 NONE.
- Mỗi block dùng chính xác cùng candidate set, ngưỡng và hậu kiểm; evaluator đã kiểm tra IDs/candidate trước khi ghi report.
- `legacy` tương đương prompt ở checkout HEAD trước các bổ sung topic path, reporting requirements và sibling contrasts được thử nghiệm. `enriched` thêm ba phần này.
- Mỗi arm dùng cache tạm riêng để tất cả 12 block-level calls đều inference thực; một block legacy phải retry nên arm legacy có 7 structured attempts.
- Thứ tự chạy legacy trước enriched; latency lần đầu được tách riêng vì model warm-up. Một pilot 5 disclosure block không dùng cho suy luận tổng quát.

## Kết quả

| Chỉ số | Legacy | Enriched | Chênh lệch |
|---|---:|---:|---:|
| Disclosure micro precision | 100.0% | 100.0% | 0.0 điểm % |
| Disclosure micro recall | 36.4% | 45.5% | +9.1 điểm % |
| Disclosure micro-F1 | 53.3% | 62.5% | +9.2 điểm % |
| Disclosure macro-F1 | 37.0% | 48.1% | +11.1 điểm % |
| Exact match trên disclosure blocks | 1/5 (20.0%) | 1/5 (20.0%) | Không đổi |
| Candidate chứa đủ mã gold | 4/5 (80.0%) | 4/5 (80.0%) | Không đổi |
| ENV precision / recall / F1 | 100.0 / 85.7 / 92.3% | 100.0 / 71.4 / 83.3% | Recall giảm 14.3 điểm % |
| Review rate trên 9 blocks | 66.7% | 55.6% | -11.1 điểm % |
| Structured output failures | 1/7 attempts | 0/6 attempts | Enriched ít lỗi hơn trong mẫu này |
| Median wall time mỗi model block | 79.06 giây | 79.28 giây | +0.22 giây |

Paired exact-match theo block: enriched thắng 0, legacy thắng 0, hòa 5/5. Enriched giữ thêm một nhãn gold ở đầu ra cuối so với legacy; block đó vẫn chưa exact match. Một nhãn khác vẫn vắng do candidate miss, và raw LLM còn bỏ sót nhiều mã dù chúng có trong candidates.

Stage outcome của 11 lượt gold code: legacy có 4 cuối đúng, 4 LLM omissions, 2 bị postprocessor chuyển khỏi nhãn cuối và 1 retrieval miss; enriched có 5 cuối đúng, 4 LLM omissions, 1 postprocessor removal và 1 retrieval miss.

## Nhận xét

Trong mẫu paired này, enriched cải thiện recall/F1 disclosure và giảm review rate, nhưng exact match không tăng; ENV recall thấp hơn. Median latency gần như bằng nhau, không thấy chi phí prompt đáng kể trong mẫu nhỏ này. Có một structured-output retry ở legacy, nên không quy toàn bộ chênh lệch schema reliability cho nội dung prompt.

Kết quả ủng hộ giữ prompt enriched hiện tại làm phiên bản thử nghiệm chính, nhưng **chưa đủ căn cứ tuyên bố nó tốt hơn tổng quát hoặc mở test**. Nên chạy paired trên một validation set rộng hơn, đủ support cho từng mã, rồi khóa prompt trước khi đánh giá test. Không chỉnh threshold hoặc retrieval policy theo pilot này.

JSON có IDs, candidate sets, prompt hashes, per-block outputs, stage attribution và latency: `prompt_paired_validation_2026-12-16.json`.
