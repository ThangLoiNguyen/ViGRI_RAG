# Paired validation: legacy và enriched prompt

Ngày chạy: 16-12-2026 · Model: `gemma4:e2b` · Split: validation

## Thiết kế phép đo

- Mẫu cố định **52 block**: 36 disclosure, 8 ENV-only, 8 NONE; gồm 4 công ty. Có 26 mã disclosure; support mỗi mã trong mẫu từ 1 đến 10.
- Hai prompt dùng cùng IDs, candidate set, threshold, hậu kiểm, model và temperature 0. Candidate-set parity được kiểm tra trước khi ghi report.
- `legacy` là prompt trước phần enrichment. `enriched` thêm taxonomy path/topic, một phần reporting requirements và hướng dẫn phân biệt mã anh em.
- Cache inference tách riêng cho từng nhánh; latency chỉ tính lần gọi thật. Cổng lọc loại 9/52 block; một block ENV được deterministic guard xử lý, nên mỗi nhánh có 42 lần gọi LLM. Chạy toàn bộ legacy trước, rồi enriched.
- Đây là validation lấy mẫu có chủ đích, không theo phân phối production; số liệu có tính chẩn đoán, không phải ước lượng hiệu năng triển khai.

## So sánh

| Chỉ số | Legacy | Enriched | Chênh lệch |
|---|---:|---:|---:|
| ENV precision | 100.0% | 100.0% | +0.0 điểm % |
| ENV recall | 88.6% | 86.4% | -2.3 điểm % |
| ENV F1 | 94.0% | 92.7% | -1.3 điểm % |
| Disclosure micro precision (final) | 75.0% | 75.0% | +0.0 điểm % |
| Disclosure micro recall (final) | 37.5% | 37.5% | +0.0 điểm % |
| Disclosure micro-F1 (final) | 50.0% | 50.0% | +0.0 điểm % |
| Disclosure macro-F1 (26 codes) | 27.6% | 28.8% | +1.2 điểm % |
| Exact match (36 disclosure blocks) | 3/36 (8.3%) | 3/36 (8.3%) | Không đổi |
| Candidate chứa đủ toàn bộ gold disclosure | 72.2% | 72.2% | Không đổi |
| Review rate (52 blocks) | 76.9% | 75.0% | -1.9 điểm % |
| Raw LLM disclosure micro-F1 | 53.2% | 54.4% | +1.3 điểm % |
| Raw LLM exact match | 19.4% | 13.9% | -5.6 điểm % |
| Median uncached latency / LLM call | 70.3s | 69.7s | -0.5s |

Exact match là 3/36 (8,3%) ở cả hai nhánh. Theo trạng thái exact match, enriched thắng 0 block, legacy thắng 0, hòa 36. Tuy vậy, **8/52 dự đoán cuối đã đổi**; phần lớn thay đổi nhưng vẫn sai theo gold nên tỷ lệ exact không đổi.

## Những thay đổi đầu ra đáng chú ý

| Block | Gold | Legacy | Enriched | Nhận xét |
|---|---|---|---|---|
| `MCH_2025_BCTN_block_000743` | GRI 301-1, GRI 302-1, GRI 302-4 | GRI 302-1 | GRI 302-1, GRI 302-4 | Bổ sung một mã gold, vẫn chưa exact |
| `MPC_2024_BCTN_block_000664` | GRI 302-3, GRI 305-1 | GRI 303-2 | GRI 302-1 | Đổi mã sai, vẫn chưa exact |
| `VNM_2022_BCTN_block_000759` | GRI 306-2, GRI 306-3 | GRI 306-2 | GRI 305-5, GRI 306-2 | Phát sinh false positive |
| `MPC_2022_BCTN_block_000641` | GRI 305-7, GRI 306-2 | GRI 307-1, GRI 306-2 | GRI 306-2 | Loại được false positive |
| `MCH_2021_BCTN_block_000199` | GRI 303-1, GRI 303-2, GRI 303-3 | GRI 303-1, GRI 303-2 | GRI 303-1, GRI 303-2, GRI 306-2 | Phát sinh false positive |
| `MCH_2024_BCTN_block_000114` | GRI 302-1, GRI 302-3, GRI 302-4 | GRI 302-1 | ENV | Mất mã gold so với legacy |
| `MPC_2023_BCTN_block_000585` | GRI 306-2, GRI 306-4 | GRI 306-4, GRI 301-2 | GRI 306-4 | Loại được false positive |
| `VNM_2025_BCTN_block_002853` | ∅ (ENV-only) | ENV | NONE | Mất ENV true positive |

Enriched có một cải thiện rõ ở `MCH_2025_BCTN_block_000743`: giữ GRI 302-1 và bổ sung gold GRI 302-4. Nhưng ở `MCH_2024_BCTN_block_000114`, kết quả đổi từ GRI 302-1 sang ENV dù gold có ba mã energy; đây là regression đáng kể. Một ENV-only block (`VNM_2025_BCTN_block_002853`) đổi ENV thành NONE, phù hợp với ENV recall giảm.

## Chẩn đoán pipeline

- Hai nhánh có cùng số nhãn tham chiếu xuất hiện trong nhãn cuối: **27/72**. Mỗi nhánh ghi nhận 15 nhãn không có trong raw LLM output, 20 không xuất hiện ở nhãn cuối sau hậu kiểm, 8 không nằm trong candidate set và 2 block bị environment gate lọc. Artifact ban đầu không tách riêng mã đang chờ review với mã bị từ chối.

### Phân loại lại disposition từ cache

Evaluator đã được cập nhật để lưu riêng `review_codes` và `rejected_codes`. Phát lại offline trên cùng 52 validation IDs và candidate lists (không gọi Ollama) cho thấy:

| Disposition của nhãn tham chiếu | Legacy | Enriched |
|---|---:|---:|
| Có trong nhãn cuối | 27 | 27 |
| Được giữ thành đề xuất chờ review | 19 | 20 |
| Bị hậu kiểm từ chối (`rejected_codes`) | 0 | 0 |
| Không có trong nhãn cuối, review hay rejected | 1 | 0 |
| LLM không phát mã | 15 | 15 |
| Không có trong candidate set | 8 | 8 |
| Bị ENV gate lọc | 2 | 2 |

Các hàng là phân loại theo mã, tổng mỗi nhánh bằng 72 lượt nhãn tham chiếu. Một cache legacy bị thiếu; Ollama bị vô hiệu hóa nên lần phát lại dùng nhánh fallback cho block đó. Vì vậy đây là audit disposition, không phải lần inference mới hay phép tính lại metric paired. Nó cho thấy nhiều false negative cuối pipeline vẫn được giữ cho con người review. Một mã legacy còn lại cần audit vì không được lưu ở cả nhãn cuối, review hay rejected. Chi tiết và giới hạn cache nằm trong `prompt_stage_reclassification_2026-12-16.json`.
- Candidate chứa đủ toàn bộ mã gold ở **26/36 disclosure blocks**; retrieval/candidate coverage vẫn là nút thắt độc lập với prompt.
- Macro-F1 tăng nhẹ nhưng micro-F1 và exact match cuối không tăng; đồng thời ENV recall và raw exact match giảm. Review rate giảm một block, chưa đủ để kết luận giảm đáng kể khối lượng review.
- Enriched có structured-output failure 0/42; legacy có 1 failure trong 43 attempts (một retry). Số liệu quá ít để khẳng định độ ổn định format tốt hơn.
- Median latency tương đương (69,7s so với 70,3s); tổng uncached inference khoảng 51,6 phút enriched và 55,0 phút legacy. Đây là thời gian trên máy/mô hình hiện tại, không phải benchmark phần cứng tổng quát.

## Quyết định triển khai

Tại thời điểm báo cáo, chưa có bằng chứng đủ mạnh để đặt enriched làm mặc định; runtime dùng **legacy**. Sau đó, nhánh enriched và runner paired-validation đã được gỡ khỏi ứng dụng để tránh duy trì một tùy chọn thử nghiệm không cải thiện metric chính. Các JSON/Markdown kết quả paired được giữ lại như hồ sơ lịch sử, không phải tùy chọn runtime.

## Giới hạn và bước tiếp theo

- Mẫu chỉ gồm 4 công ty và 52 block, support nhiều mã còn thấp; không diễn giải các điểm phần trăm như hiệu năng production.
- Trong các lần chạy lại cùng phiên, có block cho output legacy khác nhau dù temperature 0; cần kiểm tra độ tái lập runtime/model trước khi suy luận chênh lệch nhỏ.
- Ưu tiên audit 8 candidate misses, 20 nhãn không vào nhãn cuối (phân biệt `review_codes` với `rejected_codes` trong lần chạy mới) và các ca ENV/disclosure chuyển mức. Evaluator hiện tại đã được cập nhật để lưu disposition theo từng mã; cần chạy lại trên validation với IDs khóa trước. Chỉ nâng enriched lên mặc định nếu gains ở exact/micro-F1 và ENV recall ổn định qua lần chạy độc lập.
- Không chạy test split trong vòng này để chọn prompt; hai prompt chỉ được so sánh trên validation.

## Artifacts

- `prompt_paired_validation_broad_2026-12-16.json`: protocol, hashes, aggregate metrics và paired outcomes.
- `prompt_paired_validation_broad_2026-12-16_legacy_raw.json` và `_enriched_raw.json`: output từng block, gold, prediction, review, evidence, latency và stage attribution.
- `prompt_paired_validation_broad_2026-12-16_cache/`: cache inference riêng theo từng nhánh.
- `prompt_stage_reclassification_2026-12-16.json`: disposition theo từng mã, phát lại offline từ cache; không phải lần inference mới.
