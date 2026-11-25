# Báo cáo kiểm duyệt Gold Audit AI-assisted — 2026-11-25

## Kết luận

Chưa promote `samples_adjudicated.jsonl.gz` vào production. Bản này phù hợp làm corpus candidate để tiếp tục
human review, nhưng chưa vượt kiểm tra non-regression trên mọi chỉ số quan trọng.

Queue nguồn `data/qa/GOLD_AUDIT_QUEUE.csv` được giữ nguyên. Snapshot trước kiểm duyệt nằm tại
`data/qa/GOLD_AUDIT_QUEUE.before_ai_review_2026-11-25.csv`.

## Phạm vi và chính sách

- 2.478 quan hệ `(block, disclosure)` từ 140.029 records.
- Duyệt semantic 1.256 dòng: toàn bộ cảnh báo và mẫu phân tầng 20% của `ACCEPT_CANDIDATE`.
- 1.222 dòng còn lại được triage khi nhãn nguồn, evidence hợp lệ và cổng disclosure đồng thuận.
- Context trước/sau chỉ dùng để hiểu mảnh bảng; target vẫn là evidence chính.
- Chỉ mô hình 8B + rule conflict mới có quyền đề xuất `REJECT`; mô hình nhỏ không tạo hard-negative.
- Lỗi kỹ thuật fail-closed thành `UNCERTAIN`, không bị hiểu nhầm là một quyết định semantic.

## Kết quả adjudication

| Quyết định | Số nhãn | Tác động khi apply |
|---|---:|---|
| ACCEPT | 1.605 | `label_confidence=HIGH` |
| UNCERTAIN | 873 | `label_confidence=LOW`, `needs_review=true` |
| REJECT | 0 | Không xóa nhãn, không sinh hard-negative |

Sau khi apply sang bản mới:

- 140.029 records và 2.478 nhãn được giữ nguyên.
- 1.605 nhãn HIGH, 873 nhãn LOW.
- 781 records có `needs_review=true`.
- 0 hard-negative.

## Kiểm soát lỗi

Semantic review gặp 1.105 lỗi đầu ra cục bộ: 1.028 `JSONDecodeError` và 77 `ValueError`. Các dòng này được
ghi provenance `AI_TECHNICAL_FALLBACK_V1` và hạ về `UNCERTAIN` nếu không có ba tín hiệu đồng thuận.

Quyết định âm duy nhất của AI đối với `PLX_2023_BCTN_block_001678 / GRI 306-3` bị phát hiện sai: target trực
tiếp nêu loại chất thải phát sinh và khối lượng `70 kg/tháng`. Quyết định được override thành `ACCEPT` trong
`data/qa/GOLD_AUDIT_OVERRIDES.csv`. Vì vậy corpus candidate không chứa hard-negative tự động.

## Shadow evaluation so với baseline production

| Chỉ số test | Baseline | Adjudicated shadow | Delta |
|---|---:|---:|---:|
| ENV precision | 0,74664 | 0,77144 | +0,02480 |
| ENV recall | 0,86329 | 0,83325 | -0,03005 |
| ENV F1 | 0,80074 | 0,80116 | +0,00041 |
| ENV F2 | 0,83714 | 0,82011 | -0,01703 |
| Disclosure micro-F1 | 0,52747 | 0,53001 | +0,00254 |
| Disclosure macro-F1 supported | 0,37340 | 0,36868 | -0,00473 |
| Exact match trên disclosure blocks | 0,46209 | 0,48341 | +0,02133 |
| Candidate fused label recall | 0,95693 | 0,95693 | 0 |

Ngưỡng ENV do validation chọn tăng từ 0,50 lên 0,60. Điều này tăng precision nhưng làm giảm recall và F2,
trái với mục tiêu không bỏ sót công bố môi trường. Macro-F1 cũng giảm, nên không đạt non-regression.

## Việc còn lại để đạt gold đáng tin cậy

1. Human review 873 nhãn `UNCERTAIN`, ưu tiên 305-1/2/3, 302-1, 303-2 và 306-2.
2. Sửa parser structured-output hoặc thay bộ duyệt semantic; không dùng 1.105 technical fallback làm gold.
3. Kiểm duyệt theo từng mã với checklist reporting requirement và exclusion notes thống nhất.
4. Chỉ tạo hard-negative từ `REJECT` có reviewer con người và lý do cụ thể.
5. Chạy lại shadow evaluation; yêu cầu tối thiểu không giảm ENV F2, macro-F1 supported và candidate recall.

## Artefact

- `data/qa/GOLD_AUDIT_AI_REVIEW.csv`: queue đã điền quyết định/provenance.
- `data/qa/GOLD_AUDIT_OVERRIDES.csv`: override có truy vết.
- `data/processed/samples_adjudicated.jsonl.gz`: corpus candidate, không ghi đè nguồn.
- `reports/gold_audit_ai_review.json`: thống kê kiểm duyệt.
- `reports/adjudicated_shadow_report.json`: benchmark shadow đầy đủ.
