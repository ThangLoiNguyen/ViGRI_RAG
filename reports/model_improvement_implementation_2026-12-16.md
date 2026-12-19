# Báo cáo triển khai cải thiện mô hình ViGRI_RAG

Ngày: 2026-12-16

## Tóm tắt

Đã bổ sung truy vết lỗi theo từng mã nhãn đúng trong evaluator LLM. Mỗi nhãn bị bỏ sót được phân vào tầng sớm nhất có thể quan sát: ENV gate, retrieval, quyết định raw của LLM, hậu kiểm, hoặc đường fallback. Báo cáo cũng thống kê kết quả tổng và theo từng mã.

Các cơ chế prompt phân cấp, đánh giá candidate độc lập kèm evidence, lưu mã chưa đủ chứng cứ thành đề xuất review, hàng đợi nhãn hiếm train-only và cảnh báo bảng trộn nhóm đã có trong trạng thái project được rà soát. Lần cập nhật này không thay taxonomy, model weights, retrieval policy, ngưỡng runtime hay bộ nhãn huấn luyện.

## Thay đổi trong lần này

- `vigri/evaluate_llm.py`: thêm phân loại nguyên nhân theo nhãn gold; lưu raw LLM codes và kết quả stage vào từng dòng; tổng hợp số lượt theo stage và theo mã.
- `tests/test_core.py`: thêm kiểm thử cho sáu kết quả attribution.
- Không thay đổi quy tắc gán nhãn production hay UX.

## Pilot validation

Chạy cùng mẫu validation phân tầng 9 block đã dùng cho prompt prototype. Có 6 block qua ENV filter và 5 block có disclosure trong nh?n tham chi?u, gồm 11 lượt nhãn đúng cần truy vết.

| Kết quả | Số lượt |
|---|---:|
| Nhãn đúng có trong đầu ra cuối | 5/11 |
| LLM không phát ra mã dù mã có trong candidate | 4/11 |
| Retrieval không đưa mã đúng vào candidate | 1/11 |
| Raw LLM có mã nhưng mã không vào nhãn cuối sau hậu kiểm | 1/11 |
| Block disclosure tham chiếu bị ENV filter chặn | 0 |

Các metric pilot: disclosure micro precision 100%, recall 45,5%, F1 62,5%; exact match disclosure 1/5 (20%); candidate chứa đủ mã đúng 4/5 (80%); review rate 55,6%; structured output lỗi 0/6. Đây là pilot rất nhỏ, không phải ước lượng chất lượng toàn hệ thống.

Trong lượt chạy này, 6 lần gọi model được phục vụ từ cache. Latency ghi nhận 0,046 giây/lần là thời gian đọc cache, **không phải** latency inference của Gemma. Pilot trước đó ghi trung bình 79,55 giây/lần, nhưng cũng cần xác minh cache/model-load trước khi dùng làm số benchmark.

Chi tiết từng block và truy vết stage: `stage_diagnostic_validation_pilot_2026-12-16.json`.

## Kiểm tra

- `.venv\\Scripts\\python.exe -m pytest -q`: **57 passed**.
- `py_compile vigri\\evaluate_llm.py`: passed.
- Ollama local khả dụng và có model `gemma4:e2b`.
- Lần đánh giá sử dụng validation, không dùng test để tune. Response được cache; không được diễn giải latency lượt này như tốc độ suy luận.

## Nhận định và bước tiếp theo

Pilot chỉ ra ưu tiên hiện tại là quyết định đa nhãn của LLM: 4/11 nhãn tham chiếu có candidate nhưng không xuất hiện trong raw output. Có một lỗi retrieval riêng (GRI 301-1) và một trường hợp (GRI 305-1) có trong raw output nhưng không vào nhãn cuối. Artifact pilot chưa lưu riêng disposition `review_codes` và `rejected_codes`, nên không thể kết luận mã này bị từ chối thay vì chuyển sang review. Evaluator hiện đã được cập nhật để lưu hai danh sách và phân biệt `review_pending` với `postprocessor_rejected` ở các lần chạy mới. Vì mẫu chỉ có 11 lượt nhãn, các tỷ lệ này dùng để định hướng đọc lỗi, chưa đủ để đổi ngưỡng hay policy.

Next: compare prompt variants on the same locked validation IDs and candidates, then evaluate test once after a variant is selected. Rare labels use the expert-confirmed train rows directly; sparse support remains a model limitation, and keyword-derived labels are never added.

Không có bằng chứng từ lượt chạy này để tuyên bố accuracy của mô hình đã tăng. Thay đổi mới làm lỗi dễ định vị và các thí nghiệm sau có thể nhắm đúng tầng hơn.

## Bổ sung paired prompt validation

Sau pilot stage attribution, đã chạy phép so sánh paired trên đúng 9 validation IDs và candidate lists giống nhau, với cache tạm riêng để đo inference thật. Legacy micro-F1/recall là 53,3%/36,4%; enriched là 62,5%/45,5%. Exact match giữ nguyên 1/5 ở cả hai arm; enriched thắng exact-match 0 block, legacy thắng 0, hòa 5. ENV recall giảm từ 85,7% xuống 71,4% ở enriched. Median latency mỗi block gần như tương đương: 79,06 giây legacy, 79,28 giây enriched.

Đây là pilot chỉ có 5 disclosure block. Nó gợi ý enriched prompt giúp recall disclosure trong mẫu, nhưng chưa đủ để khẳng định cải thiện tổng quát; cũng cần xem xét ENV recall giảm. Báo cáo paired và raw JSON riêng: `prompt_paired_validation_2026-12-16.md` và `prompt_paired_validation_2026-12-16.json`.
