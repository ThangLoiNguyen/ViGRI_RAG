# VEGA

Gán nhãn công bố môi trường **GRI 301–308** cho báo cáo thường niên tiếng Việt, ở mức **block** (đoạn văn hoặc bảng).
Đầu vào là file Excel có sheet `Blocks` (kết quả của bước chuyển PDF → Excel). Đầu ra là cùng file đó, có thêm
6 cột nhãn theo đúng định dạng nhóm đã dùng khi gán nhãn tay.

```
File Excel (sheet Blocks)
   │  1. Lọc block môi trường: TF-IDF + Logistic Regression (p_env ≥ 0.4) hoặc có từ khóa môi trường
   ▼
Block môi trường
   │  2. Chọn candidate: retriever TF-IDF trên thẻ kiến thức GRI (top 5) + tối đa 3 mã từ baseline (tối đa 7 mã; ngưỡng baseline 0,05 chọn trên validation)
   ▼
   │  3. LLM Gemma (gemma4:e2b, chạy local qua Ollama) gán nhãn cả block theo cây quyết định:
   │     DISCLOSURE (mã GRI 30x-y) | STANDARD (nhánh GRI 30x) | ENV (môi trường chung) | NONE
   ▼
   │  4. Hậu kiểm: mã phải nằm trong candidate, luật cam kết/từ khóa nhánh, đánh dấu block cần người duyệt
   ▼
File Excel đã gán nhãn + file chi tiết từng block
```

Kiến thức production được dựng từ 110 workbook mới nhất trong `data/raw`
(109 workbook có block nội dung; `DQC_2024` không có block được gán). Ba workbook khác được giữ ngoài
corpus trong `test_file/` để smoke test giao diện. Khi gán một file đã có trong
corpus, các block cùng `document_id` bị loại khỏi knowledge pool. Benchmark nghiên cứu dùng
split cố định theo doanh nghiệp để các báo cáo cùng công ty không rò rỉ qua các split.

## Cấu trúc

| Đường dẫn | Nội dung |
|---|---|
| `app.py` | Giao diện Streamlit: tải file Excel lên, xem kết quả, tải file đã gán nhãn về |
| `vigri/label_excel.py` | Luồng gán nhãn một file Excel (dùng chung cho app và dòng lệnh), prompt, hậu kiểm, xuất Excel |
| `vigri/d2_dataset.py` | Đọc sheet `Blocks` thành bản ghi block; dựng `data/processed/samples.jsonl.gz` từ `data/raw` |
| `vigri/d2_split.py` | Chia train/validation/test theo doanh nghiệp và ghi manifest tái lập |
| `vigri/d3_kb.py` | Thẻ kiến thức: chuẩn GRI, ví dụ đã gán, hard negative, ví dụ "môi trường chung" |
| `vigri/d4_baseline.py` | Baseline TF-IDF + Logistic Regression: p_env (môi trường?) và điểm từng mã GRI |
| `vigri/d4_retrieve.py` | Retriever TF-IDF: điểm mã GRI = điểm cao nhất trong các chunk của mã |
| `vigri/d5_classify.py` | Gộp candidate retriever + baseline, chọn ví dụ few-shot giống block nhất |
| `vigri/evaluate.py` | Benchmark filter, multi-label baseline và candidate recall; tune threshold chỉ trên validation |
| `vigri/evaluate_llm.py` | Smoke/evaluation full RAG + Ollama trên test company-held-out, có cache |
| `vigri/taxonomy_audit.py` | Audit nhãn KB, support train/validation/test và phân biệt supervised/few-shot/zero-shot |
| `vigri/rules.py` | Luật hậu kiểm theo cây quyết định (cam kết → ENV, từ khóa của nhánh) |
| `vigri/llm.py` | Gọi Ollama, cache câu trả lời theo prompt + model |
| `kb/gri_env_standards.json` | Taxonomy runtime đúng 24 mã được phép retrieve/predict |
| `kb/gri_all_standards.json` | 32 mã tham khảo; không được app dùng để dự đoán |
| `data/raw/` | 110 workbook gán nhãn mới nhất dùng dựng corpus/model |
| `test_file/` | 3 workbook chọn ngẫu nhiên có seed, tuyệt đối không đưa vào corpus |
| `kb/Thu_vien_nhan_GRI_ViGRI_RAG.xlsx` | Nguồn sự thật của profile 24 mã; đồng bộ bằng `python -m vigri.sync_gri_library` |
| `data/processed/samples.jsonl.gz` | Các block đã gán nhãn, dựng từ `data/raw` |
| `data/processed/{train,validation,test}.jsonl.gz` | Split company-held-out dùng cho benchmark |
| `data/processed/split_manifest.json` | Seed, assignment và phân bố nhãn từng split |
| `data/processed/data_quality_report.json` | Lỗi evidence/target và thống kê chất lượng |
| `reports/baseline_report.json` | Kết quả benchmark đầy đủ, gồm per-label metrics |
| `reports/taxonomy_audit.json` | Coverage 24 nhãn runtime, nhãn hiếm/zero-shot và cảnh báo taxonomy |
| `examples/` | 2 file Excel để chạy thử; knowledge pool tự loại cùng `document_id` nếu có trong `data/raw` |
| `tests/` | Kiểm thử (`pytest`) |

## Cài đặt

Cần **Python 3.10** và khoảng 8 GB RAM.

```powershell
git clone https://github.com/nguyenkhoinguyen07122005-cpu/ViGRI_RAG.git
cd ViGRI_RAG
python -m venv .venv              # máy có nhiều bản Python: py -3.10 -m venv .venv
.venv\Scripts\activate            # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

**LLM:** cài [Ollama](https://ollama.com), mở ứng dụng Ollama rồi tải model (khoảng 4.6 GB):

```powershell
ollama pull gemma4:e2b
```

Không có Ollama vẫn chạy được ở chế độ chỉ dùng baseline (tắt "Dùng LLM" trong app, hoặc `--no-llm` ở dòng lệnh).

## Chạy

**Giao diện:**

```powershell
streamlit run app.py
```

Mở http://localhost:8501, tải lên một file trong `examples/`, bấm **Gán nhãn file**. Lần chạy đầu tiên mất khoảng
2–3 phút để dựng kiến thức (lưu vào `outputs/cache/`); các lần sau, kể cả khi mở lại app, chỉ mất vài giây.
Mỗi block môi trường là một lần gọi LLM (khoảng 30–60 giây trên laptop không có GPU), nên muốn chạy thử nhanh
thì giảm "Số block môi trường tối đa" (mặc định 100; đặt 0 để chạy tất cả); các block qua lọc nhưng chưa
chạy tới sẽ để trống nhãn.
Kết quả hiển thị theo từng block và tải về được hai file Excel:

- `<tên>.gri_labeled.xlsx`: bản sao file gốc, sheet `Blocks` có thêm 6 cột `is_environmental`, `gri_standard`,
  `gri_disclosure`, `evidence`, `needs_review`, `note`; block cần người duyệt được tô vàng
- `<tên>.gri_details.xlsx`: mức nhãn, độ tin cậy, lý do, candidate của từng block (sheet `Labels`), tổng hợp
  theo mã (sheet `Summary`)

Hai file này cũng được lưu trong `outputs/labeled/`.

**Dòng lệnh** (cùng luồng với app):

```powershell
python -m vigri.label_excel examples\MPC_2024_BCTN.xlsx                  # Gemma qua Ollama
python -m vigri.label_excel examples\MPC_2024_BCTN.xlsx --max-blocks 20  # chỉ 20 block môi trường đầu
python -m vigri.label_excel examples\MPC_2024_BCTN.xlsx --no-llm         # chỉ baseline, không cần Ollama
```

**Dựng lại kiến thức** từ các file Excel đã gán nhãn (sau khi thêm hoặc sửa file trong `data/raw`):

```powershell
python -m vigri.d2_dataset
python -m vigri.d2_split --seed 42 --trials 10000
```

Thư mục `test_file/` hiện giữ ba báo cáo được chọn ngẫu nhiên với seed `20261124` chỉ dùng để kiểm thử giao diện:
`DPM_2024_BCTN`, `TLG_2021_BCTN`, `VGT_2023_BCTN`. Ba file này không nằm trong
`data/raw`, vì vậy không được đọc vào `samples.jsonl.gz` hay model giao diện. Các báo cáo
năm khác của cùng doanh nghiệp vẫn thuộc tập huấn luyện; do đó đây là document-held-out
phục vụ smoke test giao diện, không phải company-held-out benchmark.

**Đánh giá không rò rỉ** (không gọi LLM, threshold chọn trên validation):

```powershell
python -m vigri.evaluate
python -m vigri.taxonomy_audit --strict
```

**Smoke/evaluation full RAG + Gemma** (cần `ollama serve` và `gemma4:e2b`):

```powershell
python -m vigri.evaluate_llm --per-standard 1 --n-env 2 --n-negative 2
```

Response được cache trong `outputs/llm_eval/`; có thể tăng `--per-standard`, `--n-env`,
`--n-negative` để chạy mẫu lớn hơn mà không gọi lại các prompt đã cache.

**Kiểm thử:**

```powershell
pytest -q
```

## Ghi chú

- Câu trả lời của LLM được cache trong `outputs/llm_raw_blocks/`; chạy lại cùng file với cùng model sẽ không
  gọi LLM lần nữa. Kiến thức đã dựng được cache trong `outputs/cache/` và tự dựng lại khi `samples.jsonl.gz`
  thay đổi. Xóa thư mục `outputs/` để chạy lại từ đầu.
- Ollama chạy ở địa chỉ khác `http://localhost:11434` thì đặt biến môi trường `OLLAMA_URL`.
- Nhãn là gợi ý của model; các block có cờ `needs_review` cần người kiểm tra lại.
- Bộ nhãn hiện tại chưa phải gold label được chuyên gia độc lập phê duyệt. Workbook mới không có
  `confidence_per_label` hay `needs_review`, vì vậy sample weighting theo confidence hiện không hoạt động.
- Cột `confidence` trong file chi tiết là **điểm vận hành chưa hiệu chuẩn**, không phải xác suất dự đoán đúng.
  `raw_confidence` giữ số thô từ model để audit; điểm vận hành luôn dưới 0,90 và bị hạ khi hậu kiểm có cảnh báo.
