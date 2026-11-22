# VEGA

Gán nhãn công bố môi trường **GRI 301–308** cho báo cáo thường niên tiếng Việt, ở mức **block** (đoạn văn hoặc bảng).
Đầu vào là file Excel có sheet `Blocks` (kết quả của bước chuyển PDF → Excel). Đầu ra là cùng file đó, có thêm
6 cột nhãn theo đúng định dạng nhóm đã dùng khi gán nhãn tay.

```
File Excel (sheet Blocks)
   │  1. Lọc block môi trường: TF-IDF + Logistic Regression (p_env ≥ 0.3) hoặc có từ khóa môi trường
   ▼
Block môi trường
   │  2. Chọn candidate: retriever TF-IDF trên thẻ kiến thức GRI (top 5) + tối đa 3 mã từ baseline (tối đa 7 mã)
   ▼
   │  3. LLM Gemma (gemma4:e2b, chạy local qua Ollama) gán nhãn cả block theo cây quyết định:
   │     DISCLOSURE (mã GRI 30x-y) | STANDARD (nhánh GRI 30x) | ENV (môi trường chung) | NONE
   ▼
   │  4. Hậu kiểm: mã phải nằm trong candidate, luật cam kết/từ khóa nhánh, đánh dấu block cần người duyệt
   ▼
File Excel đã gán nhãn + file chi tiết từng block
```

Kiến thức (thẻ GRI, ví dụ đã gán nhãn, baseline) được dựng từ 99 báo cáo do nhóm gán nhãn tay
(`data/raw`), bỏ qua các block thuộc chính báo cáo đang được gán nhãn.

## Cấu trúc

| Đường dẫn | Nội dung |
|---|---|
| `app.py` | Giao diện Streamlit: tải file Excel lên, xem kết quả, tải file đã gán nhãn về |
| `vigri/label_excel.py` | Luồng gán nhãn một file Excel (dùng chung cho app và dòng lệnh), prompt, hậu kiểm, xuất Excel |
| `vigri/d2_dataset.py` | Đọc sheet `Blocks` thành bản ghi block; dựng `data/processed/samples.jsonl.gz` từ `data/raw` |
| `vigri/d3_kb.py` | Thẻ kiến thức: chuẩn GRI, ví dụ đã gán, hard negative, ví dụ "môi trường chung" |
| `vigri/d4_baseline.py` | Baseline TF-IDF + Logistic Regression: p_env (môi trường?) và điểm từng mã GRI |
| `vigri/d4_retrieve.py` | Retriever TF-IDF: điểm mã GRI = điểm cao nhất trong các chunk của mã |
| `vigri/d5_classify.py` | Gộp candidate retriever + baseline, chọn ví dụ few-shot giống block nhất |
| `vigri/rules.py` | Luật hậu kiểm theo cây quyết định (cam kết → ENV, từ khóa của nhánh) |
| `vigri/llm.py` | Gọi Ollama, cache câu trả lời theo prompt + model |
| `kb/gri_env_standards.json` | Thẻ chuẩn GRI 301–308 (diễn giải từ GRI Standards) |
| `data/raw/` | 100 file Excel đã gán nhãn tay của nhóm (`DQC_2024` chỉ có một dòng tiêu đề nên không góp block nào) |
| `data/processed/samples.jsonl.gz` | Các block đã gán nhãn, dựng từ `data/raw` |
| `examples/` | 2 file Excel chưa gán nhãn để chạy thử (MPC 2024, HPG 2023; không có trong `data/raw`) |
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
```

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
