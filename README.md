# ViGRI-RAG

Nhận diện công bố môi trường **GRI 301–308** trong báo cáo thường niên tiếng Việt bằng **Retrieval-Augmented Generation**. Mỗi nhãn đều kèm bằng chứng trích nguyên văn.

Repo này là phần **model**, triển khai từ mục 4 trở đi của tài liệu *"Đề xuất định dạng dữ liệu ViGRI-RAG"*. Đầu vào là các file Excel do nhóm gán nhãn tay.

```
Excel đã gán nhãn tay (data/raw/*.xlsx, sheet "Samples")
        │  D2: Excel -> JSONL, kiểm tra, chia train/val/test theo công ty   (mục 10, 12, 15, 18)
        ▼
Input chuẩn hóa có tag [SECTION] [PREVIOUS] [TARGET] [NEXT], Q1/Q2/Q3   (mục 4, 4.1)
        │
        ├── D3 Knowledge base: thẻ luật GRI + ví dụ TRAIN + hard negative, chống leakage   (mục 5, 6)
        ▼
D4 Retriever: top-k GRI candidate, S(g) = max điểm chunk; baseline TF-IDF/LR, PhoBERT   (mục 7, 7.1)
        ▼
D5 LLM: chỉ chọn trong candidate -> JSON, evidence ⊆ target, YES/NO/UNCERTAIN, abstain   (mục 8, 9)
        ▼
Đánh giá 2 tầng: Recall@k, MRR │ P/R/F1 -> ma trận báo cáo × disclosure   (mục 10, 16, 17)
```

## Cấu trúc

| Module | Mục | Việc làm |
|---|---|---|
| `vigri/d2_dataset.py` | 10, 12, 15, 18 | Đọc Excel đã gán nhãn → `data/processed/*.jsonl`; kiểm tra nhãn hợp lệ, evidence ⊆ target, ID trùng, mẫu âm có nhãn; chia tập theo công ty |
| `vigri/d3_kb.py` | 5, 5.1, 6 | Knowledge base: thẻ normative (`kb/gri_env_standards.json`), ví dụ và hard negative chỉ lấy từ TRAIN, loại thẻ gần trùng test |
| `vigri/d4_retrieve.py` | 4, 4.1, 7, 7.1 | Query có tag, ablation Q1/Q2/Q3; retriever TF-IDF hoặc embedding trên GPU (bge-m3, e5); Recall@1/3/5, MRR |
| `vigri/d4_baseline.py` | 3 | Baseline TF-IDF + Logistic Regression: tầng A (môi trường?) và tầng B (disclosure); tầng A dùng để lọc trước khi gọi LLM |
| `vigri/d4_transformer.py` | 3 | Baseline fine-tune PhoBERT / XLM-R trên GPU |
| `vigri/d5_classify.py` | 8, 9, 9.1–9.3 | Prompt candidate-constrained; hậu kiểm nhãn ∈ candidate, evidence ⊆ target, decision, abstain |
| `vigri/evaluate.py` | 10, 16, 17 | Final record, metric retrieval và phân loại (mức Disclosure và Standard), so với baseline, phân tích lỗi theo tầng |
| `vigri/d5_report.py` | — | Ma trận báo cáo × disclosure kèm trang và bằng chứng |
| `vigri/llm.py` | — | Backend LLM: `ollama` (local GPU), `openai`, `anthropic`, `claude-cli`, `manual` |
| `vigri/augment.py` | — | *(Tùy chọn)* sinh đoạn văn cho disclosure ít mẫu; chỉ vào TRAIN, mặc định không dùng |
| `run_pipeline.py` | — | Chạy toàn bộ luồng bằng 1 lệnh |
| `app.py` | — | Giao diện demo Streamlit |

## Cài đặt (Windows + RTX 4050)

```powershell
cd D:\ViGRI_RAG
python -m venv .venv
.venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

**LLM local miễn phí:** cài [Ollama](https://ollama.com), rồi chạy `ollama pull qwen2.5:7b` (khoảng 4.7GB, vừa 6GB VRAM).
**Hoặc dùng API:** đặt biến môi trường `OPENAI_API_KEY` / `ANTHROPIC_API_KEY`.

## Chạy

Chép các file Excel đã gán nhãn vào `data\raw\`. Mỗi file cần có sheet `Samples` với các cột như file ACG: `sample_id`, `page`, `section_title`, `subsection_title`, `content_type`, `previous_text`, `target_text`, `next_text`, `is_environmental (A00)`, `labels (A00)`, `evidence (A00)`…

```powershell
# Chạy thử nhanh: chỉ gửi LLM các đoạn môi trường + 20 đoạn âm
python run_pipeline.py --train TNG STK --val MSH --test ACG --backend ollama --model qwen2.5:7b --llm-scope env

# Chạy toàn bộ tập test (tầng A lọc trước, chỉ đoạn có p_env >= 0.7 mới gửi LLM)
python run_pipeline.py --train TNG STK --val MSH --test ACG --backend ollama --model qwen2.5:7b

# Retriever embedding trên GPU
python run_pipeline.py --train TNG STK --val MSH --test ACG --retriever sbert --embed-model BAAI/bge-m3 --backend ollama --model qwen2.5:7b

# Chỉ chạy phần không cần LLM (D2, D3, D4 retriever, baseline)
python run_pipeline.py --train TNG STK --val MSH --test ACG --llm-scope none

# Baseline PhoBERT trên GPU
python -m vigri.d4_transformer --model vinai/phobert-base-v2 --epochs 6 --batch 8

# Giao diện demo và kiểm thử
streamlit run app.py
pytest -q
```

Kết quả nằm trong `outputs\`: `metrics.json`, `retrieval_metrics.json`, `baseline_metrics.json`, `per_label_metrics.csv`, `error_analysis.csv`, `report_disclosure_matrix.xlsx`. Câu trả lời của LLM được cache trong `outputs\llm_raw\`; prompt thay đổi thì sẽ tự gọi lại.

## Gán nhãn hàng loạt một file Excel mới, theo câu

Đầu vào là file Excel do bước PDF → Excel (D1) tạo ra, **chưa gán nhãn** (sheet `Blocks`). Lệnh này dùng toàn bộ dữ liệu đã gán nhãn của nhóm để gán nhãn cho file mới.

```powershell
# Cần chạy D2 trước một lần để có data\processed\samples.jsonl
python run_pipeline.py --raw-dir data\raw --test-dir data\test --llm-scope none

# Cách 1: trong app (khuyên dùng) - tab "📄 Gán nhãn cả file": tải file lên, bấm "Gán nhãn file"
streamlit run app.py

# Cách 2: dòng lệnh, kết quả in ra màn hình
python -m vigri.label_excel data\new\VNM_2025_BCTN.output.xlsx --backend ollama --model qwen2.5:7b --max-blocks 20
python -m vigri.label_excel data\new\VNM_2025_BCTN.output.xlsx --no-llm            # chỉ baseline, vài giây
python -m vigri.label_excel data\new\VNM_2025_BCTN.output.xlsx --save-excel        # xuất thêm file Excel
```

Cách hoạt động:
1. **Lọc block môi trường (nhánh E):** baseline p_env ≥ 0.3 hoặc có từ khóa môi trường. Block không qua lọc được ghi FALSE và không chia câu.
2. **Chia câu** trong các block môi trường. Mỗi câu nhận **một nhãn** ở 1 trong 4 mức: `DISCLOSURE` (GRI 30x-y), `STANDARD` (chỉ nhánh GRI 30x), `ENV` (môi trường chung), `NONE`.
3. **LLM gán tất cả câu của một block trong một lần gọi**, có ngữ cảnh cả đoạn. Ứng viên lấy từ retriever cộng baseline.
4. **Đánh dấu `needs_review`** (cột cuối, tô vàng) khi: model không chắc, độ tin cậy dưới 0.6, mã ngoài danh sách ứng viên, baseline lệch mạnh với LLM, văn bản OCR lỗi hoặc mất dấu.

Đầu ra trong `outputs\labeled\` (file gốc không bị sửa):
- `<tên>.gri_labeled.xlsx`: bản sao file gốc, **giữ nguyên các sheet và thứ tự**. Sheet `Blocks` có 6 cột nhãn sau `table_json` (mức block, tổng hợp từ các câu), đúng định dạng nhóm gán.
- `<tên>.gri_sentences.xlsx`: nhãn từng câu (sheet `Sentences`), thống kê theo nhãn (`Summary`), thông tin lần chạy (`Info`).

**Vòng gán nhãn:** người duyệt sửa các dòng tô vàng trong `<tên>.gri_sentences.xlsx` (sửa nhãn, đặt `needs_review` = FALSE), rồi chép file vào `data\raw`. D2 sẽ đọc sheet `Sentences` thành dữ liệu train **mức câu**. Chỉ chép **một trong hai** file (câu hoặc block) của cùng một báo cáo vào `data\raw`, để không bị trùng dữ liệu.

## Giới hạn

- Nội dung thẻ GRI trong `kb/gri_env_standards.json` là diễn giải lại. Nhóm cần rà soát với chuẩn GRI gốc.
- Nếu Excel chưa có cột `gold_*` (chưa thống nhất giữa 2 người gán) thì nhãn A00 được dùng làm gold.
