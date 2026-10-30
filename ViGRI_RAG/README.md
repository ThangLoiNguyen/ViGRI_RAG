# ViGRI-RAG

Nhận diện công bố môi trường **GRI 301–308** trong báo cáo thường niên tiếng Việt bằng **Retrieval-Augmented Generation**. Mỗi nhãn đều kèm bằng chứng trích nguyên văn từ báo cáo.

Pipeline được triển khai theo tài liệu *"Đề xuất định dạng dữ liệu ViGRI-RAG"* (mục 1–18). Mỗi module ghi chú rõ nó ứng với mục nào.

```
PDF ─D1─▶ Blocks (Excel) ─AI gán nhãn─▶ Blocks_label ─D2─▶ JSONL (train/val/test theo công ty)
                                                           │
                       kb/gri_env_standards.json ─D3─▶ Knowledge base (thẻ luật + ví dụ TRAIN + hard negative)
                                                           │
                    Tầng A: TF-IDF/LR lọc đoạn môi trường ─┤
                                                           ▼
                         D4 Retriever: top-k GRI candidate (Q1/Q2/Q3, S(g) = max chunk)
                                                           ▼
                D5 LLM: chọn trong candidate → JSON + evidence ⊆ target + YES/NO/UNCERTAIN + abstain
                                                           ▼
            Đánh giá 2 tầng (Recall@k, MRR │ P/R/F1) ─▶ ma trận báo cáo × disclosure ─▶ app demo
```

## Cấu trúc

| Module | Tầng | Mục tài liệu | Việc làm |
|---|---|---|---|
| `vigri/d1_extract.py` | D1 | 13, 14 | PDF → sheet `Blocks`: block_id `<MÃ>_<NĂM>_AR_p<trang>_b<thứ tự>`, chương/mục theo cỡ chữ, bảng duỗi thành text, cắt tối đa 5 câu, cờ chất lượng (mất dấu, ký tự lạ) |
| `vigri/annotate_ai.py` | Gán nhãn | 12 | Clone sheet thành `<sheet>_label`, nhiều AI gán độc lập, cột mô tả GRI để đối chiếu, tô vàng các dòng AI lệch nhau để người xử lý |
| `vigri/augment.py` | Dữ liệu | 6 | Sinh đoạn văn tăng cường cho disclosure ít mẫu, mẫu âm và câu "bẫy" quản trị; **chỉ vào TRAIN** |
| `vigri/d2_dataset.py` | D2 | 10, 11, 12, 15, 18 | Excel → JSONL, kiểm tra (nhãn hợp lệ, evidence ⊆ target, ID trùng, mẫu âm có nhãn), chia tập theo công ty |
| `vigri/d3_kb.py` | D3 | 5, 5.1, 6 | Thẻ kiến thức: normative, labeled_example và hard_negative (chỉ từ TRAIN), kiểm tra leakage và gần trùng |
| `vigri/d4_retrieve.py` | D4 | 4, 4.1, 7, 7.1 | Retriever TF-IDF hoặc embedding (GPU), ablation Q1/Q2/Q3, Recall@k, MRR |
| `vigri/d4_baseline.py` | D4 | 3 | Baseline TF-IDF + Logistic Regression (tầng A môi trường, tầng B đa nhãn) |
| `vigri/d4_transformer.py` | D4 | 3 | Fine-tune PhoBERT / XLM-R trên GPU |
| `vigri/d5_classify.py` | D5 | 8, 9 | LLM chỉ được chọn trong candidate; hậu kiểm evidence, decision, abstain |
| `vigri/evaluate.py` | Đánh giá | 10, 16, 17 | Final record, metric 2 tầng, so sánh với baseline, phân tích lỗi theo tầng |
| `vigri/d5_report.py` | Đầu ra | — | Ma trận báo cáo × disclosure kèm trang và bằng chứng |
| `vigri/walkthrough.py` | Demo | 4 → 17 | Cho 1 đoạn văn đi qua toàn bộ luồng, ghi ra markdown |
| `vigri/llm.py` | — | — | Backend LLM: `ollama` (local GPU), `openai`, `anthropic`, `claude-cli`, `manual` |
| `run_pipeline.py` | — | — | Chạy toàn bộ luồng bằng 1 lệnh |
| `app.py` | — | — | Giao diện demo Streamlit |

```
data/pdf/        PDF gốc (tên <MÃ>_<NĂM>*.pdf)       data/raw/        Excel blocks / đã gán nhãn
data/synthetic/  dữ liệu tăng cường                    data/processed/  samples, train, validation, test .jsonl
kb/              thẻ GRI viết tay + gri_knowledge.jsonl outputs/         kết quả, metric, cache LLM
```

## Cài đặt trên Windows + RTX 4050

```powershell
cd D:\ViGRI_RAG
python -m venv .venv
.venv\Scripts\activate
# PyTorch bản CUDA cho GPU (kiểm tra bằng: python -c "import torch; print(torch.cuda.is_available())")
pip install torch --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

**LLM chạy local miễn phí (khuyên dùng để test luồng):** cài [Ollama](https://ollama.com), rồi:
```powershell
ollama pull qwen2.5:7b        # bản 4-bit ~4.7GB, vừa 6GB VRAM; máy yếu hơn thì dùng qwen2.5:3b
```
**Dùng GPT/Claude qua API:** đặt biến môi trường `OPENAI_API_KEY` hoặc `ANTHROPIC_API_KEY`.

## Chạy

```powershell
# Toàn bộ luồng (ACG làm TEST, dữ liệu tăng cường làm TRAIN)
python run_pipeline.py --backend ollama --model qwen2.5:7b

# Demo nhanh: chỉ gửi LLM các mẫu môi trường + 20 mẫu âm
python run_pipeline.py --backend ollama --model qwen2.5:7b --llm-scope env

# Retriever embedding trên GPU
python run_pipeline.py --retriever sbert --embed-model BAAI/bge-m3 --backend openai --model gpt-4o-mini

# Khi có đủ 4 công ty: chia theo công ty (mục 15)
python run_pipeline.py --train TNG STK --val MSH --test ACG --backend openai

# Giao diện demo
streamlit run app.py
```

Từng bước riêng lẻ:
```powershell
python -m vigri.d1_extract data\pdf\ACG_2025_AR.pdf --company ACG --year 2025
python -m vigri.annotate_ai data\raw\ACG_2025_blocks.xlsx --annotators ollama:qwen2.5:7b openai:gpt-4o-mini
python -m vigri.augment --backend ollama --model qwen2.5:7b --target 8
python -m vigri.d4_transformer --model vinai/phobert-base-v2 --epochs 6 --batch 8
pytest -q
```

Kết quả LLM được cache trong `outputs/llm_raw/`, nên chạy lại không tốn thêm lượt gọi. Muốn chạy lại bằng model khác thì xóa thư mục này. Với backend `manual`, prompt được ghi vào `outputs/prompts/`; dán vào chatbot rồi lưu JSON trả lời vào `outputs/llm_raw/<sample_id>.json`.

## Quy trình gán nhãn

1. `d1_extract` tạo sheet `Blocks`.
2. `annotate_ai` clone sang `Blocks_label`. Mỗi AI ghi vào cột riêng, kèm cột `gri_description` để đối chiếu và cột `ai_majority_labels`. Dòng `needs_human_review = TRUE` (tô vàng) là chỗ các AI gán khác nhau, người cần vào xử lý.
3. Người gán sửa các cột `is_environmental (A00)`, `labels (A00)`, `evidence (A00)`. Người thứ hai điền `A01_*` nếu có. Sau khi thống nhất thì điền `gold_*` (mục 12).
4. Quy ước: đoạn văn nhắc nhiều chủ đề thì chọn **nhãn chiếm ưu thế** làm nhãn chính. Kế hoạch, thành lập ban/nhóm, cam kết chung chung là nội dung **quản trị**, không gán disclosure.

## Giới hạn hiện tại

- Mới có báo cáo ACG được gán nhãn. TRAIN đang dùng dữ liệu tăng cường do LLM sinh, nên kết quả chỉ để **kiểm tra luồng**, chưa phải kết quả nghiên cứu.
- Nhãn gold đang là nhãn A00 (`pre_annotated`), chưa qua thống nhất giữa 2 người.
- Nội dung thẻ GRI trong `kb/gri_env_standards.json` là diễn giải lại, nhóm cần rà soát với chuẩn GRI gốc.
