# VEGA

Gán nhãn công bố môi trường **GRI 301–308** cho báo cáo thường niên tiếng Việt, ở mức **block** (đoạn văn hoặc bảng).
Đầu vào là file Excel có sheet `Blocks` (kết quả của bước chuyển PDF → Excel). Đầu ra là cùng file đó, có thêm
6 cột nhãn theo đúng định dạng nhóm đã dùng khi gán nhãn tay.

## Pipeline tổng quan

Sơ đồ tách quy trình chuẩn bị dữ liệu/đánh giá khỏi luồng gán nhãn file. Trong suy luận, người dùng có thể tắt LLM để chạy baseline; khi bật, LLM chỉ đề xuất và mọi mã disclosure đều đi qua hậu kiểm.

![Sơ đồ pipeline tổng quan VEGA](docs/pipeline_overview.png)

```mermaid
flowchart TB
  subgraph OFFLINE["A. Chuẩn bị dữ liệu và đánh giá"]
    RAW["Workbook đã gán nhãn<br/>data/raw"] --> BUILD["D2: đọc và chuẩn hóa block"]
    BUILD --> SAMPLES["samples.jsonl.gz"]
    SAMPLES --> SPLIT["Chia theo doanh nghiệp<br/>train / calibration / validation / test"]
    SPLIT --> TRAIN["Train baseline<br/>TF-IDF + Logistic Regression"]
    SPLIT --> KB["D3: thẻ GRI, ví dụ,<br/>hard negatives, nhãn ENV"]
    SPLIT --> CAL["Calibration và policy<br/>validation chọn ngưỡng"]
    SPLIT --> TEST["Test giữ độc lập"]
    TEST --> EVAL["Benchmark, candidate recall,<br/>taxonomy / release audit"]
    TRAIN --> EVAL
    CAL --> EVAL
  end

  subgraph ONLINE["B. Gán nhãn một file (Streamlit hoặc CLI)"]
    INPUT["Excel đầu vào<br/>sheet Blocks"] --> READ["Đọc block và metadata<br/>giữ ngữ cảnh block kề"]
    READ --> EXCLUDE["Dựng knowledge pool<br/>loại document_id của file khỏi pool"]
    EXCLUDE --> FILTER["M1: lọc block môi trường<br/>baseline p_env + cue mạnh"]
    FILTER --> CAND["M2–M4: tạo candidate<br/>retrieval phân cấp theo standard<br/>+ baseline, giới hạn số mã"]
    KB -. "thẻ GRI / contrasts" .-> CAND
    TRAIN -. "baseline / điểm nhãn" .-> FILTER
    TRAIN -. "điểm baseline từng mã" .-> CAND
    CAND --> PROMPT["M5: prompt có đường dẫn taxonomy,<br/>cặp dễ nhầm, ví dụ và context có nguồn"]
    PROMPT --> MODE{"Chế độ gán nhãn"}
    MODE -->|"LLM bật"| LLM["Gemma qua Ollama<br/>chọn ENV / STANDARD / DISCLOSURE / NONE<br/>và assessment từng candidate"]
    MODE -->|"LLM tắt"| BASE["Baseline đề xuất nhãn"]
    LLM --> VERIFY["M6: hậu kiểm từng mã<br/>schema + candidate + evidence target<br/>+ rule theo disclosure"]
    BASE --> VERIFY
    READ -. "block kề chỉ làm rõ ngữ cảnh;<br/>không thay evidence target" .-> PROMPT
    VERIFY --> DECISION{"Kết quả hậu kiểm"}
    DECISION -->|"Đủ căn cứ"| ACCEPT["Đưa vào nhãn đề xuất<br/>evidence trích từ target"]
    DECISION -->|"Thiếu căn cứ / độ tin cậy thấp"| REVIEW["Giữ trong review_codes<br/>đưa người dùng kiểm tra"]
    DECISION -->|"Mâu thuẫn / không qua rule"| REJECT["Ghi rejected_codes<br/>không đưa vào nhãn chính"]
    ACCEPT --> OUTPUT["Hiển thị kết quả<br/>và xuất Excel"]
    REVIEW --> OUTPUT
    REJECT --> OUTPUT
    OUTPUT --> MAIN["gri_labeled.xlsx<br/>6 cột nhãn chính"]
    OUTPUT --> DETAIL["gri_details.xlsx<br/>Labels / Summary / Info<br/>kèm audit theo từng mã"]
  end
```

**Cách đọc:** phần A tạo baseline/knowledge và đánh giá trên các tập tách theo doanh nghiệp. Phần B xử lý từng file mới; retrieval đề xuất tập mã ứng viên, LLM đánh giá các mã đó, rồi hậu kiểm quyết định mã nào được giữ, chờ review hoặc bị chặn. Context từ block liền kề được lưu kèm nguồn để hỗ trợ review, nhưng không tự trở thành evidence cho nhãn disclosure của target.

Corpus chính thức được dựng từ 110 workbook đã duyệt trong `data/raw`
(109 workbook có block nội dung; `DQC_2024` không có block được gán). Ba workbook khác được giữ ngoài
corpus trong `test_file/` để smoke test giao diện. Khi gán một file đã có trong
corpus, các block cùng `document_id` bị loại khỏi knowledge pool. Calibrator được fit từ dự đoán out-of-fold:
model train-base chưa thấy hai công ty `calibration`, sau đó classifier production được refit trên train + calibration.
`validation` chỉ chọn threshold và `test` chỉ báo cáo.
Các split cố định theo doanh nghiệp nên báo cáo cùng công ty không rò rỉ qua nhau.

## Cấu trúc

| Đường dẫn | Nội dung |
|---|---|
| `app.py` | Giao diện Streamlit: tải file Excel lên, xem kết quả, tải file đã gán nhãn về |
| `vigri/label_excel.py` | Luồng gán nhãn một file Excel (dùng chung cho app và dòng lệnh), prompt, hậu kiểm, xuất Excel |
| `vigri/d2_dataset.py` | Đọc sheet `Blocks` thành bản ghi block; dựng `data/processed/samples.jsonl.gz` từ `data/raw` |
| `vigri/d2_split.py` | Chia train/validation/calibration/test theo doanh nghiệp và ghi manifest tái lập |
| `vigri/d3_kb.py` | Thẻ kiến thức: chuẩn GRI, ví dụ đã gán, hard negative, ví dụ "môi trường chung" |
| `vigri/d4_baseline.py` | Baseline TF-IDF + Logistic Regression: p_env (môi trường?) và điểm từng mã GRI |
| `vigri/d4_retrieve.py` | Retriever TF-IDF phân cấp: xếp standard, chọn mã con theo ngưỡng tương đối/tuyệt đối và giữ candidate toàn cục dự phòng |
| `kb/gri_contrasts.json` | Nguồn cấu hình duy nhất cho các cặp disclosure dễ nhầm; prompt sinh phần đối chiếu từ file này và taxonomy audit kiểm tra mã liên kết |
| `vigri/d5_classify.py` | Gộp candidate retriever + baseline, chọn ví dụ few-shot giống block nhất |
| `vigri/evaluate.py` | Benchmark filter, multi-label baseline và candidate recall; tune threshold chỉ trên validation |
| `vigri/evaluate_llm.py` | Smoke/evaluation full RAG + Ollama trên test company-held-out, có cache |
| `vigri/taxonomy_audit.py` | Audit nhãn KB, support train/validation/test và phân biệt supervised/few-shot/zero-shot |
| `vigri/gold_audit.py` | Công cụ QA tùy chọn: tạo/apply queue adjudication, giữ nguyên workbook nguồn |
| `vigri/rules.py` | Luật hậu kiểm theo cây quyết định (cam kết → ENV, từ khóa của nhánh) |
| `vigri/llm.py` | Gọi Ollama, cache câu trả lời theo prompt + model |
| `kb/gri_env_standards.json` | Taxonomy runtime gồm 28 mã được phép retrieve/predict |
| `kb/gri_all_standards.json` | 32 mã tham khảo; không được app dùng để dự đoán |
| `data/raw/` | 110 workbook thuộc corpus chính thức dùng dựng corpus/model |
| `test_file/` | 3 workbook chọn ngẫu nhiên có seed, tuyệt đối không đưa vào corpus |
| `kb/Thu_vien_nhan_GRI_ViGRI_RAG.xlsx` | Nguồn sự thật của profile 28 mã; đồng bộ bằng `python -m vigri.sync_gri_library` |
| `data/processed/samples.jsonl.gz` | Các block đã gán nhãn, dựng từ `data/raw` |
| `data/processed/{train,validation,calibration,test}.jsonl.gz` | Split company-held-out dùng cho train/tune/calibrate/test |
| `data/processed/split_manifest.json` | Seed, assignment và phân bố nhãn từng split |
| `data/processed/data_quality_report.json` | Lỗi evidence/target và thống kê chất lượng |
| `data/processed/corpus_release.json` | Trạng thái và căn cứ phê duyệt của corpus |
| `data/processed/corpus_manifest.json` | Hash nguồn Excel, taxonomy, holdout và corpus đã dựng |
| `reports/baseline_report.json` | Kết quả benchmark đầy đủ, gồm per-label metrics |
| `reports/taxonomy_audit.json` | Coverage 28 nhãn runtime, nhãn hiếm/zero-shot và cảnh báo taxonomy |
| `examples/` | 2 file Excel để chạy thử; knowledge pool tự loại cùng `document_id` nếu có trong `data/raw` |
| `tests/` | Kiểm thử (`pytest`) |

Chỉ xem benchmark là kết quả của corpus hiện tại khi `corpus_provenance.release_id` khớp với
`data/processed/corpus_release.json`. Các báo cáo cũ không có provenance này vẫn được giữ làm lịch sử.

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
Khoảng 3–6 phút để fit train-base, calibration và refit production (lưu vào `outputs/cache/`); các lần sau,
kể cả khi mở lại app, chỉ mất vài giây.
Mỗi block môi trường là một lần gọi LLM (khoảng 30–60 giây trên laptop không có GPU), nên muốn chạy thử nhanh
thì giảm "Số block môi trường tối đa" (mặc định 0 để chạy tất cả); các block qua lọc nhưng chưa
chạy tới sẽ để trống nhãn.
Kết quả hiển thị theo từng block và tải về được hai file Excel:

- `<tên>.gri_labeled.xlsx`: bản sao file gốc, sheet `Blocks` có thêm 6 cột `is_environmental`, `gri_standard`,
  `gri_disclosure`, `evidence`, `needs_review`, `note`; chỉ mã qua hậu kiểm mới vào cột nhãn chính. Mã chưa đủ
  căn cứ được ghi trong `note` để review, không bị trộn vào nhãn chính
- `<tên>.gri_details.xlsx`: nhãn đề xuất, mã chờ review/bị chặn, evidence, điểm vận hành và lý do từng block
  (sheet `Labels`), tổng hợp mã đã qua hậu kiểm (sheet `Summary`)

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
python -m vigri.d2_split --seed 42 --trials 10000 --anchor data\processed\evaluation_anchor.json
python -m vigri.taxonomy_audit --strict
python -m vigri.evaluate
```

Khi nhập một batch nhãn mới, cập nhật `release_id`, `source_batch` và căn cứ phê duyệt trong
`data/processed/corpus_release.json` trước khi dựng corpus để manifest không gắn nhầm phiên bản.

Gold Audit là công cụ QA tùy chọn để lấy mẫu rà soát hoặc xử lý bất đồng. Nó không phải điều kiện để dựng hay huấn luyện trên corpus chính thức. Queue/báo cáo audit hiện có được giữ làm lịch sử; không xem chúng là kết quả kiểm toán của release mới nếu chưa chạy lại trên corpus mới.

Sau khi chuyên gia điền `adjudication`, `reviewer`, `review_note` trong queue, tạo corpus mới (không ghi đè nguồn):

```powershell
python -m vigri.gold_audit --apply --output-samples data\processed\samples_adjudicated.jsonl.gz
```

Kiểm duyệt AI-assisted bảo thủ (ghi sang queue mới, có checkpoint/provenance và không ghi đè queue nguồn):

```powershell
python -m vigri.expert_gold_review --model qwen3:8b --batch-size 8
python -m vigri.gold_audit --apply --csv data\qa\GOLD_AUDIT_AI_REVIEW.csv `
  --output-samples data\processed\samples_adjudicated.jsonl.gz
python -m vigri.evaluate --samples data\processed\samples_adjudicated.jsonl.gz `
  --out reports\adjudicated_shadow_report.json
```

Kết quả AI-assisted không thay chữ ký chuyên gia GRI. Dòng lỗi kỹ thuật luôn fail-closed thành `UNCERTAIN`;
chỉ promote corpus mới khi shadow evaluation vượt tiêu chí non-regression.

Thư mục `test_file/` hiện giữ ba báo cáo được chọn ngẫu nhiên với seed `20261124` chỉ dùng để kiểm thử giao diện:
`DPM_2024_BCTN`, `TLG_2021_BCTN`, `VGT_2023_BCTN`. Ba file này không nằm trong
`data/raw`, vì vậy không được đọc vào `samples.jsonl.gz` hay model giao diện. Các báo cáo
năm khác của cùng doanh nghiệp vẫn thuộc tập huấn luyện; do đó đây là document-held-out
phục vụ smoke test giao diện, không phải company-held-out benchmark.

**Đánh giá không rò rỉ** (không gọi LLM; calibration fit trên calibration, threshold chọn trên validation):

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
- Mọi kết quả trong giao diện là đề xuất tự động, chưa phải nhãn vàng. `needs_review` cho biết cần người kiểm tra;
  `review_codes` là mã chờ review và không được tính vào disclosure chính; `rejected_codes` là mã bị hậu kiểm chặn.
- Corpus hiện được đánh dấu nhãn chính thức theo xác nhận của chủ dự án rằng các nhãn đã được kiểm tra. Điều này
  không đồng nghĩa với một gold evaluation set được adjudicate độc lập. Workbook không có `confidence_per_label`
  hay `needs_review`, vì vậy sample weighting theo confidence hiện không hoạt động.
- Platt calibration hiện chạy **shadow**: được đo ECE nhưng chưa thay đổi filter/nhãn cho đến khi vượt kiểm tra
  non-regression. Chỉ sáu mã đủ support để fit calibrator riêng; mã hiếm giữ score gốc.
  Cột `confidence` trên output là **điểm vận hành tổng hợp**, không phải xác suất dự đoán đúng.
  `raw_confidence` giữ số thô từ LLM để audit; điểm vận hành luôn dưới 0,90 và bị hạ khi hậu kiểm có cảnh báo.
- Không tự coi mọi block ENV là hard negative. Chỉ đưa một block vào tập hard negative sau khi đã được xem xét
  theo tiêu chí gán nhãn; quy trình Gold Audit hiện có là công cụ hỗ trợ tùy chọn cho quyết định đó.

## Kiểm soát phát hành và holdout ngoài giao diện

- `data/processed/external_holdout_manifest.json` là denylist bắt buộc cho ba tài liệu chỉ dùng smoke test giao diện.
  Dataset builder, split và evaluator sẽ dừng ngay nếu phát hiện một `document_id` thuộc denylist. Luồng inference
  giao diện vẫn được phép đọc file người dùng tải lên, nhưng kết quả đó không được dùng để train, hiệu chỉnh ngưỡng
  hoặc lựa chọn prompt.
- Công cụ adjudication cũ chỉ áp dụng khi cần xử lý bất đồng riêng; các quyết định đó không tự động sửa workbook
  nguồn. Evidence của dự đoán phải được kiểm tra theo target; `UNCERTAIN` từ luồng suy luận vẫn cần review trước khi
  dùng làm nhãn huấn luyện.
- LLM chọn một hoặc nhiều standard trước, sau đó đánh giá từng mã con trong cùng một lời gọi; prompt nêu rõ các cặp mã dễ nhầm.
- M6 yêu cầu assessment theo từng candidate ở ba trạng thái `SUPPORTED`, `INSUFFICIENT`, `CONTRADICTED`. Chỉ mã có trạng thái
  `SUPPORTED`, evidence nằm trong target và qua cổng riêng của disclosure mới vào nhãn chính. Thiếu căn cứ thì đưa vào
  `review_codes`; mâu thuẫn tường minh được ghi ở `rejected_codes`.
- Taxonomy runtime là profile mã GRI 301–308 của dự án. Khi đối chiếu báo cáo theo năm, cần chọn đúng phiên bản GRI;
  không tự động coi mã legacy và disclosure trong bộ Universal Standards mới là tương đương.
- Output đa nhãn, mã zero-shot và nhãn có support thấp luôn bắt buộc duyệt. Ngưỡng retrieval hiện là cấu hình khởi đầu,
  được chọn bằng lưới nhỏ trên validation theo fused recall, all-label recall và số candidate; test chỉ nhận policy đã khóa.
- `reports/baseline_report.json` ghi policy truy xuất được chọn trên validation, recall theo từng mã và ảnh hưởng cap ở phân tích phân cấp.
- Ollama nhận JSON Schema theo candidate của từng block; schema và runtime contract nằm trong cache key. Context/output
  budget lần lượt là 16K/4K và response kết thúc do `length` bị fail-closed. Báo cáo LLM ghi số attempt, failure và
  block fallback, không chỉ ghi nhãn cuối.

Tạo worklist Gold Audit theo rủi ro mà không tự điền adjudication:

```powershell
python -m vigri.gold_review_priority `
  --output data\qa\GOLD_AUDIT_PRIORITY.csv `
  --report reports\gold_review_priority_report.json
```

Kiểm duyệt các dòng `CRITICAL` rồi `HIGH`; có thể duyệt đại diện của nhóm nội dung trùng trước. Chỉ sao chép quyết
định sang bản trùng sau khi người duyệt xác nhận ngữ cảnh tương đương. Worklist này không tạo hard-negative: chỉ quyết
định `REJECT` có reviewer và lý do, được apply sang shadow corpus, mới có thể trở thành hard-negative để đánh giá.

Đánh giá chéo theo công ty và kiểm soát phát hành:

```powershell
python -m vigri.cross_validate --folds 3 --out reports\group_cv_report.json
python -m vigri.evaluate --out reports\candidate_report.json
python -m vigri.release_gate --candidate reports\candidate_report.json `
  --reference reports\baseline_report.json --out reports\release_gate.json
```

`non_regression_pass=true` chỉ có nghĩa bản mới không suy giảm quá tolerance so với bản tham chiếu.
Chỉ khi `readiness_pass=true` thì các ngưỡng chất lượng tuyệt đối mới đồng thời đạt; không được dùng hai trạng thái này
thay thế cho nhau.
