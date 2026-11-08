"""Chạy toàn bộ luồng ViGRI-RAG bằng một lệnh.

  Đầu vào: file Excel đã gán nhãn tay trong data/raw/ (sheet "Samples")
  D2  Excel -> JSONL + kiểm tra + chia tập theo công ty
  AUG sinh dữ liệu tăng cường cho nhãn ít mẫu (tùy chọn --augment, chỉ vào TRAIN)
  D3  Knowledge base
  D4  Retriever (Q1/Q2/Q3) + baseline TF-IDF/LR (tầng A)
  D5  LLM phân loại + đánh giá + ma trận báo cáo × disclosure

Ví dụ:
  python run_pipeline.py --backend ollama --model qwen2.5:7b              # chạy local trên GPU
  python run_pipeline.py --backend openai --model gpt-4o-mini --augment
  python run_pipeline.py --retriever sbert --embed-model BAAI/bge-m3
  python run_pipeline.py --llm-scope env --n-neg 20                         # demo nhanh, ít lượt gọi LLM
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def run(step, args):
    print(f"\n{'=' * 70}\n▶ {step}: python -m {' '.join(args)}\n{'=' * 70}", flush=True)
    t = time.time()
    r = subprocess.run([sys.executable, "-m", *args], cwd=ROOT)
    if r.returncode != 0:
        sys.exit(f"✗ {step} lỗi (mã {r.returncode})")
    print(f"✓ {step} ({time.time() - t:.0f}s)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="ollama", help="claude-cli | anthropic | openai | ollama | manual")
    ap.add_argument("--model", default=None)
    ap.add_argument("--augment", action="store_true", help="dùng dữ liệu tăng cường cho nhãn ít mẫu (sinh mới nếu chưa có)")
    ap.add_argument("--jsonl", nargs="*", default=None,
                    help="(tùy chọn) dùng file JSONL thay cho Excel trong data/raw")
    ap.add_argument("--raw-dir", default=None, help="thư mục Excel đã gán nhãn (mặc định data/raw)")
    ap.add_argument("--test-dir", default=None, help="thư mục Excel làm TEST; khi có, mọi file trong --raw-dir là TRAIN")
    ap.add_argument("--val-dir", default=None, help="thư mục Excel làm VALIDATION (tùy chọn)")
    ap.add_argument("--train", nargs="*", default=[])
    ap.add_argument("--val", nargs="*", default=[])
    ap.add_argument("--test", nargs="*", default=None)
    ap.add_argument("--retriever", default="tfidf", choices=["tfidf", "sbert"])
    ap.add_argument("--embed-model", default="BAAI/bge-m3")
    ap.add_argument("--llm-scope", default="all", choices=["all", "env", "none"],
                    help="all: toàn bộ test (có lọc tầng A); env: chỉ mẫu môi trường + n mẫu âm; none: bỏ qua LLM")
    ap.add_argument("--prefilter", type=float, default=0.7, help="ngưỡng p_env tầng A khi --llm-scope all")
    ap.add_argument("--n-neg", type=int, default=20)
    ap.add_argument("--query-type", default="Q1", choices=["Q1", "Q2", "Q3"],
                    help="candidate cho LLM lấy từ query nào (chọn query có Recall@5 cao nhất ở D4)")
    ap.add_argument("--fuse-baseline", type=int, default=3,
                    help="thêm tối đa n nhãn baseline vào candidate của LLM (0 = chỉ retriever)")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    llm = ["--backend", a.backend] + (["--model", a.model] if a.model else [])


    split = ["--train", *a.train, "--val", *a.val] + (["--test", *a.test] if a.test is not None else []) \
        + (["--jsonl", *a.jsonl] if a.jsonl else []) + (["--raw-dir", a.raw_dir] if a.raw_dir else []) \
        + (["--test-dir", a.test_dir] if a.test_dir else []) + (["--val-dir", a.val_dir] if a.val_dir else [])
    if a.augment and not (ROOT / "data" / "synthetic" / "synthetic_samples.jsonl").exists():
        run("D2 (lần 1, để đếm mẫu thật trong TRAIN)", ["vigri.d2_dataset", *split])
        run("Tăng cường dữ liệu", ["vigri.augment", *llm, "--workers", str(a.workers)])
    run("D2 Excel -> JSONL", ["vigri.d2_dataset", *split] + (["--use-synthetic"] if a.augment else []))
    rep = json.loads((ROOT / "outputs" / "d2_validation_report.json").read_text(encoding="utf-8"))
    if not rep["split_sizes"].get("test"):
        sys.exit("✗ TEST rỗng: chưa có file Excel đã gán nhãn nào cho tập test. Chép file vào thư mục --test-dir "
                 "(vd data\\test) hoặc chỉ định --test <mã công ty>, rồi chạy lại.")
    run("D3 knowledge base", ["vigri.d3_kb"])
    run("D4 retriever", ["vigri.d4_retrieve", "--backend", a.retriever, "--model", a.embed_model])
    run("D4 baseline TF-IDF + LR", ["vigri.d4_baseline"])
    d5_opts = ["--query-type", a.query_type, "--fuse-baseline", str(a.fuse_baseline)]
    if a.llm_scope == "all":
        run("D5 LLM", ["vigri.d5_classify", "--all", "--prefilter", str(a.prefilter), "--workers", str(a.workers),
                       *d5_opts, *llm])
    elif a.llm_scope == "env":
        run("D5 LLM", ["vigri.d5_classify", "--env-only", "--n-neg", str(a.n_neg), "--workers", str(a.workers),
                       *d5_opts, *llm])
    if a.llm_scope != "none":
        run("Đánh giá", ["vigri.evaluate"])
        run("Ma trận báo cáo × disclosure", ["vigri.d5_report"])
    print("\nXong. Xem outputs/metrics.json, outputs/report_disclosure_matrix.xlsx. "
          "Mở giao diện demo: streamlit run app.py")


if __name__ == "__main__":
    main()
