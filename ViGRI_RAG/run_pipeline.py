"""Chạy toàn bộ luồng ViGRI-RAG bằng một lệnh.

  D1  PDF -> Blocks           (chỉ khi có PDF trong data/pdf/, tên file <MÃ>_<NĂM>*.pdf)
  AI  gán nhãn hỗ trợ          (tùy chọn --annotate)
  AUG sinh dữ liệu tăng cường  (tùy chọn --augment)
  D2  Excel -> JSONL + split
  D3  Knowledge base
  D4  Retriever (Q1/Q2/Q3) + baseline TF-IDF/LR (tầng A)
  D5  LLM phân loại + đánh giá + ma trận báo cáo × disclosure + walkthrough

Ví dụ:
  python run_pipeline.py --backend ollama --model qwen2.5:7b              # chạy local trên GPU
  python run_pipeline.py --backend openai --model gpt-4o-mini --augment
  python run_pipeline.py --retriever sbert --embed-model BAAI/bge-m3
  python run_pipeline.py --llm-scope env --n-neg 20                         # demo nhanh, ít lượt gọi LLM
"""
import argparse
import re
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
    ap.add_argument("--backend", default="claude-cli", help="claude-cli | anthropic | openai | ollama | manual")
    ap.add_argument("--model", default=None)
    ap.add_argument("--annotate", action="store_true", help="gán nhãn AI cho file Blocks chưa có nhãn")
    ap.add_argument("--augment", action="store_true", help="sinh dữ liệu tăng cường (nếu chưa có)")
    ap.add_argument("--jsonl", nargs="*", default=None,
                    help="JSONL D2 có sẵn của nhóm: bỏ qua D1/Excel, bắt đầu từ D2 import -> D3...")
    ap.add_argument("--train", nargs="*", default=[])
    ap.add_argument("--val", nargs="*", default=[])
    ap.add_argument("--test", nargs="*", default=None)
    ap.add_argument("--retriever", default="tfidf", choices=["tfidf", "sbert"])
    ap.add_argument("--embed-model", default="BAAI/bge-m3")
    ap.add_argument("--llm-scope", default="all", choices=["all", "env", "none"],
                    help="all: toàn bộ test (có lọc tầng A); env: chỉ mẫu môi trường + n mẫu âm; none: bỏ qua LLM")
    ap.add_argument("--prefilter", type=float, default=0.7, help="ngưỡng p_env tầng A khi --llm-scope all")
    ap.add_argument("--n-neg", type=int, default=20)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--demo-sample", default="ACG_2025_00507")
    a = ap.parse_args()
    llm = ["--backend", a.backend] + (["--model", a.model] if a.model else [])

    for pdf in ([] if a.jsonl else sorted((ROOT / "data" / "pdf").glob("*.pdf"))):
        m = re.match(r"([A-Z0-9]+)_(\d{4})", pdf.stem)
        out = ROOT / "data" / "raw" / f"{m.group(1)}_{m.group(2)}_blocks.xlsx" if m else None
        if m and not out.exists():
            run(f"D1 {pdf.name}", ["vigri.d1_extract", str(pdf), "--company", m.group(1), "--year", m.group(2)])
        if m and a.annotate and out.exists():
            ann = [f"{a.backend}:{a.model}" if a.model else a.backend]
            run(f"AI gán nhãn {out.name}", ["vigri.annotate_ai", str(out), "--annotators", *ann, "--out", str(out)])

    split = ["--train", *a.train, "--val", *a.val] + (["--test", *a.test] if a.test is not None else []) \
        + (["--jsonl", *a.jsonl] if a.jsonl else [])
    if a.augment and not (ROOT / "data" / "synthetic" / "synthetic_samples.jsonl").exists():
        run("D2 (lần 1, để đếm mẫu thật trong TRAIN)", ["vigri.d2_dataset", *split, "--no-synthetic"])
        run("Tăng cường dữ liệu", ["vigri.augment", *llm, "--workers", str(a.workers)])
    run("D2 dataset", ["vigri.d2_dataset", *split])
    run("D3 knowledge base", ["vigri.d3_kb"])
    run("D4 retriever", ["vigri.d4_retrieve", "--backend", a.retriever, "--model", a.embed_model])
    run("D4 baseline TF-IDF + LR", ["vigri.d4_baseline"])
    if a.llm_scope == "all":
        run("D5 LLM", ["vigri.d5_classify", "--all", "--prefilter", str(a.prefilter), "--workers", str(a.workers), *llm])
    elif a.llm_scope == "env":
        run("D5 LLM", ["vigri.d5_classify", "--env-only", "--n-neg", str(a.n_neg), "--workers", str(a.workers), *llm])
    if a.llm_scope != "none":
        run("Đánh giá", ["vigri.evaluate"])
        run("Ma trận báo cáo × disclosure", ["vigri.d5_report"])
        run("Walkthrough", ["vigri.walkthrough", "--sample-id", a.demo_sample])
    print("\nXong. Xem outputs/metrics.json, outputs/report_disclosure_matrix.xlsx, demo/. "
          "Mở giao diện demo: streamlit run app.py")


if __name__ == "__main__":
    main()
