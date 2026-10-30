"""Gọi LLM dùng chung cho cả pipeline (phân loại D5, sinh dữ liệu tăng cường, gán nhãn AI).

Backend:
  claude-cli : lệnh `claude -p` (Claude Code CLI đã đăng nhập)
  anthropic  : Anthropic API, cần ANTHROPIC_API_KEY  (pip install anthropic)
  openai     : OpenAI API (GPT), cần OPENAI_API_KEY   (pip install openai)
  ollama     : LLM chạy local qua Ollama (miễn phí, chạy trên GPU của máy), vd qwen2.5:7b
  manual     : không gọi API; ghi prompt ra file để dán vào chatbot, đọc câu trả lời từ file

Mọi câu trả lời được cache theo khóa (cache_path), chạy lại không tốn thêm lượt gọi.
"""
import hashlib
import json
import os
import re
import shutil
import subprocess
import urllib.request
from pathlib import Path

DEFAULT_MODELS = {"anthropic": "claude-sonnet-5-5", "openai": "gpt-4o-mini", "claude-cli": None,
                  "ollama": "qwen2.5:7b"}
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")


class ManualPending(Exception):
    """Backend manual: prompt đã được ghi ra, đang chờ người dán câu trả lời."""


def call_llm(prompt, backend="claude-cli", model=None, max_tokens=4000):
    model = model or DEFAULT_MODELS.get(backend)
    if backend == "claude-cli":
        args = ["claude", "-p", "--output-format", "text"] + (["--model", model] if model else [])
        p = subprocess.run(args, input=prompt, capture_output=True, text=True, timeout=600)
        if p.returncode != 0:
            raise RuntimeError(f"claude CLI lỗi: {p.stderr[:500]}")
        return p.stdout
    if backend == "anthropic":
        import anthropic
        msg = anthropic.Anthropic().messages.create(
            model=model, max_tokens=max_tokens, messages=[{"role": "user", "content": prompt}])
        return "".join(b.text for b in msg.content if b.type == "text")
    if backend == "openai":
        from openai import OpenAI
        r = OpenAI().chat.completions.create(
            model=model, temperature=0, messages=[{"role": "user", "content": prompt}])
        return r.choices[0].message.content
    if backend == "ollama":
        # LLM chạy local (vd. RTX 4050 6GB: qwen2.5:7b bản 4-bit). Cần `ollama serve` và `ollama pull <model>`.
        body = json.dumps({"model": model, "stream": False, "options": {"temperature": 0, "num_ctx": 8192},
                           "messages": [{"role": "user", "content": prompt}]}).encode("utf-8")
        req = urllib.request.Request(f"{OLLAMA_URL}/api/chat", data=body, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=900) as resp:
            return json.loads(resp.read().decode("utf-8"))["message"]["content"]
    raise ValueError(f"backend không hỗ trợ: {backend}")


def cached_call(prompt, cache_path, backend="claude-cli", model=None, prompt_path=None):
    """Trả về text câu trả lời; dùng cache nếu đã có. Với backend manual, ghi prompt rồi raise ManualPending."""
    cache_path = Path(cache_path)
    meta_path = cache_path.with_suffix(".meta.json")
    key = {"prompt_sha1": hashlib.sha1(prompt.encode("utf-8")).hexdigest(), "backend": backend, "model": model}
    if prompt_path:
        Path(prompt_path).parent.mkdir(parents=True, exist_ok=True)
        Path(prompt_path).write_text(prompt, encoding="utf-8")
    if cache_path.exists() and cache_path.stat().st_size > 0:
        old = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else None
        # Dùng lại cache nếu cùng prompt + model; câu trả lời dán tay (manual, không có meta) luôn được dùng
        if backend == "manual" or old is None or old == key:
            return cache_path.read_text(encoding="utf-8")
    if backend == "manual":
        raise ManualPending(str(prompt_path or cache_path))
    text = call_llm(prompt, backend, model)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(text, encoding="utf-8")
    meta_path.write_text(json.dumps(key), encoding="utf-8")
    return text


def extract_json(text):
    """Lấy khối JSON đầu tiên (object hoặc array) trong câu trả lời, bỏ qua ```json ... ```."""
    text = re.sub(r"```(?:json)?", "", text)
    starts = [i for i in (text.find("{"), text.find("[")) if i >= 0]
    if not starts:
        raise ValueError("Không tìm thấy JSON trong câu trả lời")
    start = min(starts)
    end = max(text.rfind("}"), text.rfind("]"))
    return json.loads(text[start:end + 1])


def available_backends():
    out = ["manual"]
    if shutil.which("claude"):
        out.append("claude-cli")
    try:
        urllib.request.urlopen(f"{OLLAMA_URL}/api/tags", timeout=1)
        out.append("ollama")
    except Exception:
        pass
    if os.environ.get("ANTHROPIC_API_KEY"):
        out.append("anthropic")
    if os.environ.get("OPENAI_API_KEY"):
        out.append("openai")
    return out
