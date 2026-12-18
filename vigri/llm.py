"""Gọi LLM chạy local qua Ollama (mặc định gemma4:e2b).

Cần cài Ollama (https://ollama.com), mở ứng dụng (hoặc chạy `ollama serve`) và tải model:
    ollama pull gemma4:e2b
Địa chỉ Ollama đổi được bằng biến môi trường OLLAMA_URL (mặc định http://localhost:11434).

Mọi câu trả lời được cache theo prompt + model (cache_path), chạy lại không phải gọi LLM lần nữa.
"""
import hashlib
import json
import os
import re
import urllib.request
from pathlib import Path

DEFAULT_MODEL = "gemma4:e2b"
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
LLM_RUNTIME_CONTRACT_VERSION = 6


def call_llm(prompt, model=None, json_mode=False, runtime_config=None):
    """Yêu cầu output JSON từ Ollama.

    ``json_mode=True`` dùng JSON mode chung. Khi truyền một ``dict`` JSON Schema,
    Ollama constrained-decoding theo schema đó. Cách thứ hai ổn định hơn và cũng
    giúp phát hiện thay đổi contract trong cache.
    """
    runtime = dict(runtime_config or {})
    options = {"temperature": 0, "num_ctx": 16384, "num_predict": 4096}
    options.update(runtime.pop("options", {}))
    allowed = {"think", "timeout_seconds"}
    if runtime.keys() - allowed:
        raise ValueError(f"Runtime config Ollama không hỗ trợ: {sorted(runtime.keys() - allowed)}")
    timeout_seconds = float(runtime.pop("timeout_seconds", 900))
    payload = {"model": model or DEFAULT_MODEL, "stream": False,
               "options": options,
               "messages": [{"role": "user", "content": prompt}]}
    if "think" in runtime:
        payload["think"] = runtime["think"]
    if json_mode:
        payload["format"] = json_mode if isinstance(json_mode, dict) else "json"
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(f"{OLLAMA_URL}/api/chat", data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout_seconds) as resp:
        result = json.loads(resp.read().decode("utf-8"))
    if result.get("done_reason") == "length":
        raise RuntimeError("Ollama cắt response vì chạm giới hạn output/context")
    return result["message"]["content"]


def cached_call(prompt, cache_path, model=None, prompt_path=None, json_mode=False,
                runtime_config=None):
    """Trả về text câu trả lời; dùng cache nếu đã có câu trả lời cho đúng prompt + model này."""
    model = model or DEFAULT_MODEL
    cache_path = Path(cache_path)
    meta_path = cache_path.with_suffix(".meta.json")
    output_contract = (json.dumps(json_mode, ensure_ascii=False, sort_keys=True)
                       if isinstance(json_mode, dict) else str(bool(json_mode)))
    runtime_config = dict(runtime_config or {})
    key = {"prompt_sha1": hashlib.sha1(prompt.encode("utf-8")).hexdigest(), "model": model,
           "output_contract_sha1": hashlib.sha1(output_contract.encode("utf-8")).hexdigest(),
           "runtime_config": runtime_config,
           "runtime_contract_version": LLM_RUNTIME_CONTRACT_VERSION}
    if prompt_path:
        Path(prompt_path).parent.mkdir(parents=True, exist_ok=True)
        Path(prompt_path).write_text(prompt, encoding="utf-8")
    if cache_path.exists() and cache_path.stat().st_size > 0 and meta_path.exists():
        old = json.loads(meta_path.read_text(encoding="utf-8"))
        if (old.get("prompt_sha1") == key["prompt_sha1"] and old.get("model") == model
                and old.get("output_contract_sha1") == key["output_contract_sha1"]
                and old.get("runtime_config", {}) == runtime_config
                and old.get("runtime_contract_version") == key["runtime_contract_version"]):
            return cache_path.read_text(encoding="utf-8")
    if runtime_config:
        text = call_llm(prompt, model, json_mode=json_mode, runtime_config=runtime_config)
    else:
        text = call_llm(prompt, model, json_mode=json_mode)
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
    def reject_duplicate_keys(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"Duplicate JSON key: {key}")
            result[key] = value
        return result

    return json.loads(text[start:end + 1], object_pairs_hook=reject_duplicate_keys)


def check_ollama(model=None):
    """Trả về None nếu Ollama đang chạy và đã có model; ngược lại trả về thông báo lỗi dễ hiểu."""
    model = model or DEFAULT_MODEL
    try:
        with urllib.request.urlopen(f"{OLLAMA_URL}/api/tags", timeout=3) as resp:
            names = {m["name"] for m in json.loads(resp.read().decode("utf-8")).get("models", [])}
    except Exception:
        return (f"Không kết nối được Ollama ở {OLLAMA_URL}. Hãy mở ứng dụng Ollama "
                f"(hoặc chạy 'ollama serve') rồi thử lại.")
    if model not in names and f"{model}:latest" not in names:
        return (f"Ollama chưa có model '{model}'. Các model đang có: {sorted(names) or 'không có'}. "
                f"Tải bằng: ollama pull {model}")
    return None
