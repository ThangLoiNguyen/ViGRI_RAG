"""ViGRI-RAG: nhận diện công bố môi trường GRI 301-308 trong báo cáo thường niên tiếng Việt."""
import sys

# Console Windows mặc định cp1252 -> in tiếng Việt bị lỗi; ép UTF-8
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8")
    except Exception:
        pass
