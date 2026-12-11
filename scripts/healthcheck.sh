#!/bin/bash
# 容器健康检查：调用 vLLM 的 /health 端点
# 用 Python urllib，避免镜像内可能没有 curl
PORT="${PORT:-8000}"
python3 - "${PORT}" <<'PY'
import sys, urllib.request
port = sys.argv[1] if len(sys.argv) > 1 else "8000"
try:
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as r:
        sys.exit(0 if r.status == 200 else 1)
except Exception:
    sys.exit(1)
PY
