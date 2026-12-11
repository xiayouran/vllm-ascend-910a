#!/bin/bash
# 构建镜像。定制基础镜像不在公共 registry，在本地没有的时候从 ModelScope 下载。
# 用法：
#   bash scripts/build.sh              # 构建，tag 是 vllm-ascend-910a:qwen38
#   bash scripts/build.sh --skip-load  # 基础镜像已 load 过，直接 build
set -euo pipefail

BASE_IMAGE="quay.io/ascend/vllm-ascend:v0.30.0rc2-910-qwen36-35b"
TARGET_IMAGE="vllm-ascend-910a:qwen38"
MS_REPO="seeshem/Qwen3.6-35B-A3B-w8a8-vllm-ascend910a"
CACHE_DIR="${MS_CACHE_DIR:-/data1/liyanpeng/ms_cache}"
SKIP_LOAD=0
[ "${1:-}" = "--skip-load" ] && SKIP_LOAD=1

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "${SCRIPT_DIR}")"

echo "构建 ${TARGET_IMAGE}"

if [ "${SKIP_LOAD}" = "0" ]; then
    if docker image inspect "${BASE_IMAGE}" >/dev/null 2>&1; then
        echo "[1/3] 基础镜像已存在，跳过下载"
    else
        echo "[1/3] 本地没有基础镜像，从 ModelScope 下载（约 34GB）"
        python3 - "${MS_REPO}" "${CACHE_DIR}" <<'PY'
import sys
from modelscope import snapshot_download
repo, cache = sys.argv[1], sys.argv[2]
print(f"下载 {repo} 的 .env/* 到 {cache}")
snapshot_download(repo, allow_patterns=[".env/*"], cache_dir=cache, max_workers=4)
print("下载完成")
PY
        echo "[1/3] docker load 定制镜像"
        TAR_FILE=$(find "${CACHE_DIR}" -name "vllm-ascend-v0.30.rc2-910-qwen36-35b.tar.gz" -print -quit)
        if [ -z "${TAR_FILE}" ]; then
            echo "没找到镜像 tar.gz，检查 ${CACHE_DIR}"
            exit 1
        fi
        docker load -i "${TAR_FILE}"
        echo "[1/3] 镜像已加载"
    fi
else
    echo "[1/3] 跳过下载和 load"
fi

echo "[2/3] docker build"
cd "${PROJECT_DIR}"
docker build -t "${TARGET_IMAGE}" .

echo "[3/3] 完成，镜像 ${TARGET_IMAGE}"
echo "下一步：cp config/serve.env.example config/serve.env 然后 docker compose up -d"
