#!/bin/bash
# ==============================================================================
# 构建镜像 — 自动处理定制基础镜像的下载与加载
# ==============================================================================
# 定制镜像藏在 ModelScope 仓库 .env/ 目录，34GB，不在公共 registry。
# 本脚本：检查本地镜像 → 缺失则从 ModelScope 下载 → docker load → docker build
#
# 用法：
#   bash scripts/build.sh              # 构建，镜像 tag: vllm-ascend-910a:qwen38
#   bash scripts/build.sh --skip-load  # 已 load 基础镜像，直接构建
# ==============================================================================
set -euo pipefail

BASE_IMAGE="quay.io/ascend/vllm-ascend:v0.30.0rc2-910-qwen36-35b"
TARGET_IMAGE="vllm-ascend-910a:qwen38"
MS_REPO="seeshem/Qwen3.6-35B-A3B-w8a8-vllm-ascend910a"
CACHE_DIR="${MS_CACHE_DIR:-/data1/liyanpeng/ms_cache}"
SKIP_LOAD=0
[ "${1:-}" = "--skip-load" ] && SKIP_LOAD=1

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "${SCRIPT_DIR}")"

echo "======================================================================"
echo " 构建 ${TARGET_IMAGE}"
echo "======================================================================"

if [ "${SKIP_LOAD}" = "0" ]; then
    if docker image inspect "${BASE_IMAGE}" >/dev/null 2>&1; then
        echo "[1/3] ✅ 基础镜像已存在，跳过下载"
    else
        echo "[1/3] ⬇️  基础镜像不存在，从 ModelScope 下载（约 34GB，需耐心等待）"
        python3 - "${MS_REPO}" "${CACHE_DIR}" <<'PY'
import sys
from modelscope import snapshot_download
repo, cache = sys.argv[1], sys.argv[2]
print(f"下载 {repo} 的 .env/* 到 {cache}")
snapshot_download(repo, allow_patterns=[".env/*"], cache_dir=cache, max_workers=4)
print("下载完成")
PY
        echo "[1/3] 📦 docker load 定制镜像..."
        TAR_FILE=$(find "${CACHE_DIR}" -name "vllm-ascend-v0.30.rc2-910-qwen36-35b.tar.gz" -print -quit)
        if [ -z "${TAR_FILE}" ]; then
            echo "❌ 未找到镜像 tar.gz，请检查 ${CACHE_DIR}"
            exit 1
        fi
        docker load -i "${TAR_FILE}"
        echo "[1/3] ✅ 镜像已加载"
    fi
else
    echo "[1/3] ⏭️  跳过镜像下载/加载（--skip-load）"
fi

echo "[2/3] 🔨 docker build..."
cd "${PROJECT_DIR}"
docker build -t "${TARGET_IMAGE}" .

echo "[3/3] ✅ 完成！镜像: ${TARGET_IMAGE}"
echo ""
echo "下一步："
echo "  cp config/serve.env.example config/serve.env   # 按需修改"
echo "  docker compose up -d"
