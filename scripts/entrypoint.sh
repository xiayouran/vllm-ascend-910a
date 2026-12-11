#!/bin/bash
# ==============================================================================
# 容器入口脚本（env-driven）
# 所有参数通过环境变量覆盖，适配其他模型时无需改脚本或重新构建镜像。
# 用法见 config/serve.env.example 和 docker-compose.yml
# ==============================================================================
set -e

# 加载 CANN 环境（镜像内自带）
if [ -f /usr/local/Ascend/ascend-toolkit/set_env.sh ]; then
    source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null || true
fi

# 默认值（与 Dockerfile ENV 一致，独立运行脚本时也安全）
MODEL_PATH="${MODEL_PATH:-/data/model}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-qwen3.8}"
TENSOR_PARALLEL_SIZE="${TENSOR_PARALLEL_SIZE:-8}"
DTYPE="${DTYPE:-float16}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-32768}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-16}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.90}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8000}"
ENABLE_MTP="${ENABLE_MTP:-1}"
MTP_METHOD="${MTP_METHOD:-qwen3_5_mtp}"
NUM_SPECULATIVE_TOKENS="${NUM_SPECULATIVE_TOKENS:-3}"
ENABLE_TOOL_CALL="${ENABLE_TOOL_CALL:-1}"
TOOL_CALL_PARSER="${TOOL_CALL_PARSER:-qwen3_xml}"

echo "======================================================================"
echo " vllm-ascend-910a 启动配置"
echo "----------------------------------------------------------------------"
echo "  MODEL_PATH            = ${MODEL_PATH}"
echo "  SERVED_MODEL_NAME     = ${SERVED_MODEL_NAME}"
echo "  TENSOR_PARALLEL_SIZE  = ${TENSOR_PARALLEL_SIZE}"
echo "  DTYPE                 = ${DTYPE}"
echo "  MAX_MODEL_LEN         = ${MAX_MODEL_LEN}"
echo "  MAX_NUM_SEQS          = ${MAX_NUM_SEQS}"
echo "  GPU_MEMORY_UTIL       = ${GPU_MEMORY_UTILIZATION}"
echo "  ENABLE_MTP            = ${ENABLE_MTP} (${MTP_METHOD}, n=${NUM_SPECULATIVE_TOKENS})"
echo "  ENABLE_TOOL_CALL      = ${ENABLE_TOOL_CALL} (parser=${TOOL_CALL_PARSER})"
echo "  SOC_VERSION           = ${SOC_VERSION:-<unset>}"
echo "======================================================================"

# 用数组构建命令，避免 JSON 引号被 shell 破坏
CMD=(
    vllm serve "${MODEL_PATH}"
    --host "${HOST}"
    --port "${PORT}"
    --tensor-parallel-size "${TENSOR_PARALLEL_SIZE}"
    --dtype "${DTYPE}"
    --max-model-len "${MAX_MODEL_LEN}"
    --max-num-seqs "${MAX_NUM_SEQS}"
    --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION}"
    --trust-remote-code
    --served-model-name "${SERVED_MODEL_NAME}"
    --enforce-eager
    --no-enable-prefix-caching
)

# MTP 投机解码：910A 上必须开启，否则 GDN 状态污染导致隔次乱码（见 docs/04）
if [ "${ENABLE_MTP}" = "1" ]; then
    SPEC_CFG="{\"method\":\"${MTP_METHOD}\",\"num_speculative_tokens\":${NUM_SPECULATIVE_TOKENS}}"
    CMD+=(--speculative-config "${SPEC_CFG}")
    echo "[entrypoint] MTP 投机解码已启用: ${SPEC_CFG}"
else
    echo "[entrypoint] ⚠️  MTP 已关闭 — 910A + Qwen3.5 架构可能出现隔次乱码，除非你清楚在做什么"
fi

# Function Call：qwen3_xml 是 Qwen3 特有格式（不是 hermes，见 docs/05）
if [ "${ENABLE_TOOL_CALL}" = "1" ]; then
    CMD+=(--enable-auto-tool-choice --tool-call-parser "${TOOL_CALL_PARSER}")
    echo "[entrypoint] Function Call 已启用: parser=${TOOL_CALL_PARSER}"
fi

# 追加用户自定义参数（空格分隔，如 "--kv-cache-memory-bytes 6442450944"）
if [ -n "${EXTRA_ARGS:-}" ]; then
    # shellcheck disable=SC2206
    read -r -a EXTRA_ARRAY <<< "${EXTRA_ARGS}"
    CMD+=("${EXTRA_ARRAY[@]}")
    echo "[entrypoint] 附加参数: ${EXTRA_ARGS}"
fi

echo "[entrypoint] 执行命令: ${CMD[*]}"
echo "======================================================================"

exec "${CMD[@]}"
