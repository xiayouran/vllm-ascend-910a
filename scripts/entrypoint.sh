#!/bin/bash
# 容器入口。参数都从环境变量读，换模型不用改脚本也不用重新构建镜像。
# 用法见 config/serve.env.example 和 docker-compose.yml
set -e

# 加载 CANN 环境（镜像内自带）
if [ -f /usr/local/Ascend/ascend-toolkit/set_env.sh ]; then
    source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null || true
fi

# 默认值（与 Dockerfile ENV 一致，独立运行脚本时也安全）
MODEL_PATH="${MODEL_PATH:-/data/model}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-qwen3.8}"
TENSOR_PARALLEL_SIZE="${TENSOR_PARALLEL_SIZE:-8}"
# PP 按层切，不切单层矩阵，所以复用现有 OM 形状；一代 910 支持多 worker
# 共享一张卡，PP 段数可以大于物理卡数。见 docs/12。
PIPELINE_PARALLEL_SIZE="${PIPELINE_PARALLEL_SIZE:-1}"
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
ENABLE_REASONING="${ENABLE_REASONING:-1}"
REASONING_PARSER="${REASONING_PARSER:-qwen3}"
# 量化方法。BF16 权重留空；910A 的 int8 权重填 ascend，见 docs/09
QUANTIZATION="${QUANTIZATION:-}"

echo "启动配置：model=${MODEL_PATH} name=${SERVED_MODEL_NAME} tp=${TENSOR_PARALLEL_SIZE} pp=${PIPELINE_PARALLEL_SIZE}"
echo "  dtype=${DTYPE} max_len=${MAX_MODEL_LEN} max_seqs=${MAX_NUM_SEQS} gpu_mem=${GPU_MEMORY_UTILIZATION}"
echo "  MTP=${ENABLE_MTP} (${MTP_METHOD}, n=${NUM_SPECULATIVE_TOKENS}) tool_call=${ENABLE_TOOL_CALL} (${TOOL_CALL_PARSER}) reasoning=${ENABLE_REASONING} (${REASONING_PARSER})"
echo "  quantization=${QUANTIZATION:-<none>} SOC_VERSION=${SOC_VERSION:-<unset>}"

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

# 910A 的 int8 权重必须显式指定 ascend，见 docs/09
if [ -n "${QUANTIZATION}" ]; then
    CMD+=(--quantization "${QUANTIZATION}")
fi

# 910A + Qwen3.5 不开 MTP 会隔次乱码，见 docs/04
if [ "${ENABLE_MTP}" = "1" ]; then
    SPEC_CFG="{\"method\":\"${MTP_METHOD}\",\"num_speculative_tokens\":${NUM_SPECULATIVE_TOKENS}}"
    CMD+=(--speculative-config "${SPEC_CFG}")
else
    echo "[warn] MTP 已关闭，910A + Qwen3.5 可能隔次乱码"
fi

# Qwen3 的 tool call 是 XML 格式，parser 用 qwen3_xml，见 docs/05
if [ "${ENABLE_TOOL_CALL}" = "1" ]; then
    CMD+=(--enable-auto-tool-choice --tool-call-parser "${TOOL_CALL_PARSER}")
fi

# 把 <think>...</think> 拆到 reasoning 字段，content 只留回答，见 docs/05
if [ "${ENABLE_REASONING}" = "1" ]; then
    CMD+=(--reasoning-parser "${REASONING_PARSER}")
fi

# PP>1 才显式传，默认 1 时不加，保持已验证的基线命令不变
if [ "${PIPELINE_PARALLEL_SIZE}" -gt 1 ]; then
    CMD+=(--pipeline-parallel-size "${PIPELINE_PARALLEL_SIZE}")
fi

# 追加用户自定义参数（空格分隔，如 "--kv-cache-memory-bytes 6442450944"）
if [ -n "${EXTRA_ARGS:-}" ]; then
    # shellcheck disable=SC2206
    read -r -a EXTRA_ARRAY <<< "${EXTRA_ARGS}"
    CMD+=("${EXTRA_ARRAY[@]}")
    echo "[entrypoint] 附加参数: ${EXTRA_ARGS}"
fi

echo "执行命令: ${CMD[*]}"

exec "${CMD[@]}"
