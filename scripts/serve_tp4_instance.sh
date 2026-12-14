#!/bin/bash
# 在容器内启动一个 TP4 实例。参数：端口、可见卡列表。
# 用法：./serve_tp4_instance.sh <port> <visible_devices>
#   ./serve_tp4_instance.sh 8001 0,1,2,3
#   ./serve_tp4_instance.sh 8002 4,5,6,7
#
# 注意：不要设 HCCL_IF_BASE_PORT。实测该变量会让 CANN C++ 层在初始化时
# 抛 basic_string::_S_construct null not valid 崩溃（见 docs/13）。
# 两个实例靠 ASCEND_RT_VISIBLE_DEVICES 分成独立通信域，默认端口不冲突。
set -e

PORT="${1:-8001}"
VISIBLE="${2:-0,1,2,3}"

source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null || true

export ASCEND_RT_VISIBLE_DEVICES="${VISIBLE}"
unset HCCL_IF_BASE_PORT
# 910A + Qwen3.5 上 GDN conv 融合稳定提速约 20%，见 docs/11
export VLLM_ASCEND_LEGACY_910_GDN_CONV_FUSED=1
export VLLM_ASCEND_LEGACY_910_GDN_BATCH_FAST=0
export VLLM_ASCEND_LEGACY_910_OP_SRC=/vllm-workspace/legacy_910_plugins/legacy_910_ops

# 用 heredoc 定义 JSON，避开多层 shell 的引号转义问题
SPEC_CFG='{"method":"qwen3_5_mtp","num_speculative_tokens":3}'

echo "[serve_tp4] port=${PORT} visible=${VISIBLE} spec=${SPEC_CFG}"

cd /data
exec vllm serve /data/model \
  --host 0.0.0.0 --port "${PORT}" \
  --served-model-name qwen3.8 \
  --tensor-parallel-size 4 \
  --dtype float16 \
  --quantization ascend \
  --max-model-len 32768 \
  --max-num-seqs 8 \
  --gpu-memory-utilization 0.90 \
  --trust-remote-code \
  --enforce-eager \
  --no-enable-prefix-caching \
  --enable-auto-tool-choice --tool-call-parser qwen3_xml \
  --reasoning-parser qwen3 \
  --speculative-config "${SPEC_CFG}"
