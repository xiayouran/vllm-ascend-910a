#!/bin/bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null
export SOC_VERSION=ascend910a
export HCCL_BUFFSIZE=512
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export VLLM_USE_MODELSCOPE=False
export TORCH_DEVICE_BACKEND_AUTOLOAD=1
export VLLM_ASCEND_LEGACY_910_OP_SRC=/vllm-workspace/legacy_910_plugins/legacy_910_ops
# 仅关闭导致 IndexError 的 batch fast path
export VLLM_ASCEND_LEGACY_910_GDN_BATCH_FAST=0
MODEL=/data/model
vllm serve $MODEL \
  --host 0.0.0.0 --port 8000 \
  --tensor-parallel-size 8 \
  --dtype float16 \
  --max-model-len 32768 \
  --max-num-seqs 16 \
  --gpu-memory-utilization 0.90 \
  --trust-remote-code \
  --served-model-name qwen3.8 \
  --enforce-eager \
  --no-enable-prefix-caching \
  --enable-auto-tool-choice \
  --tool-call-parser qwen3_xml \
  --reasoning-parser qwen3 \
  --speculative-config '{"method":"qwen3_5_mtp","num_speculative_tokens":3}'
