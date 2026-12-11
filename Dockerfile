# ==============================================================================
# vllm-ascend-910a — Ascend 910A (soc 104) 上运行 Qwen3.5/3.8 系列模型
# ==============================================================================
# 基础镜像来自社区定制镜像（seeshem 发布在 ModelScope），已内置:
#   - CANN 9.2 的 ascend910 算子库（832 个算子，官方 v0.34 镜像里是空的）
#   - legacy_910 补丁（GDN / attention 的 910A 软件模拟实现）
# 致谢见 docs/ACKNOWLEDGEMENTS.md
#
# ⚠️ 前置条件：构建前必须先 docker load 定制镜像（见 scripts/build.sh）
#   本 Dockerfile 不会自动下载 34GB 镜像，避免构建时长时间阻塞。
#
# 构建：
#   docker build -t vllm-ascend-910a:qwen38 .
# 运行：
#   docker compose up -d    （见 docker-compose.yml）
# ==============================================================================

ARG BASE_IMAGE=quay.io/ascend/vllm-ascend:v0.30.0rc2-910-qwen36-35b
FROM ${BASE_IMAGE}

LABEL org.opencontainers.image.title="vllm-ascend-910a" \
      org.opencontainers.image.description="Qwen3.5/3.8 on Ascend 910A (soc 104) with vllm-ascend" \
      org.opencontainers.image.source="https://github.com/xiayouran/vllm-ascend-910a"

# ------------------------------------------------------------------------------
# 910A 关键环境变量（全部实测验证，缺一不可）
# ------------------------------------------------------------------------------
ENV SOC_VERSION=ascend910a \
    HCCL_BUFFSIZE=512 \
    PYTORCH_NPU_ALLOC_CONF=expandable_segments:True \
    VLLM_USE_MODELSCOPE=False \
    TORCH_DEVICE_BACKEND_AUTOLOAD=1 \
    VLLM_ASCEND_LEGACY_910_OP_SRC=/vllm-workspace/legacy_910_plugins/legacy_910_ops \
    VLLM_ASCEND_LEGACY_910_GDN_BATCH_FAST=0 \
    LANG=C.UTF-8

# ------------------------------------------------------------------------------
# 可覆盖的服务参数（默认值针对 Qwen3.8-27B / 8 卡 910A）
# 适配其他模型时，通过 -e 或 docker-compose 覆盖即可，无需改代码
# ------------------------------------------------------------------------------
ENV MODEL_PATH=/data/model \
    SERVED_MODEL_NAME=qwen3.8 \
    TENSOR_PARALLEL_SIZE=8 \
    DTYPE=float16 \
    MAX_MODEL_LEN=32768 \
    MAX_NUM_SEQS=16 \
    GPU_MEMORY_UTILIZATION=0.90 \
    HOST=0.0.0.0 \
    PORT=8000 \
    ENABLE_MTP=1 \
    MTP_METHOD=qwen3_5_mtp \
    NUM_SPECULATIVE_TOKENS=3 \
    ENABLE_TOOL_CALL=1 \
    TOOL_CALL_PARSER=qwen3_xml

WORKDIR /data

# 拷贝入口脚本（env-driver，支持适配其他模型）
COPY scripts/entrypoint.sh /data/entrypoint.sh
COPY scripts/healthcheck.sh /data/healthcheck.sh
RUN chmod +x /data/entrypoint.sh /data/healthcheck.sh

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=180s --retries=3 \
    CMD ["/data/healthcheck.sh"]

ENTRYPOINT ["/data/entrypoint.sh"]
