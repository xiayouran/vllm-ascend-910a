# 910A (soc 104) 上跑 Qwen3.5/3.8 的镜像。
# 基础镜像是 seeshem 发在 ModelScope 的社区定制版，里面带了 CANN 9.2 的
# ascend910 算子库（官方 v0.34 里是空的）和 legacy_910 的 GDN/attention 补丁。
# 致谢见 docs/ACKNOWLEDGEMENTS.md。
#
# 构建前要先 docker load 那个 34GB 的定制镜像，见 scripts/build.sh。
# 这里不下载，免得 build 卡半天没动静。

ARG BASE_IMAGE=quay.io/ascend/vllm-ascend:v0.30.0rc2-910-qwen36-35b
FROM ${BASE_IMAGE}

LABEL org.opencontainers.image.title="vllm-ascend-910a" \
      org.opencontainers.image.description="Qwen3.5/3.8 on Ascend 910A (soc 104) with vllm-ascend" \
      org.opencontainers.image.source="https://github.com/xiayouran/vllm-ascend-910a"

# 910A 的环境变量，少一个都可能起不来，原因见 docs/03
ENV SOC_VERSION=ascend910a \
    HCCL_BUFFSIZE=512 \
    PYTORCH_NPU_ALLOC_CONF=expandable_segments:True \
    VLLM_USE_MODELSCOPE=False \
    TORCH_DEVICE_BACKEND_AUTOLOAD=1 \
    VLLM_ASCEND_LEGACY_910_OP_SRC=/vllm-workspace/legacy_910_plugins/legacy_910_ops \
    VLLM_ASCEND_LEGACY_910_GDN_BATCH_FAST=0 \
    LANG=C.UTF-8

# 默认值是 Qwen3.8-27B / 8 卡。换模型用 -e 或 compose 覆盖，不用改文件。
ENV MODEL_PATH=/data/model \
    SERVED_MODEL_NAME=qwen3.8 \
    TENSOR_PARALLEL_SIZE=8 \
    PIPELINE_PARALLEL_SIZE=1 \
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
    TOOL_CALL_PARSER=qwen3_xml \
    ENABLE_REASONING=1 \
    REASONING_PARSER=qwen3

WORKDIR /data

COPY scripts/entrypoint.sh /data/entrypoint.sh
COPY scripts/healthcheck.sh /data/healthcheck.sh
RUN chmod +x /data/entrypoint.sh /data/healthcheck.sh

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=180s --retries=3 \
    CMD ["/data/healthcheck.sh"]

ENTRYPOINT ["/data/entrypoint.sh"]
