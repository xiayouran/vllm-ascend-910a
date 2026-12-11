# 07 · Docker 化部署（完整代码说明）

本页说明仓库里的 Dockerfile / Compose / 入口脚本如何工作，以及如何适配其他模型。

## 设计目标

1. **一次构建、开箱即用**：把调试得到的所有关键环境变量固化进镜像。
2. **模型无关**：模型路径、TP 大小、投机解码、Function Call 都通过环境变量覆盖，适配其他模型不改代码。
3. **不重复下载**：34GB 定制镜像单独 load，Dockerfile 只 `FROM`，构建秒级完成。

## 文件职责

| 文件 | 作用 |
|---|---|
| `Dockerfile` | 继承定制镜像，固化 910A 环境变量，COPY 入口/健康检查脚本，设 HEALTHCHECK |
| `docker-compose.yml` | 8 卡设备透传、driver/firmware/模型卷挂载、host 网络、健康检查 |
| `scripts/entrypoint.sh` | 容器入口：读取环境变量 → 组装 vLLM 命令 → `exec` |
| `scripts/healthcheck.sh` | 用 Python urllib 调 `/health`（不依赖 curl） |
| `scripts/build.sh` | 检查/下载/load 定制镜像 → `docker build` |
| `config/serve.env.example` | 全部可覆盖参数的配置样例 |
| `Makefile` | build / up / down / logs / health / shell 等快捷命令 |
| `client/chat.py` | 完整客户端示例（标准库，无依赖） |

## Dockerfile 详解

关键点：

```dockerfile
ARG BASE_IMAGE=quay.io/ascend/vllm-ascend:v0.30.0rc2-910-qwen36-35b
FROM ${BASE_IMAGE}
```

- 用 `ARG` 让基础镜像可替换（适配其他定制镜像时 `docker build --build-arg BASE_IMAGE=...`）。
- **不会自动下载基础镜像**——这是刻意的，34GB 下载应该由 `scripts/build.sh` 显式控制，避免构建时卡住。

固化的环境变量（缺一不可，详见 docs/03）：

```dockerfile
ENV SOC_VERSION=ascend910a \
    HCCL_BUFFSIZE=512 \
    PYTORCH_NPU_ALLOC_CONF=expandable_segments:True \
    VLLM_USE_MODELSCOPE=False \
    TORCH_DEVICE_BACKEND_AUTOLOAD=1 \
    VLLM_ASCEND_LEGACY_910_OP_SRC=/vllm-workspace/legacy_910_plugins/legacy_910_ops \
    VLLM_ASCEND_LEGACY_910_GDN_BATCH_FAST=0
```

可覆盖参数（默认 Qwen3.8-27B / 8 卡）：

```dockerfile
ENV MODEL_PATH=/data/model \
    SERVED_MODEL_NAME=qwen3.8 \
    TENSOR_PARALLEL_SIZE=8 \
    DTYPE=float16 \
    MAX_MODEL_LEN=32768 \
    ...
    ENABLE_MTP=1 \
    MTP_METHOD=qwen3_5_mtp \
    NUM_SPECULATIVE_TOKENS=3 \
    ENABLE_TOOL_CALL=1 \
    TOOL_CALL_PARSER=qwen3_xml
```

## 入口脚本如何工作

`entrypoint.sh` 用 bash 数组组装命令，避免 JSON 引号被 shell 破坏：

```bash
CMD=(
    vllm serve "${MODEL_PATH}"
    --host "${HOST}" --port "${PORT}"
    --tensor-parallel-size "${TENSOR_PARALLEL_SIZE}"
    --dtype "${DTYPE}"
    ...
)
# MTP 投机解码（910A + Qwen3.5 必须开启）
if [ "${ENABLE_MTP}" = "1" ]; then
    SPEC_CFG="{\"method\":\"${MTP_METHOD}\",\"num_speculative_tokens\":${NUM_SPECULATIVE_TOKENS}}"
    CMD+=(--speculative-config "${SPEC_CFG}")
fi
# Function Call（parser 必须是 qwen3_xml）
if [ "${ENABLE_TOOL_CALL}" = "1" ]; then
    CMD+=(--enable-auto-tool-choice --tool-call-parser "${TOOL_CALL_PARSER}")
fi
exec "${CMD[@]}"
```

`EXTRA_ARGS` 可追加任意 vLLM 参数，无需改脚本。

## 适配其他模型

| 场景 | 需要改什么 |
|---|---|
| 换模型（同为 Qwen3.5 架构）| 改 `config/serve.env` 的 `SERVED_MODEL_NAME`、`MODEL_HOST_PATH` |
| 改卡数 | 改 `TENSOR_PARALLEL_SIZE`，并调整 docker-compose 的 `devices` 列表 |
| 非 Qwen3.5 架构 | 设 `ENABLE_MTP=0`（若该架构不需要投机解码）|
| 不需要 Function Call | 设 `ENABLE_TOOL_CALL=0` |
| 其他特殊参数 | 用 `EXTRA_ARGS` 追加 |

**注意**：910A 的算子依赖（`VLLM_ASCEND_LEGACY_910_OP_SRC` 等）与模型无关，任何模型都要保留。

## 构建与运行

```bash
# 首次构建（自动下载 + load 定制镜像）
make build

# 基础镜像已存在时
make build-fast

# 启动 / 停止 / 日志
make up && make logs
make down

# 健康检查
make health

# 客户端示例
python3 client/chat.py             # 全部示例
python3 client/chat.py basic       # 单个示例
IMAGE_PATH=/path/to/img.png python3 client/chat.py mm   # 多模态
```

## 排障

- **构建时 `FROM` 拉不到镜像**：先 `bash scripts/build.sh` 确保基础镜像已 load。
- **启动后 500**：检查是否残留旧 EngineCore 进程占用 HCCL 端口 16666，用 `scripts/restart_qwen38.sh` 清理。
- **生成隔次乱码**：确认 `ENABLE_MTP=1`（见 docs/04）。
- **Function Call 报 400**：确认 `ENABLE_TOOL_CALL=1` 且 parser 是 `qwen3_xml`（见 docs/05）。
