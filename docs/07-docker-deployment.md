# Docker 代码说明

这篇讲仓库里的 Dockerfile、Compose、入口脚本怎么配合，以及换模型时要动哪里。

## 几个设计取舍

- 调试出来的环境变量都写死在镜像里了，构建完就能用。
- 模型路径、卡数、投机解码、Function Call、思考分离都走环境变量，换模型不用改代码。
- 34GB 的定制镜像单独 load，Dockerfile 只 `FROM`，不重复下载，构建很快。

## 各文件干什么

| 文件 | 作用 |
|---|---|
| `Dockerfile` | 继承定制镜像，写死 910A 的环境变量，COPY 入口和健康检查脚本 |
| `docker-compose.yml` | 挂 8 张卡、驱动、模型，host 网络，健康检查 |
| `scripts/entrypoint.sh` | 读环境变量，拼出 vLLM 命令，然后 exec |
| `scripts/healthcheck.sh` | 用 Python urllib 调 `/health`，不依赖 curl |
| `scripts/build.sh` | 检查/下载/load 定制镜像，再 docker build |
| `config/serve.env.example` | 可覆盖参数的配置样例 |
| `Makefile` | build/up/down/logs/health/shell 几个快捷命令 |
| `client/chat.py` | 客户端示例，只用标准库 |

## Dockerfile

```dockerfile
ARG BASE_IMAGE=quay.io/ascend/vllm-ascend:v0.30.0rc2-910-qwen36-35b
FROM ${BASE_IMAGE}
```

用 ARG 是为了能换基础镜像（`docker build --build-arg BASE_IMAGE=...`）。不自动下载是故意的：34GB 的下载交给 `scripts/build.sh` 显式做，不然构建时卡在那里不知道进度。

写死的环境变量（详见 docs/03）：

```dockerfile
ENV SOC_VERSION=ascend910a \
    HCCL_BUFFSIZE=512 \
    PYTORCH_NPU_ALLOC_CONF=expandable_segments:True \
    VLLM_USE_MODELSCOPE=False \
    TORCH_DEVICE_BACKEND_AUTOLOAD=1 \
    VLLM_ASCEND_LEGACY_910_OP_SRC=/vllm-workspace/legacy_910_plugins/legacy_910_ops \
    VLLM_ASCEND_LEGACY_910_GDN_BATCH_FAST=0
```

可覆盖的参数，默认是 Qwen3.8-27B / 8 卡：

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
    TOOL_CALL_PARSER=qwen3_xml \
    ENABLE_REASONING=1 \
    REASONING_PARSER=qwen3
```

## 入口脚本

`entrypoint.sh` 用 bash 数组拼命令，避免 JSON 里的引号被 shell 吃掉：

```bash
CMD=(
    vllm serve "${MODEL_PATH}"
    --host "${HOST}" --port "${PORT}"
    --tensor-parallel-size "${TENSOR_PARALLEL_SIZE}"
    --dtype "${DTYPE}"
    ...
)
if [ "${ENABLE_MTP}" = "1" ]; then
    SPEC_CFG="{\"method\":\"${MTP_METHOD}\",\"num_speculative_tokens\":${NUM_SPECULATIVE_TOKENS}}"
    CMD+=(--speculative-config "${SPEC_CFG}")
fi
if [ "${ENABLE_TOOL_CALL}" = "1" ]; then
    CMD+=(--enable-auto-tool-choice --tool-call-parser "${TOOL_CALL_PARSER}")
fi
if [ "${ENABLE_REASONING}" = "1" ]; then
    CMD+=(--reasoning-parser "${REASONING_PARSER}")
fi
exec "${CMD[@]}"
```

还有 `EXTRA_ARGS`，可以追加任何 vLLM 参数，不用改脚本。

## 换模型

| 情况 | 改哪里 |
|---|---|
| 换模型，还是 Qwen3.5 架构 | `config/serve.env` 里的 `SERVED_MODEL_NAME`、`MODEL_HOST_PATH` |
| 改卡数 | `TENSOR_PARALLEL_SIZE`，同时改 docker-compose 的 `devices` |
| 不是 Qwen3.5 架构 | `ENABLE_MTP=0`（前提是不需要投机解码）|
| 不用 Function Call | `ENABLE_TOOL_CALL=0` |
| 不想拆思考内容 | `ENABLE_REASONING=0` |
| 别的特殊参数 | 塞进 `EXTRA_ARGS` |

910A 的算子依赖（`VLLM_ASCEND_LEGACY_910_OP_SRC` 那几个）跟模型无关，什么模型都得留着。

## 构建和运行

```bash
make build          # 首次，会自动下载并 load 定制镜像
make build-fast     # 基础镜像已存在
make up && make logs
make down
make health

python3 client/chat.py        # 全部示例
python3 client/chat.py basic  # 单个
IMAGE_PATH=/path/to/img.png python3 client/chat.py mm   # 多模态
```

## 出问题看这里

- FROM 拉不到镜像：先跑 `bash scripts/build.sh`，确认基础镜像已经 load。
- 启动后 500：大概率是旧的 EngineCore 还占着 HCCL 端口 16666，用 `scripts/restart_qwen38.sh` 清一下。
- 隔次乱码：`ENABLE_MTP` 是不是 1，见 docs/04。
- Function Call 报 400：`ENABLE_TOOL_CALL` 是不是 1，parser 是不是 `qwen3_xml`，见 docs/05。
