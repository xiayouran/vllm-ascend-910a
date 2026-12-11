# 部署步骤

从零到能用的完整过程。换模型时主要改模型路径和模型名，其他步骤一样。

## 1. 环境

宿主机是 CANN 8.0.RC3 + driver 26.0.rc1。先确认设备可见：

```bash
npu-smi info
```

用户不在 docker 组的话加上，重新登录生效：

```bash
sudo usermod -aG docker $USER
```

Miniconda 装在 `/data1/liyanpeng/miniconda3`，没放 HOME。

## 2. 下载定制镜像

镜像在 ModelScope 仓库的 `.env/` 下：

```python
from modelscope import snapshot_download
snapshot_download(
    "seeshem/Qwen3.6-35B-A3B-w8a8-vllm-ascend910a",
    allow_patterns=[".env/*"],
    cache_dir="/data1/liyanpeng/ms_cache",
    max_workers=4,
)
```

大约 34GB。加载：

```bash
docker load -i /data1/liyanpeng/ms_cache/.../.env/vllm-ascend-v0.30.rc2-910-qwen36-35b.tar.gz
docker tag <image-id> quay.io/ascend/vllm-ascend:v0.30.0rc2-910-qwen36-35b
```

用后台脚本监控下载的话注意，`pgrep -f "dl_ms.py"` 会匹配到脚本自己，导致死循环。下载完手动 docker load 就行。

## 3. 启动容器

```bash
docker run -itd --name qwen38-910a \
  --device /dev/davinci0 --device /dev/davinci1 \
  --device /dev/davinci2 --device /dev/davinci3 \
  --device /dev/davinci4 --device /dev/davinci5 \
  --device /dev/davinci6 --device /dev/davinci7 \
  --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
  -v /usr/local/Ascend/firmware:/usr/local/Ascend/firmware \
  -v /mnt/storage/liyanpeng/huggingface/orcarouter/Qwen3.8-27B-Uncensored:/data/model:ro \
  -v /data1/liyanpeng/work:/data/work \
  -e SOC_VERSION=ascend910a \
  --network host --shm-size=64g \
  quay.io/ascend/vllm-ascend:v0.30.0rc2-910-qwen36-35b \
  bash
```

## 4. 启动服务

脚本在 `scripts/serve_spec.sh`，内容如下：

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null
export SOC_VERSION=ascend910a
export HCCL_BUFFSIZE=512
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export VLLM_USE_MODELSCOPE=False
export TORCH_DEVICE_BACKEND_AUTOLOAD=1
export VLLM_ASCEND_LEGACY_910_OP_SRC=/vllm-workspace/legacy_910_plugins/legacy_910_ops
export VLLM_ASCEND_LEGACY_910_GDN_BATCH_FAST=0

vllm serve /data/model \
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
  --speculative-config '{"method":"qwen3_5_mtp","num_speculative_tokens":3}'
```

每个参数的作用：

| 参数 | 作用 |
|---|---|
| `SOC_VERSION=ascend910a` | 让 CANN 用 A 系列配置（GE 主要看设备真实 soc）|
| `VLLM_ASCEND_LEGACY_910_OP_SRC` | 镜像默认算子路径是错的，不设会报 `No module named 'aclop_matmul'` |
| `VLLM_ASCEND_LEGACY_910_GDN_BATCH_FAST=0` | 关掉 batch fast path，Dense 模型会在那里触发 `IndexError: tuple index out of range` |
| `--dtype float16` | 910A 没有原生 BF16，vLLM 会把 BF16 权重转成 FP16 |
| `--enforce-eager` | 镜像会强制，一代 910 不支持 graph/ATB/Triton |
| `--no-enable-prefix-caching` | 混合结构的 KV layout 有断言，不开 |
| `--speculative-config` | MTP 投机解码，不加会隔次乱码，见 04 |
| `--tool-call-parser qwen3_xml` | Function Call 解析，不是 hermes |

## 5. 权重

不用量化，直接拿下好的 BF16 权重，`--dtype float16` 会转换。52GB、18 分片，NFS 冷读比较慢，首次加载大约 90 秒。

作者原方案是 W8A8 量化（msmodelslim）：attention o_proj 和 mtp 层不量化，视觉塔 FP16。想复现的话可以这样配，但可能触发 GDN 的 int8 路径 bug，见 04。

## 6. 重启

```bash
bash scripts/restart_qwen38.sh
```

进程要杀干净，否则 HCCL 端口 16666 被占，新服务返回 500：

```bash
for p in $(ps -eo pid,stat,cmd | grep -iE "vllm serve|VLLM::EngineCore|VLLM::Worker|resource_tracker" \
  | grep -v grep | grep -v " Z " | awk "{print \$1}"); do kill -9 $p; done
```

Z 状态的僵尸进程不用管。

## 7. 验证

```bash
curl http://localhost:8000/v1/models
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen3.8","messages":[{"role":"user","content":"中国的首都是哪里？"}],"max_tokens":32}'
```

## 换模型的注意点

1. 先看架构是不是 Qwen3.5 系列（`Qwen3_5ForConditionalGeneration`）。纯 full-attention 的模型（比如 Qwen2.5）用不上这套，官方镜像就行。
2. 模型要有 MTP 权重，在 `model.safetensors.index.json` 里搜 `mtp.*`，没有的话投机解码配置会失败。
3. Dense 模型保留 `VLLM_ASCEND_LEGACY_910_GDN_BATCH_FAST=0`。
4. 非 Qwen3 系列的 Function Call parser 要换，先看 `tokenizer_config.json` 里的 chat_template 是什么格式。
