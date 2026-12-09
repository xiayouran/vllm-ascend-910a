# 03 · 完整部署指南（可复用）

本页给出从零到可用的完整步骤。适配其他模型时，主要替换**模型路径**和**模型名**，其余步骤通用。

## 1. 环境准备

```bash
# 宿主机（CANN 8.0.RC3 + driver 26.0.rc1）
# 确认设备可见
npu-smi info

# 把用户加入 docker 组（如未加入）
sudo usermod -aG docker $USER   # 需重新登录生效

# Miniconda 装到指定路径（不在 HOME）
# 安装到 /data1/liyanpeng/miniconda3
```

## 2. 下载定制镜像

镜像藏在 ModelScope 仓库 `.env/` 下：

```python
from modelscope import snapshot_download
snapshot_download(
    "seeshem/Qwen3.6-35B-A3B-w8a8-vllm-ascend910a",
    allow_patterns=[".env/*"],
    cache_dir="/data1/liyanpeng/ms_cache",
    max_workers=4,
)
```

下载约 34GB。加载：

```bash
docker load -i /data1/liyanpeng/ms_cache/.../.env/vllm-ascend-v0.30.rc2-910-qwen36-35b.tar.gz
docker tag <image-id> quay.io/ascend/vllm-ascend:v0.30.0rc2-910-qwen36-35b
```

> ⚠️ 若用后台脚本监控下载，注意 `pgrep -f "dl_ms.py"` 会匹配到脚本自身导致死循环——下载完成后需手动 `docker load`。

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

见 `scripts/serve_spec.sh`。完整参数：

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

### 参数说明

| 参数 | 为什么必须 |
|---|---|
| `SOC_VERSION=ascend910a` | 告诉 CANN 用 A 系列配置（虽然 GE 主要信设备真实 soc） |
| `VLLM_ASCEND_LEGACY_910_OP_SRC=...` | **关键**：镜像默认算子路径错误，缺 `aclop_matmul` 会报 `ModuleNotFoundError` |
| `VLLM_ASCEND_LEGACY_910_GDN_BATCH_FAST=0` | 避免 Dense 模型触发 `IndexError: tuple index out of range`（batch fast path 假设 3D shape） |
| `--dtype float16` | 910A 无原生 BF16，vLLM 自动把 BF16 权重 cast 为 FP16 |
| `--enforce-eager` | 镜像自动强制（first-gen 910 无 graph/ATB/Triton 支持） |
| `--no-enable-prefix-caching` | hybrid 结构 KV layout 断言，避免崩溃 |
| `--speculative-config ...` | **最关键**：MTP 投机解码，不用会隔次乱码（见 04） |
| `--tool-call-parser qwen3_xml` | Function Call 解析（不是 hermes！） |

## 5. 关于权重

- **不需要量化**：直接用已下载的 BF16 权重，`--dtype float16` 会自动转换。
- 52GB / 18 分片，NFS 冷读取较慢，首次加载约 90 秒。
- 若想用作者原方案的 W8A8 量化（需 msmodelslim），注意作者的配置是：attention o_proj 和 mtp 层不量化，视觉塔 FP16。但代价是可能触发 GDN 的 int8 路径 bug——见 04。

## 6. 重启

```bash
bash scripts/restart_qwen38.sh
```

**必须彻底清理进程**，否则 HCCL 端口 16666 占用导致新服务 500：

```bash
for p in $(ps -eo pid,stat,cmd | grep -iE "vllm serve|VLLM::EngineCore|VLLM::Worker|resource_tracker" \
  | grep -v grep | grep -v " Z " | awk "{print \$1}"); do kill -9 $p; done
```

僵尸进程（Z 状态）无害，无需处理。

## 7. 验证

```bash
curl http://localhost:8000/v1/models
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen3.8","messages":[{"role":"user","content":"中国的首都是哪里？"}],"max_tokens":32}'
```

## 适配其他模型的注意事项

1. 确认新模型架构是否为 Qwen3.5 系列（`Qwen3_5ForConditionalGeneration`）。若是纯 full-attention 模型（如 Qwen2.5），本方案大概率过于复杂——直接用官方镜像即可。
2. 模型必须有 MTP 权重（`model.safetensors.index.json` 里搜 `mtp.*`），否则投机解码配置会失败。
3. Dense 模型必须保留 `VLLM_ASCEND_LEGACY_910_GDN_BATCH_FAST=0`。
4. 若新模型不是 Qwen3 系列，Function Call 的 parser 需要换成对应格式（先看 `tokenizer_config.json` 的 chat_template）。
