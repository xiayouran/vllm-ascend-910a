# INT8 权重适配

Qwen3.8-27B 原权重是 BF16，52GB，8 卡 each 32GB 的 910A 上跑下来大约 2.1 tok/s。换成 llm-compressor 导出的 W8A8 int8 权重后，权重文件 30GB，理论上能走 910A 的 int8 Cube 单元。这份记录说明怎么把这类权重跑起来，以及中间踩的几个坑。

## 权重格式

INT8 版本的 config.json 是这样的：

```json
{
  "architectures": ["Qwen3_5ForConditionalGeneration"],
  "model_type": "qwen3_5",
  "dtype": "bfloat16",
  "quantization_config": {
    "quant_method": "compressed-tensors",
    "format": "int-quantized",
    "version": "0.18.0",
    "config_groups": {
      "group_0": {
        "weights":    {"num_bits": 8, "strategy": "channel", "symmetric": true},
        "input_activations": {"num_bits": 8, "strategy": "token", "dynamic": true}
      }
    },
    "ignore": ["model.visual.*", "...linear_attn*", "lm_head", "re:mtp\\..*"]
  }
}
```

权重是标准的 `weight` (I8) 加 `weight_scale` (BF16)，一共 400 组：

| 层 | 数量 |
|---|---|
| linear_attn.in_proj_qkv / in_proj_z / out_proj | 各 48 |
| mlp.gate_proj / up_proj / down_proj | 各 64 |
| self_attn.q_proj / k_proj / v_proj / o_proj | 各 16 |

视觉塔、GDN 的门控参数（A_log、dt_bias、conv1d）、lm_head 和 MTP 都保持 BF16。

## 为什么不能直接用 --quantization compressed-tensors

910A 的平台层在 `vllm_ascend/platform.py` 里做了分支：一代 910 只注册 `ascend` 这个量化方法（`AscendLegacy910Config`），跳过标准的 `compressed-tensors`。原因是 910A 没有 A2/A3 的 aclnn quant-matmul 算子，标准实现跑不了。

`ascend` 这套是为 ModelSlim checkpoint 写的，读的是 ModelSlim 扁平描述表 `quant_model_description.json`，格式是：

```json
{
  "model.language_model.layers.0.mlp.down_proj.weight": "W8A8",
  ...
}
```

`AscendLegacy910Config.get_quant_type()` 按层名查这张表，命中就走 int8 Cube OM，没命中就用 FP16 的原生 linear。所以第一步是把描述表生成出来。`scripts/prepare_int8.py` 干这个，扫描 safetensors 头部，把所有 I8 的 weight 登记为 W8A8。

## 三个坑

### 1. quantization method 校验冲突

config.json 里写着 `quant_method: compressed-tensors`，命令行传 `--quantization ascend`，vLLM 的 `_verify_quantization()` 会直接报错：

```
Quantization method specified in the model config (compressed-tensors)
does not match the quantization method specified in the `quantization`
argument (ascend).
```

`prepare_int8.py` 会把 `quantization_config` 从 config.json 里移除，原内容备份成 `config.json.orig`。这样 vLLM 不会再自己推断量化方法，`--quantization ascend` 才能生效，随后 `maybe_update_config()` 会去读描述表。

### 2. weight_scale 形状不匹配

checkpoint 的 scale 是 `[N, 1]`，910A legacy 代码在 `has_weight_offset=False` 分支注册的是 `[N]`。加载时 vLLM 的张量加载器直接断言：

```
File "vllm/model_executor/layers/linear.py", line 861, in weight_loader
    assert param_data.shape == loaded_weight.shape
AssertionError
```

改成 `[N, 1]` 就好，后面的 `process_weights_after_loading()` 本来就有 `reshape(-1)`，不受影响。`scripts/patch_910_quant_scale.py` 在容器里改 site-packages 里的那一行，会留 `.orig-int8` 备份。

### 3. 一张卡只能跑一个 vLLM 进程

910A 的 ACL 上下文是独占的。第二个容器启动时报：

```
aclInit, error code is 507899
Resource_Busy(EL0005): The resources are busy.
```

C++ 层拿到 NULL 字符串，外面看到的是 `std::logic_error: basic_string::_S_construct null not valid`，很有迷惑性。想测 INT8 就得先停掉 BF16 服务，两个不能并存。

## 完整步骤

```bash
# 1. 生成描述表、移除 config 里的量化声明（宿主机执行）
python3 scripts/prepare_int8.py \
  /mnt/storage/liyanpeng/huggingface/orcarouter/Qwen3.8-27B-Uncensored-INT8

# 2. 把 scale 形状补丁打进容器
docker cp scripts/patch_910_quant_scale.py qwen38-910a:/data/
docker exec qwen38-910a python3 /data/patch_910_quant_scale.py

# 3. 换挂载，重建容器（先停掉现有 vLLM）
docker exec qwen38-910a bash -lc \
  'pkill -9 -f "vllm serve|VLLM::EngineCore|VLLM::Worker"; true'
docker rm -f qwen38-910a

docker run -d --name qwen38-910a \
  --entrypoint /usr/local/bin/entrypoint.sh \
  --env-file /path/to/orig.env \
  --device /dev/davinci0 ... --device /dev/davinci7 \
  --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc \
  -v /usr/local/Ascend/driver/lib64:/usr/local/Ascend/driver/lib64 \
  -v /usr/local/Ascend/driver/version.info:/usr/local/Ascend/driver/version.info \
  -v /etc/ascend_install.info:/etc/ascend_install.info \
  -v /mnt/storage/liyanpeng/huggingface/orcarouter/Qwen3.8-27B-Uncensored-INT8:/data/model:ro \
  -v /data1/liyanpeng/work:/data/work \
  --shm-size 32g \
  vllm-ascend-910a:qwen38-int8-base bash -c 'sleep infinity'

# 4. 启动服务，关键多了 --quantization ascend
vllm serve /data/model \
  --quantization ascend \
  --dtype float16 \
  --tensor-parallel-size 8 \
  --enforce-eager \
  --no-enable-prefix-caching \
  --max-model-len 32768 \
  --gpu-memory-utilization 0.90 \
  --speculative-config '{"method":"qwen3_5_mtp","num_speculative_tokens":3}' \
  --enable-auto-tool-choice --tool-call-parser qwen3_xml \
  --reasoning-parser qwen3
```

`--quantization` 也可以走 `entrypoint.sh` 的 `QUANTIZATION` 环境变量，见 `config/serve.env.example`。

注意环境变量要完整继承原容器。少传 ATB/CANN 那批变量，CANN 初始化会挂。最省事的办法是：

```bash
docker inspect qwen38-910a --format '{{range .Config.Env}}{{println .}}{{end}}' > orig.env
```

然后 `docker run --env-file orig.env`。

## 加载日志里应该看到什么

启动后日志里会有这些标志：

```
quantization=ascend
LEGACY_910_GDN_PATCH_INSTALLED
Loading safetensors checkpoint shards ...
```

权重加载完以后，如果 int8 OM 命中，会有 `using native int8 Cube OMs`。如果看到大量 `no int8 OM for N=..., K=..., falling back to fp16`，说明形状不在 OM 表里，那部分层退回 FP16 计算，加速效果会打折。结果如何看 docs/06 里的测速方法。

## 实测结果

在同一台 910A、同一组参数（8 卡、MTP 3 token、max-model-len 32768、eager）下对比：

| 权重 | 权重文件 | 单请求生成速度 |
|---|---|---|
| BF16 | 52 GB | 约 2.1–2.3 tok/s |
| W8A8 int8 | 30 GB | 约 4.0–4.6 tok/s |

接近翻倍，说明大部分线性层确实走了 int8 Cube，没有大面积回退到 FP16。HBM 占用和 BF16 差不多（每卡约 14.5G/32G），省下来的是权重体积和算力开销，不是显存。

能力验证和 BF16 一致：普通问答、思考分离（`reasoning` 字段）、Function Call（`qwen3_xml`，`finish_reason=tool_calls`）、多模态图片输入都正常。MTP 仍然必须开着，关掉照样会隔次乱码，这条对 int8 权重一样成立。

## 回退到 BF16

原始 config.json 备份在 `config.json.orig`，描述文件可以留着不影响 BF16。要做的是：

1. 把 `config.json.orig` 内容还原到 `config.json`；
2. 容器挂载换回 `Qwen3.8-27B-Uncensored`；
3. 启动参数去掉 `--quantization ascend`。

镜像 `vllm-ascend-910a:qwen38-int8-base` 是在 BF16 服务调通后 commit 的，保留了 GDN 补丁和编译好的 OM 文件，BF16 和 INT8 都能用。
