# 为什么官方镜像不行

## 问题

Qwen3.8-27B 是 Qwen3.5 架构，linear_attention(GDN) 和 full_attention 混着来（`full_attention_interval=4`，三层 GDN 一层 full attention），需要比较新的 vLLM 才认识。

于是卡住了：

```
新模型 (Qwen3.5) → 需要新 vLLM (v0.34) → 需要新 CANN (9.3)
                 → CANN 9.3 不支持 910A，ascend910 算子库是空的

老 CANN (8.0) → 有 910A 算子库 → 但 v0.9.1 的 vLLM 不认识 Qwen3_5
```

## v0.34 上的三个补丁

先是在官方 v0.34 镜像上试，改了三处：

1. `vllm_ascend/device/hardware.py`，让 soc 104 映射成 A2：
   ```python
   if soc_version == 104:
       return AscendDeviceType.A2
   ```
2. `vllm_ascend/ops/triton/triton_utils.py`，910A 的融合核没有 cube/vector 分离，给个兜底：
   ```python
   if _NUM_AICORE <= 0 or _NUM_VECTORCORE <= 0:
       import torch_npu
       if torch_npu.npu.get_soc_version() == 104:
           _NUM_AICORE = 32
           _NUM_VECTORCORE = 32
   ```
3. dtype 从 bfloat16 改成 half，910A 没有原生 BF16，Add 算子会报 `DT_BF16 unsupported`。

启动还得删镜像里两个签名过期的包，不然 E39011 设备起不来：`cann-hybm-compat.tar.gz`（两个路径下各一份）。

## 卡死的地方

拿基础算子定位：

| 算子 | 结果 |
|---|---|
| MatMul | OK |
| LayerNorm | `No operator information library that supports operator LayerNorm`，build op model failed 500002 |

根因：CANN 9.3 镜像里 `config/ascend910/` 是空的（0 个算子），`kernel/ascend910` 目录压根不存在；`ascend910b` 则有 1264 个。GE 从设备读到 soc=104，去查 `ascend910` 库，当然找不到。

SOC_VERSION 环境变量试过 ascend910 / ascend910b / Ascend910ProB / 空，都不行——GE 只认设备真实 soc，不认环境变量。而且镜像里的 torch_npu 2.10.0.post7 是按 CANN 9.2 编译的，跟镜像内的 CANN 9.3.0.P257 对不上。

又试过把宿主机 CANN 8.0 的 910A 算子库（853 个算子，4.6GB）塞进容器。LayerNorm 能找到了，但 impl 路径不兼容：CANN 8.0 用 `impl/dynamic/`，CANN 9.3 编译器报 `ModuleNotFoundError: No module named 'impl.dynamic'`。

官方 v0.34.0rc1 验证的硬件只有 A2/A3/950DT/300I Duo/200I Pro。Qwen3.5 的 GDN 依赖 `fla-npu 26.11.0`，官方明确说只在 A2、A3、950DT 上提供。910A 没有 GDN 算子包，这是设计上就放弃的，打补丁解决不了。社区 fork（shirwy/vllm-ascend-910a）基于 v0.9.1rc1 + CANN 8.1，只验证过 Qwen3-8B/30B-A3B，不认识 Qwen3.5。

## 能用的路子

CSDN 博主 seeshem（大海里的猴儿）在 910A 上跑通了 Qwen3.6-35B-A3B 和 Qwen3.8-27B，有 AisBench 压测截图，8/8 成功，大约 30 token/s。

他的定制镜像藏在 ModelScope 仓库的 `.env/` 里。第一次列文件 `.env` 显示成 tree，要递归查才能看到那个 34GB 的 tar.gz。

镜像内的软件栈：

| 组件 | 版本 |
|---|---|
| CANN | 9.2.0 |
| Python | 3.12.13 |
| torch / torch_npu | 2.10.0 / 2.10.0.post7 |
| vllm | 0.30.0 |
| vllm-ascend | 0.30.0rc3.dev0 |

它能跑的原因：镜像里的 `ascend910` 算子库有 832 个算子（v0.34 是 0），还补过 nnal 算子。

## 三条路的结果

| 路子 | 结果 |
|---|---|
| 官方 v0.34 + 补丁 | 不通，CANN 9.3 没有 910A 算子库 |
| 社区 fork v0.9.1 | 不通，不认识 Qwen3_5 架构 |
| 社区定制 v0.30 镜像 | 能用 |
