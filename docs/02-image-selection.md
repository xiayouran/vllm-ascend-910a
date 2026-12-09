# 02 · 路线抉择：为什么官方 v0.34 走不通

## 背景

需求是部署 Qwen3.8-27B（Qwen3.5 架构）。该架构是 **linear_attention(GDN) + full_attention 混合**（`full_attention_interval=4`，即 3 层 GDN + 1 层 full attention），需要新版本 vLLM 支持。

这形成一个**版本死结**：

```
新模型 (Qwen3.5)  →  需要新 vLLM (v0.34)
                  →  需要新 CANN (9.3)
                  →  CANN 9.3 不支持 910A (ascend910 算子库为空)

旧 CANN (8.0)      →  有 910A 算子库
                  →  但 v0.9.1 vLLM 不认识 Qwen3_5 架构
```

## v0.34 路线的三次补丁与最终失败

我们尝试在官方 v0.34 镜像上适配，做了 3 个补丁：

1. **`vllm_ascend/device/hardware.py`**：让 soc 104 映射到 A2 类型
   ```python
   if soc_version == 104:
       return AscendDeviceType.A2
   ```

2. **`vllm_ascend/ops/triton/triton_utils.py`**：910A 融合核没有 cube/vector 分离，兜底数值
   ```python
   if _NUM_AICORE <= 0 or _NUM_VECTORCORE <= 0:
       import torch_npu
       if torch_npu.npu.get_soc_version() == 104:
           _NUM_AICORE = 32
           _NUM_VECTORCORE = 32
   ```

3. **dtype**：从 `bfloat16` 改成 `half`（910A 无原生 BF16，Add 算子报 `DT_BF16 unsupported`）

启动时还需删除镜像内两个签名过期的包（否则 E39011 设备起不来）：
- `cann-hybm-compat.tar.gz`（两个路径下各一份）

### 最终障碍（无法绕过）

用基础算子定位：

| 算子 | 结果 |
|---|---|
| MatMul | OK |
| LayerNorm | **FAIL** — `No operator information library that supports operator LayerNorm` → build op model failed 500002 |

**精确根因**：

- CANN 9.3 镜像里 `config/ascend910/` 算子库是**空的（0 个算子）**，`kernel/ascend910` 目录不存在。
- 对比 `ascend910b` 有 1264 个算子。
- GE 从设备读到真实 soc=104，查 `ascend910` 库，必然找不到算子。
- **SOC_VERSION 环境变量无效**：试过 `ascend910` / `ascend910b` / `Ascend910ProB` / 空，全部失败——GE 不信环境变量，只信设备真实 soc。
- 镜像内 `torch_npu 2.10.0.post7` 是为 CANN 9.2 编译的，与镜像内 CANN 9.3.0.P257 版本错配。

**尝试注入旧算子库**：把宿主机 CANN 8.0 的 910A 算子库（853 个算子，4.6GB）注入容器。LayerNorm 能找到了，但 impl 路径不兼容——CANN 8.0 用 `impl/dynamic/`，CANN 9.3 编译器报 `ModuleNotFoundError: No module named 'impl.dynamic'`。

### 官方文档铁证

- vllm-ascend v0.34.0rc1 验证硬件仅 A2/A3/950DT/300I Duo/200I Pro。
- Qwen3.5 的 GDN 依赖 `fla-npu 26.11.0`，官方明确"在 A2、A3 和 Ascend 950DT 上提供"。
- **910A 完全没有 GDN 算子包，这是设计层面的放弃，不是补丁能解决的。**

社区 fork（shirwy/vllm-ascend-910a）基于 v0.9.1rc1 + CANN 8.1，只验证过 Qwen3-8B/30B-A3B，不支持 Qwen3.5 架构。

## 可行路线：社区定制镜像

CSDN 博主 seeshem（大海里的猴儿）已在 910A 上跑通 Qwen3.6-35B-A3B **和 Qwen3.8-27B**（文章彩蛋，有 AisBench 压测截图：8/8 成功，~30 token/s）。

**关键发现**：定制镜像藏在 ModelScope 仓库 `.env/` 目录里，第一次查文件时 `.env` 显示为 tree 目录，要递归查才能看到里面的 34GB 镜像包。

软件栈：

| 组件 | 版本 |
|---|---|
| CANN | 9.2.0 |
| Python | 3.12.13 |
| torch / torch_npu | 2.10.0 / 2.10.0.post7 |
| vllm | 0.30.0 |
| vllm-ascend | 0.30.0rc3.dev0 |

**为什么它能跑**：镜像内的 `ascend910` 算子库有 **832 个算子**（v0.34 是 0），并且补过 nnal 算子。这是 910A 能跑 GDN 的根本。

## 结论

| 路线 | 结果 |
|---|---|
| 官方 v0.34 + 补丁 | ❌ CANN 9.3 无 910A 算子库，死结 |
| 社区 fork v0.9.1 | ❌ 不认识 Qwen3_5 架构 |
| **社区定制 v0.30 镜像** | ✅ 唯一可行路线 |
