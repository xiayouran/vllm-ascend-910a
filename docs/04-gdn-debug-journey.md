# 04 · 乱码攻坚：从 logprobs 到 MTP 投机解码

> 这是本次适配最有价值的部分。服务能启动但输出乱码，通过科学的二分定位，最终发现根因是**定制镜像的 legacy 补丁为 MTP 投机解码设计，非投机模式下 GDN 状态管理空转**。

## 时间线

### 阶段 1：服务能起，但生成乱码

镜像启动成功（18/18 权重加载、`/health` 200），但生成内容是"看似中文实则乱语"。

初步验证：

| 检查 | 结果 |
|---|---|
| greedy (temperature=0) | 仍然乱码 → 排除采样器因素 |
| tokenizer 解码 | 正常（有完整中文片段）→ 排除 embedding/lm_head |
| 权重加载 | 无 missing/unexpected keys → 排除权重问题 |

**结论**：错在中间层 hidden states，即 **GDN（Gated DeltaNet）层的循环状态计算**。

Qwen3.5 架构是 `full_attention_interval=4`，即 3 层 linear_attention(GDN) + 1 层 full_attention 交替，64 层里 48 层走 GDN。910A 没有 GDN 硬件算子，全靠软件模拟。

### 阶段 2：崩溃修复（batch fast path）

早期还有 `IndexError: tuple index out of range` 崩溃：

```
_depthwise_causal_conv_decode_batch (gdn.py:2177)
x.shape[2]  # 假设 3D，但 Dense 传来 2D
```

触发路径：`_GDN_BATCH_FAST_ENABLED=1`（默认开）的批处理分支。

**修复**：`export VLLM_ASCEND_LEGACY_910_GDN_BATCH_FAST=0`

不崩了，但输出仍乱。

### 阶段 3：logprobs 诊断 —— 决定性证据

用 `/v1/completions` 的 `logprobs` 对比"正确请求"和"错误请求"：

| 请求 | top token logprob | 分布 |
|---|---|---|
| OK | **-1.02**（北京）| 尖锐，候选词合理（，-1.32 / 而 -2.99），且**每次完全相同** |
| BAD | **-5.19** | 平坦，垃圾 |

**结论**：
- 不是数值爆炸（无 NaN/Inf）。
- OK 路径是确定性干净计算，BAD 路径状态被污染。

### 阶段 4：锁定"严格交替"规律

做了多组对照实验：

| 实验 | 结果 |
|---|---|
| 连续请求（间隔 5s） | 偶/奇索引严格 OK/BAD 交替 |
| 改变 prompt 长度 | 无影响 |
| 改变 prompt 内容 | 无影响 |
| `max_tokens=1`（纯 prefill） | **也交替** → bug 在 prefill，非 decode |
| 恢复 GDN_FAST/DECODE_FAST/OM 到默认（v5） | 仍交替 → 排除 FAST/OM 开关因素 |

早期误判为"奇数 token 对、偶数 token 乱"，实际上是**连续请求交替**，不是 decode step 问题。

**规律**：有一个全局状态槽两组 buffer 交替，一组干净一组污染。

### 阶段 5：插桩确认 spec 路径空转

在 `gdn.py` 的 `legacy_gdn_forward_core` 入口插桩，打印 `DIAG_GDN_CORE`：

```
spec=False 全程
prefill: has_init=tensor([False])
decode:  has_init=None
```

关键发现：

- **`spec=False` 全程** —— 投机路径从未启用。
- 但镜像的 `gdn.py` / `attention.py` 几乎全是投机解码专用逻辑：
  - `spec_sequence_masks`
  - `_legacy_910_conv_spec_layout`（跨请求残留标记）
  - `_GDN_STEP_EPOCH`（层间交替验证）
  - `_causal_conv_spec_sequence_batched`

**推断**：补丁假设 MTP 投机解码始终开启。非投机模式下，spec 状态管理空转，module 级标记跨请求残留 → 隔次污染。

### 阶段 6：验证假设 —— 找到作者原配置

回看社区文章，作者的**成功配置明确启用了投机解码**：

```bash
--speculative-config '{"method":"qwen3_5_mtp","num_speculative_tokens":3}'
```

我们之前所有启动脚本都没加这个参数！

同时确认模型**有 MTP 权重**（`model.safetensors.index.json` 里 15 个 `mtp.*` key），方案可行。

### 阶段 7：启用 MTP —— 解决

加上投机配置后：

- ✅ 6 次请求第二个 token 全是"北京"（logprob -1.02），交替乱码消失。
- ✅ 4 个连续问题全部正确（首都=北京、1+1=2、水=H₂O、AI 定义）。
- ✅ 长文本（量子计算介绍）结构清晰、内容准确。

## 根因总结

```
定制镜像的 legacy 910 补丁 (gdn.py / attention.py)
  └─ 为 Qwen3.6-35B-A3B (MoE + W8A8 + MTP 投机解码) 设计
       └─ GDN 的 conv/ssm state 管理依赖 spec_sequence_masks
            └─ 非投机模式 (spec=False) 下状态槽位未正确失效
                 └─ 跨请求污染 → 严格 OK/BAD 交替乱码
```

**修复**：启用 MTP 投机解码，让补丁走它设计好的路径。

## 可复用的排查方法论

1. **先排除采样器**：greedy vs sampling 对比。
2. **再排除 tokenizer/embedding**：直接看 `/tokenize` 输出。
3. **用 logprobs 区分"数值爆炸" vs "语义偏移"**：
   - logits 是垃圾（平坦、低置信度）→ hidden states 错。
   - logits 合理但采样错 → sampler 问题。
4. **找规律**：严格交替 = 状态槽位问题；逐步劣化 = 递归状态传递问题。
5. **max_tokens=1 测试**：区分 prefill bug vs decode bug。
6. **回看参考配置**：作者的成功配置里每一个参数都可能是关键，不要擅自删减。

## 附：诊断脚本

本仓库 `scripts/` 里的验证脚本可复用；完整的中间诊断脚本（probe_logprobs.py / probe_compare.py / diag_*.sh 等）记录了当时的思路，见仓库 commit 历史或作者博客。
