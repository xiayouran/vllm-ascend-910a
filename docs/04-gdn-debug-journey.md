# 乱码排查过程

服务起来了，权重加载完整，health 返回 200，但生成内容是看着像中文的胡言乱语。这篇记排查过程。

## 一开始的排除

| 检查 | 结果 |
|---|---|
| greedy（temperature=0） | 还是乱，不是采样的问题 |
| /tokenize | 解码正常，有完整中文片段，不是 embedding/lm_head 的问题 |
| 权重加载 | 没有 missing/unexpected key |

所以错在中间层 hidden states，具体是 GDN（Gated DeltaNet）层的循环状态计算。Qwen3.5 是 `full_attention_interval=4`，三层 GDN 加一层 full attention 交替，64 层里 48 层走 GDN。910A 没有 GDN 硬件算子，全靠软件模拟。

## 先修崩溃

一开始还有 `IndexError: tuple index out of range`：

```
_depthwise_causal_conv_decode_batch (gdn.py:2177)
x.shape[2]  # 假设是 3D，Dense 传来的是 2D
```

是 `_GDN_BATCH_FAST_ENABLED=1`（默认开）的批处理分支触发的。设 `VLLM_ASCEND_LEGACY_910_GDN_BATCH_FAST=0` 就不崩了，但还是乱。

## logprobs 定位

用 `/v1/completions` 的 logprobs 对比正常请求和异常请求：

| 请求 | top token logprob | 分布 |
|---|---|---|
| 正常 | -1.02（北京）| 尖锐，候选合理，而且每次完全一样 |
| 异常 | -5.19 | 平坦，垃圾 |

不是数值爆炸（没有 NaN/Inf）。正常路径是确定性的干净计算，异常路径的状态被污染了。

## 找到规律

做了几组对照：

| 实验 | 结果 |
|---|---|
| 连续请求，间隔 5 秒 | 奇偶索引严格正常/乱码交替 |
| 改 prompt 长度 | 没影响 |
| 改 prompt 内容 | 没影响 |
| max_tokens=1（纯 prefill） | 也交替，说明问题在 prefill，不在 decode |
| 恢复 GDN_FAST/DECODE_FAST/OM 到默认 | 还是交替，不是这些开关的问题 |

一开始以为是"奇数 token 对、偶数 token 乱"，后来才发现是连续请求在交替，不是 decode step。规律是有个全局状态槽在两组 buffer 之间切，一组干净一组脏。

## 插桩

在 `gdn.py` 的 `legacy_gdn_forward_core` 入口加了 `DIAG_GDN_CORE` 日志，打印 spec 状态、has_init、tokens、out_sum：

```
spec=False 全程
prefill: has_init=tensor([False])
decode:  has_init=None
```

spec 全程是 False，投机路径根本没启用。但镜像里的 `gdn.py` 和 `attention.py` 几乎全是投机解码的逻辑：`spec_sequence_masks`、`_legacy_910_conv_spec_layout`、`_GDN_STEP_EPOCH`、`_causal_conv_spec_sequence_batched`。

怀疑补丁是按"MTP 投机解码一直开着"写的。非投机模式下 spec 状态管理空转，module 级的标记跨请求残留，导致隔次污染。

## 验证

翻回社区文章，作者的成功配置里明确带了：

```bash
--speculative-config '{"method":"qwen3_5_mtp","num_speculative_tokens":3}'
```

我们之前所有启动脚本都没加这个参数。再确认模型有 MTP 权重（`model.safetensors.index.json` 里 15 个 `mtp.*` key），可以试。

加上之后：

- 6 次请求第二个 token 全是"北京"（logprob -1.02），交替乱码没了。
- 连续四个问题全对：首都=北京、1+1=2、水=H₂O、AI 定义。
- 长文本（量子计算介绍）结构清楚，内容正常。

## 根因

```
定制镜像的 legacy 910 补丁
  为 Qwen3.6-35B-A3B（MoE + W8A8 + MTP 投机解码）写的
    GDN 的 conv/ssm state 管理依赖 spec_sequence_masks
      非投机模式（spec=False）下状态槽位没正确失效
        跨请求污染 → 一次正常一次乱码
```

修复就是启用 MTP 投机解码，让补丁走它预期的路径。

## 这类问题的排查顺序

1. 先分采样器：greedy 和 sampling 对比。
2. 再分 tokenizer/embedding：直接看 /tokenize 输出。
3. 用 logprobs 分"数值爆炸"和"语义偏移"：logits 平坦且置信度低说明 hidden states 错了；logits 合理但采样错说明是 sampler 问题。
4. 找规律：严格交替是状态槽位问题，逐步劣化是递归状态传递问题。
5. max_tokens=1 测一下，分得清是 prefill 还是 decode。
6. 回头看参考配置，作者每个参数都可能有意义，别随便删。
