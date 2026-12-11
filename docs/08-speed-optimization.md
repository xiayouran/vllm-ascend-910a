# 显存和速度优化

这篇记两件事：为什么显存只用一半，以及试过哪些加速手段、结果如何。

## 显存为什么是一半

8 卡每卡 32 GiB HBM，实际只占 15.8 GiB（48%）。脚本里 `gpu_memory_utilization=0.9` 其实已经设了，但启动日志里有一行：

```
First-generation 910 limits a single process to about 14.50 GiB of allocatable HBM
even though the card reports 32.00 GiB. gpu_memory_utilization=0.900 requested
28.80 GiB; clamping the effective budget to 14.50 GiB.
```

一代 910 的 ACL 栈限制了单进程只能用 14.5 GiB HBM，跟物理显存大小无关，也跟 utilization 参数无关。调 utilization 没用，会被强制压到 14.5 GiB。

14.5 GiB 的构成：权重 6.94 GiB + KV cache 7.03 GiB，已经满了。KV cache 能装 365,190 tokens，按 32K 上下文算支持 11.14 路并发。

## 并发瓶颈不是显存

运行时 `NPU KV cache usage` 只有 1.5%，KV cache 根本没用满。之前并发 16 超时（300s）是 decode 太慢（2-5 tok/s）导致请求排队，不是 KV cache 耗尽。

所以单纯撑大显存不会让单个请求变快，对总吞吐的提升也有限。

## 试过的两个方案

### 混合内存（HBM + 设备 DDR）

镜像里有这套机制，把权重溢出到设备 DDR，单进程预算从 14.5 提到 27.5 GiB：

```bash
export LD_PRELOAD=/vllm-workspace/legacy_910_plugins/legacy_910_runtime/mixed_alloc/libnpu_acl_mixed_alloc.so
export VLLM_ASCEND_LEGACY_910_MIXED_ALLOC=1
export VLLM_ASCEND_LEGACY_910_MIXED_MEMORY_LIMIT_GIB=27.5
export VLLM_ASCEND_LEGACY_910_MIXED_POST_LOAD_HBM_LIMIT_GIB=14.0
```

`LD_PRELOAD` 必须在 Python 启动前设置，且 `LD_LIBRARY_PATH` 要先包含 driver/lib64。启动日志出现 `mixed HBM+DDR allocator is active (budget 27.50 GiB)` 才算生效。

实测结果：

- 显存占用 48% → 77%（15.8 → 25.2 GiB）
- **KV cache 反而缩水**：7.03 → 4.28 GiB（2 GiB non-torch 预留 + DDR 溢出开销），并发从 11.14x 降到 6.76x
- 速度没提升，输出正确性复测通过（有一次偶发串话，复测未重现）

结论：这套机制解决的是"装下更大的模型"，对 27B 模型是负收益。已回退。

### ACL Graph（图模式）

社区在 910B3 + vllm-ascend 0.30 上实测，把 decode 的碎算子下发录成整图重放，吞吐能从 10 tok/s 提到 100 tok/s。配置是去掉 `--enforce-eager`，加：

```bash
--compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}'
```

在这台 910A 上的实测：

- 启动日志明确写着 `npugraph_ex is not supported by the current hardware profile. Disabling it.` —— 一代 910 不支持图编译优化层
- 没有出现 `Graph capturing finished` 或 `ACL graph replay is active` 日志
- 速度 2.12 tok/s，和基线 2.2 tok/s 没有区别
- 输出出现状态污染（回答里串入思考文本）

结论：一代 910 的 legacy 补丁 + GDN + MTP 组合下，图模式静默回退到 eager，还引入了状态污染。已回退。

## 还值得试的方向

按可能收益排序：

1. **W8A8 量化——已试，收益有限**。llm-compressor 导出的 W8A8 int8 权重跑通了，同条件实测 3.3 tok/s，对比 BF16 的 2.2 tok/s 只有约 1.5 倍，不是社区文章那个数量级。原因是 910A 的 native int8 Cube 只支持固定形状表（k ∈ {1024, 2048, 4096}），这个模型的 5120/17408 维度大多落到表外，加载时被反量化回 FP16，常驻 HBM 的权重和 BF16 一样是每卡 6.94 GiB。详见 docs/09。社区那个 30 tok/s 是 A2/A3 上 graph + int8 OM 全命中的结果，不能直接套到一代 910。
2. **KV cache int8**：`--kv-cache-dtype int8`。这个定制镜像打了 `patch_kv_cache_dtype.py`，明确支持 int8/mxfp8。能把 KV cache 容量翻倍（并发能力翻倍），prefill 精度影响小。但注意 910A 单进程 14.5 GiB 硬限仍在，收益受限于 KV cache 从 7 GiB 翻倍到 14 GiB 的空间。
3. **降低 max_model_len**：如果业务用不到 32K，设成 8192 能省 KV cache 开销，但对 decode 速度帮助不大。
4. **--block-size 128**：长文本场景下吞吐更高，当前默认可能不是最优。

不建议在 910A 上试：图模式（已验证无效且有害）、混合内存（对 27B 负收益）、增大 gpu-memory-utilization（被硬件 clamp）。

## 现状

服务跑在 `/data/serve_spec.sh` 的稳定配置上：MTP 投机解码 + reasoning-parser + FP16，2.1-2.3 tok/s，建议并发 4-8。这是这台机器当前能稳定跑出的最好结果。
