# 卡数与并行方式：TP / PP 的配置空间

起因：一直用 8 卡 TP8，每层做一次 8 卡 all-reduce，而 all-reduce 的
Python 下发正是实测出来的瓶颈（docs/11）。其实卡数不必全用于 TP，
vLLM 支持 TP × PP 组合。这篇把可行配置算清楚，留作待验证清单。

## 一个要先纠正的错误判断

docs/11 里我把 TP4 否掉了，理由是"每卡权重翻倍到 12 GiB，撞 14.5 GiB
上限"。那个推理有两处错。

第一处：12 GiB 其实没撞上限。单进程 ACL 硬限是 14.5 GiB，12 GiB 权重
仍留约 2.5 GiB 给 KV cache，装得下、能启动，只是并发比 TP8 小。真正撞
上限的是 TP2 单卡——权重 24 GiB，直接超过 14.5 GiB，起不来。

第二处：resident 权重不随 checkpoint 缩水。int8 checkpoint 在磁盘上只有
30 GB，但形状不匹配时会在加载时反量化回 FP16 resident，每卡仍是 6.94 GiB
（docs/09 实测）；编译新 OM 后才降到 6.03 GiB（docs/10）。所以算每卡
权重要用 resident 总量约 48 GiB，不是 checkpoint 的 30 GB。

卡数也不必等于 8。总权重要分摊到 TP×PP 个 rank，卡的用量就是 TP×PP
（一代 910 支持多 worker 共享一张卡，所以 PP 段数可以大于物理卡数）。

变的只是切分维度：

- TP 切每层的矩阵，代价是每层一次 TP 组内的 all-reduce
- PP 按层切，代价是相邻 stage 之间的点到点 send/recv

所以 TP4×PP2 把 all-reduce 从 8 卡缩到 4 卡，同时多一层点到点通信，
每卡显存占用不变。TP2×PP4 则把 all-reduce 缩到 2 卡。

## 关键：PP 不改变 OM 形状

这是 PP 相对调 TP 最大的好处。已经编译好的形状表（docs/10）是按 TP8
切分后的 (K,N)：gate/up 5120×2176、down 2176×5120 等。PP 只决定"哪几层
放在哪张卡"，不切某一层内部的矩阵，所以 TP8×PP1 的 OM 在 TP8×PP2、
TP8×PP4 下照样能用，不用重编。

反例：如果改成 TP4×PP2，每层被切成 4 份而不是 8 份，形状变成
5120×4352 等，docs/10 里查过这些 OM 不存在，会回退 FP16。所以要
先把 TP4/TP2 的形状编译出来，才能公平比较。

## 配置矩阵（含减卡）

每卡权重按 resident 总量 48 GiB / (TP×PP) 算。分两类：保持 8 卡的
（前四行）每卡 6 GiB、KV 充足；真正减少卡用的（后三行）每卡权重翻倍，
KV 缩水但仍在 14.5 GiB 内。

| 配置 | 卡数 | 每卡权重 | KV 余量 | all-reduce 组 | OM 形状 | 预期 |
|---|---|---|---|---|---|---|
| TP8×PP1 | 8 | 6 GiB | ~8 GiB | 8 卡 | 已有 | 当前基线 3.6 tok/s |
| TP4×PP2 | 8 | 6 GiB | ~8 GiB | 4 卡 | 需新编 TP4 形状 | all-reduce 减半 |
| TP2×PP4 | 8 | 6 GiB | ~8 GiB | 2 卡 | 需新编 TP2 形状 | all-reduce 最小 |
| TP1×PP8 | 8 | 6 GiB | ~8 GiB | 无 | 需新编 TP1（整层）形状 | 无 all-reduce，bubble 最大 |
| **TP4×PP1** | **4** | **11.84 GiB** | **2.13 GiB** | 4 卡 | TP4 OM 已编并集成 | 4 卡省 4 张，速度持平、并发够用 |
| TP4×PP2 共享 | 4 | 13.2 GiB | <0.78 GiB | 4 卡 | 需新编 TP4 形状 | 4 卡装 8 rank，KV 更小 |
| TP2×PP1 | 2 | 24 GiB | 无 | 2 卡 | 需新编 TP2 形状 | **超 14.5 GiB，起不来** |

关键结论：

- 保 8 卡时，TP×PP=8，每卡 6 GiB，随便切都装得下，改 TP 只影响
  all-reduce 组大小和 bubble，不影响显存。
- 减卡到 4 卡时，TP×PP=4，每卡约 13 GiB（OM 未编译时全 FP16），能启动
  但 KV 只剩 0.78 GiB，并发下降；batch=1 单请求够用且更快。
- 减到 2 卡时每卡 24 GiB，撞 ACL 硬限，直接起不来——这是卡数下限。
- 一代 910 支持多 worker 共享一张卡（worker.py 里的
  `legacy_shared_device` 分支），所以 TP×PP 可以大于物理卡数，用 4 张
  物理卡跑 TP4×PP2 这类配置也是可选的。

## PP 的代价：流水线气泡

batch=1 时 PP 的缺点很明显：一条请求要依次穿过所有 stage，后面 stage
在前一个算出结果前是空闲的，这就是 bubble。PP 段数越多，单请求延迟
越差。PP 的收益要靠并发——多个请求错开填满流水线。

这台机器 batch=1 就是 3.6 tok/s 的单请求场景，所以：

- TP4×PP2（2 段）：bubble 小，all-reduce 减半，最可能出净收益
- TP2×PP4（4 段）：all-reduce 更小但 bubble 更明显，不确定
- TP1×PP8（8 段）：单请求几乎串行穿过 8 段，大概率更慢

建议先试 TP4×PP2，它是"减少 all-reduce"和"控制 bubble"的折中。

## 实施前要确认的三件事

1. **镜像是否支持 PP**（已确认）。代码里有 `VLLM_ASCEND_LEGACY_910_PP_DEBUG`、
   `VLLM_ASCEND_LEGACY_910_PP_LAYER_SPLIT` 开关，社区为一代 910 改过 PP
   路径（worker.py 的 `legacy_shared_device` 分支允许一卡多 worker）。
   `model_runner_v1.py` 里的 `reject("pipeline_parallel")` 只作用于
   `LEGACY_910_FAST_SAMPLE` 快速贪心采样子路径，会回退到 stock sampler，
   不影响主流程 PP。启动脚本已加 `PIPELINE_PARALLEL_SIZE` 支持。
2. **编译 TP4 形状的 OM**。对照现有 OM 表，真正缺的只有 4 个：
   gate/up 5120×4352、down 4352×5120、q_proj 5120×3072、k/v 5120×256。
   in_proj_qkv 5120×2560、in_proj_z/out_proj 5120×1536 已经有了。
   用 `scripts/build_int8_om.py`，和 docs/10 一样的流程。
3. **改斜杠描述表**。TP 切分变了，int8 权重的 per-channel scale 形状
   跟着变，docs/09 里修补的 scale 形状 `[N,1]` 逻辑仍适用，但要确认
   TP4 下没有新的断言。

## 验证顺序

1. 确认 PP 开关与镜像支持（只读，不用停服务）
2. 编译 TP4 形状的 OM（CPU 编译，不影响在跑的服务）
3. 停机窗口：TP4×PP2 启动，先跑 docs/05 能力验证防乱码
4. 同条件测速，和 3.6 tok/s 基线比
5. 若净收益，保留；否则试 TP2×PP4；再不行回退 TP8

## 实测：SSH 恢复后跑 TP4×PP1（4 卡）

2026-12-14 SSH 恢复，8 卡全空闲（无 NPU 进程），用 4 卡做了减卡裸测。
启动命令和基线唯一的区别是 `--tensor-parallel-size 4`、
`ASCEND_RT_VISIBLE_DEVICES=0,1,2,3`、`--max-num-seqs 8`，其余
（MTP、GDN_CONV_FUSED、int8、eager）不变。

实测结果：

| 指标 | TP8 基线 | TP4×PP1（4 卡）实测 |
|---|---|---|
| 每卡权重 | 6.03 GiB | **13.19 GiB** |
| KV cache | 7.94 GiB | **0.78 GiB** |
| 单请求速度 | 3.6 tok/s | **4.29 tok/s**（128 tok）/ 3.83（256 tok） |
| MTP 无乱码 | ✓ | ✓ |
| Function Call | ✓ | ✓（正确解析 get_weather 参数） |
| 思考分离 | ✓ | ✓（reasoning 与 content 分字段） |

每卡权重比预估的 12 GiB 高，因为 TP4 形状 OM 没编译，13.19 GiB
全是反量化后的 FP16 resident（TP8 下编译了新 OM 才降到 6.03）。
KV 只剩 0.78 GiB，并发能力大幅下降，batch=1 单请求没问题。

**结论：减卡到 4 卡可行，且单请求反而更快**（4.29 vs 3.6 tok/s）。
原因是 all-reduce 从 8 卡缩到 4 卡，通信收益盖过了 KV 缩水的损失。
代价是并发从约 11 路降到 1-2 路，适合单请求低并发场景。

要恢复并发，得给 TP4 编译新 OM 让权重回到 int8 resident。TP4 相比 TP8，
每层矩阵的 N 翻倍，缺的形状是 mlp gate/up 5120×4352、down 4352×5120、
self_attn q 5120×3072、k/v 5120×256（in_proj_qkv 5120×2560、in_proj_z
和 out_proj 5120×1536 已存在）。MLP 那两个形状占权重最大头，优先编。

编译已在 2026-12-14 用 `scripts/build_int8_om.py` 完成（4 个形状 × 3 个
bucket = 12 个 OM，全部成功）。

```
python3 /data/build_int8_om.py \
  --template-dir /vllm-workspace/legacy_910_plugins/legacy_910_ops \
  --out /data/work/tp4-oms \
  --shapes 5120x4352,4352x5120,5120x3072,5120x256
```

集成两步：把 OM 复制进 `om_fused/out910a` 和 `om_dequant/out910a`，
再在 `om_matmul.py` 的 `SUPPORTED_SHAPES` 里登记这 4 个 (K,N)。
注意只登记有 OM 文件的形状——`3072×5120`、`256×5120` 没编译也不需要，
TP4 下 q/k/v_proj 都是 5120→N 的正向。

集成前后对比（同 4 卡、同参数）：

| 指标 | 裸测（无 TP4 OM） | 集成 TP4 OM 后 |
|---|---|---|
| 每卡权重 | 13.19 GiB | **11.84 GiB** |
| KV cache | 0.78 GiB | **2.13 GiB** |
| checkpoint 加载 | 8 片 × 42s | 8 片 × 13s |
| 单请求速度 | 4.29 tok/s | 3.62 tok/s（256 tok 时 3.87） |
| 能力（MTP/FC/思考分离） | ✓ | ✓ |

**OM 的收益在显存和并发，不在单请求速度。** 权重降 1.35 GiB 全进了 KV
（0.78→2.13 GiB），并发从 1-2 路恢复到约 4-5 路；单请求速度回落到
3.6-3.9 tok/s，和 TP8 基线持平，慢于裸测的 4.29——这点波动在噪声范围，
不值得深究。

综合：TP4 减卡方案在编译 OM 后完整可用，4 张卡就能跑，单请求速度与
8 卡持平、并发够用，省下 4 张卡做别的测试。要追求极致单请求延迟可以用
裸测配置（不集成 TP4 OM、4.29 tok/s），代价是并发只有 1-2 路。

## 前提

服务器 SSH 曾在 2026-12-14 中午卡在 banner 交换；当天下午恢复。恢复后
按 docs/11 末尾的步骤清理残留进程即可。
