# 图模式与通信：一代 910 上能拿到什么

2026-12-14 把镜像里 vllm-ascend / `_910_legacy` 的代码和社区留下的探针
通读了一遍，专门看图模式和通信。这篇只列**在这套软件栈里真实存在、
代码支持、有可能拿到**的方向，不列 A2/A3 才有、或者要改 CANN 二进制的。

先给结论。一代 910 的瓶颈测得很清楚（社区 profiling，见
`allreduce_skew_stable_20261026.csv`）：一个约 174 ms 的 step 里有 131 ms
耗在 all-reduce 的 Python 下发上，而真正的 HCCL 传输只有几微秒。
所以**通信方向的优先级高于图模式**——先把 Python 下发开销去掉，比
把算子录成图更直接。

## 已确认是死路的（别再试）

- **NPUGraph / ACL Graph capture**：实测 `torch.npu.NPUGraph()` 捕获直接
  `CAPTURE_FAIL`（`NPUGraph.cpp:216` 的 capture-status 断言）。代码里
  `support_static_graph_mode()` 对一代 910 明确返回 `False`。这跟 config
  怎么写无关，是驱动层不支持。docs/08 里那次 `--enforce-eager` 关掉后
  静默回退，根源就在这。
- **npugraph_ex**：同上，`enable_npugraph_ex` 被强制置 False。

## 通信方向（优先级高）

这批开关都是社区为一代 910 写的，默认关闭，用环境变量开启。代码都在
`_910_legacy/` 里，不需要重编译。

### 1. TORCHAIR_GRAPH_ALLREDUCE —— 最值得先试

```bash
export VLLM_ASCEND_LEGACY_910_TORCHAIR=1
export VLLM_ASCEND_LEGACY_910_TORCHAIR_GRAPH_ALLREDUCE=1
```

原理（`torchair_meta.py` 注释写得很直白）：把 `GroupCoordinator.all_reduce`
换成 functional collective，torchair 的 c10d converter 会把它编成 GE 图
里的 `HcomAllReduce` 节点，和层计算在同一张图里。这样 8 个 TP worker
不会各自在 Python 边界下发 HCCL，消除了那 131 ms 的调度开销。

代价：必须同时开 torchair GE 图编译（下一节），等于把整个模型走 GE 图。
风险是 GE 编译期的显存临时拷贝——见下面的 LAYERWISE。

### 2. DIRECT_HCCL —— 不编译图也能试的轻量方案

```bash
export VLLM_ASCEND_LEGACY_910_DIRECT_HCCL=1
export VLLM_ASCEND_LEGACY_910_DIRECT_HCCL_BYTES=...   # 阈值
```

`_910_legacy/direct_hccl.py` 提供 `maybe_direct_hccl_all_reduce`，绕过
vLLM 的 GroupCoordinator 直接调 HCCL。开启后 all-reduce 仍是一个显式的
Python 边界（用 `torch._dynamo.disable` 打断图），但省掉了 vLLM 分布式层
的封装开销。**这个不需要 torchair，改动最小**，适合作为第一步单独试。
有 `TRACE` 开关可以看到每次调用的实际耗时。

### 3. IPC_ALLREDUCE —— 社区专门为一代 910 做的绕过方案

```bash
export VLLM_ASCEND_LEGACY_910_IPC_ALLREDUCE=1
export VLLM_ASCEND_LEGACY_910_IPC_ALLREDUCE_BYTES=...
```

`_910_legacy/ipc_allreduce.py`（25 KB）+ `legacy_910_runtime/` 下四个
prototype。思路是用 `aclrtIpcMemGetExportKey/ImportByKey` 在卡间直接共享
设备内存，收发两端用 IPC 句柄读写，绕开 HCCL 的 Python 调用链。社区留了
`prototype_ipc_allreduce*.py` 四个版本（基础、barrier、shm、torchbuf），
说明这条路他们花了不少功夫调。功能等价性有 `IPC_ALLREDUCE_CHECK` 开关。

复杂度最高，但如果 DIRECT_HCCL 不够，这是下一档。

### 4. 减 TP 规模 / 换并行方式

社区文档里 Qwen3-32B 提到 **PP4 去掉每 token 的 all-reduce**（每个卡放
16 层完整 decoder layer），把 PP 当作通信瓶颈的结构性解法。代价是 PP
本身有流水线气泡，且单进程 14.5 GiB 硬限下每卡要装下 16 层权重——27B
模型可能装不下，得配合 `PP_LAYER_SPLIT` 调。

另外 `--tensor-parallel-size 4` 把 all-reduce 的参与方减半，通信开销
近似线性下降，但每卡权重翻倍（6 GB → 12 GB），会撞 14.5 GiB 上限。
INT8 权重省到 6.03 GiB 后，这个方案现在**可能有余地**了。

## 图模式方向

### 5. TORCHAIR / GE 图 —— 一代 910 唯一可行的图路径

```bash
export VLLM_ASCEND_LEGACY_910_TORCHAIR=1
# 必须配合去掉 --enforce-eager
```

这条路和 NPUGraph 完全不同：不靠设备侧 graph capture，而是把 eager 的
FX 图用 torchair lower 成 GE 可执行文件。代码注释明确写了
"First-generation 910 cannot capture ACL/NPUGraph, but torchair can still
lower the eager FX graph to a GE executable"。

基础设施已确认可用：

- `_910_legacy/torchair_backend.py` 有完整实现（layerwise、fullgraph、
  graph_sync、input_guard 等一堆开关）
- `torch_npu/dynamo/torchair` 里 `get_npu_backend` / `CompilerConfig`
  都能正常调用
- `compilation/compiler_interface.py` 有 torchair fallback 入口

前置条件：`compilation_config.mode` 要设成 `STOCK_TORCH_COMPILE`，代码里
`platform.py` 只在 `legacy_torchair` 为真且 mode 是这个值时才保留编译路径。
具体怎么让 vLLM 选这个 mode，需要试 `--compilation-config` 的参数组合。

显存坑：`LAYERWISE=1` + `LAYER_GROUP=N` 是专门为一代 910 设计的——注释说
GE 编译整个 stage 时会临时复制全量权重，14.5 GiB 装不下，所以一层一层
编。默认 LAYER_GROUP=4。

### 6. 算子级融合（不算图模式，但同样减下发）

代码里有一批 `FUSED_*` / `*_OM` 开关，把常见小算子链录成单个 ACL OM：

```bash
VLLM_ASCEND_LEGACY_910_ADD_RMSNORM=1       # residual add + rmsnorm
VLLM_ASCEND_LEGACY_910_FAST_INPUT_NORM=1
VLLM_ASCEND_LEGACY_910_GDN_FUSED=1         # GDN 相关融合
VLLM_ASCEND_LEGACY_910_QKV_OM=1            # QKV 投影 OM
VLLM_ASCEND_LEGACY_910_LMHEAD_CONST_OM=1
VLLM_ASCEND_LEGACY_910_ATTENTION_OM=1
```

这些不依赖 graph capture，是单个算子的 OM 化，在 910A 上能work。风险是
一旦某个融合算子有 bug 就是乱码（之前 GDN_BATCH_FAST 就踩过），要一个
一个开、每次跑完整能力验证。

## 建议的试验顺序

1. **DIRECT_HCCL=1**（最小改动、不动图、单独可验证）——先量 all-reduce 耗时变化
2. **TORCHAIR=1 + GRAPH_ALLREDUCE=1 + LAYERWISE=1**（收益最大、风险最高）
3. 如果 torchair 折腾不通，试 **IPC_ALLREDUCE=1**
4. 结构性方案：**TP4 + INT8 权重**（现在权重降到 6 GB，有腾挪空间）
5. 算子融合逐个试，作为补充

每步都要有停机窗口：910A 单卡单进程独占，改环境变量必须重启服务。
回退就是把变量去掉。建议每步都先跑一遍 docs/05 的能力验证，确认没有
状态污染再测速。
