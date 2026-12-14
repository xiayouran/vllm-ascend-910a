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

## 逐个实测的结果（2026-12-14）

拿到停机授权后按上面的顺序全试了一遍。结论如下，只有一个方向留了下来。

### 1. DIRECT_HCCL —— 不适用，跳过

代码里两道硬门槛：`coordinator.world_size != 4` 直接返回 None（当前 TP8），
且依赖 `hccl_direct_910a` 扩展——镜像里根本没有这个模块。这是社区给四卡
MoE 部署写的，和当前 27B dense / TP8 对不上。没有重启试。

### 2. TORCHAIR GE 图 —— 试了两次，放弃

前面铺垫都通了：顶层 `torchair` 包没装，但把
`torch_npu/dynamo` 加进 sys.path 就能 `import torchair`（用一个 .pth 文件
持久化）。`--compilation-config '{"mode":1}'` 能触发真正的 GE 编译，日志
出现 `First-generation 910: torchair full-graph compilation enabled` 和
`GroupCoordinator.all_reduce captured as HcomAllReduce`，说明 graph allreduce
确实接上了。

但编译阶段连续撞上 Qwen3.5 特有的两个问题：

- `LAYERWISE=1`：`RuntimeError: layerwise torchair compilation requires a
  model with .model.layers`。这个模型是 `Qwen3_5ForConditionalGeneration`，
  decoder 在 `.model.language_model.layers`，找不到约定路径。
- 关掉 layerwise 走整图：先报 `NoneType has no attribute shape`
  （`torchair_backend.py` 的 `logged_call` 假设第一个位置参数是 tensor，
  但多模态模型传了 None），打了个补丁让它容错；接着又报
  `Dynamo failed to run FX node: ge(None, SymInt)`，出在
  `vocab_parallel_embedding.get_masked_input_and_mask`——TP 分词的
  `org_vocab_start_index` 是 None，fake tensor 比较不了。

第二个问题要改模型的 embedding 才能绕过，之后再冒出什么未知。这属于
逐子系统适配 torchair，不是加环境变量能解决的，停在这里。两次失败后
都已恢复稳定配置。留下的两个补丁（.pth、logged_call）只在 TORCHAIR=1
时生效，不影响正常服务。

### 3. IPC_ALLREDUCE —— 不适用，跳过

和 DIRECT_HCCL 一样：`coordinator.world_size not in (2, 4)` 直接返回，
TP8 不生效。 IPC push 路径还依赖 `ipc_push_910a` 扩展。跟 1 一样绑定 TP4。

### 4. TP4 + INT8 —— 显存放不下，放弃

TP8 每卡权重 6.03 GiB，TP4 翻倍到约 12 GiB，而单进程硬限是 14.5 GiB，
只剩约 2 GiB 给 KV cache（现在是 7.94 GiB）。而且 TP4 的形状
（5120×4352、4352×5120、5120×3072、5120×256 等）没有 OM，会回退 FP16，
权重占用只会更高。结构性不可行，没实际启动。

### 5. 算子融合 —— 有一个有效，已保留

大部分开关默认就是开的（`ADD_RMSNORM=1`、`FAST_INPUT_NORM=1`、
`GDN_DECODE_FUSED=1`、`GDN_DECODE_FAST=1`），MOE/router 相关的对 dense
模型不适用。默认关且适用于本模型的只有 `GDN_CONV_FUSED` 和当初为解决
IndexError 特意关掉的 `GDN_BATCH_FAST`（不碰）。

实测 `VLLM_ASCEND_LEGACY_910_GDN_CONV_FUSED=1`，做了开/关 A/B 对照，
同样的 prompt / 温度 / 关思考，200 token 生成：

| 配置 | 冷启动第一次 | 热态 run2 | 热态 run3 |
|---|---|---|---|
| GDN_CONV_FUSED=1 | 2.91 tok/s | **3.67** | **3.63** |
| 关闭（对照） | 2.55 tok/s | 3.01 | 3.07 |

热态下约 20% 提升，输出正确（3-4-5 三角形面积答 6），0 错误。已把这个
开关写进最终启动配置保留。

注意 vLLM 会打印 `Unknown vLLM environment variable: GDN_CONV_FUSED`，
那只是它的通用 env 白名单不认识这个 ASCEND 前缀变量；`gdn.py` 用
`os.environ.get` 直接读，开关照样生效。

## 结论

五个方向里四个在这套组合上拿不到（两个绑定 TP4、一个显存放不下、一个
要逐子系统适配 torchair），只有一个 `GDN_CONV_FUSED` 拿到约 20% 提升并
已保留。当前服务速度从 3.28 提到约 3.6 tok/s。

这也反过来印证了之前的判断：一代 910 上真正的限速环节是 Python 下发和
算子调度，不是算力。能减少下发次数的融合开关立刻见效；要重构执行路径
的（图模式、换通信方式）要么绕不开驱动限制，要么这个模型的图编译适配
成本太高。

## 续：又扫了一遍开关（2026-12-14 下午）

用户问还能不能继续提速，把镜像里全部 `LEGACY_910_*` 开关（70+ 个）连同
默认值重新扫了一遍。先排除一批已经开着的：`FAST_GREEDY_TOPK`、
`FAST_TOPK_SAMPLE`、`GDN_FAST`、`GDN_DECODE_FAST`、`GDN_DECODE_FUSED`、
`GDN_SPEC_FUSED`、`GDN_BATCH_OM` 默认都是 1。我们测速全用 temperature=0，
`FAST_GREEDY_TOPK=1` 正好覆盖贪心路径，这条没有额外空间。MOE/router
那批对 dense 模型无效，`GDN_BATCH_FAST` 当初为绕 IndexError 关掉，不碰。

剩下默认关、理论上对得上的只有一组 GDN 投影/复制开关。其中最值得试的是
`GDN_REPLICATE`——`gdn.py:129` 的注释写得很直白：一代 910 上小的 HCCL
all-reduce 被下发和同步延迟吃满，而 GDN 的 out_proj 只有约 1 GiB、各 head
独立，干脆让每个 TP rank 存一份完整 out_proj（加载后一次性 all-gather），
decode 时就省掉每 token 的 out_proj all-reduce。这正好打在前面定位的
131 ms 下发瓶颈上。本模型 64 层里约 48 层是 linear_attention，比社区注释
里写的 30 层还多，理论收益更大。注释同时要求配合 `GDN_INT8_PROJ=1`，
否则复制出来的全量权重是 FP16，每 token 流式读 2 GiB 反而更慢。

社区 `legacy_910_runtime/tp4_35b_w8a8_81xx_*` 那一批实验日志里，base 配置
就是 `replicate=True` + int8 投影转换，说明组合本身是通的。

### 这次没验证成，以及原因

这台机器当前状态下没能拿到可靠 A/B，试了多次都卡在环境问题，不是开关
本身被否掉：

- 第一次启动 `GDN_REPLICATE=1 + GDN_INT8_PROJ=1`，`replicate=True` 在 8 个
  worker 上都识别了，权重也正常加载完（231 秒），随后进程组卡死约 19 分钟
  再崩，日志里只有 TBE 子进程的连锁 `ConnectionRefused`，没有 OOM 或断言。
  那段时间正好撞上宿主机 k8s 在重启一批容器，SSH 也连续卡在 banner 交换，
  判断是系统级不稳定，不是 replicate 的确定性问题。
- 后续几次重试全部死在 `OSError: [Errno 98] Address already in use`。注意
  这不是普通的端口残留：容器内 `ss`、`netstat` 都看不到 LISTEN，但直接用
  Python `bind(("0.0.0.0", 8000))` 就是失败，换 8123 就成功。宿主机上 etcd
  和 2379 端口跟 8000/8010 有 ESTAB 连接，加上 host 网络 + 大量 TIME_WAIT，
  `SO_REUSEADDR` 也压不住。清了 1736 个 `/dev/shm/sem.mp-*` 和 `psm_*` 残留
  也没用——最后是靠换冷门端口才绕过 bind。

补测后结论收紧了一步：这不是偶发的系统抖动，是可复现的卡死。第二次用
冷门端口 8123 干净启动（绕开了 bind 问题），权重同样加载完（259 秒），
`replicate=True` 也已识别，但日志时间戳在 07:30:36 之后直接跳到 07:47:15
崩溃，中间 17 分钟无任何输出；`GDN_REPLICATED` 计数始终为 0，说明卡在
`process_weights_after_loading` 里那次全量 out_proj 的 all-gather，还没走到
打印复制完成的日志。第一次是 19 分钟卡死，这次 17 分钟，模式一致。

所以 `GDN_REPLICATE` 虽在社区的 TP4/35B 上能用，但在本模型（48 个
linear_attention 层、hidden 5120）TP8 下，加载后的权重复制 all-gather 会
卡死。可能是层数和矩阵规模放大后 8 卡 all-gather 的同步超时，也可能撞上
14.5 GiB 单卡显存上限——日志里没有 OOM 或断言，进程是被整体杀掉，更像
前者。真要继续得改 `GDN_REPLICATE_SOURCE` 或减小层组，属于逐层适配，投入
产出比低，停在这里。最终配置仍以 `GDN_CONV_FUSED=1` 为准。

### 一个运维层面的发现

服务重度加载（加载 30 GB checkpoint、replicate all-gather 阶段）时，SSH
会稳定地卡在 `Connection timed out during banner exchange`，ping 通、22 端口
开、TCP 能手握，就是服务端不发 banner；等加载结束或进程崩溃后自行恢复。
后面再测这类长加载，别把这个当成服务器宕机，用 host 网络的 HTTP 端口看
服务状态比 SSH 可靠。
