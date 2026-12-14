# 给 910A 的 int8 算子扩展新形状

这篇回答一个问题：能不能让 910A 的 int8 算子支持 5120、17408 这类
形状，把 docs/09 里没命中的那些层也拉回 int8 Cube。

结论分三层：

- **能不能编出这些形状的 OM：能。** atc 在镜像里，模板在镜像里，
  实测 30 个新形状全部编译成功，OM 能被 ACL 正确加载。
- **能不能接进服务：能。** 已端到端跑通，7 类层全部走 int8 OM，
  权重占用从 6.94 GiB 降到 6.03 GiB，输出正常、能力完整。
- **能不能因此变快：不能。** 同条件测速 3.26–3.34 → 3.28–3.31 tok/s，
  在噪声范围内。省下的 0.91 GiB 进了 KV cache（7.03 → 7.94 GiB），
  对并发有好处，但单请求速度不动。原因在最后一节。

## 910A 的 int8 是怎么跑起来的

一代 910 上没有 aclnn 的 quant matmul，运行时 TBE 编译 int8 MatMul
也失败。社区镜像走的是 atc 离线编译的 ACL OM 这条路：

1. 用一个固定的 ONNX 图描述量化矩阵乘：
   - dequant（prefill）：`int8 x @ int8 w -> fp32 -> *xs -> *ws -> fp16`
   - fused（decode）：在图内对 fp16 x 做 per-token 量化，再 MatMul，
     乘 scale 后输出 fp16
2. 用 atc 把图编成 `.om`，每个 `(M, K, N)` 一个文件。M 是 token 数，
   decode 用 M=1/16，prefill 用 M=512；K/N 是矩阵维度。
3. 运行时 `om_matmul.py` 按 `(K, N)` 查 `SUPPORTED_SHAPES`，命中才走
   OM，否则回退 FP16。

所以"支持新形状"实质是两件事：**编出对应的 OM** + **在形状表里登记**。
这不是改芯片微码，也不涉及 CANN 二进制，是纯软件配置层面能做的事。

## 实测：编译新形状可行

镜像里 `/vllm-workspace/legacy_910_plugins/legacy_910_ops/` 下有现成的
ONNX 模板和编好的 OM。`build_dequant_oms.py` 这类构建脚本没打进镜像，
但模板本身够用——计算图原样保留，只改 tensor 的 shape。

Qwen3.8-27B 是混合架构（GDN linear_attn + 每 4 层一个 full attention），
TP=8 下 int8 层的实际形状是这些：

| 层 | 完整形状 | TP8 后 (K,N) | 原表命中 |
|---|---|---|---|
| mlp.gate/up | 5120→17408 | 5120×2176 | 否 |
| mlp.down | 17408→5120 | 2176×5120 | 否 |
| linear_attn.in_proj_qkv | 5120→10240 | 5120×1280 | 是 |
| linear_attn.in_proj_z | 5120→6144 | 5120×768 | 否 |
| linear_attn.out_proj | 6144→5120 | 768×5120 | 否 |
| self_attn.q_proj | 5120→12288 | 5120×1536 | 否 |
| self_attn.k/v_proj | 5120→1024 | 5120×128 | 否 |

用 `scripts/build_int8_om.py` 对这 10 个形状各编 fused M=1、fused M=16、
dequant M=512 三个 bucket，一共 30 个 OM，**全部编译成功**，大小 53–80 KB，
和社区自带 OM 同一量级。用社区的 loader（`om_matmul._load_acl_model`）
加载新 OM 也成功，返回合法的 model id。

## 编译参数要从已有 OM 里读

第一次编译用了 `--soc_version=Ascend910B --precision_mode=must_keep_origin_dtype`，
编出来的 OM 能被 atc 接受、能被加载，但和社区 OM 的执行表现不一致。
用 `strings` 看社区 OM 里嵌的编译命令，实际参数是：

```
atc.bin --model=... --framework=5 --output=... \
  --soc_version=Ascend910A \
  --input_shape=x:1,5120;w:5120,5120;ws:5120 \
  --input_format=ND \
  --precision_mode=allow_fp32_to_fp16
```

两个坑：

- soc 写 `Ascend910A`，不是 `npu-smi` 显示的 910B，也不是环境变量里的
  `ascend910a`（atc 不认）。社区编译路径是 `/data/vllm-workspace/cann/...`，
  说明构建发生在镜像之外的一个挂载目录里。
- precision 是 `allow_fp32_to_fp16`。这是量化图里 fp32 scale 运算需要的。

脚本里把这两个参数写成了默认值。换 CANN 版本后，最好先 `strings 某个.om`
确认一下，别照抄。

## 新形状要用到 OM，还差什么

编出 OM 只是第一步，真正生效要改镜像：

1. 把 fused OM 放进 `om_fused/out910a/`，dequant OM 放进
   `om_dequant/out910a/`。
2. 在 `om_matmul.py` 的 `SUPPORTED_SHAPES` 里加上 `(K, N)` 元组。
3. 通过 `VLLM_ASCEND_LEGACY_910_OM_DIR` 等环境变量（或直接替换镜像内
   文件）让运行时看到新 OM。
4. `enable_thinking`、`MTP`、Function Call 这些不用动，OM 只在
   LinearRunner 这一层替换。

注意 HBM：一层线性要 3 个 OM，每个 50–80 KB，本身占不了多少。但每个
ACL model 会常驻一段 device workspace，镜像注释里说单进程只有约 15 GiB，
加载太多 OM 会挤掉 KV cache。社区当初只留 M=1 的 exact bucket、
M=16 的 copy bucket 就是因为这个。全量加 10 个形状之前先确认 workspace
预算。

## 端到端实测（已做，推翻了早先的推测）

2026-12-14 在有停机窗口时把新形状完整接进服务跑了一轮。做法就是上面
四步：新 OM 合并进镜像的两个 out910a 目录，`om_matmul.py` 的
`SUPPORTED_SHAPES` 从 26 项加到 35 项，停服务用原命令重启（OM 目录走
默认路径，不用额外设环境变量）。备份留在
`om_matmul.py.bak-int8shapes`，回退时还原它并移走新 OM 即可。

结果：

| 指标 | 集成前 | 集成后 |
|---|---|---|
| 走 int8 OM 的层类 | 1/7（仅 in_proj_qkv） | 7/7 全部 |
| 每卡权重占用 | 6.94 GiB | **6.03 GiB** |
| KV cache | 7.03 GiB | 7.94 GiB |
| 单请求吞吐（200字/温度0/关思考） | 3.26–3.34 tok/s | 3.28–3.31 tok/s |
| 输出 / 错误 | 正常 / 0 | 正常 / 0 |

早先我推测"权重被反量化回 FP16，补形状没用"——这个推测是错的。权重
实打实降了 0.91 GiB（13%），说明之前大部分层确实因为形状没命中而
回退了 FP16，补上 OM 后它们以 int8 驻留了。省下的空间进了 KV cache，
对并发有实际价值。

但**单请求速度没动**。这才是真正值得记下的结论：一代 910 的 decode
瓶颈不在 int8 Cube 算不算得动，而在

- 平台强制 eager（日志写 `forcing eager native-Torch execution`）；
- TP8 每层一次 all-reduce，batch=1 时纯串行；
- MTP + 量化 + GDN 的调度开销。

OM 命中率不是这条链路的限速环节。要数量级提升得解决图模式和通信，
这两样一代 910 的软件栈都拿不到。

**当前状态：保留新形状。** 稳定性没问题（0 错误、能力完整），省了
13% 权重、多了 13% KV cache，没有理由退回 FP16 回退状态。回退方法已
记在上面，随时可还原。

## 相关文件

- `scripts/build_int8_om.py`：从模板编译新形状 OM
- `docs/09-int8-quantization.md`：W8A8 权重的适配过程和实测
- 社区 OM 实现：`/vllm-workspace/legacy_910_plugins/legacy_910_ops/om_matmul.py`
  （来自社区定制镜像，致谢见 ACKNOWLEDGEMENTS）
