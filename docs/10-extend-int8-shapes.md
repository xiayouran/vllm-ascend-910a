# 给 910A 的 int8 算子扩展新形状

这篇回答一个问题：能不能让 910A 的 int8 算子支持 5120、17408 这类
形状，把 docs/09 里没命中的那些层也拉回 int8 Cube。

结论分两层：

- **能不能编出这些形状的 OM：能。** atc 在镜像里，模板在镜像里，
  实测 30 个新形状全部编译成功，OM 能被 ACL 正确加载。
- **能不能因此拿到明显加速：不确定，而且大概率有限。** 原因在最后
  一节。这篇把可复现的方法和已知的坑都记下来，留给下次验证。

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

## 为什么加速收益存疑

这次没有把新 OM 接进服务跑完整测速，因为 910A 一张卡只能一个进程
独占 ACL 上下文，服务运行时第二进程跑 OM 会撞 stream（507011）。要验证
只能停服务、换镜像、重启、测速、必要时回退，是一轮完整的停机窗口。
留下这个口子，下次有窗口时按上面四步做完再测。

但从 docs/09 的数据看，就算新形状全部命中，也别期待数量级提升：

- 每卡权重占用和 BF16 一样是 6.94 GiB。如果 int8 真正在 HBM 里常驻，
  31 GB ÷ 8 卡 ≈ 3.9 GiB，应该是现在的一半。占用没降，说明权重在
  加载时就被反量化回 FP16 了——补 OM 形状解决不了这个问题，它发生在
  权重加载路径，不在 OM 这一层。
- 日志明确写着 `forcing eager native-Torch execution (no graph, ATB,
  AscendC or Triton)`。decode 拿不到图模式收益。
- TP8 每层一次 all-reduce，batch=1 时这部分是纯串行开销。

真正卡住的不是"OM 覆不覆盖 5120"，而是**权重有没有以 int8 形式留在
HBM**、**能不能开图模式**。这两条都在 OM 之外。如果哪天社区的
int8 权重加载路径修了、或者 910A 的图模式可用了，再回来补形状，收益
才会显现。现在为了补形状去停机重启，性价比不高。

## 相关文件

- `scripts/build_int8_om.py`：从模板编译新形状 OM
- `docs/09-int8-quantization.md`：W8A8 权重的适配过程和实测
- 社区 OM 实现：`/vllm-workspace/legacy_910_plugins/legacy_910_ops/om_matmul.py`
  （来自社区定制镜像，致谢见 ACKNOWLEDGEMENTS）
