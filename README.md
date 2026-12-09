# Ascend 910A 部署 Qwen3.8-27B 实战笔记

> 用 vllm-ascend 在 **Ascend 910A（ soc 104，32GB，8 卡）** 上跑通 **Qwen3.8-27B（Qwen3.5 架构，Dense，BF16）** 的完整记录。
>
> 核心价值：官方已放弃 910A，本文给出一条**社区定制镜像**的可行路线，并完整记录从误判芯片、算子死结、乱码攻坚到能力验证的全过程。

## 一句话结论

**官方 v0.34 镜像在 910A 上走不通（CANN 9.3 的 ascend910 算子库是空的）；能用的是社区定制的 v0.30 镜像 + MTP 投机解码。**

```
# 关键启动参数（缺一不可）
export VLLM_ASCEND_LEGACY_910_OP_SRC=/vllm-workspace/legacy_910_plugins/legacy_910_ops
vllm serve /data/model \
  --dtype float16 --tensor-parallel-size 8 --enforce-eager \
  --no-enable-prefix-caching \
  --speculative-config '{"method":"qwen3_5_mtp","num_speculative_tokens":3}' \
  --enable-auto-tool-choice --tool-call-parser qwen3_xml
```

## 📁 目录结构

```
.
├── README.md                       # 本文：总览 + 快速开始
├── docs/
│   ├── 01-hardware-identification.md   # 芯片识别陷阱：显示 910B 实际 910A
│   ├── 02-image-selection.md           # 路线抉择：为什么官方 v0.34 不行
│   ├── 03-deployment-guide.md          # 完整部署步骤（可复用）
│   ├── 04-gdn-debug-journey.md         # 乱码攻坚：从 logprobs 到 MTP 投机解码
│   ├── 05-capabilities.md              # 思考开关 / Function Call / 多模态 实测
│   └── 06-benchmark.md                 # 性能基准数据
└── scripts/
    ├── serve_spec.sh               # 容器内最终启动脚本
    ├── restart_qwen38.sh           # 宿主机重启脚本（含彻底清理进程）
    ├── enable_function_call.sh     # 为已有服务增量开启 Function Call
    └── verify_capabilities.py      # 能力验证脚本（思考/FC/多模态）
```

## 硬件与软件栈

| 项 | 值 |
|---|---|
| 服务器 | 192.168.3.39，8 卡 Ascend 910A，32GB HBM/卡 |
| 芯片识别 | `npu-smi` 显示 **910B**，真实 soc enum **104**（A 系列） |
| 宿主机 CANN | 8.0.RC3.alpha001 + driver 26.0.rc1 |
| 容器镜像 | `quay.io/ascend/vllm-ascend:v0.30.0rc2-910-qwen36-35b`（ModelScope 定制） |
| 容器内栈 | CANN 9.2 + Python 3.12.13 + torch 2.10.0 + vllm 0.30.0 + vllm-ascend 0.30.0rc3.dev0 |
| 模型 | Qwen3.8-27B-Uncensored，52GB，18 分片，`Qwen3_5ForConditionalGeneration` |
| 权重精度 | 原始 BF16，启动时由 vLLM 自动 cast 为 FP16（910A 无原生 BF16 计算） |

## 快速开始

1. **获取定制镜像**（藏在 ModelScope 仓库的 `.env/` 目录里，需递归查看）：
   ```python
   from modelscope import snapshot_download
   snapshot_download(
       "seeshem/Qwen3.6-35B-A3B-w8a8-vllm-ascend910a",
       allow_patterns=[".env/*"],
       cache_dir="/data1/liyanpeng/ms_cache",
       max_workers=4,
   )
   # 下载后 docker load -i .env/vllm-ascend-v0.30.rc2-910-qwen36-35b.tar.gz
   ```

2. **启动容器**：8 卡全挂载 + driver/firmware 挂载，模型挂到 `/data/model`，`SOC_VERSION=ascend910a`。

3. **启动服务**：用 `scripts/serve_spec.sh`（见下）。

4. **验证**：`curl http://localhost:8000/v1/models` 应返回 `qwen3.8`。

## ⚠️ 三个必踩的坑

1. **算子路径**：必须设 `VLLM_ASCEND_LEGACY_910_OP_SRC=/vllm-workspace/legacy_910_plugins/legacy_910_ops`，否则报 `No module named 'aclop_matmul'`。

2. **必须启用 MTP 投机解码**：不启用（哪怕是纯文本问答）会导致 GDN state slot 跨请求污染，表现为**严格"一次正常、一次乱码"交替**。这是本仓库最重要的发现。

3. **重启要杀干净**：必须 kill 所有 `VLLM::EngineCore` / `VLLM::Worker` / `resource_tracker`，否则 HCCL 端口 16666 占用导致新服务 500。用 `scripts/restart_qwen38.sh`。

## API 用法速查

```bash
# 关闭思考（官方 API 参数）
"chat_template_kwargs": {"enable_thinking": false}

# Function Call（parser = qwen3_xml，不是 hermes）
"tools": [{"type":"function","function":{...}}]

# 多模态（image_url，标准 OpenAI 格式）
{"type":"image_url", "image_url":{"url":"data:image/png;base64,..."}}
```

详细原理见 `docs/05-capabilities.md`。

## 🙏 致谢

本笔记的关键路线（定制镜像 + MTP 投机解码）来自社区先行者的公开分享，特别感谢：

- **seeshem（CSDN「大海里的猴儿」）** —— 在 910A 上跑通 Qwen3.6/3.8 并发布定制镜像，没有他的工作就没有这条路
- **shirwy** —— 社区 910A fork `vllm-ascend-910a` 作者
- 以及 vllm-project、vllm-ascend、Qwen 团队、ModelScope 等上游项目

完整致谢见 [docs/ACKNOWLEDGEMENTS.md](docs/ACKNOWLEDGEMENTS.md)。

## 参考资料

- CSDN seeshem（大海里的猴儿）部署实录：https://blog.csdn.net/weixin_50005386/article/details/170870632
- 权重镜像说明：https://ai6s.net/6b0cd44c40858c2d881ed0e1.html
- 社区 fork：https://github.com/shirwy/vllm-ascend-910a
- 官方 vllm-ascend FAQ（明确不支持 Ascend 910 / 910 Pro B）

## 免责声明

本笔记为个人实战记录，镜像来自社区，非官方支持。模型权重（`-Uncensored`）的使用请遵守当地法律法规。文中不含任何凭据、密码。
