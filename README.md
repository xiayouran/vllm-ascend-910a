# 在 Ascend 910A 上跑 Qwen3.8-27B

用 vllm-ascend 在一台 910A（soc 104，8 卡，每卡 32GB）上部署 Qwen3.8-27B 的过程记录。官方早就不管 910A 了，这条路是靠社区改过的镜像走通的。

先说结果：官方 v0.34 镜像在这台机器上起不来，CANN 9.3 里 `ascend910` 的算子库是空的。能用的是社区定制的 v0.30 镜像，加上 MTP 投机解码。

```bash
export VLLM_ASCEND_LEGACY_910_OP_SRC=/vllm-workspace/legacy_910_plugins/legacy_910_ops
vllm serve /data/model \
  --dtype float16 --tensor-parallel-size 8 --enforce-eager \
  --no-enable-prefix-caching \
  --speculative-config '{"method":"qwen3_5_mtp","num_speculative_tokens":3}' \
  --enable-auto-tool-choice --tool-call-parser qwen3_xml
```

上面几个参数一个都不能少，原因写在 docs/ 里。

## 目录

```
.
├── Dockerfile                  # 镜像定义
├── docker-compose.yml          # 8 卡映射、模型挂载、健康检查（单 TP8 实例）
├── docker-compose.dual.yml     # 双 TP4 实例 + nginx 统一入口（见 docs/13）
├── nginx/nginx.conf            # 反代配置：SSE 流式、least_conn、被动健康检查
├── Makefile                    # build/up/logs/health 等命令
├── config/serve.env.example    # 参数配置样例，换模型改这里
├── client/chat.py              # 客户端示例
├── docs/
│   ├── 01-hardware-identification.md   # 芯片识别：显示 910B，实际 910A
│   ├── 02-image-selection.md           # 为什么官方镜像不行
│   ├── 03-deployment-guide.md          # 部署步骤
│   ├── 04-gdn-debug-journey.md         # 乱码排查过程
│   ├── 05-capabilities.md              # 思考开关、function call、多模态
│   ├── 06-benchmark.md                 # 实测速度
│   ├── 07-docker-deployment.md         # Docker 代码说明
│   ├── 08-speed-optimization.md        # 显存真相、加速手段实测与调研
│   ├── 09-int8-quantization.md          # W8A8 int8 权重适配
│   ├── 10-extend-int8-shapes.md          # 给 int8 算子编译新形状 OM 的可行性
│   ├── 11-graph-and-comm-directions.md   # 图模式与通信：能拿到什么、试验顺序
│   ├── 12-parallel-config-matrix.md      # TP/PP 配置矩阵与 OM 复用关系
│   ├── 13-dual-tp4-loadbalancer.md       # 双 TP4 + nginx：单容器双进程与卡独占坑
│   └── ACKNOWLEDGEMENTS.md             # 致谢
└── scripts/
    ├── build.sh                # 构建镜像
    ├── entrypoint.sh           # 容器入口
    ├── healthcheck.sh          # 健康检查
    ├── serve_spec.sh           # 静态启动脚本
    ├── restart_qwen38.sh       # 重启（会清理旧进程）
    ├── enable_function_call.sh # 给已有服务加 function call
    ├── prepare_int8.py         # 把 llm-compressor int8 权重整理成 910A 可读
    ├── patch_910_quant_scale.py # 修补 910A 量化的 scale 形状
    ├── build_int8_om.py        # 用 atc 给 int8 算子编译新形状 OM
    ├── dual_entrypoint.sh      # 单容器拉起两个 TP4 进程
    ├── serve_tp4_instance.sh   # 单个 TP4 实例启动（参数化卡组/端口）
    ├── verify_capabilities.py  # 能力验证
    └── bench_speed.py          # 测速
```

## INT8 权重

除原始 BF16 外，这套流程也跑通了 llm-compressor 导出的 W8A8 int8 权重（30GB，走 910A 的 int8 Cube）。和 BF16 不能同时跑，一张卡只认一个 vLLM 进程。切换方法见 docs/09，两个脚本负责格式转换和代码补丁。

```bash
python3 scripts/prepare_int8.py /path/to/Qwen3.8-27B-Uncensored-INT8
# 容器挂载换成 INT8 目录，启动时加 --quantization ascend
```

## 环境

| 项 | 值 |
|---|---|
| 机器 | 192.168.3.39，8 卡 Ascend 910A，32GB HBM |
| 芯片 | npu-smi 显示 910B，runtime soc enum 是 104（A 系列）|
| 宿主机 | CANN 8.0.RC3.alpha001，driver 26.0.rc1 |
| 镜像 | quay.io/ascend/vllm-ascend:v0.30.0rc2-910-qwen36-35b（ModelScope 上的定制版）|
| 容器内 | CANN 9.2，Python 3.12.13，torch 2.10.0，vllm 0.30.0，vllm-ascend 0.30.0rc3.dev0 |
| 模型 | Qwen3.8-27B-Uncensored，52GB，18 个分片，Qwen3_5ForConditionalGeneration |
| 权重 | 原始 BF16，启动时由 vLLM 转成 FP16（910A 没有原生 BF16 计算）|

## 启动

```bash
cp config/serve.env.example config/serve.env   # 按需改模型路径
make build          # 首次会下载 34GB 定制镜像
make up
make health         # 应返回 HTTP 200
python3 client/chat.py basic
```

基础镜像如果已经 docker load 过，用 `make build-fast` 跳过下载。

不用 compose 的话，镜像在 ModelScope 仓库的 `.env/` 目录里，得递归查才能看到：

```python
from modelscope import snapshot_download
snapshot_download(
    "seeshem/Qwen3.6-35B-A3B-w8a8-vllm-ascend910a",
    allow_patterns=[".env/*"],
    cache_dir="/data1/liyanpeng/ms_cache",
    max_workers=4,
)
# 然后 docker load -i .env/vllm-ascend-v0.30.rc2-910-qwen36-35b.tar.gz
```

手动启动参考 `scripts/serve_spec.sh`。

## 几个容易卡住的地方

- 算子路径要设 `VLLM_ASCEND_LEGACY_910_OP_SRC=/vllm-workspace/legacy_910_plugins/legacy_910_ops`，否则报 `No module named 'aclop_matmul'`。
- MTP 投机解码必须开。不开的话，哪怕是普通问答，GDN 的状态会在请求之间串，表现为一次正常一次乱码。这个坑排查了很久，见 docs/04。
- 重启时要把 VLLM::EngineCore、VLLM::Worker、resource_tracker 都杀干净，不然 HCCL 端口 16666 被占，新服务返回 500。用 `scripts/restart_qwen38.sh`。

## API 用法

```bash
# 思考在 reasoning 字段，回答在 content（启动要加 --reasoning-parser qwen3）
# 关掉思考
"chat_template_kwargs": {"enable_thinking": false}

# function call，parser 用 qwen3_xml，不是 hermes
"tools": [{"type":"function","function":{...}}]

# 图片输入，标准 OpenAI 格式
{"type":"image_url", "image_url":{"url":"data:image/png;base64,..."}}
```

细节见 docs/05。

## 致谢

这条路是 seeshem（CSDN「大海里的猴儿」）先走出来的，他在 910A 上跑通了 Qwen3.6/3.8 并把定制镜像放了出去。还有 shirwy 的 910A fork。详见 docs/ACKNOWLEDGEMENTS.md。

参考链接：

- https://blog.csdn.net/weixin_50005386/article/details/170870632
- https://ai6s.net/6b0cd44c40858c2d881ed0e1.html
- https://github.com/shirwy/vllm-ascend-910a

镜像来自社区，不是官方支持。模型权重是 Uncensored 版本，使用请自行遵守当地规定。文中没有密码或凭据。
