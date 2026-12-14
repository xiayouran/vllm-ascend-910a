# 双 TP4 实例 + 统一入口

目标：8 卡拆成两个独立的 TP4 实例，前面挂一层 nginx，对外只暴露一个
OpenAI 兼容地址，请求按连接数分到两组卡上。这样比单个 TP8 多了进程级
隔离——一个实例挂了，另一个还能继续服务。

## 结论先行：单容器双进程，不是双容器

最开始想用两个容器各挂 4 卡，实测**行不通**——这台 910A 的 NPU 是
**单容器独占模式**：一个容器挂了卡，另一个容器 import
`vllm_ascend_C` 时直接 SIGABRT：

```
terminate called after throwing an instance of 'std::logic_error'
  what():  basic_string::_S_construct null not valid
DrvMngGetConsoleLogLevel failed. (ret=4)
```

这不是偶发，vllm-ascend issue #23486 和华为论坛都有同样报告：容器独占
卡时，第二个容器即使 `ASCEND_RT_VISIBLE_DEVICES` 指到空闲卡也会崩在
CANN runtime 初始化。所以改成：

- **一个容器独占全部 8 卡**，挂 8 个 davinci 节点；
- 容器内跑**两个 vLLM 进程**，用 `ASCEND_RT_VISIBLE_DEVICES` 分成
  `0,1,2,3`（实例 A，端口 8001）和 `4,5,6,7`（实例 B，端口 8002）；
- nginx 是独立容器，不需要 NPU，只做 HTTP 反代。

`scripts/dual_entrypoint.sh` 负责拉起两个进程并 `wait -n`，任一退出就
退出容器，靠 `restart: unless-stopped` 整体重建。

## 要不要 nginx：要，但有三处必须配

两个实例监听不同端口，对外一个地址就得有 L7 反代。选 nginx 是因为它
对 SSE 流的控制成熟，且是纯 HTTP 层、不碰 NPU，风险最低。不用
vLLM 自己的多实例路由——那套在一代 910 的定制镜像上没验证过。

`nginx/nginx.conf` 里针对 OpenAI 流式接口做了三件事，缺一个就会出现
"客户端要等整段生成完才一次性收到"或"长回答被掐断"：

```nginx
proxy_buffering off;        # 关键：关掉 SSE 缓冲，否则流式退化成一次性返回
proxy_cache off;
gzip off;
proxy_read_timeout 3600s;   # 长生成不被掐断
proxy_send_timeout 3600s;
proxy_http_version 1.1;     # upstream keepalive
proxy_set_header Connection "";
```

负载均衡用 `least_conn` 而不是轮询——生成请求耗时差异大，连接数少的一路
更可能更快返回。`max_fails=3 fail_timeout=10s` 做被动健康检查，配合
`proxy_next_upstream` 在 502/504 时自动切到另一个实例。注意 nginx 开源版
没有主动健康检查（要 Plus 或第三方模块），这里是被摘除——请求失败后才摘，
对两实例够用。

## 前提：提交带 TP4 OM 补丁的镜像

当前容器是在社区镜像上手工打了 TP4 OM 补丁（`om_fused/out910a` 里
4352 等形状、`om_matmul.py` 的 SUPPORTED_SHAPES），`qwen38-int8-base`
镜像里**没有**。先提交成新镜像：

```bash
docker commit qwen38-910a vllm-ascend-910a:qwen38-dual
# 验证补丁在新镜像里：期望输出 4 和 1
docker run --rm --entrypoint bash vllm-ascend-910a:qwen38-dual -c \
  'D=/vllm-workspace/legacy_910_plugins/legacy_910_ops; \
   ls $D/om_fused/out910a/ | grep -c 4352; grep -c 4352 $D/om_matmul.py'
```

## 昇腾卡隔离的坑

- **必须把 8 个 davinci 节点全挂进容器**。实测只挂 `/dev/davinci4..7`
  时 `torch.npu.device_count()` 返回 **0**，vLLM 起不来。
- 卡隔离靠 `ASCEND_RT_VISIBLE_DEVICES`，容器内设 `0,1,2,3` 和 `4,5,6,7`
  各得到 4 张卡。
- **不要设 `HCCL_IF_BASE_PORT`**。排查中加过它，但崩溃根因是容器独占，
  去掉它更干净——两个进程靠 visible devices 分通信域，默认端口不冲突。

## 启动（compose 托管，开机自启）

```bash
cd /data1/liyanpeng/dual
docker-compose -f docker-compose.dual.yml up -d
# 后端就绪后用 /v1/models 判断（/health 端点 vLLM 返回空是正常的）
for p in 8001 8002; do curl -s http://127.0.0.1:$p/v1/models | head -c 40; echo " :$p"; done
curl -s http://127.0.0.1:30001/v1/models | head -c 40; echo " :30001"
```

两个服务都设了 `restart: unless-stopped`，宿主机重启后 docker 自动拉起。
`dual_entrypoint.sh` 作为容器主进程负责：拉驱动守护进程 → 起 A →
**等 A 完全就绪** → 起 B → `wait -n` 监听，任一实例退出就重启整个容器。

**串行启动是硬性要求**：脚本会轮询 8001 的 `/v1/models` 直到返回模型名
（最多 900s），A 没起来绝不起 B。早期版本同时拉起两个进程，一起读 NFS
权重把存储服务端卡死，整机进入 D 状态、load 647（见下方实测）。

### 权重放本地盘

compose 默认挂载 `/data1/liyanpeng/models/Qwen3.8-27B-Uncensored-INT8`
（本地 NVMe，1.4 TiB 空闲），不再依赖 NFS。拷一份权重过去即可：

```bash
mkdir -p /data1/liyanpeng/models
cp -a /mnt/storage/liyanpeng/huggingface/orcarouter/Qwen3.8-27B-Uncensored-INT8 \
      /data1/liyanpeng/models/
# 校验：md5 对比其中一个分片
md5sum /mnt/storage/.../Qwen3.8-27B-Uncensored-INT8/model-00001-of-00007.safetensors \
       /data1/liyanpeng/models/Qwen3.8-27B-Uncensored-INT8/model-00001-of-00007.safetensors
```

要用别的路径可设环境变量 `MODEL_HOST_PATH`。本地盘冷读秒级，NFS 冷读
约 116 s/片（8 片 13 分钟），开机自启必须走本地盘。

统一入口是 `http://<host>:30001/v1`，后端 8001/8002。两个实例都用
`--served-model-name qwen3.8`，客户端无感。

## 端口一览

| 端口 | 服务 | 说明 |
|---|---|---|
| 30001 | nginx | 对外统一入口，SSE 反代到后端 |
| 8001 | vLLM 进程 A | 卡 0-3，不直接对外 |
| 8002 | vLLM 进程 B | 卡 4-7，不直接对外 |

## 什么时候不该这么拆

- 追求**单请求最低延迟**：两个 TP4 的单请求速度和 TP8 持平（docs/12），
  没收益；价值在总并发和故障隔离。
- **长上下文**：每实例 KV 只有 2.13 GiB（TP8 是 7.94 GiB），单个超长
  会话放不进一个实例。拆分适合"很多个中等长度请求"。
- 两个实例共享容器的 CPU/内存，进程级隔离弱于容器级，但 NPU 侧已分开。

## 实测记录（2026-12-14）

双实例 + 统一入口已在 39 上跑通，以下是踩过的坑和最终数据。

### 坑：两个进程同时读 NFS 会把整机拖垮

第一次让 A、B 同时从 `/mnt/storage`（`192.168.250.29:/FS/nas_ai`）加载
29 GiB 权重，NFS 服务端卡住，两个进程全停在 D 状态（不可中断 IO）。
现象很有迷惑性：

- TCP 端口 22/8001 都 open，ICMP 通的，但 sshd banner 和 vLLM HTTP
  都不返回；
- `load average` 飙到 **647**，内存 235/254 GiB；
- `pkill -9` 杀不掉 D 状态进程，它们变成僵尸挂在容器主进程
  `sleep infinity` 下，父进程不 wait 就一直留着。

恢复办法：NFS 恢复后 `ls /mnt/storage/...` 能返回，再
`docker restart qwen38-910a` 让 init 回收僵尸，内存立刻从 235 GiB 降到
16 GiB，load 逐步回落。**关键是串行启动**：等 A 完全就绪再起 B，
第二个进程读的是页缓存，既快又不会二次压垮 NFS。

### 坑：容器重启后驱动守护进程没了

`docker restart` 之后 `slogd`/`dmp_daemon` 不会自动拉起（entrypoint 里
的 lspci 分支在新容器里判断不一致），直接起 vLLM 会崩在
`basic_string::_S_construct null not valid`。启动前先手动补 daemon：

```bash
docker exec qwen38-910a bash -c '
  source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null || true
  for d in slogd dmp_daemon; do
    pgrep -x $d >/dev/null 2>&1 && continue
    BIN=$(find /usr/local/Ascend -type f -name $d 2>/dev/null | head -1)
    [ -n "$BIN" ] && nohup $BIN >/dev/null 2>&1 &
  done'
```

### 建议：把权重拷到本地盘

NFS 冷读约 **116 s/片**，8 片要 13 分钟。`/data1` 有 1.4 TiB 空闲，
把 INT8 权重（29 GiB）拷到 `/data1/liyanpeng/models/` 后，加载只读本地
NVMe，既快又不依赖网络存储。生产环境建议这么做，把 `/data/model` 的
挂载源改到本地副本即可，其余配置不变。

### 验证结果

| 项 | 结果 |
|---|---|
| 统一入口 | `http://<host>:30001/v1` 正常，`/v1/models` 返回 qwen3.8 |
| 基础推理 | 正常，`content` 与 `reasoning` 分离（reasoning_tokens=18） |
| Function Call | 正确返回 `get_weather({"city":"北京"})` |
| 单请求速度 | 191 out tokens / 47 s ≈ **4.06 tok/s**（含首 token 延迟，与 TP4 基线一致） |
| 负载均衡 | nginx access log 显示 12 个请求严格交替到 8001/8002 |
| 稳定性 | 两实例共存时内存 106 GiB、load≈3，无崩溃 |

为便于确认分发，nginx 的 access log 格式带上了 `$upstream_addr`：

```nginx
log_format upstream_log '$remote_addr $upstream_addr $status "$request"';
access_log /var/log/nginx/access.log upstream_log;
```

`docker logs qwen38-lb` 可直接看到每个请求落到哪个后端。
verify 脚本在 `scripts/verify_dual.sh` / `verify_dual.py`。
