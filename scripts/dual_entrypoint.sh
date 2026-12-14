#!/bin/bash
# 同一容器里串行跑两个 TP4 实例。
# 为什么不用两个容器：这台 910A 的 NPU 是单容器独占模式，一个容器挂了卡，
# 另一个容器 import vllm_ascend_C 就会 SIGABRT（basic_string::_S_construct
# null not valid，见 docs/13）。所以让一个容器独占全部 8 卡，内部两个
# 进程用 ASCEND_RT_VISIBLE_DEVICES 分成 0-3 / 4-7 两组。
#
# 两个必须注意的点（都是踩过的坑）：
# 1. 容器重建后 slogd/dmp_daemon 不会自动起，不拉会崩在驱动初始化；
# 2. 必须串行启动：A 完全就绪再起 B。同时读权重曾把 NFS 服务端卡死，
#    整机 D 状态、load 647（见 docs/13）。
set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null || true
for d in slogd dmp_daemon; do
  pgrep -x "$d" >/dev/null 2>&1 && continue
  BIN=$(find /usr/local/Ascend -type f -name "$d" 2>/dev/null | head -1)
  [ -n "$BIN" ] && nohup "$BIN" >/dev/null 2>&1 &
done
sleep 3
echo "[dual] daemons=$(ps aux 2>/dev/null | grep -cE '[s]logd|[d]mp_daemon')"

echo "[dual] 启动实例 A: port=8001 cards=0,1,2,3"
"${SCRIPT_DIR}/serve_tp4_instance.sh" 8001 0,1,2,3 > /data/tp4_a.log 2>&1 &
PID_A=$!

A_READY=0
for i in $(seq 1 180); do
  if curl -s -m 3 http://127.0.0.1:8001/v1/models 2>/dev/null | grep -q qwen; then
    A_READY=1
    echo "[dual] A 就绪，耗时约 $((i*5))s"
    break
  fi
  if ! kill -0 "$PID_A" 2>/dev/null; then
    echo "[dual] A 提前退出，容器重启"
    exit 1
  fi
  sleep 5
done
if [ "${A_READY}" -ne 1 ]; then
  echo "[dual] A 等待超时(900s)，容器重启"
  kill "${PID_A}" 2>/dev/null || true
  exit 1
fi

echo "[dual] 启动实例 B: port=8002 cards=4,5,6,7"
"${SCRIPT_DIR}/serve_tp4_instance.sh" 8002 4,5,6,7 > /data/tp4_b.log 2>&1 &
PID_B=$!
echo "[dual] A pid=${PID_A} B pid=${PID_B}"

trap 'kill ${PID_A} ${PID_B} 2>/dev/null || true' EXIT
wait -n "${PID_A}" "${PID_B}"
echo "[dual] 一个实例退出，容器即将重启"
