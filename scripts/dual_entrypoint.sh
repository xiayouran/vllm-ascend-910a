#!/bin/bash
# 同一容器里跑两个 TP4 实例。
# 为什么不用两个容器：这台 910A 的 NPU 是单容器独占模式，一个容器挂了卡，
# 另一个容器 import vllm_ascend_C 就会 SIGABRT（basic_string::_S_construct
# null not valid，见 docs/13）。所以让一个容器独占全部 8 卡，内部两个
# 进程用 ASCEND_RT_VISIBLE_DEVICES 分成 0-3 / 4-7 两组。
set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

echo "[dual] 启动实例 A: port=8001 cards=0,1,2,3"
"${SCRIPT_DIR}/serve_tp4_instance.sh" 8001 0,1,2,3 > /data/tp4_a.log 2>&1 &
PID_A=$!

echo "[dual] 启动实例 B: port=8002 cards=4,5,6,7"
"${SCRIPT_DIR}/serve_tp4_instance.sh" 8002 4,5,6,7 > /data/tp4_b.log 2>&1 &
PID_B=$!

echo "[dual] A pid=${PID_A} B pid=${PID_B}"

# 任一进程退出就退出容器，让 restart 策略拉起整个容器重建两个实例
trap 'kill ${PID_A} ${PID_B} 2>/dev/null || true' EXIT
wait -n ${PID_A} ${PID_B}
echo "[dual] 一个实例退出，容器即将重启"
