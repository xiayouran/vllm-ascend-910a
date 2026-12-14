#!/usr/bin/env python3
"""给 910A 的 int8 线性层编译新形状的 ACL OM。

910A 的 W8A8 不走 aclnn 也不走运行时 TBE 编译，用的是 atc 离线编出来的
.om 文件。镜像里带的 OM 只覆盖社区当初编译的那一批形状（om_matmul.py
里的 SUPPORTED_SHAPES）。换个模型，隐藏维度或 TP 切分后的 N 不一样，
这些层就匹配不到 OM，静默回退到 FP16。

这个脚本从镜像自带的 ONNX 模板改维度，只改 tensor 的 shape，计算图
原样保留，然后调 atc 重新编译。这样编出来的 OM 和社区那批是同一套
算子结构，只是形状不同。

编译在容器里跑（需要 atc 和 ONNX 模板），但不需要占用 NPU，可以和
正在跑的服务并行。编译出来的 OM 要真正用起来，还得做两件事：
  1. 把 OM 放进镜像的 om_fused/out910a 和 om_dequant/out910a 目录；
  2. 在 om_matmul.py 的 SUPPORTED_SHAPES 里登记新形状。

用法（在容器内）：
    python3 /data/build_int8_om.py \
        --template-dir /vllm-workspace/legacy_910_plugins/legacy_910_ops \
        --out /data/work/custom-oms \
        --shapes 5120x2176,2176x5120,5120x768,768x5120

atc 的 soc_version 和 precision_mode 从镜像里已有 OM 的内嵌编译命令
读出来，写死在 DEFAULT_ATC_ARGS。如果换了 CANN 版本，先用
inspect_om.py 看一眼新 OM 里记录的参数再改这里。
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path

import onnx

# 从镜像自带 OM 的 strings 里读到的社区原始编译参数。注意 soc 是
# Ascend910A 而不是 npu-smi 显示的 910B，这一点很容易搞错。
DEFAULT_ATC_ARGS = [
    "--framework=5",
    "--soc_version=Ascend910A",
    "--input_format=ND",
    "--precision_mode=allow_fp32_to_fp16",
]

# 每个 bucket 用不同的 ONNX 模板。M=1/16 是 decode，M=512 是 prefill。
BUCKETS = [
    ("fused", 1),
    ("fused", 16),
    ("dequant", 512),
]


def template_path(template_dir: str, kind: str) -> Path:
    base = Path(template_dir)
    if kind == "fused":
        return base / "om_fused/onnx/fused_qlinear_1x5120x5120.onnx"
    return base / "om_dequant/onnx/dequant_qlinear_512x5120x5120.onnx"


def set_dims(value_info, dims):
    tensor_type = value_info.type.tensor_type
    for dim, value in zip(tensor_type.shape.dim, dims):
        dim.dim_value = value
        dim.ClearField("dim_param")


def build_one(kind: str, m: int, k: int, n: int, template_dir: str,
              out_dir: str, atc_args: list) -> bool:
    model = onnx.load(str(template_path(template_dir, kind)))
    graph = model.graph

    dims = {"x": [m, k], "w": [k, n], "ws": [n], "y": [m, n]}
    if kind == "dequant":
        dims["xs"] = [m]
    for vi in list(graph.input) + list(graph.output):
        if vi.name in dims:
            set_dims(vi, dims[vi.name])

    prefix = "fused_qlinear" if kind == "fused" else "dequant_qlinear"
    base = f"{prefix}_{m}x{k}x{n}"
    onnx_path = Path(out_dir) / f"{base}.onnx"
    om_base = str(Path(out_dir) / base)

    onnx.checker.check_model(model)
    onnx.save(model, str(onnx_path))

    input_shape = f"x:{m},{k};w:{k},{n};ws:{n}"
    if kind == "dequant":
        input_shape += f";xs:{m}"

    cmd = ["atc", f"--model={onnx_path}", f"--input_shape={input_shape}",
           f"--output={om_base}"] + atc_args
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=600)

    om_path = Path(om_base + ".om")
    ok = om_path.is_file() and om_path.stat().st_size > 0
    size = om_path.stat().st_size if ok else 0
    print(f"{base}: {'OK' if ok else 'FAIL'} ({size} bytes)", flush=True)
    if not ok:
        print("\n".join((result.stdout + result.stderr).splitlines()[-10:]))
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--template-dir", default="/vllm-workspace/legacy_910_plugins/legacy_910_ops")
    ap.add_argument("--out", default="/data/work/custom-oms")
    ap.add_argument("--shapes", required=True,
                    help="逗号分隔的 KxN 列表，例如 5120x2176,2176x5120")
    ap.add_argument("--atc-arg", action="append", default=None,
                    help="覆盖 atc 参数，可重复；不给则用社区默认值")
    args = ap.parse_args()

    shapes = []
    for item in args.shapes.split(","):
        item = item.strip()
        if not item:
            continue
        k, n = (int(x) for x in item.lower().split("x"))
        shapes.append((k, n))

    os.makedirs(args.out, exist_ok=True)
    atc_args = args.atc_arg if args.atc_arg else DEFAULT_ATC_ARGS

    failed = 0
    total = 0
    for kind, m in BUCKETS:
        print(f"=== {kind} M={m} ===", flush=True)
        for k, n in shapes:
            total += 1
            if not build_one(kind, m, k, n, args.template_dir, args.out, atc_args):
                failed += 1

    print(f"\n编译完成：{total - failed}/{total} 成功，输出在 {args.out}")
    print("下一步：把 OM 复制到镜像的 om_fused/out910a 和 om_dequant/out910a，")
    print("并在 om_matmul.py 的 SUPPORTED_SHAPES 里加上这些 (K,N)。")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
