#!/usr/bin/env python3
"""把 llm-compressor 的 W8A8 int8 权重整理成 910A 能直接读的形式。

llm-compressor 导出的 checkpoint 里，量化信息写在 config.json 的
quantization_config 中（compressed-tensors 格式）。910A 的 vllm-ascend
不走这套配置，它自己的 --quantization ascend 读的是 ModelSlim 风格的
quant_model_description.json。本脚本做两件事：

1. 扫描所有 safetensors 分片，找出 dtype 为 I8 的 weight，写出
   quant_model_description.json，把每个量化层标成 W8A8。
2. 把 config.json 里的 quantization_config 移走（备份成
   config.json.orig）。不这么做的话，vLLM 会报 "Quantization method
   specified in the model config (compressed-tensors) does not match
   ... (ascend)"。

两个文件都写在权重目录里，不改任何 safetensors。

用法：
    python3 scripts/prepare_int8.py /path/to/Qwen3.8-27B-Uncensored-INT8

在宿主机上跑就行，不需要进容器。
"""

import argparse
import json
import os
import struct
import sys
from collections import Counter


def read_shard_header(path):
    """只读 safetensors 头部，不碰权重数据。"""
    with open(path, "rb") as f:
        length = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(length))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("model_dir", help="INT8 权重目录")
    ap.add_argument(
        "--desc-name",
        default="quant_model_description.json",
        help="输出的描述文件名，默认 quant_model_description.json",
    )
    args = ap.parse_args()

    model_dir = os.path.abspath(args.model_dir)
    if not os.path.isdir(model_dir):
        sys.exit(f"目录不存在：{model_dir}")

    shards = sorted(
        os.path.join(model_dir, name)
        for name in os.listdir(model_dir)
        if name.endswith(".safetensors") and not name.startswith("model-extra")
    )
    if not shards:
        sys.exit(f"没找到 safetensors 分片：{model_dir}")

    desc = {}
    for shard in shards:
        for name, meta in read_shard_header(shard).items():
            if name == "__metadata__":
                continue
            if meta.get("dtype") == "I8" and name.endswith(".weight"):
                desc[name] = "W8A8"

    if not desc:
        sys.exit("分片里没有 I8 权重，确认是不是 llm-compressor 的 int8 checkpoint")

    desc_path = os.path.join(model_dir, args.desc_name)
    with open(desc_path, "w", encoding="utf-8") as f:
        json.dump(desc, f, indent=2, ensure_ascii=False)

    config_path = os.path.join(model_dir, "config.json")
    with open(config_path, encoding="utf-8") as f:
        config = json.load(f)

    quant_cfg = config.pop("quantization_config", None)
    if quant_cfg is not None:
        backup = config_path + ".orig"
        if not os.path.exists(backup):
            with open(backup, "w", encoding="utf-8") as f:
                json.dump({"quantization_config": quant_cfg}, f, indent=2)
                f.write("\n")
        with open(config_path, "w", encoding="utf-8") as f:
            json.dump(config, f, indent=2, ensure_ascii=False)
            f.write("\n")

    kinds = Counter()
    for name in desc:
        parts = name.split(".")
        # model.language_model.layers.N.<kind>.weight
        kinds[".".join(parts[4:-1]) if len(parts) > 5 else name] += 1

    print(f"描述文件：{desc_path}")
    print(f"W8A8 层数：{len(desc)}")
    for kind, count in sorted(kinds.items()):
        print(f"  {kind}: {count}")
    if quant_cfg is not None:
        print(f"原始量化配置备份：{config_path}.orig")
        print(f"已从 config.json 移除 quant_method={quant_cfg.get('quant_method')}")
    else:
        print("config.json 没有 quantization_config，无需改动")


if __name__ == "__main__":
    main()
