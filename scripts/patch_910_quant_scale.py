#!/usr/bin/env python3
"""修补 vllm-ascend 910A 量化代码，让它认 compressed-tensors 的 scale 形状。

背景：社区镜像里的 _910_legacy/quantization.py 是为 ModelSlim / 重物化
checkpoint 写的。那类 checkpoint 的 weight_scale 是一维 [N]。而
llm-compressor（compressed-tensors）导出的 int8 权重，per-channel scale 是
二维 [N, 1]。vLLM 的张量加载器会直接断言形状相等：

    assert param_data.shape == loaded_weight.shape
    AssertionError

改法只有一处：AscendLegacy910W8A8LinearMethod.create_weights 里，
has_weight_offset=False 分支注册的 weight_scale 从 [N] 改成 [N, 1]。
后面的 process_weights_after_loading 本来就会 reshape(-1)，不受影响。

这个脚本在容器里跑，改的是 site-packages 里的文件。会留一份 .orig-int8 备份。

用法：
    docker cp scripts/patch_910_quant_scale.py qwen38-910a:/data/
    docker exec qwen38-910a python3 /data/patch_910_quant_scale.py

Dockerfile 里也可以加一行 RUN python3 patch_910_quant_scale.py 固化进镜像。
"""

import sys

TARGET = (
    "/usr/local/python3.12.13/lib/python3.12/site-packages/"
    "vllm_ascend/_910_legacy/quantization.py"
)

OLD = '''            else:
                _register_scale(
                    "weight_scale",
                    torch.float32,
                    (self.output_size_per_partition,),
                )'''

NEW = '''            else:
                # compressed-tensors (llm-compressor) W8A8 checkpoints keep
                # per-channel scales as [N, 1] instead of the flat [N] used
                # by the ModelSlim rematerializer.  Match the checkpoint
                # layout so the TP loader's shape assertion passes; the
                # dequant path reshapes the scale flat later anyway.
                _register_scale(
                    "weight_scale",
                    torch.float32,
                    (self.output_size_per_partition, 1),
                )'''


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else TARGET
    with open(path, encoding="utf-8") as f:
        source = f.read()

    if NEW in source:
        print(f"已经打过补丁：{path}")
        return

    if OLD not in source:
        sys.exit(f"找不到目标代码段，镜像版本可能变了：{path}")

    backup = path + ".orig-int8"
    with open(backup, "w", encoding="utf-8") as f:
        f.write(source)

    with open(path, "w", encoding="utf-8") as f:
        f.write(source.replace(OLD, NEW, 1))

    print(f"补丁已应用：{path}")
    print(f"原文件备份：{backup}")


if __name__ == "__main__":
    main()
