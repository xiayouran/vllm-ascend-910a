# 01 · 芯片识别陷阱：显示 910B，实际 910A

## 现象

在服务器上执行 `npu-smi info`，Chip Name 显示为 **Ascend 910B**。但按 910B 的方式部署全部失败。

## 真实身份判据

| 判据 | 值 | 说明 |
|---|---|---|
| `npu-smi` Chip Name | 910B | **误报** |
| runtime soc enum | **104** | 真实 soc，torch_npu / GE 读到的值 |
| HBM 容量 | 32 GB | 910B 通常 40/64GB |
| Aicore Count | 30 | A 系列特征 |
| Compatibility | NOT SUPPORT | 官方支持矩阵里没有 |
| 固件 | 9.0.0.0.205 | — |

**结论**：这是一台 910A（A 系列衍生型号），npu-smi 的 Chip Name 不可信。

## 命名陷阱

华为昇腾 910 系列命名混乱，以下是几个容易混淆的点：

- `Ascend910B`（不带数字）、`910ProB`、`910PremiumA` 都属于 **A 系列**，不是真正的 910B。
- `npu-smi` 的 Chip Name 字段在部分固件上误报（官方 issue #587 有讨论）。
- 真正的判据应该看 **runtime soc enum**（`torch_npu.npu.get_soc_version()`）和 **HBM 容量**。

## 为什么这件事重要

不同 soc 走完全不同的算子路径：

- soc 104（910A）：CANN 8.0 有算子库，CANN 9.3 没有。
- soc 910b/910b2（910B）：CANN 9.3 有完整算子库。

如果误判为 910B 而用官方 v0.34 镜像，GE（Graph Engine）会从设备读到真实 soc=104，去查 `config/ascend910/` 算子库，发现是空的 → 所有算子 build 失败。

## 排查命令

```bash
# 宿主机侧
npu-smi info                          # Chip Name（可能误报）
npu-smi info -t board -i 0            # 看 HBM 容量

# 容器内（torch_npu 读到的真实 soc）
python3 -c "import torch_npu; print(torch_npu.npu.get_soc_version())"   # -> 104
```

## 关键教训

**永远用 runtime soc enum 判断芯片，不要只看 npu-smi 的字符串。**
