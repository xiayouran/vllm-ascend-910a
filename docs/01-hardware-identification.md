# 芯片识别：显示 910B，实际是 910A

## 现象

`npu-smi info` 里 Chip Name 写的是 Ascend 910B。按 910B 部署，全部失败。

## 真实身份

| 判据 | 值 |
|---|---|
| npu-smi Chip Name | 910B（不准）|
| runtime soc enum | 104 |
| HBM | 32 GB，910B 一般是 40/64GB |
| Aicore 数量 | 30 |
| Compatibility | NOT SUPPORT |
| 固件 | 9.0.0.0.205 |

soc enum 104 说明这是 A 系列衍生型号，就是 910A。npu-smi 那个字符串不能信。

## 命名为什么乱

华为 910 系列有几个容易混的名字：Ascend910B（不带数字）、910ProB、910PremiumA，这些其实都是 A 系列，不是 910B。npu-smi 在部分固件上会误报，官方 issue #587 有人讨论过。

判断芯片要看 `torch_npu.npu.get_soc_version()` 的返回值和 HBM 容量，不要看 npu-smi 的字符串。

## 为什么要较真

不同 soc 走完全不同的算子路径：

- soc 104（910A）：CANN 8.0 有算子库，CANN 9.3 没有。
- soc 910b/910b2（910B）：CANN 9.3 有完整算子库。

误判成 910B 用了官方 v0.34 镜像的话，GE 会从设备读到真实 soc=104，去查 `config/ascend910/`，发现是空的，算子全部 build 失败。

## 查的方法

```bash
npu-smi info                          # Chip Name，可能不准
npu-smi info -t board -i 0            # 看 HBM 容量

# 容器内，torch_npu 读到的是真实 soc
python3 -c "import torch_npu; print(torch_npu.npu.get_soc_version())"   # 104
```
