# 致谢

这条路不是我一个人走出来的，记一下帮上忙的人和项目。

主要参考：

- seeshem（CSDN「大海里的猴儿」）。他在 910A 上跑通了 Qwen3.6-35B-A3B 和 Qwen3.8-27B，还把定制镜像发到了 ModelScope。没有这个镜像，这事基本没戏。
  - 部署实录：https://blog.csdn.net/weixin_50005386/article/details/170870632
  - 权重镜像说明：https://ai6s.net/6b0cd44c40858c2d881ed0e1.html
  - 定制镜像：https://www.modelscope.cn/models/seeshem/Qwen3.6-35B-A3B-w8a8-vllm-ascend910a
- shirwy，社区 910A fork 的作者，v0.9.1rc1 + CANN 8.1 那套适配有参考价值。
  - https://github.com/shirwy/vllm-ascend-910a
- INT8 适配里 patch 的那份 `_910_legacy/quantization.py`，W8A8 linear 的 int8 Cube OM 实现本身也是 seeshem 镜像里带的。`scripts/patch_910_quant_scale.py` 只改了一处 scale 形状，让 llm-compressor 的 checkpoint 能被这套实现读进去，底层算子的活还是社区代码做的。

上游项目：vllm-project/vllm、vllm-project/vllm-ascend、Ascend/CANN、阿里的 Qwen 团队、ModelScope。

排查过程、插桩诊断、参数组合和实测数据是我自己做的，但关键路线——定制镜像加 MTP 投机解码——是从上面这些人的公开分享里来的。
