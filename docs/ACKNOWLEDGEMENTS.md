# 致谢

本笔记能完成，站在了很多先行者的肩膀上。感谢以下个人或项目：

## 核心参考

- **seeshem（CSDN 博主「大海里的猴儿」）** —— 最重要的一条线索。他在 910A 上跑通了 Qwen3.6-35B-A3B 和 Qwen3.8-27B，并把定制镜像发布在 ModelScope。没有他的工作，这条路根本走不通。
  - 部署实录：https://blog.csdn.net/weixin_50005386/article/details/170870632
  - 权重镜像说明：https://ai6s.net/6b0cd44c40858c2d881ed0e1.html
  - 定制镜像：https://www.modelscope.cn/models/seeshem/Qwen3.6-35B-A3B-w8a8-vllm-ascend910a

- **shirwy** —— 社区 910A fork `vllm-ascend-910a` 的作者，提供了基于 v0.9.1rc1 + CANN 8.1 的适配参考。
  - https://github.com/shirwy/vllm-ascend-910a

## 上游项目

- **vllm-project/vllm** —— 高性能 LLM 推理引擎。
- **vllm-project/vllm-ascend** —— vLLM 的昇腾后端。
- **Ascend / CANN** —— 华为昇腾软件栈。
- **Qwen 团队（阿里巴巴）** —— Qwen3.5 / Qwen3.8 系列模型。
- **ModelScope（魔搭）** —— 模型与镜像托管平台。

## 说明

本文记录的排查过程、插桩诊断、参数组合与实测数据是本次适配的独立工作；但**关键路线（定制镜像 + MTP 投机解码）直接来自上述先行者的公开分享**。在此一并致谢。

如果这份笔记帮你少走了弯路，欢迎给上述项目点个 star。
