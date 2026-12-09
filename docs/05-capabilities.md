# 05 · 能力实测：思考开关 / Function Call / 多模态

三项能力都在真实服务上验证过，以下结论基于实测而非文档推断。

## 1. 关闭思考模式

官方说"可通过配置 API 参数让模型跳过思考"——这个参数就是 `chat_template_kwargs`。

### 实测结果

| 方式 | 结果 |
|---|---|
| 默认请求 | 输出带 `<think>...</think>\n\n北京`，prompt 62 tokens |
| `chat_template_kwargs: {"enable_thinking": false}` | ✅ 直接输出 `北京`，无思考，prompt 降到 22 tokens |
| `/no_think` 前缀 | ❌ 无效（这是老版 Qwen 用法，Qwen3.8 不适用）|

### 用法

```json
{
  "model": "qwen3.8",
  "messages": [{"role": "user", "content": "中国的首都是哪里？"}],
  "chat_template_kwargs": {"enable_thinking": false}
}
```

### 原理

模型自带 8952 字节的 chat template，`tokenizer_config.json` 里有：

```
{%- if enable_thinking is defined and enable_thinking is false %}
  {{- '<think>\n\n</think>\n\n' }}
```

这是原生支持，无需改服务配置。

## 2. Function Call

### ⚠️ Parser 选择：qwen3_xml（不是 hermes）

Qwen3.8 的 chat template 用的是 Qwen3 特有的 **XML 格式**：

```
<tool_call>
<function=get_weather>
<parameter=city>北京</parameter>
</function>
</tool_call>
```

镜像里的 tool parser 注册名（在 `lazy_parsers` 里）包括 `hermes`、`qwen3_xml`、`qwen3_coder` 等。**必须用 `qwen3_xml`**，否则解析失败。

> 我最初建议用 hermes，实测前先查了 chat template 格式才纠正。这是一个容易踩的坑。

### 启动参数

```bash
--enable-auto-tool-choice --tool-call-parser qwen3_xml
```

不启用时，带 `tools` 的请求会报 400：

```
"auto" tool choice requires --enable-auto-tool-choice and --tool-call-parser to be set
```

### 验证结果（4 项全 PASS）

| 测试 | 输入 | 输出 |
|---|---|---|
| 触发工具 | "北京天气，用摄氏度" + get_weather 工具 | `get_weather({"city":"北京","unit":"celsius"})`，`finish_reason=tool_calls` |
| 不误触发 | 带工具的普通问答 | 不调用工具，正常回答 |
| 工具选择 | 两个工具（天气/时间）+ "现在纽约几点" | 正确选中 `get_time({"city":"纽约"})` |
| 无工具 | 不带 tools 的纯问答 | 正常 |

### 注意

工具调用请求的 `content` 字段会残留思考文本（以 `</think>` 结尾），但 `tool_calls` 结构正确。应用层优先读 `tool_calls` 即可。若想 content 干净，可叠加 `chat_template_kwargs.enable_thinking=false`——两者不冲突。

## 3. 多模态输入

### 实测结果

| 检查 | 结果 |
|---|---|
| 视觉塔权重 | 1199 个权重键中 333 个 `visual/vision` |
| 配置 | `vision_config`、`image_token_id=248056`、`preprocessor_config.json` (Qwen3VLProcessor) |
| 实测 | 左红右蓝的分块图 → 回答 **"红色，蓝色"** ✅ |

### 用法

标准 OpenAI `image_url` 格式：

```json
{
  "model": "qwen3.8",
  "messages": [{
    "role": "user",
    "content": [
      {"type": "image_url", "image_url": {"url": "data:image/png;base64,..."}},
      {"type": "text", "text": "这张图片是什么颜色？"}
    ]
  }]
}
```

### 关于启动日志的警告

```
Disabled mm_prefix attention mode because multimodal inputs are configuration-disabled
```

这只是关闭了多模态前缀注意力的**性能优化**，不影响图像理解，无需处理。

## 组合使用

三种能力可以同时使用：

```json
{
  "model": "qwen3.8",
  "messages": [...],
  "tools": [...],
  "chat_template_kwargs": {"enable_thinking": false}
}
```

验证脚本见 `scripts/verify_capabilities.py`。
