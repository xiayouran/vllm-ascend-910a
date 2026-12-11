# 三个能力：思考开关、Function Call、多模态

都在跑起来的服务上试过，下面是实测结果。

## 思考内容和回答分开

默认情况下模型会先思考再回答。思考内容和回答在同一个 `content` 里，中间夹一个 `</think>`：

```
用户问"你是谁"，这是一个简单的身份询问...
就按这个回复。
</think>
你好！我是通义千问（Qwen）...
```

要拆成两个字段，启动加 `--reasoning-parser qwen3`：

```bash
--reasoning-parser qwen3
```

加完之后，思考进了 `message.reasoning`，`message.content` 只剩回答，两边都不带 `<think>` 标签：

```json
{
  "content": "\n\n1 + 1 = 2。在通常的十进制算术里，1 加 1 的结果是 2。",
  "reasoning": "用户问"1+1等于几？"。需要直接回答，注意是在十进制算术下。\n"
}
```

字段名是 `reasoning`（这个定制 vLLM 的叫法），不是新版 vLLM 的 `reasoning_content`。读的时候认准 `reasoning`。

不加这个参数的话，`reasoning` 字段是 null，思考全混在 `content` 里。这个镜像注册了 `qwen3` parser（`vllm/reasoning/__init__.py` 里），命令行 `--help` 不显示，但参数确实能用。

## 关掉思考

不想让模型思考，配 API 参数 `chat_template_kwargs`：

| 方式 | 结果 |
|---|---|
| 默认（开了 reasoning-parser） | `content` 是回答，`reasoning` 是思考，两个字段 |
| `chat_template_kwargs: {"enable_thinking": false}` | 直接输出"北京"，无思考，prompt 22 tokens，`reasoning` 为空 |
| `/no_think` 前缀 | 没用，那是老版 Qwen 的用法 |

```json
{
  "model": "qwen3.8",
  "messages": [{"role": "user", "content": "中国的首都是哪里？"}],
  "chat_template_kwargs": {"enable_thinking": false}
}
```

模型自带 8952 字节的 chat template，`tokenizer_config.json` 里有这么一段：

```
{%- if enable_thinking is defined and enable_thinking is false %}
  {{- '<think>\n\n</think>\n\n' }}
```

原生支持，不用改服务配置。

## Function Call

### parser 用 qwen3_xml

Qwen3.8 的 chat template 用的是 Qwen3 特有的 XML 格式：

```
<tool_call>
<function=get_weather>
<parameter=city>北京</parameter>
</function>
</tool_call>
```

镜像里注册了不少 tool parser（`hermes`、`qwen3_xml`、`qwen3_coder` 等），得用 `qwen3_xml`。我一开始说用 hermes，查了 chat template 才发现不对。

启动加：

```bash
--enable-auto-tool-choice --tool-call-parser qwen3_xml
```

不加的话，带 `tools` 的请求报 400：

```
"auto" tool choice requires --enable-auto-tool-choice and --tool-call-parser to be set
```

测了四个场景：

| 场景 | 结果 |
|---|---|
| "北京天气，用摄氏度" + get_weather | 调了 `get_weather({"city":"北京","unit":"celsius"})`，finish_reason=tool_calls |
| 带工具的普通问答 | 不误触发，正常回答 |
| 两个工具 + "现在纽约几点" | 选了 `get_time({"city":"纽约"})` |
| 不带 tools 的问答 | 正常 |

工具调用时 `tool_calls` 是对的。没开 reasoning-parser 的时候 `content` 会残留思考文本，开了之后 `content` 是空的，思考在 `reasoning` 里。应用层读 `tool_calls` 就行。不想出思考就加 `chat_template_kwargs.enable_thinking=false`，跟 function call 不冲突。

## 多模态

模型有完整视觉塔：1199 个权重键里 333 个是 `visual/vision`，配置里有 `vision_config`、`image_token_id=248056`，预处理用的是 Qwen3VLProcessor。

实测：给一张左红右蓝的图，回答"红色，蓝色"。

用法是标准 OpenAI 格式：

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

启动日志里有这么一行：

```
Disabled mm_prefix attention mode because multimodal inputs are configuration-disabled
```

只是关掉了多模态前缀注意力的性能优化，不影响图像理解，不用管。

## 一起用

三个可以同时用：

```json
{
  "model": "qwen3.8",
  "messages": [...],
  "tools": [...],
  "chat_template_kwargs": {"enable_thinking": false}
}
```

验证脚本在 `scripts/verify_capabilities.py`。
