#!/usr/bin/env python3
# ==============================================================================
# Qwen3.8-27B (910A) 客户端示例
# 覆盖：普通对话 / 关闭思考 / Function Call / 多模态 / 流式输出
# 仅用标准库，无第三方依赖。
# ==============================================================================
import json
import sys
import urllib.request

BASE_URL = "http://localhost:8000/v1"
MODEL = "qwen3.8"


def chat(messages, *, tools=None, enable_thinking=True, stream=False, max_tokens=512):
    """调用 Chat Completions API。"""
    payload = {
        "model": MODEL,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.6,
        "stream": stream,
        # 官方 API 参数：跳过思考过程
        "chat_template_kwargs": {"enable_thinking": enable_thinking},
    }
    if tools:
        payload["tools"] = tools

    req = urllib.request.Request(
        f"{BASE_URL}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=600) as resp:
        if not stream:
            return json.loads(resp.read().decode("utf-8"))
        # 流式：逐块 yield 文本内容
        for raw in resp:
            line = raw.decode("utf-8", errors="ignore").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            try:
                chunk = json.loads(data)
            except json.JSONDecodeError:
                continue
            delta = chunk.get("choices", [{}])[0].get("delta", {})
            if delta.get("content"):
                yield delta["content"]


def show(title, result):
    print(f"\n{'=' * 60}\n{title}\n{'-' * 60}")
    msg = result["choices"][0]["message"]
    print("content:", (msg.get("content") or "")[:500])
    if msg.get("tool_calls"):
        print("tool_calls:", json.dumps(msg["tool_calls"], ensure_ascii=False))
    print("finish_reason:", result["choices"][0].get("finish_reason"))


def demo_basic():
    r = chat([{"role": "user", "content": "请用一句话介绍量子计算"}])
    show("1. 普通对话（默认思考）", r)


def demo_no_think():
    r = chat(
        [{"role": "user", "content": "中国的首都是哪里？"}],
        enable_thinking=False,
    )
    show("2. 关闭思考（直接返回）", r)


def demo_function_call():
    tools = [{
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "获取指定城市的天气",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "城市名"},
                    "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                },
                "required": ["city"],
            },
        },
    }]
    r = chat(
        [{"role": "user", "content": "北京今天天气怎么样？用摄氏度"}],
        tools=tools,
    )
    show("3. Function Call", r)


def demo_stream():
    print(f"\n{'=' * 60}\n4. 流式输出\n{'-' * 60}")
    for text in chat(
        [{"role": "user", "content": "数到 10，每个数字之间用逗号隔开"}],
        stream=True,
        enable_thinking=False,
    ):
        print(text, end="", flush=True)
    print()


def demo_multimodal():
    """需要一张本地图片；无图片时跳过。"""
    import base64
    import os

    image_path = os.environ.get("IMAGE_PATH", "")
    if not image_path or not os.path.exists(image_path):
        print("\n[跳过多模态示例] 设置 IMAGE_PATH 环境变量指定图片路径即可启用")
        return
    with open(image_path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode()
    ext = os.path.splitext(image_path)[1].lstrip(".") or "png"
    r = chat([{
        "role": "user",
        "content": [
            {"type": "image_url", "image_url": {"url": f"data:image/{ext};base64,{b64}"}},
            {"type": "text", "text": "描述这张图片的内容"},
        ],
    }])
    show("5. 多模态图片理解", r)


def main():
    # 先探测服务
    try:
        with urllib.request.urlopen(f"{BASE_URL}/models", timeout=5) as resp:
            models = json.loads(resp.read().decode())
            print("服务可用，模型:", [m["id"] for m in models.get("data", [])])
    except Exception as e:
        print(f"❌ 服务不可用（{BASE_URL}）: {e}")
        print("请先执行: docker compose up -d")
        sys.exit(1)

    demos = {
        "basic": demo_basic,
        "no_think": demo_no_think,
        "fc": demo_function_call,
        "stream": demo_stream,
        "mm": demo_multimodal,
    }
    targets = sys.argv[1:] or list(demos)
    for name in targets:
        if name in demos:
            demos[name]()
        else:
            print(f"未知示例: {name}（可选: {', '.join(demos)}）")


if __name__ == "__main__":
    main()
