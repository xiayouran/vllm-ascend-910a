#!/usr/bin/env python3
"""验证统一入口(30001)的推理、能力、负载均衡与测速。"""
import json
import time
import urllib.request

BASE = "http://127.0.0.1:30001/v1"


def post(path, payload, timeout=120):
    data = json.dumps(payload).encode()
    req = urllib.request.Request(
        BASE + path,
        data=data,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read().decode()


def chat(messages, **kw):
    payload = {"model": "qwen3.8", "messages": messages, "max_tokens": 128}
    payload.update(kw)
    return json.loads(post("/chat/completions", payload))


def main():
    print("=== 1. 基础推理 ===")
    r = chat([{"role": "user", "content": "用一句话解释什么是负载均衡。"}])
    print("content:", r["choices"][0]["message"]["content"][:200])

    print("\n=== 2. Function Call ===")
    tools = [{
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "查询天气",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        },
    }]
    r = chat(
        [{"role": "user", "content": "北京天气怎么样?"}],
        tools=tools,
    )
    msg = r["choices"][0]["message"]
    print("tool_calls:", json.dumps(msg.get("tool_calls"), ensure_ascii=False)[:300])

    print("\n=== 3. 思考分离 ===")
    r = chat([{"role": "user", "content": "1+1等于几?请思考后回答。"}])
    msg = r["choices"][0]["message"]
    print("reasoning:", str(msg.get("reasoning_content"))[:150])
    print("content:", str(msg.get("content"))[:150])

    print("\n=== 4. 测速(单请求,32->256 tokens) ===")
    t0 = time.time()
    r = chat(
        [{"role": "user", "content": "写一段关于秋天的短文,至少200字。"}],
        max_tokens=256,
        temperature=0.7,
    )
    dt = time.time() - t0
    usage = r["usage"]
    out = usage["completion_tokens"]
    print(f"out_tokens={out} elapsed={dt:.1f}s speed={out/dt:.2f} tok/s")

    print("\n=== 5. 负载均衡分发(10 次 /v1/models 的 created 时间戳) ===")
    stamps = set()
    for _ in range(10):
        r = json.loads(post("/models", None, timeout=5)) if False else None
        req = urllib.request.Request(BASE + "/models")
        with urllib.request.urlopen(req, timeout=5) as resp:
            d = json.loads(resp.read().decode())
        stamps.add(d["data"][0]["created"])
    print("distinct created stamps:", len(stamps), sorted(stamps)[:4])


if __name__ == "__main__":
    main()
