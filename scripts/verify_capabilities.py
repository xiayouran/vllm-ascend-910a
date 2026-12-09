import json, urllib.request, time, sys

URL = "http://localhost:8000/v1/chat/completions"
MODEL = "qwen3.8"

# 等待就绪
for i in range(60):
    try:
        r = urllib.request.urlopen("http://localhost:8000/v1/models", timeout=3)
        if r.status == 200:
            print(f"[READY after ~{i*5}s]")
            break
    except Exception:
        pass
    time.sleep(5)
else:
    print("TIMEOUT waiting for service")
    sys.exit(1)

tools = [{
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "获取指定城市的当前天气信息",
        "parameters": {
            "type": "object",
            "properties": {
                "city": {"type": "string", "description": "城市名称"},
                "unit": {"type": "string", "enum": ["celsius", "fahrenheit"], "description": "温度单位"}
            },
            "required": ["city"],
        },
    },
}]

def call(messages, tools=None, extra=None, tag=""):
    p = {"model": MODEL, "messages": messages, "max_tokens": 300, "temperature": 0}
    if tools is not None: p["tools"] = tools
    if extra: p.update(extra)
    req = urllib.request.Request(URL, data=json.dumps(p).encode(), headers={"Content-Type": "application/json"})
    print(f"\n===== {tag} =====")
    try:
        with urllib.request.urlopen(req, timeout=180) as r:
            d = json.loads(r.read().decode())
    except Exception as e:
        body = e.read().decode()[:600] if hasattr(e, "read") else ""
        print("ERROR:", e, "|", body)
        return None
    msg = d["choices"][0]["message"]
    print("content:", repr((msg.get("content") or "")[:400]))
    tc = msg.get("tool_calls")
    if tc:
        print("tool_calls:", json.dumps(tc, ensure_ascii=False)[:800])
    else:
        print("tool_calls: NONE")
    print("finish_reason:", d["choices"][0].get("finish_reason"))
    return msg

# 1) 应触发工具调用
m1 = call([{"role": "user", "content": "北京今天天气怎么样？记得告诉我温度单位用摄氏度。"}],
          tools=tools, tag="1) 触发 get_weather")

# 2) 普通问答不应误触发
m2 = call([{"role": "user", "content": "中国的首都是哪里？"}],
          tools=tools, extra={"chat_template_kwargs": {"enable_thinking": False}},
          tag="2) 普通问答（不应误触发工具）")

# 3) 多工具选择
tools2 = tools + [{"type": "function", "function": {
    "name": "get_time", "description": "获取指定城市的当前时间",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
m3 = call([{"role": "user", "content": "现在纽约几点了？"}],
          tools=tools2, tag="3) 从两个工具中选 get_time")

# 4) 无 tools 参数仍正常
m4 = call([{"role": "user", "content": "1+1等于几？"}],
          extra={"chat_template_kwargs": {"enable_thinking": False}},
          tag="4) 无 tools 纯问答")

ok = bool(m1 and m1.get("tool_calls")) and bool(m3 and m3.get("tool_calls"))
print("\n=== FC 验证结果:", "PASS" if ok else "CHECK NEEDED", "===")
