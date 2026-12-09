#!/usr/bin/env python3
"""Qwen3.8-27B on Ascend 910A 性能基准测试"""
import json, urllib.request, time, statistics, concurrent.futures

URL = "http://localhost:8000/v1/chat/completions"
MODEL = "qwen3.8"

def gen(prompt, max_tokens, enable_thinking=False, stream=False, timeout=300):
    payload = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0,
        "chat_template_kwargs": {"enable_thinking": enable_thinking},
        "stream": stream,
    }
    req = urllib.request.Request(URL, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        chunks = []
        first_text = None
        for raw in r:
            line = raw.decode("utf-8", errors="ignore").strip()
            if not line.startswith("data:"): continue
            data = line[5:].strip()
            if data == "[DONE]": break
            try: d = json.loads(data)
            except Exception: continue
            delta = d.get("choices", [{}])[0].get("delta", {})
            text = delta.get("content") or ""
            if text:
                if first_text is None: first_text = time.perf_counter()
                chunks.append(text)
        t1 = time.perf_counter()
    return {"ttft": (first_text - t0) if first_text else 0,
            "e2e": t1 - t0,
            "chars": sum(len(c) for c in chunks),
            "text": "".join(chunks)}

print("=" * 62)
print("Qwen3.8-27B @ Ascend 910A x8 (TP=8) 性能基准")
print("配置: MTP 投机解码(num_spec=3) + BF16->FP16 + enforce-eager")
print("=" * 62)

# ---------- 1. 单请求延迟/吞吐（非流式，按 usage 计 token） ----------
print("\n[1] 单请求生成性能（关闭思考）")
for max_tok in [64, 128, 256, 512]:
    payload = {"model": MODEL, "messages": [{"role": "user", "content": "请写一段关于人工智能的短文，不少于200字。"}],
               "max_tokens": max_tok, "temperature": 0,
               "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(URL, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=300) as r:
        d = json.loads(r.read().decode())
    dt = time.perf_counter() - t0
    out = d.get("usage", {}).get("completion_tokens", 0)
    print(f"  max_tokens={max_tok:4d}  输出={out:4d} tok  耗时={dt:6.2f}s  吞吐={out/dt:6.2f} tok/s")

# ---------- 2. 流式 TTFT / TPOT ----------
print("\n[2] 流式首 Token 延迟(TTFT) 与每 Token 延迟(TPOT)")
for max_tok in [64, 256]:
    lat = []
    for _ in range(3):
        r = gen("请数从1到100，逐个数字列出来。", max_tok, stream=True)
        lat.append(r)
    ttfts = [x["ttft"] for x in lat if x["ttft"] > 0]
    print(f"  max_tokens={max_tok:4d}  TTFT avg={statistics.mean(ttfts):.3f}s  "
          f"E2E avg={statistics.mean([x['e2e'] for x in lat]):.2f}s  "
          f"字符数 avg={statistics.mean([x['chars'] for x in lat]):.0f}")

# ---------- 3. 并发吞吐 ----------
print("\n[3] 并发吞吐（16 个不同问题，关闭思考，max_tokens=128）")
questions = [
    "中国的首都是哪里？", "1+1等于几？", "水的化学式是什么？", "太阳系最大的行星是什么？",
    "光速是多少？", "地球有几大洲？", "电脑CPU的中文名是什么？", "一年有多少天？",
    "圆周率前三位是多少？", "人类的心脏有几个心房？", "What is 2+3?", "苹果的英文名？",
    "火星是什么颜色？", "世界上最高的山峰？", "Java 是谁发明的？", "血红蛋白含什么元素？",
]
for conc in [1, 4, 8, 16]:
    qs = questions[:conc]
    def one(q):
        payload = {"model": MODEL, "messages": [{"role": "user", "content": q}],
                   "max_tokens": 128, "temperature": 0,
                   "chat_template_kwargs": {"enable_thinking": False}}
        req = urllib.request.Request(URL, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
        t0 = time.perf_counter()
        with urllib.request.urlopen(req, timeout=300) as resp:
            d = json.loads(resp.read().decode())
        dt = time.perf_counter() - t0
        return d.get("usage", {}).get("completion_tokens", 0), dt
    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=conc) as ex:
        results = list(ex.map(one, qs))
    wall = time.perf_counter() - t0
    total_out = sum(x[0] for x in results)
    print(f"  并发={conc:2d}  墙钟={wall:6.2f}s  总输出={total_out:4d} tok  "
          f"聚合吞吐={total_out/wall:7.2f} tok/s  平均延迟={statistics.mean([x[1] for x in results]):.2f}s")

print("\n[DONE]")
