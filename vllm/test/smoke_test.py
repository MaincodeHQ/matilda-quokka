#!/usr/bin/env python3
"""Smoke test for a Matilda Quokka 1 vLLM server. Standard library only.

  python3 smoke_test.py --base-url http://localhost:8000 [--greedy-out greedy.json] [--greedy-ref ref.json]
"""
import argparse
import concurrent.futures as cf
import json
import sys
import time
import urllib.request

SAMPLING = {"temperature": 1.0, "top_p": 0.95, "top_k": 20}
GREEDY_PROMPTS = [
    "Explain in three sentences why the sky is blue.",
    "Write a Python function that returns the n-th Fibonacci number iteratively.",
    "What is the capital of Australia, and when did it become the capital?",
    "List the first ten prime numbers and their sum.",
    "A bat and a ball cost 1.10 in total. The bat costs 1.00 more than the ball. How much does the ball cost?",
]
WEATHER_TOOL = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the current weather for a city.",
        "parameters": {
            "type": "object",
            "properties": {
                "city": {"type": "string", "description": "City name"},
                "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
            },
            "required": ["city"],
        },
    },
}

failures = []


def call(base, path, body=None, timeout=1800):
    req = urllib.request.Request(base + path, data=None if body is None else json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def check(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f": {detail}" if detail else ""), flush=True)
    if not ok:
        failures.append(name)


def reasoning_of(msg):
    return msg.get("reasoning_content") or msg.get("reasoning")


def chat(base, model, messages, **kw):
    return call(base, "/v1/chat/completions", {"model": model, "messages": messages, **SAMPLING, **kw})


def short(s, n=160):
    s = (s or "").replace("\n", " ")
    return s if len(s) <= n else s[:n] + "..."


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://localhost:8000")
    ap.add_argument("--greedy-out")
    ap.add_argument("--greedy-ref")
    ap.add_argument("--greedy-only", action="store_true")
    ap.add_argument("--greedy-tokens", type=int, default=512)
    ap.add_argument("--throughput-requests", type=int, default=32)
    a = ap.parse_args()
    base = a.base_url.rstrip("/")

    models = call(base, "/v1/models")
    model = models["data"][0]["id"]
    check("/v1/models", bool(model), f"id={model} max_model_len={models['data'][0].get('max_model_len')}")

    if not a.greedy_only:
        q = [{"role": "user", "content": "What is 17 * 23? Answer with the number only."}]
        r = chat(base, model, q, max_tokens=8192)
        m = r["choices"][0]["message"]
        check("thinking on: reasoning separated", bool(reasoning_of(m)) and "<think>" not in (m.get("content") or "")
              and "</think>" not in (m.get("content") or ""),
              f"reasoning {len(reasoning_of(m) or '')} chars, content={short(m.get('content'))!r}")
        check("thinking on: correct answer", "391" in (m.get("content") or ""))

        r = chat(base, model, q, max_tokens=1024, chat_template_kwargs={"enable_thinking": False})
        m = r["choices"][0]["message"]
        check("thinking off (chat_template_kwargs)", not reasoning_of(m) and "391" in (m.get("content") or ""),
              f"reasoning={reasoning_of(m)!r} content={short(m.get('content'))!r} completion_tokens={r['usage']['completion_tokens']}")

        toks = {}
        for effort in ("low", "xhigh"):
            r = chat(base, model, q, max_tokens=8192, reasoning_effort=effort)
            toks[effort] = (r["usage"]["prompt_tokens"], r["usage"]["completion_tokens"])
        check("reasoning_effort reaches the chat template", toks["low"][0] != toks["xhigh"][0],
              f"(prompt, completion) tokens low={toks['low']} xhigh={toks['xhigh']}")

        msgs = [{"role": "user", "content": "What's the weather like in Melbourne right now? Use the tool."}]
        r = chat(base, model, msgs, tools=[WEATHER_TOOL], tool_choice="auto", max_tokens=8192)
        m = r["choices"][0]["message"]
        tcs = m.get("tool_calls") or []
        ok = bool(tcs) and tcs[0]["function"]["name"] == "get_weather" and r["choices"][0]["finish_reason"] == "tool_calls"
        args = json.loads(tcs[0]["function"]["arguments"]) if tcs else {}
        check("tool call returned as structured tool_calls", ok and "melbourne" in json.dumps(args).lower(),
              f"finish_reason={r['choices'][0]['finish_reason']} calls={[(t['function']['name'], t['function']['arguments']) for t in tcs]} content={short(m.get('content'))!r}")
        if tcs:
            msgs += [{"role": "assistant", "content": m.get("content") or "", "tool_calls": tcs},
                     {"role": "tool", "tool_call_id": tcs[0]["id"],
                      "content": json.dumps({"city": "Melbourne", "temperature_c": 17, "condition": "light rain"})}]
            r = chat(base, model, msgs, tools=[WEATHER_TOOL], max_tokens=8192)
            m = r["choices"][0]["message"]
            c = m.get("content") or ""
            check("follow-up turn uses the tool result", "17" in c and not m.get("tool_calls"), f"content={short(c)!r}")

    greedy = []
    for i, p in enumerate(GREEDY_PROMPTS):
        # The last prompt runs with thinking on, so the reasoning path is compared too.
        thinking = i == len(GREEDY_PROMPTS) - 1
        r = call(base, "/v1/chat/completions", {"model": model, "messages": [{"role": "user", "content": p}],
                                                "temperature": 0.0, "max_tokens": a.greedy_tokens, "logprobs": True,
                                                "chat_template_kwargs": {"enable_thinking": thinking}})
        greedy.append([t["token"] for t in r["choices"][0]["logprobs"]["content"]])
    print(f"greedy: {[len(g) for g in greedy]} tokens per prompt", flush=True)
    if a.greedy_out:
        json.dump({"prompts": GREEDY_PROMPTS, "tokens": greedy}, open(a.greedy_out, "w"))
    if a.greedy_ref:
        ref = json.load(open(a.greedy_ref))["tokens"]
        for i, (g, rg) in enumerate(zip(greedy, ref)):
            n = next((k for k, (x, y) in enumerate(zip(g, rg)) if x != y), min(len(g), len(rg)))
            check(f"greedy prompt {i} matches reference token for token", g == rg,
                  f"{len(g)} vs {len(rg)} tokens, first difference at {n if g != rg else '-'}")

    if a.throughput_requests and not a.greedy_only:
        body = {"model": model, "messages": [{"role": "user", "content": "Write a long story about a quokka."}],
                **SAMPLING, "max_tokens": 1024, "ignore_eos": True, "chat_template_kwargs": {"enable_thinking": False}}
        t = time.time()
        r = call(base, "/v1/chat/completions", body)
        dt = time.time() - t
        print(f"throughput: single stream {r['usage']['completion_tokens'] / dt:.1f} tok/s "
              f"({r['usage']['completion_tokens']} tokens in {dt:.1f} s, including prefill)", flush=True)
        n = a.throughput_requests
        t = time.time()
        with cf.ThreadPoolExecutor(n) as ex:
            rs = list(ex.map(lambda _: call(base, "/v1/chat/completions", body), range(n)))
        dt = time.time() - t
        tot = sum(x["usage"]["completion_tokens"] for x in rs)
        print(f"throughput: {n} concurrent streams {tot / dt:.1f} tok/s aggregate ({tot} tokens in {dt:.1f} s)", flush=True)

    print("RESULT:", "ALL PASS" if not failures else f"{len(failures)} FAILED: {failures}")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
