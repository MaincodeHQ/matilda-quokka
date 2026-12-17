"""Functional checks against an OpenAI-compatible server: chat, thinking on/off, reasoning separation, tool calling.

Usage: check_server.py <base url, e.g. http://127.0.0.1:18471> <output json>
"""
import json
import sys
import urllib.request

MODEL = "matilda-quokka-1"


def post(base, path, body):
    req = urllib.request.Request(base + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=1200) as r:
        return json.load(r)


def chat(base, messages, **kw):
    body = {"model": MODEL, "messages": messages, "temperature": 1.0, "top_p": 0.95, "top_k": 20, "max_tokens": 4096}
    body.update(kw)
    return post(base, "/v1/chat/completions", body)


TOOLS = [{"type": "function", "function": {
    "name": "get_weather", "description": "Current weather for a city.",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "unit": {"type": "string", "enum": ["c", "f"]}},
                   "required": ["city"]}}}]


def main(base, out):
    results = {}
    q = [{"role": "user", "content": "What is 17 * 23? Answer with the number only."}]

    r = chat(base, q)
    m = r["choices"][0]["message"]
    results["thinking_on"] = {"content": m.get("content"), "reasoning": m.get("reasoning_content") or m.get("reasoning"),
                              "finish": r["choices"][0]["finish_reason"], "usage": r.get("usage")}
    results["thinking_on"]["ok"] = bool(results["thinking_on"]["reasoning"]) and "391" in (m.get("content") or "") \
        and "<think>" not in (m.get("content") or "") and "</think>" not in (m.get("content") or "")

    r = chat(base, q, chat_template_kwargs={"enable_thinking": False})
    m = r["choices"][0]["message"]
    results["thinking_off"] = {"content": m.get("content"), "reasoning": m.get("reasoning_content") or m.get("reasoning"),
                               "finish": r["choices"][0]["finish_reason"]}
    results["thinking_off"]["ok"] = "391" in (m.get("content") or "") and not results["thinking_off"]["reasoning"]

    r = chat(base, [{"role": "user", "content": "What's the weather in Melbourne right now? Use celsius."}], tools=TOOLS)
    m = r["choices"][0]["message"]
    calls = m.get("tool_calls") or []
    results["tool_call"] = {"content": m.get("content"), "tool_calls": calls, "finish": r["choices"][0]["finish_reason"]}
    try:
        args = json.loads(calls[0]["function"]["arguments"])
        results["tool_call"]["ok"] = calls[0]["function"]["name"] == "get_weather" and "melbourne" in args.get("city", "").lower()
    except (IndexError, KeyError, ValueError):
        results["tool_call"]["ok"] = False

    if calls:
        follow = [{"role": "user", "content": "What's the weather in Melbourne right now? Use celsius."},
                  {"role": "assistant", "content": m.get("content") or "", "tool_calls": calls},
                  {"role": "tool", "tool_call_id": calls[0].get("id", "call_0"), "content": json.dumps({"temp_c": 18, "sky": "light rain"})}]
        r = chat(base, follow, tools=TOOLS, chat_template_kwargs={"enable_thinking": False})
        c = r["choices"][0]["message"].get("content") or ""
        results["tool_result"] = {"content": c, "ok": "18" in c}

    json.dump(results, open(out, "w"), indent=1)
    for k, v in results.items():
        print(k, "OK" if v.get("ok") else "FAIL")


if __name__ == "__main__":
    main(*sys.argv[1:3])
