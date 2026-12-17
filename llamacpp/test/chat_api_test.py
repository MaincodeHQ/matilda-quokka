"""Checks the embedded chat template through an OpenAI-compatible /v1/chat/completions endpoint.

Usage: python chat_api_test.py http://127.0.0.1:8080 [out.json]
Cases: thinking off, thinking on (reasoning returned separately), and a tool call.
"""
import json
import sys
import urllib.request

BASE = sys.argv[1].rstrip("/")
TOOLS = [{"type": "function", "function": {
    "name": "get_weather", "description": "Current weather for a city",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "unit": {"type": "string", "enum": ["c", "f"]}},
                   "required": ["city"]}}}]


def chat(body):
    body = {"model": "matilda-quokka-1", "temperature": 1.0, "top_p": 0.95, "top_k": 20, "seed": 0, **body}
    req = urllib.request.Request(f"{BASE}/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=1800) as r:
        return json.load(r)["choices"][0]


def main():
    results, ok = {}, True
    q = [{"role": "user", "content": "What is 17 * 23? Reply with the number only."}]

    c = chat({"messages": q, "max_tokens": 64, "chat_template_kwargs": {"enable_thinking": False}})
    m = c["message"]
    passed = "391" in (m.get("content") or "") and not m.get("reasoning_content")
    results["thinking_off"] = {"pass": passed, "message": m, "finish_reason": c["finish_reason"]}

    c = chat({"messages": q, "max_tokens": 4096, "chat_template_kwargs": {"enable_thinking": True, "reasoning_effort": "low"}})
    m = c["message"]
    passed = bool(m.get("reasoning_content")) and "391" in (m.get("content") or "") and "<think>" not in (m.get("content") or "")
    results["thinking_on"] = {"pass": passed, "message": m, "finish_reason": c["finish_reason"]}

    msgs = [{"role": "user", "content": "What's the weather in Melbourne right now, in celsius?"}]
    c = chat({"messages": msgs, "tools": TOOLS, "max_tokens": 4096, "chat_template_kwargs": {"enable_thinking": False}})
    m = c["message"]
    calls = m.get("tool_calls") or []
    passed = len(calls) == 1 and calls[0]["function"]["name"] == "get_weather" and \
        "melbourne" in json.loads(calls[0]["function"]["arguments"]).get("city", "").lower()
    results["tool_call"] = {"pass": passed, "message": m, "finish_reason": c["finish_reason"]}

    if passed:
        msgs += [m, {"role": "tool", "tool_call_id": calls[0].get("id", "0"), "content": json.dumps({"temp_c": 18, "sky": "light rain"})}]
        c = chat({"messages": msgs, "tools": TOOLS, "max_tokens": 4096, "chat_template_kwargs": {"enable_thinking": False}})
        m = c["message"]
        passed = "18" in (m.get("content") or "") and not m.get("tool_calls")
        results["tool_result"] = {"pass": passed, "message": m, "finish_reason": c["finish_reason"]}

    for k, v in results.items():
        ok &= v["pass"]
        print(f"{k}: {'PASS' if v['pass'] else 'FAIL'} {json.dumps(v['message'])[:300]}")
    if len(sys.argv) > 2:
        json.dump(results, open(sys.argv[2], "w"), indent=1)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
