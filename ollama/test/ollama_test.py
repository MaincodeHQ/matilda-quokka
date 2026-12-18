"""Checks a running Ollama with the model created from the Modelfile.

Usage: python ollama_test.py http://127.0.0.1:11434 MODEL [out.json]
Cases: /api/chat with think off, think on, a tool call and its result; with IMAGE=path (and IMAGE_EXPECT=text that the
answer must contain) also a question about that image.
"""
import base64
import json
import os
import sys
import urllib.request

BASE, MODEL = sys.argv[1].rstrip("/"), sys.argv[2]
TOOLS = [{"type": "function", "function": {
    "name": "get_weather", "description": "Current weather for a city",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "unit": {"type": "string", "enum": ["c", "f"]}},
                   "required": ["city"]}}}]


def chat(body):
    body = {"model": MODEL, "stream": False, "options": {"seed": 0, "num_predict": 4096}, **body}
    req = urllib.request.Request(f"{BASE}/api/chat", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=1800) as r:
        return json.load(r)


def main():
    res = {}
    q = [{"role": "user", "content": "What is 17 * 23? Reply with the number only."}]
    m = chat({"messages": q, "think": False})["message"]
    res["think_off"] = {"pass": "391" in m.get("content", "") and not m.get("thinking"), "message": m}
    m = chat({"messages": q, "think": True})["message"]
    res["think_on"] = {"pass": bool(m.get("thinking")) and "391" in m.get("content", "") and "<think>" not in m.get("content", ""), "message": m}
    msgs = [{"role": "user", "content": "What's the weather in Melbourne right now, in celsius?"}]
    m = chat({"messages": msgs, "tools": TOOLS, "think": False})["message"]
    calls = m.get("tool_calls") or []
    ok = len(calls) == 1 and calls[0]["function"]["name"] == "get_weather" and "melbourne" in str(calls[0]["function"]["arguments"].get("city", "")).lower()
    res["tool_call"] = {"pass": ok, "message": m}
    if ok:
        msgs += [m, {"role": "tool", "tool_name": "get_weather", "content": json.dumps({"temp_c": 18, "sky": "light rain"})}]
        m = chat({"messages": msgs, "tools": TOOLS, "think": False})["message"]
        res["tool_result"] = {"pass": "18" in m.get("content", "") and not m.get("tool_calls"), "message": m}
    if os.environ.get("IMAGE"):
        img = base64.b64encode(open(os.environ["IMAGE"], "rb").read()).decode()
        msgs = [{"role": "user", "content": os.environ.get("IMAGE_PROMPT", "Describe this image."), "images": [img]}]
        m = chat({"messages": msgs, "think": False})["message"]
        res["image"] = {"pass": os.environ.get("IMAGE_EXPECT", "").lower() in m.get("content", "").lower() and bool(m.get("content")), "message": m}
    for k, v in res.items():
        print(f"{k}: {'PASS' if v['pass'] else 'FAIL'} {json.dumps(v['message'])[:300]}")
    if len(sys.argv) > 3:
        json.dump(res, open(sys.argv[3], "w"), indent=1)
    sys.exit(0 if all(v["pass"] for v in res.values()) else 1)


if __name__ == "__main__":
    main()
