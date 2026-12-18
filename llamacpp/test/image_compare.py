#!/usr/bin/env python3
"""Send the same image + prompt to several OpenAI-compatible servers (temperature 0) and compare the answers.

cases.json: [{"id": "chart", "image": "path/to/chart.png", "prompt": "..."}, ...]
python image_compare.py cases.json --server ref=http://host:8000/v1,model-name --server gguf=http://localhost:8080/v1 \
    --out results/image_compare.json
"""
import argparse, base64, difflib, json, mimetypes, sys, time, urllib.request


def chat(url, model, image, prompt, max_tokens, think):
    mime = mimetypes.guess_type(image)[0] or "image/png"
    data = base64.b64encode(open(image, "rb").read()).decode()
    body = {
        "model": model or "default",
        "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{data}"}},
            {"type": "text", "text": prompt}]}],
        "temperature": 0, "max_tokens": max_tokens,
        "chat_template_kwargs": {"enable_thinking": think},
    }
    req = urllib.request.Request(url.rstrip("/") + "/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    t = time.time()
    with urllib.request.urlopen(req, timeout=3600) as r:
        d = json.load(r)
    m = d["choices"][0]["message"]
    return {"content": m.get("content") or "", "reasoning": m.get("reasoning_content") or m.get("reasoning") or "",
            "finish_reason": d["choices"][0]["finish_reason"], "usage": d.get("usage"), "seconds": round(time.time() - t, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cases")
    ap.add_argument("--server", action="append", required=True, help="name=url[,model]; the first one is the reference")
    ap.add_argument("--max-tokens", type=int, default=300)
    ap.add_argument("--think", action="store_true")
    ap.add_argument("--out")
    a = ap.parse_args()
    servers = []
    for s in a.server:
        name, rest = s.split("=", 1)
        url, _, model = rest.partition(",")
        servers.append((name, url, model))
    results = []
    for c in json.load(open(a.cases)):
        row = {"id": c["id"], "prompt": c["prompt"], "answers": {}}
        for name, url, model in servers:
            row["answers"][name] = chat(url, model, c["image"], c["prompt"], a.max_tokens, a.think)
        ref = row["answers"][servers[0][0]]["content"]
        for name, _, _ in servers[1:]:
            out = row["answers"][name]["content"]
            n = next((i for i, (x, y) in enumerate(zip(ref, out)) if x != y), min(len(ref), len(out)))
            row["answers"][name]["identical_to_ref"] = out == ref
            row["answers"][name]["common_prefix_chars"] = n
            row["answers"][name]["similarity"] = round(difflib.SequenceMatcher(None, ref, out).ratio(), 3)
        results.append(row)
        print(json.dumps({"id": c["id"], **{k: {kk: v.get(kk) for kk in ("identical_to_ref", "common_prefix_chars", "similarity", "seconds")}
                                            for k, v in row["answers"].items()}}), flush=True)
    if a.out:
        json.dump(results, open(a.out, "w"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    sys.exit(main())
