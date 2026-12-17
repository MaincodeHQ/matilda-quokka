"""Prefill and decode speed of a running llama-server (single request, from the server's own timings).

Usage: python bench_server.py http://127.0.0.1:8080 [label] [prompt_tokens] [gen_tokens]
"""
import json
import sys
import urllib.request

base = sys.argv[1].rstrip("/")
label = sys.argv[2] if len(sys.argv) > 2 else base
n_prompt = int(sys.argv[3]) if len(sys.argv) > 3 else 2048
n_gen = int(sys.argv[4]) if len(sys.argv) > 4 else 256
words = ("the quick brown fox jumps over the lazy dog while seven wizards quietly juggle " * 400).split()
prompt = " ".join(words[: int(n_prompt * 0.95)])
body = {"prompt": prompt, "n_predict": n_gen, "temperature": 0, "ignore_eos": True, "cache_prompt": False}
req = urllib.request.Request(f"{base}/completion", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
t = json.load(urllib.request.urlopen(req, timeout=3600))["timings"]
print(json.dumps({"label": label, "prompt_tokens": t["prompt_n"], "prefill_tok_s": round(t["prompt_per_second"], 1),
                  "gen_tokens": t["predicted_n"], "decode_tok_s": round(t["predicted_per_second"], 2)}))
