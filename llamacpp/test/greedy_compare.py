"""Greedy completions from the same prompt token ids on several servers, compared token for token.

Usage:
  python greedy_compare.py --tokenizer MODEL_DIR --out results.json \
      --vllm ref=http://127.0.0.1:8000 --llama bf16=http://127.0.0.1:8080 --llama q8=http://127.0.0.1:8081
The first server is the reference. vLLM is queried through /v1/completions, llama-server through /completion.
"""
import argparse
import json
import math
import urllib.request

from transformers import AutoTokenizer

PROMPTS = [
    ("capital-nothink", False, [{"role": "user", "content": "What is the capital of Australia? Answer in one sentence."}]),
    ("code-nothink", False, [{"role": "user", "content": "Write a Python function that returns the n-th Fibonacci number iteratively."}]),
    ("story-nothink", False, [{"role": "system", "content": "You are a concise assistant."},
                              {"role": "user", "content": "Explain in three sentences why the sky is blue."}]),
    ("math-think", True, [{"role": "user", "content": "A train travels 120 km in 1.5 hours. What is its average speed in km/h?"}]),
    ("logic-think", True, [{"role": "user", "content": "If all bloops are razzies and all razzies are lazzies, are all bloops lazzies?"}]),
]


def post(url, body):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=3600) as r:
        return json.load(r)


def run_vllm(base, ids, n, model):
    r = post(f"{base}/v1/completions", {"model": model, "prompt": ids, "max_tokens": n, "temperature": 0,
                                         "logprobs": 5, "return_tokens_as_token_ids": True, "skip_special_tokens": False})
    lp = r["choices"][0]["logprobs"]
    toks = [int(t.split(":")[1]) for t in lp["tokens"]]
    tops = [{int(k.split(":")[1]): v for k, v in d.items()} for d in lp["top_logprobs"]]
    return toks, tops


def run_llama(base, ids, n):
    r = post(f"{base}/completion", {"prompt": ids, "n_predict": n, "temperature": 0, "top_k": 1, "n_probs": 5,
                                    "cache_prompt": False, "samplers": ["top_k"], "return_tokens": True})
    toks = r["tokens"]
    # llama-server holds back probabilities of tokens that end inside a UTF-8 character; align by token id
    probs, tops, j = r.get("completion_probabilities", []), [], 0
    for t in toks:
        if j < len(probs) and probs[j]["id"] == t:
            tops.append({x["id"]: x["logprob"] for x in probs[j]["top_logprobs"]})
            j += 1
        else:
            tops.append({})
    return toks, tops


def compare(ref, other):
    rt, rtop = ref
    ot, otop = other
    n = 0
    while n < min(len(rt), len(ot)) and rt[n] == ot[n]:
        n += 1
    deltas = [abs(rtop[i][rt[i]] - otop[i][rt[i]]) for i in range(n) if rt[i] in rtop[i] and rt[i] in otop[i]]
    out = {"match_prefix": n, "ref_len": len(rt), "other_len": len(ot), "exact": rt == ot,
           "mean_abs_dlogprob": sum(deltas) / len(deltas) if deltas else None,
           "max_abs_dlogprob": max(deltas) if deltas else None}
    if n < min(len(rt), len(ot)):
        a, b = rt[n], ot[n]
        out["diverge"] = {"pos": n, "ref_tok": a, "other_tok": b,
                          "ref_margin": rtop[n].get(a, math.nan) - rtop[n].get(b, -math.inf),
                          "other_margin": otop[n].get(b, math.nan) - otop[n].get(a, -math.inf)}
    return out


def resync(ref, ids, run):
    """Teacher-forced greedy agreement: after each divergence, continue from the reference prefix."""
    rt, rtop = ref
    pos, diverges, agree = 0, [], 0
    while pos < len(rt):
        ot, otop = run(ids + rt[:pos], len(rt) - pos)
        n = 0
        while n < min(len(ot), len(rt) - pos) and ot[n] == rt[pos + n]:
            n += 1
        agree += n
        pos += n
        if pos >= len(rt):
            break
        if n >= len(ot):
            diverges.append({"pos": pos, "other_stopped": True})
            break
        a, b = rt[pos], ot[n]
        diverges.append({"pos": pos, "ref_tok": a, "other_tok": b,
                         "ref_margin": rtop[pos].get(a, math.nan) - rtop[pos].get(b, -math.inf),
                         "other_margin": otop[n].get(b, math.nan) - otop[n].get(a, -math.inf)})
        pos += 1
    return {"positions": len(rt), "agree": agree, "diverges": diverges}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--vllm", action="append", default=[])
    ap.add_argument("--llama", action="append", default=[])
    ap.add_argument("--served-model-name", default="matilda-quokka-1")
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--resync", action="store_true", help="also report teacher-forced agreement along the reference")
    a = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(a.tokenizer, trust_remote_code=True)
    servers = [("vllm", *s.split("=", 1)) for s in a.vllm] + [("llama", *s.split("=", 1)) for s in a.llama]
    results = []
    for name, think, msgs in PROMPTS:
        ids = tok.apply_chat_template(msgs, add_generation_prompt=True, enable_thinking=think, tokenize=True)
        if not isinstance(ids, list):
            ids = list(ids["input_ids"])
        gens = {}
        for kind, label, url in servers:
            gens[label] = run_vllm(url, ids, a.max_tokens, a.served_model_name) if kind == "vllm" else run_llama(url, ids, a.max_tokens)
        ref_label = servers[0][1]
        row = {"prompt": name, "thinking": think, "prompt_tokens": len(ids),
               "text": {k: tok.decode(v[0]) for k, v in gens.items()},
               "tokens": {k: v[0] for k, v in gens.items()},
               "vs_" + ref_label: {k: compare(gens[ref_label], v) for k, v in gens.items() if k != ref_label}}
        if a.resync:
            row["resync_vs_" + ref_label] = {
                label: resync(gens[ref_label], ids, lambda pr, n, u=url, k=kind: run_vllm(u, pr, n, a.served_model_name) if k == "vllm" else run_llama(u, pr, n))
                for kind, label, url in servers[1:]}
            print(name, "resync", json.dumps(row["resync_vs_" + ref_label]), flush=True)
        results.append(row)
        print(name, json.dumps(row["vs_" + ref_label]), flush=True)
    json.dump(results, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
