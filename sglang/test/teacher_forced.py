"""Teacher-forced log-prob agreement: score the same token sequences (prompt + the B server's greedy continuation) on an
SGLang server (A) and a vLLM server (B) and compare per-token log-probs.

Usage: teacher_forced.py <tokenizer dir> <greedy_compare output json> <sglang url> <vllm url> <output json>
"""
import json
import sys
import urllib.request

from transformers import AutoTokenizer


def post(url, body):
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=1200) as r:
        return json.load(r)


def sglang_lp(url, ids):
    r = post(url + "/generate", {"input_ids": ids, "sampling_params": {"max_new_tokens": 1, "temperature": 0.0},
                                 "return_logprob": True, "logprob_start_len": 0})
    return [x[0] for x in r["meta_info"]["input_token_logprobs"]]


def vllm_lp(url, ids):
    r = post(url + "/v1/completions", {"model": "matilda-quokka-1", "prompt": ids, "max_tokens": 1, "temperature": 0.0,
                                       "prompt_logprobs": 0})
    out = []
    for tid, d in zip(ids, r["choices"][0]["prompt_logprobs"]):
        out.append(None if d is None else d[str(tid)]["logprob"])
    return out


def main(tok_dir, rows_path, url_a, url_b, out):
    tok = AutoTokenizer.from_pretrained(tok_dir)
    res, all_d = [], []
    for row in json.load(open(rows_path)):
        msgs = [{"role": "user", "content": row["prompt"]}]
        text = tok.apply_chat_template(msgs, add_generation_prompt=True, enable_thinking=row["thinking"], tokenize=False)
        p = tok.encode(text, add_special_tokens=False)
        ids = p + tok.encode(row["text_b"], add_special_tokens=False)
        a, b = sglang_lp(url_a, ids), vllm_lp(url_b, ids)
        d = [abs(x - y) for x, y in zip(a[len(p):], b[len(p):]) if x is not None and y is not None]
        all_d += d
        res.append({"prompt": row["prompt"], "n": len(d), "mean_abs_dlogp": sum(d) / len(d), "max_abs_dlogp": max(d)})
        print(f"n={len(d)} mean|dlogp|={res[-1]['mean_abs_dlogp']:.4f} max={res[-1]['max_abs_dlogp']:.4f} :: {row['prompt'][:50]}")
    summary = {"tokens": len(all_d), "mean_abs_dlogp": sum(all_d) / len(all_d), "max_abs_dlogp": max(all_d)}
    print("ALL", summary)
    json.dump({"rows": res, "all": summary}, open(out, "w"), indent=1)


if __name__ == "__main__":
    main(*sys.argv[1:6])
