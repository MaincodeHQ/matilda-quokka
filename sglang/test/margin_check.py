"""At each point where two servers' greedy outputs diverge, ask both for the top-5 next-token logprobs on the common prefix.

Usage: margin_check.py <tokenizer dir> <greedy_compare output json> <url A> <url B> <output json>
A near-tie at the divergence (top-2 gap of a few hundredths of a nat in both) points to kernel rounding, not a model error.
"""
import json
import sys
import urllib.request

from transformers import AutoTokenizer


def top5(url, ids):
    body = {"model": "matilda-quokka-1", "prompt": ids, "max_tokens": 1, "temperature": 0.0, "logprobs": 5}
    req = urllib.request.Request(url + "/v1/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        lp = json.load(r)["choices"][0]["logprobs"]["top_logprobs"][0]
    return sorted(lp.items(), key=lambda kv: -kv[1])


def main(tok_dir, rows_path, url_a, url_b, out):
    tok = AutoTokenizer.from_pretrained(tok_dir)
    res = []
    for row in json.load(open(rows_path)):
        if row["identical"]:
            continue
        msgs = [{"role": "user", "content": row["prompt"]}]
        text = tok.apply_chat_template(msgs, add_generation_prompt=True, enable_thinking=row["thinking"], tokenize=False)
        ids = tok.encode(text, add_special_tokens=False) + tok.encode(row["text_a"], add_special_tokens=False)[:row["first_diff_token"]]
        a, b = top5(url_a, ids), top5(url_b, ids)
        res.append({"prompt": row["prompt"], "position": row["first_diff_token"], "a": a, "b": b,
                    "gap_a": a[0][1] - a[1][1], "gap_b": b[0][1] - b[1][1]})
        print(f"pos {row['first_diff_token']}: A {a[:2]} gap {res[-1]['gap_a']:.4f} | B {b[:2]} gap {res[-1]['gap_b']:.4f}")
    json.dump(res, open(out, "w"), indent=1)


if __name__ == "__main__":
    main(*sys.argv[1:6])
