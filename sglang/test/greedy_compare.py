"""Greedy token-for-token comparison of two servers on the same chat prompts (token ids via the completions API).

Usage: greedy_compare.py <tokenizer dir> <url A> <url B> <output json> [max_tokens]
Prompts are rendered once with the checkpoint's chat template and sent as token ids to both servers.
"""
import json
import sys
import urllib.request

from transformers import AutoTokenizer

PROMPTS = [
    ([{"role": "user", "content": "Explain in three sentences why the sky is blue."}], False),
    ([{"role": "user", "content": "Write a Python function that returns the n-th Fibonacci number iteratively."}], False),
    ([{"role": "user", "content": "A farmer has 17 sheep and all but 9 run away. How many are left?"}], True),
    ([{"role": "user", "content": "Translate to French: 'The library opens at nine and closes at five.'"}], False),
]


def post(url, body):
    req = urllib.request.Request(url + "/v1/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=1800) as r:
        return json.load(r)


def generate(url, ids, n):
    body = {"model": "matilda-quokka-1", "prompt": ids, "max_tokens": n, "temperature": 0.0, "skip_special_tokens": False}
    return post(url, body)["choices"][0]["text"]


def main(tok_dir, url_a, url_b, out, max_tokens="512"):
    n = int(max_tokens)
    tok = AutoTokenizer.from_pretrained(tok_dir)
    rows = []
    for messages, think in PROMPTS:
        text = tok.apply_chat_template(messages, add_generation_prompt=True, enable_thinking=think, tokenize=False)
        ids = tok.encode(text, add_special_tokens=False)
        ta = generate(url_a, ids, n)
        tb = generate(url_b, ids, n)
        a, b = tok.encode(ta, add_special_tokens=False), tok.encode(tb, add_special_tokens=False)
        first = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None if len(a) == len(b) else min(len(a), len(b)))
        rows.append({"prompt": messages[0]["content"], "thinking": think, "len_a": len(a), "len_b": len(b),
                     "identical": ta == tb, "first_diff_token": first, "text_a": ta, "text_b": tb})
        print(f"identical={ta == tb} first_diff={first} len={len(a)}/{len(b)} :: {messages[0]['content'][:50]}")
    json.dump(rows, open(out, "w"), indent=1)


if __name__ == "__main__":
    main(*sys.argv[1:])
