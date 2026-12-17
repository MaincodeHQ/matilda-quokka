"""Compares llama-server tokenisation with the Hugging Face tokenizer (transformers >= 5.2 AutoTokenizer, which gives
the upstream class `Qwen3_5Tokenizer`) and with the raw tokenizer.json (`tokenizers`).

Usage: python tokenizer_check.py MODEL_DIR http://127.0.0.1:8080 [out.json]
"""
import json
import sys
import urllib.request

from tokenizers import Tokenizer
from transformers import AutoTokenizer

TEXTS = [
    "Hello, world! The quick brown fox jumps over the lazy dog.",
    "def fib(n):\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a\n",
    "नमस्ते, आप कैसे हैं? मैं ठीक हूँ।",
    "สวัสดีครับ ยินดีที่ได้รู้จัก",
    "東京は日本の首都です。北京是中国的首都。",
    "Ça coûte 12,50 € — naïve café, Ångström, Straße.",
    "Emoji 🦘🐨 and numbers 1234567890 3.14159 1e-9",
    "  leading spaces\ttabs\n\n\nnewlines   trailing  ",
    "<|im_start|>user\nWhat is 2+2?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
]


def main():
    raw = Tokenizer.from_file(f"{sys.argv[1]}/tokenizer.json")
    hf = AutoTokenizer.from_pretrained(sys.argv[1], trust_remote_code=True)
    print("HF tokenizer class:", type(hf).__name__)
    base = sys.argv[2].rstrip("/")
    rows, ok = [], True
    for t in TEXTS:
        ref = hf(t, add_special_tokens=False).input_ids
        assert ref == raw.encode(t, add_special_tokens=False).ids, "HF tokenizer and tokenizer.json disagree"
        req = urllib.request.Request(f"{base}/tokenize", data=json.dumps({"content": t, "add_special": False, "parse_special": True}).encode(),
                                     headers={"Content-Type": "application/json"})
        got = json.load(urllib.request.urlopen(req))["tokens"]
        rows.append({"text": t, "match": ref == got, "hf": ref, "llama": got})
        ok &= ref == got
        print("MATCH" if ref == got else "DIFF ", repr(t[:40]), len(ref), len(got))
    if len(sys.argv) > 3:
        json.dump(rows, open(sys.argv[3], "w"), indent=1, ensure_ascii=False)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
