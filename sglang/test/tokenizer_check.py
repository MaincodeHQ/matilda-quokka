"""Server-side tokenization check: SGLang's token ids for raw text must equal the vLLM reference's.

Usage: tokenizer_check.py <sglang url> <vllm url>
Includes scripts with combining marks (Devanagari, Thai), where the older upstream class `Qwen2Tokenizer` splits text differently from the model's own tokenizer.
"""
import json
import sys
import urllib.request

TEXTS = [
    "Hello, how are you today?",
    "नमस्ते, आप कैसे हैं? मैं ठीक हूँ। क्षत्रिय, द्वार, हिन्दी",
    "สวัสดีครับ วันนี้อากาศดีมาก น้ำใจ ผู้ใหญ่",
    "Ça va? Привет! 你好，世界。🙂 ありがとう",
]


def post(url, body):
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.load(r)


def sglang_ids(url, text):
    r = post(url + "/generate", {"text": text, "sampling_params": {"max_new_tokens": 1, "temperature": 0.0},
                                 "return_logprob": True, "logprob_start_len": 0})
    return [x[1] for x in r["meta_info"]["input_token_logprobs"]]


def vllm_ids(url, text):
    return post(url + "/tokenize", {"model": "matilda-quokka-1", "prompt": text, "add_special_tokens": False})["tokens"]


def main(url_a, url_b):
    ok = True
    for t in TEXTS:
        a, b = sglang_ids(url_a, t), vllm_ids(url_b, t)
        ok &= a == b
        print(f"{'OK  ' if a == b else 'DIFF'} {len(a)} vs {len(b)} tokens :: {t}")
        if a != b:
            print("   sglang", a, "\n   vllm  ", b)
    print("tokenizer", "OK" if ok else "FAIL")


if __name__ == "__main__":
    main(*sys.argv[1:3])
