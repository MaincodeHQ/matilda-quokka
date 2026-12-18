#!/usr/bin/env python3
"""Image-input check for a Matilda Quokka 1 vLLM server. Standard library only.

  python3 image_test.py --base-url http://localhost:8000 [IMAGE ...]
  python3 image_test.py --base-url http://localhost:8000 --ref-url http://other:8000 --ref-model NAME IMAGE ...
  python3 image_test.py --base-url http://localhost:8000 --expect-text-only     # server started with --language-model-only

Without IMAGE arguments it sends a generated two-colour picture. Requests use temperature 0 with thinking off, so two
servers with the same weights can be compared answer for answer.
"""
import argparse
import base64
import json
import mimetypes
import struct
import sys
import urllib.error
import urllib.request
import zlib


def two_colour_png(w=256, h=128):
    row = b"".join(b"\xff\x00\x00" if x < w // 2 else b"\x00\x00\xff" for x in range(w))
    raw = b"".join(b"\x00" + row for _ in range(h))

    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))

    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))


def data_url(path):
    mime = mimetypes.guess_type(path)[0] or "image/png"
    return f"data:{mime};base64," + base64.b64encode(open(path, "rb").read()).decode()


def ask(base, model, url, prompt, max_tokens):
    body = {"model": model, "temperature": 0, "max_tokens": max_tokens,
            "chat_template_kwargs": {"enable_thinking": False},
            "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": url}},
                                                      {"type": "text", "text": prompt}]}]}
    req = urllib.request.Request(base + "/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=1800) as r:
            out = json.loads(r.read())
        return out["usage"]["prompt_tokens"], out["choices"][0]["message"]["content"], None
    except urllib.error.HTTPError as e:
        return None, None, f"HTTP {e.code}: {e.read()[:300].decode(errors='replace')}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://localhost:8000")
    ap.add_argument("--model")
    ap.add_argument("--ref-url")
    ap.add_argument("--ref-model")
    ap.add_argument("--prompt", default="Describe this image in two or three sentences.")
    ap.add_argument("--max-tokens", type=int, default=400)
    ap.add_argument("--expect-text-only", action="store_true")
    ap.add_argument("images", nargs="*")
    a = ap.parse_args()
    model = a.model or json.loads(urllib.request.urlopen(a.base_url + "/v1/models").read())["data"][0]["id"]
    ok = True

    png = "data:image/png;base64," + base64.b64encode(two_colour_png()).decode()
    n, text, err = ask(a.base_url, model, png, "Which two colours does this image show, left half first? "
                       "Answer with the two colour names only.", 20)
    if a.expect_text_only:
        passed = err is not None and err.startswith("HTTP 400")
        print(f"[{'PASS' if passed else 'FAIL'}] image part rejected by a text-only server: {err or text!r}")
        sys.exit(0 if passed else 1)
    passed = err is None and "red" in text.lower() and "blue" in text.lower()
    ok &= passed
    print(f"[{'PASS' if passed else 'FAIL'}] generated image reaches the model: prompt_tokens={n} answer={err or text!r}")

    for path in a.images:
        n, text, err = ask(a.base_url, model, data_url(path), a.prompt, a.max_tokens)
        print(f"=== {path} (prompt_tokens={n})\n{err or text.strip()}")
        ok &= err is None
        if a.ref_url:
            rn, rtext, rerr = ask(a.ref_url, a.ref_model or model, data_url(path), a.prompt, a.max_tokens)
            same = rerr is None and rtext == text
            print(f"--- reference (prompt_tokens={rn}), identical: {same}\n{rerr or rtext.strip()}")
    print("RESULT:", "ALL PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
