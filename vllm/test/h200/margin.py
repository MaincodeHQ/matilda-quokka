import json, sys, urllib.request
base = sys.argv[1]
src = open(sys.argv[2]).read()
ns = {}
exec(src.split("def main")[0], ns)
P = ns["GREEDY_PROMPTS"]
def run(i):
    body = {"model": "Matilda-Quokka-1", "messages": [{"role": "user", "content": P[i]}], "temperature": 0.0, "max_tokens": 512, "logprobs": True, "top_logprobs": 5}
    body["chat_template_kwargs"] = {"enable_thinking": i == 4}
    r = json.load(urllib.request.urlopen(urllib.request.Request(base + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=600))
    return r["choices"][0]["logprobs"]["content"]
for i, at in ((2, 21), (4, 171)):
    c = run(i)
    for k in range(at, min(at + 1, len(c))):
        print(i, k, repr(c[k]["token"]), [(t["token"], round(t["logprob"], 4)) for t in c[k]["top_logprobs"][:3]])
