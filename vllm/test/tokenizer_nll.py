#!/usr/bin/env python3
"""Which pre-tokenizer does the model expect? Total prompt NLL of the same passage under the upstream tokenizer
classes `Qwen2Tokenizer` and `Qwen3_5Tokenizer` (sum over tokens, so it is comparable across tokenizations).

  python3 tokenizer_nll.py TOKENIZER_DIR NAME=URL [NAME=URL ...]
"""
import json
import sys
import unicodedata
import urllib.request

from transformers import Qwen2Tokenizer, Qwen3_5Tokenizer

PASSAGES = {
    "hindi": "भारत एक विशाल देश है जिसकी संस्कृति हज़ारों वर्षों पुरानी है। यहाँ अनेक भाषाएँ बोली जाती हैं और हर क्षेत्र का अपना खान-पान, पहनावा और त्योहार है। गंगा नदी को पवित्र माना जाता है और लाखों लोग हर वर्ष उसके किनारे स्नान करने आते हैं। विज्ञान और तकनीक के क्षेत्र में भी देश ने पिछले कुछ दशकों में तेज़ी से प्रगति की है।",
    "thai": "ประเทศไทยตั้งอยู่ในภูมิภาคเอเชียตะวันออกเฉียงใต้ มีกรุงเทพมหานครเป็นเมืองหลวง อาหารไทยมีชื่อเสียงไปทั่วโลกเพราะมีรสชาติที่กลมกล่อม ทั้งเปรี้ยว หวาน เค็ม และเผ็ด นักท่องเที่ยวจำนวนมากเดินทางมาเที่ยวชายหาดและวัดวาอารามที่สวยงามทุกปี",
    "bengali": "বাংলা ভাষা পৃথিবীর অন্যতম সমৃদ্ধ ভাষা। রবীন্দ্রনাথ ঠাকুর এই ভাষায় অসংখ্য কবিতা, গান ও গল্প লিখেছেন এবং ১৯১৩ সালে সাহিত্যে নোবেল পুরস্কার পেয়েছিলেন। প্রতি বছর একুশে ফেব্রুয়ারি আন্তর্জাতিক মাতৃভাষা দিবস হিসেবে পালিত হয়।",
    "tamil": "தமிழ் மொழி உலகின் மிகப் பழமையான மொழிகளில் ஒன்றாகும். சங்க இலக்கியங்கள் இரண்டாயிரம் ஆண்டுகளுக்கு முன்பே எழுதப்பட்டவை. தமிழ்நாட்டின் தலைநகரம் சென்னை ஆகும். இன்று உலகம் முழுவதும் கோடிக்கணக்கான மக்கள் தமிழ் பேசுகின்றனர்.",
    "vietnamese": "Việt Nam là một quốc gia nằm ở phía đông bán đảo Đông Dương. Thủ đô của Việt Nam là Hà Nội, còn thành phố đông dân nhất là Thành phố Hồ Chí Minh. Phở và bánh mì là những món ăn nổi tiếng được du khách khắp thế giới yêu thích.",
    "arabic_harakat": "اَلْعَرَبِيَّةُ لُغَةٌ جَمِيلَةٌ يَتَحَدَّثُ بِهَا مَلَايِينُ النَّاسِ فِي الْعَالَمِ. وَقَدْ كُتِبَ بِهَا الْقُرْآنُ الْكَرِيمُ وَكَثِيرٌ مِنَ الْكُتُبِ فِي الْعِلْمِ وَالْأَدَبِ وَالْفَلْسَفَةِ عَلَى مَرِّ الْقُرُونِ.",
}
PROBES = {
    "latin_accents_nfc": "Café, naïve façade, Ångström, résumé, señor, Zürich, crème brûlée.",
    "latin_accents_nfd": unicodedata.normalize("NFD", "Café, naïve façade, Ångström, résumé, señor, Zürich, crème brûlée."),
    "emoji_modifiers": "👋🏽 👨‍👩‍👧‍👦 🏳️‍🌈 👍🏿 ❤️ 🇦🇺",
    "korean_precomposed": "안녕하세요, 만나서 반갑습니다.",
    "korean_jamo": unicodedata.normalize("NFD", "안녕하세요, 만나서 반갑습니다."),
    "hebrew_niqqud": "בְּרֵאשִׁית בָּרָא אֱלֹהִים אֵת הַשָּׁמַיִם וְאֵת הָאָרֶץ",
    "hebrew_plain": "בראשית ברא אלהים את השמים ואת הארץ",
    "cyrillic": "Съешь же ещё этих мягких французских булок, да выпей чаю.",
    "greek_tonos": "Η γλώσσα είναι ζωντανός οργανισμός.",
    "cjk": "日本語と中文，한국어도 함께 테스트합니다。",
    "devanagari_short": "नमस्ते दुनिया",
    "thai_short": "สวัสดีครับ",
    **PASSAGES,
}


def nll(url, ids):
    model = json.loads(urllib.request.urlopen(url + "/v1/models").read())["data"][0]["id"]
    body = {"model": model, "prompt": ids, "max_tokens": 1, "temperature": 0.0, "prompt_logprobs": 0}
    r = json.loads(urllib.request.urlopen(urllib.request.Request(url + "/v1/completions", json.dumps(body).encode(),
                                                                  {"Content-Type": "application/json"})).read())
    plp = r["choices"][0]["prompt_logprobs"]
    return -sum(d[str(t)]["logprob"] for t, d in zip(ids[1:], plp[1:]))


def main():
    path, servers = sys.argv[1], dict(a.split("=", 1) for a in sys.argv[2:])
    toks = {"qwen2": Qwen2Tokenizer.from_pretrained(path), "qwen3_5": Qwen3_5Tokenizer.from_pretrained(path)}
    print("== token counts (probes that differ are marked *)")
    for name, text in PROBES.items():
        a, b = (toks[k].encode(text, add_special_tokens=False) for k in ("qwen2", "qwen3_5"))
        print(f"{'*' if a != b else ' '} {name:20s} qwen2={len(a):4d} qwen3_5={len(b):4d}")
    # Passages start after a newline so the first passage token is scored too.
    prefix = toks["qwen3_5"].encode("Text:\n", add_special_tokens=False)
    print("== total NLL in nats over the passage (lower = the model finds that tokenization more natural)")
    for sname, url in servers.items():
        tot = {"qwen2": 0.0, "qwen3_5": 0.0}
        for name, text in PASSAGES.items():
            row = {}
            for k, t in toks.items():
                ids = prefix + t.encode(text, add_special_tokens=False)
                row[k] = (nll(url, ids), len(ids) - len(prefix))
                tot[k] += row[k][0]
            print(f"{sname:8s} {name:15s} qwen2 {row['qwen2'][0]:8.1f} ({row['qwen2'][1]} tok)   "
                  f"qwen3_5 {row['qwen3_5'][0]:8.1f} ({row['qwen3_5'][1]} tok)   diff {row['qwen2'][0] - row['qwen3_5'][0]:+8.1f}")
        print(f"{sname:8s} {'TOTAL':15s} qwen2 {tot['qwen2']:8.1f}   qwen3_5 {tot['qwen3_5']:8.1f}   diff {tot['qwen2'] - tot['qwen3_5']:+8.1f}")


if __name__ == "__main__":
    main()
