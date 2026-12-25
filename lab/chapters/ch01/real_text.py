"""تجربة القسم 1.9 على نص حقيقي: الإعلان العالمي لحقوق الإنسان بست لغات.

نتعلم من المواد 1 إلى 24، ونقيس على المواد 25 إلى 30 التي لم يرها المُجزِّئ.
يستغرق نحو عشر ثوانٍ على حاسوب حديث:   python real_text.py
"""
import json
import sys
from pathlib import Path

from mini_bpe import FIRST_MERGE, decode, merge, to_bytes, train

DATA = Path(__file__).resolve().parents[2] / "data/udhr/udhr.jsonl"
LANGS = ("en", "es", "fr", "ar", "zh", "hi")
MERGES = 1000


def load():
    rows = [json.loads(line) for line in DATA.read_text(encoding="utf-8").splitlines()]
    learn = {lang: [r["text"] for r in rows if r["lang"] == lang and r["article"] <= 24] for lang in LANGS}
    held = {lang: [r["text"] for r in rows if r["lang"] == lang and r["article"] > 24] for lang in LANGS}
    return learn, held


def encode_all(text, merges):
    """الترميز بالمرور على القواعد بترتيبها (التمرين 7)، وهو أسرع هنا."""
    ids = to_bytes(text)
    for rank, pair in enumerate(merges):
        ids = merge(ids, pair, FIRST_MERGE + rank)
    return ids


def count(texts, merges):
    total = 0
    for text in texts:
        ids = encode_all(text, merges)
        assert decode(ids, merges) == text      # لا نقيس ترميزًا يفقد شيئًا
        total += len(ids)
    return total


def fired_rules(texts, merges):
    """كم قاعدة من كل 250 وجدت زوجًا تدمجه في هذه النصوص؟

    نراقب الدمج نفسه لا الترميز النهائي، فقد تعمل قاعدة ثم تدخل نتيجتها في قاعدة لاحقة.
    """
    docs = [to_bytes(text) for text in texts]
    fired = []
    for rank, pair in enumerate(merges):
        after = [merge(ids, pair, FIRST_MERGE + rank) for ids in docs]
        fired.append(sum(map(len, after)) < sum(map(len, docs)))
        docs = after
    return [sum(fired[a:a + 250]) for a in range(0, len(merges), 250)]


def run():
    """نقارن بعدد القواعد نفسه، ثم نترك المُجزِّئ المشترك يكبر."""
    learn, held = load()
    english = train(learn["en"], FIRST_MERGE + MERGES)          # يتوقف وحده قبل السقف
    everyone = train([t for lang in LANGS for t in learn[lang]], FIRST_MERGE + MERGES)
    same = everyone[:len(english)]
    table = {lang: (sum(len(to_bytes(t)) for t in held[lang]),
                    count(held[lang], english), count(held[lang], same), count(held[lang], everyone))
             for lang in LANGS}
    return table, english, everyone


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    table, english, everyone = run()
    n, m = len(english), len(everyone)
    print(f"lang  bytes  english@{n}  six@{n}  six@{m}")
    for lang, (size, a, b, c) in table.items():
        print(f"{lang:4} {size:6} {a:12} {b:8} {c:9}")
    held = load()[1]
    print("rules that fired on held-out text, per 250:", fired_rules([t for lang in LANGS for t in held[lang]], everyone))
