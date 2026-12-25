"""أدوات البيانات المصغّرة: الشيفرة التي يبنيها الفصل الثاني خطوة خطوة.

لا تحتاج إلى مكتبة خارجية. النسخة المحصّنة في project/src/arabic_llm/corpus.py
وproject/src/arabic_llm/tokenizer_eval.py، وتعطي الأقسام والأرقام نفسها.
"""
import hashlib
import json

FIELDS = ("id", "text", "language", "source", "license", "group_id")


def read_jsonl(path):
    docs = []
    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f, start=1):
            doc = json.loads(line)
            missing = [k for k in FIELDS if not doc.get(k)]
            if missing:
                raise ValueError(f"line {n}: missing {missing}")
            docs.append(doc)
    return docs


def remove_exact_duplicates(docs):
    kept, seen = [], set()
    for doc in sorted(docs, key=lambda d: d["id"]):   # الأصغر معرّفًا يبقى
        data = doc["text"].encode("utf-8")
        if data not in seen:
            seen.add(data)
            kept.append(doc)
    return kept


def rank_key(group_id, seed=2026):
    text = json.dumps([seed, group_id], ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).digest()


def split_by_group(docs, seed=2026, val=10, test=10):
    groups = {}                                  # اللغة ← مجموعاتها
    for doc in docs:
        groups.setdefault(doc["language"], set()).add(doc["group_id"])
    where = {}                                   # المجموعة ← قسمها
    for lang in sorted(groups):
        ranked = sorted(groups[lang], key=lambda g: (rank_key(g, seed), g))
        n_val = len(ranked) * val // 100
        n_test = len(ranked) * test // 100
        n_train = len(ranked) - n_val - n_test
        for i, g in enumerate(ranked):
            where[g] = "train" if i < n_train else "val" if i < n_train + n_val else "test"
    splits = {"train": [], "val": [], "test": []}
    for doc in docs:
        splits[where[doc["group_id"]]].append(doc)
    return splits


def measure(texts, encode):
    """الأعداد الخام: البايتات والحروف والتوكنات، مجموعة على كل النصوص."""
    b = c = n = 0
    for text in texts:
        ids = encode(text)
        b += len(text.encode("utf-8"))
        c += len(text)
        n += len(ids)
    return {"bytes": b, "chars": c, "tokens": n}
