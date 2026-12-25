"""تنزيل المدوّنة الأكبر من الفصل الثالث والعشرين، كما كُتب في المتن.

    python corpus.py        # من مجلد lab/chapters/ch23: ينزّل وينظّف ويجزّئ

التنزيل لا يحتاج إلا مكتبة Python المعيارية: نحو 60 ميغابايت تصير
نحو 15 ميغابايت من النص في lab/data/web. ثم نتعلم مُجزِّئًا جديدًا
ونكتب التوكنات في lab/data/web_tokens.
"""
import collections
import hashlib
import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np

CH = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(CH / "ch01")]
from mini_bpe import BOS, EOS, FIRST_MERGE, encode, merge  # noqa: E402

LAB = Path(__file__).resolve().parents[2]
WEB = LAB / "data/web"
TOKENS = LAB / "data/web_tokens"
API = "https://datasets-server.huggingface.co/rows"

SOURCES = {
    "ar": ("epfml/FineWeb2-HQ", "arb_Arab"),
    "en": ("HuggingFaceFW/fineweb-edu", "sample-10BT"),
}
PAGES = {"ar": 12, "en": 13}     # كل صفحة مئة مستند


def page(lang, offset, length=100, tries=5):
    dataset, config = SOURCES[lang]
    query = urllib.parse.urlencode({
        "dataset": dataset, "config": config, "split": "train",
        "offset": offset, "length": length})
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(f"{API}?{query}",
                                        timeout=120) as reply:
                rows = json.load(reply)["rows"]
            return [{"id": r["row"]["id"], "url": r["row"]["url"],
                     "text": r["row"]["text"]} for r in rows]
        except (urllib.error.URLError, TimeoutError) as error:
            wait = 2 ** attempt
            print(f"  محاولة {attempt + 1} فشلت ({error}); ننتظر {wait} ث")
            time.sleep(wait)
    raise RuntimeError(f"تعذر تنزيل {lang} من الموضع {offset}")


def fetch(lang, pages=None, out=WEB):
    """ينزّل الصفحات بالترتيب، ويكمل من حيث توقف إن انقطع."""
    pages = PAGES[lang] if pages is None else pages
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{lang}.jsonl"
    done = 0
    if path.exists():
        done = sum(1 for _ in path.open(encoding="utf-8"))
    with path.open("a", encoding="utf-8") as f:
        for offset in range(done, pages * 100, 100):
            for doc in page(lang, offset):
                f.write(json.dumps(doc, ensure_ascii=False) + "\n")
            f.flush()
            print(f"  {lang}: {offset + 100} مستند")
            time.sleep(0.5)
    return path


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


EXPECTED = {"ar": "00a8b599d195479c", "en": "6855ccb28acb61ea"}


def digest(lang, out=WEB):
    """بصمة الأسطر التي نستعملها من الملف، لنقارنها ببصمة الكتاب."""
    h = hashlib.sha256()
    with (out / f"{lang}.jsonl").open("rb") as f:
        for _, line in zip(range(PAGES[lang] * 100), f):
            h.update(line)
    return h.hexdigest()[:16]


def load(lang, out=WEB):
    with (out / f"{lang}.jsonl").open(encoding="utf-8") as f:
        docs = [json.loads(line) for line in f]
    return docs[:PAGES[lang] * 100]


LETTERS = {"ar": r"[\u0621-\u064A]", "en": r"[A-Za-z]"}


def script_ratio(text, lang):
    """نسبة حروف اللغة المطلوبة إلى كل الحروف في النص."""
    letters = re.findall(r"[^\W\d_]", text)
    return len(re.findall(LETTERS[lang], text)) / max(1, len(letters))


def common_lines(texts, min_docs=5):
    """الأسطر التي تتكرر في خمس وثائق أو أكثر: قوائم ومواقع وحقوق نشر."""
    seen = collections.Counter(
        line.strip() for t in texts for line in set(t.splitlines())
        if line.strip())
    return {line for line, n in seen.items() if n >= min_docs}


def cut(text, limit=20_000):
    """نقص الوثيقة الطويلة عند آخر سطر قبل الحد."""
    if len(text) <= limit:
        return text
    return text[:text.rfind("\n", 0, limit) + 1 or limit]


def clean(docs, lang):
    """يعيد الوثائق المقبولة، وعدد المرفوض لكل سبب."""
    boiler = common_lines([d["text"] for d in docs])
    kept, dropped, seen = [], collections.Counter(), set()
    for doc in docs:
        text = doc["text"]
        if script_ratio(text, lang) < 0.7:
            dropped["لغة أخرى"] += 1
            continue
        lines = [ln for ln in text.splitlines() if ln.strip() not in boiler]
        text = cut(re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip())
        key = hashlib.sha256(text.encode("utf-8")).digest()
        if len(text) < 200:
            dropped["قصير"] += 1
        elif key in seen:
            dropped["مكرر"] += 1
        else:
            seen.add(key)
            kept.append({"id": doc["id"], "text": text})
    return kept, dropped


def split_of(doc_id):
    """القسم من بصمة المعرّف: ثابت مهما تغير ترتيب الوثائق."""
    r = int(hashlib.sha256(doc_id.encode()).hexdigest(), 16) % 40
    return {0: "val", 1: "test"}.get(r, "train")


def pieces(text):
    """قطع لا يعبرها الدمج: مسافة اختيارية ثم كلمة، أو رمز واحد."""
    return re.findall(r" ?\w+|[^\w]", text)


def train_tokenizer(texts, vocab_size):
    """BPE من الفصل الأول، لكن على القطع المختلفة مع عدد مرات كل منها."""
    words = collections.Counter(p for t in texts for p in pieces(t))
    words = {tuple(w.encode("utf-8")): n for w, n in words.items()}
    merges = []
    while FIRST_MERGE + len(merges) < vocab_size:
        counts = collections.Counter()
        for w, n in words.items():
            for pair in zip(w, w[1:]):
                counts[pair] += n
        if not counts:
            break
        best = min(counts, key=lambda p: (-counts[p], p))
        new_id = FIRST_MERGE + len(merges)
        words = {tuple(merge(list(w), best, new_id)) if best[0] in w
                 else w: n for w, n in words.items()}
        merges.append(best)
    return merges


class Encoder:
    """يجزّئ كل قطعة مرة واحدة، ويتذكر نتيجتها."""

    def __init__(self, merges):
        self.merges, self.cache = merges, {}

    def __call__(self, text):
        out = []
        for p in pieces(text):
            if p not in self.cache:
                self.cache[p] = encode(p, self.merges)
            out += self.cache[p]
        return out


def sample(docs, n_bytes):
    """أول وثائق القسم حتى يبلغ مجموعها n_bytes."""
    out, total = [], 0
    for d in docs:
        if total >= n_bytes:
            break
        out.append(d["text"])
        total += len(d["text"].encode("utf-8"))
    return out


def prepare(vocab_size=2048, out=TOKENS):
    """ينظّف ويتعلم المُجزِّئ ويكتب ملفات التوكنات، ويعيد ما حدث."""
    out.mkdir(parents=True, exist_ok=True)
    kept, report = {}, {}
    for lang in SOURCES:
        kept[lang], dropped = clean(load(lang), lang)
        report[lang] = {"docs": len(kept[lang]), "dropped": dict(dropped)}
    train_text = [t for lang in SOURCES for t in sample(
        [d for d in kept[lang] if split_of(d["id"]) == "train"], 1_000_000)]
    merges = train_tokenizer(train_text, vocab_size)
    (out / "merges.json").write_text(json.dumps(merges))
    enc = Encoder(merges)
    files = {}
    for lang in SOURCES:
        for doc in kept[lang]:
            split = split_of(doc["id"])
            name = "train" if split == "train" else f"{lang}_{split}"
            if name not in files:
                files[name] = open(out / f"{name}.bin", "wb")
            ids = [BOS] + enc(doc["text"]) + [EOS]
            np.array(ids, dtype=np.uint16).tofile(files[name])
            report[lang][split] = report[lang].get(split, 0) + len(ids)
    for f in files.values():
        f.close()
    return report


def chars_per_token(texts, encode_fn):
    """كم حرفًا يحمل التوكن الواحد في المتوسط: كلما زاد كان السياق أطول."""
    return sum(len(t) for t in texts) / sum(len(encode_fn(t)) for t in texts)


def load_merges(out=TOKENS):
    return [tuple(p) for p in json.loads((out / "merges.json").read_text())]


def read(name, out=TOKENS):
    return np.memmap(out / f"{name}.bin", dtype=np.uint16, mode="r")


def run():
    for lang in SOURCES:
        fetch(lang)
        same = digest(lang) == EXPECTED[lang]
        print(lang, "البصمة مطابقة للكتاب" if same else
              "تنبيه: النصوص تختلف عن نصوص الكتاب")
    report = prepare()
    for lang, r in report.items():
        print(lang, r)
    print("merges", sha256(TOKENS / "merges.json")[:16])


if __name__ == "__main__":
    sys.exit(run())
