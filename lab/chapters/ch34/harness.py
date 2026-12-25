"""منظومة التقييم من الفصل الرابع والثلاثين، كما كُتبت في المتن.

    python harness.py       # من مجلد lab/chapters/ch34

تبني مجموعة أسئلة جديدة وتجمّدها، ثم تقيس كل النماذج بطريقة واحدة.
"""
import collections
import hashlib
import json
import math
import random
import re
import sys
import time
import unicodedata
from pathlib import Path

import torch

CH = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(CH / c) for c in ("ch23", "ch29", "ch31", "ch32",
                                       "ch33")]
import evaluate as E  # noqa: E402
import pretrain as P  # noqa: E402
import quant as Q  # noqa: E402
import spec as SP  # noqa: E402

S, R, I, C = E.S, E.R, E.I, E.C
K, D = SP.K, SP.D
OUT = S.LAB / "data/heldout34"
HASH = ("c30414519397ad9c76c4c3a2699f7919"
        "d7b1ea19a632ec31894d434520f66be1")
IGNORE = -100

NEW = {"add": ("ما مجموع {a} و{b}؟", "What is the sum of {a} and {b}?"),
       "next": ("أي عدد يلي {a}؟", "Which number follows {a}?"),
       "max": ("ما الأكبر من العددين {a} و{b}؟",
               "Which number is bigger, {a} or {b}?"),
       "copy": ("أعد كتابة هذه الكلمة: {w}",
                "Write this word again: {w}"),
       "translate": ("ما معنى {w} بالإنجليزية؟",
                     "What is {w} in Arabic?")}
STATE = {"صحيح": "correct", "خطأ": "incorrect", "صيغة": "invalid",
         "لم يتوقف": "incomplete"}


def item(task, group, lang, question, answer):
    return {"id": f"{group}-{lang}", "group": group, "task": task,
            "lang": lang, "source": "authored-ch34",
            "license": I.LICENSE,
            "messages": [{"role": "user", "content": question},
                         {"role": "assistant", "content": answer}]}


def build_heldout(n=12, seed=34):
    """لكل مهمة n مجموعة جديدة الصياغة، ولكل مجموعة سؤال بكل لغة."""
    rng, out = random.Random(seed), []
    adds = rng.sample([(a, b) for a in range(10) for b in range(10)], n)
    for a, b in adds:
        for k, lang in enumerate(("ar", "en")):
            q = NEW["add"][k].format(a=a, b=b)
            out.append(item("add", f"h34-add-{a}-{b}", lang, q,
                            str(a + b)))
    for a in rng.sample(range(99), n):
        for k, lang in enumerate(("ar", "en")):
            q = NEW["next"][k].format(a=a)
            out.append(item("next", f"h34-next-{a}", lang, q,
                            str(a + 1)))
    pairs = rng.sample([(a, b) for a in range(15) for b in range(15)
                        if a != b], n)
    for a, b in pairs:
        for k, lang in enumerate(("ar", "en")):
            q = NEW["max"][k].format(a=a, b=b)
            out.append(item("max", f"h34-max-{a}-{b}", lang, q,
                            str(max(a, b))))
    for task in ("copy", "translate"):
        for ar, en in rng.sample(I.WORDS, n):
            for k, (lang, w) in enumerate((("ar", ar), ("en", en))):
                q = NEW[task][k].format(w=w)
                other = en if lang == "ar" else ar
                a = w if task == "copy" else other
                out.append(item(task, f"h34-{task}-{en}", lang, q, a))
    return out


def freeze(records, out=OUT):
    """نكتب المجموعة مرة واحدة، ونعيد بصمتها."""
    out.mkdir(parents=True, exist_ok=True)
    text = "".join(json.dumps(r, ensure_ascii=False, sort_keys=True)
                   + "\n" for r in records)
    path = out / "heldout.jsonl"
    path.write_text(text, encoding="utf-8", newline="\n")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_heldout(out=OUT):
    """نقرأ المجموعة، ونرفضها إن تغيّر بايت واحد فيها."""
    data = (out / "heldout.jsonl").read_bytes()
    if hashlib.sha256(data).hexdigest() != HASH:
        raise ValueError("تغيّرت مجموعة الاختبار بعد تجميدها")
    return [json.loads(line) for line in data.decode().splitlines()]


def norm(text):
    """شكل واحد للنص: NFKC، وحروف صغيرة، ومسافة واحدة."""
    text = unicodedata.normalize("NFKC", text).casefold()
    return re.sub(r"\s+", " ", text).strip()


def trigrams(text):
    t = norm(text)
    return {t[i:i + 3] for i in range(len(t) - 2)}


def jaccard(a, b):
    return len(a & b) / len(a | b) if a | b else 1.0


def nearest(records, old):
    """لكل سؤال جديد: هل يطابق سؤالًا قديمًا، وأقرب تشابه له."""
    old_norm = {norm(q) for q in old}
    old_tri = [trigrams(q) for q in old]
    out = []
    for r in records:
        q = r["messages"][-2]["content"]
        t = trigrams(q)
        out.append((norm(q) in old_norm,
                    max(jaccard(t, o) for o in old_tri)))
    return out


def fact(r):
    """ما يُسأل عنه، بلا صياغة: المهمة، والأعداد أو الكلمة، والجواب."""
    q, a = r["messages"][-2]["content"], r["messages"][-1]["content"]
    if r["task"] in ("add", "next", "max"):
        return r["task"], tuple(R.numbers_in(q)), a
    return r["task"], r["lang"], a


def run(model, records, n_new=12):
    """لكل سؤال: الحالة، والدرجة، وعدد التوكنات الجديدة."""
    rows = {}
    for r in records:
        out, why = K.generate_cached(model, D.ask(r), n_new,
                                     temperature=0)
        text, ended = D.as_reply(out, why)
        score, reason = R.verify(r, text, ended)
        rows[E.key_of(r)] = {"task": r["task"], "lang": r["lang"],
                             "group": r["group"], "greedy": score,
                             "state": STATE[reason], "text": text,
                             "new": len(out)}
    return rows


def card(rows):
    """عدد كل حالة، والدقة على كل الأسئلة، والصحيح في كل مهمة."""
    states = collections.Counter(x["state"] for x in rows.values())
    tasks = collections.Counter()
    for x in rows.values():
        tasks[x["task"]] += x["greedy"]
    return states, sum(states.values()), dict(tasks)


def echo(record):
    """خط أساس بلا نموذج: أول عدد في السؤال، أو آخر كلمة فيه."""
    q = record["messages"][-2]["content"]
    nums = R.numbers_in(q)
    text = str(nums[0]) if nums else q.split()[-1].rstrip("؟?")
    return R.verify(record, text, True)[0]


def text_bits(model, tokens, table, limit=None):
    """خسارة النص لكل توكن بالـnat، وبتات لكل بايت، على نوافذ التيار."""
    model.eval()
    nats = count = size = 0
    with torch.no_grad():
        windows = P.chunk_batches(tokens, 128, size=32)
        for i, (x, y) in enumerate(windows):
            if limit is not None and i == limit:
                break
            logp = torch.log_softmax(model(x).double(), dim=-1)
            keep = y != IGNORE
            picked = logp.gather(-1, y.clamp(min=0).unsqueeze(-1))
            nats -= picked.squeeze(-1)[keep].sum().item()
            count += int(keep.sum())
            size += sum(len(table.get(t, b""))
                        for t in y[keep].tolist())
    return nats / count, nats / math.log(2) / size, count / size


def bigram_bits(counts, tokens, table, alpha=0.1):
    """الشيء نفسه لجدول ثنائي، بتنعيم alpha كي لا يكون احتمال صفرًا."""
    t = torch.as_tensor([int(x) for x in tokens], dtype=torch.long)
    prev, nxt = t[:-1], t[1:]
    keep = nxt != C.BOS
    prev, nxt = prev[keep], nxt[keep]
    V = counts.shape[1]
    row = counts[prev].double()
    p = (row.gather(1, nxt.unsqueeze(1)).squeeze(1) + alpha) / \
        (row.sum(1) + alpha * V)
    nats = -p.log().sum().item()
    size = sum(len(table.get(x, b"")) for x in nxt.tolist())
    return nats / len(nxt), nats / math.log(2) / size, len(nxt) / size


def cost(model, records, n_new=12, reps=2):
    """الزمن لكل إجابة بالملّي ثانية، والحجم بالبايت بـfloat32."""
    t0 = time.perf_counter()
    for _ in range(reps):
        for r in records:
            K.generate_cached(model, D.ask(r), n_new, temperature=0)
    ms = (time.perf_counter() - t0) / reps / len(records) * 1000
    return ms


if __name__ == "__main__":
    records = build_heldout()
    print(len(records), freeze(records))
