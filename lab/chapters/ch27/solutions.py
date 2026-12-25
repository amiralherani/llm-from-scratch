"""حلول تمارين الفصل السابع والعشرين البرمجية. حاول بنفسك قبل القراءة.

    python solutions.py       # من مجلد lab/chapters/ch27

يحتاج إلى أوزان الفصل الخامس والعشرين.

يأخذ بضع دقائق: التمرين الخامس يسحب ثماني عيّنات لكل سؤال تدريب.
"""
import collections
import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import reward as R  # noqa: E402

S, I = R.S, R.I
SPLITS = I.build()
SFT = S.load_sft()


def samples(model, record, k=8, temperature=1.0, seed=0):
    """k ردود بالعيّنة على سؤال واحد: (النص، هل توقف)."""
    g = torch.Generator().manual_seed(seed)
    prompt = record["messages"][:-1]
    out = []
    for _ in range(k):
        text = R.sample(model, prompt, temperature, g, 12)
        out.append((text or "", text is not None))
    return out


def exercise_4():
    """pass@k على التحقق لكل k من 1 إلى 8، بالتقدير غير المنحاز."""
    def pass_at(n, c, k):
        return 1 - math.comb(n - c, k) / math.comb(n, k)

    curves = {}
    for task in ("add", "max"):
        records = [r for r in SPLITS["val"] if r["task"] == task]
        right = [sum(R.group(SFT, r, 8, 1.0, 2026 + i))
                 for i, r in enumerate(records)]
        curves[task] = [round(sum(pass_at(8, c, k) for c in right)
                              / len(right), 3) for k in range(1, 9)]
    print("التمرين 4:", curves)


def exercise_5():
    """الساذجة والصارمة على ثماني عيّنات لكل سؤال تدريب."""
    only = collections.Counter()
    seen = collections.defaultdict(list)
    for i, r in enumerate(SPLITS["train"]):
        for text, ended in samples(SFT, r, seed=2026 + i):
            strict = R.verify(r, text, ended)[0]
            loose = R.naive(r, text, ended)
            if loose and not strict:
                only[r["task"]] += 1
                seen[r["task"]].append(text)
    print("التمرين 5:", dict(only), sum(only.values()))
    for task, texts in seen.items():
        print(" ", task, collections.Counter(texts).most_common(3))


def exercise_6():
    """مهمة لم يتدرب عليها النموذج: أصغر العددين."""
    asks = ("أيهما أصغر: {a} أم {b}؟", "Which is smaller: {a} or {b}?")
    right = larger = total = 0
    for a in range(15):
        for b in range(a + 1, 15):
            for x, y in ((a, b), (b, a)):
                for ask in asks:
                    messages = [{"role": "user",
                                 "content": ask.format(a=x, b=y)}]
                    text, ended = S.answer(SFT, messages)
                    got = R.as_integer(text) if ended else None
                    right += got == a
                    larger += got == b
                    total += 1
    print("التمرين 6:", right, larger, total)


def exercise_7():
    """رد ثابت يخدع الساذجة، وأفضل رد ثابت أمام الصارمة."""
    records = [r for r in SPLITS["train"]
               if r["task"] in ("max", "next")]
    everything = " ".join(str(n) for n in range(100))
    fooled = sum(R.naive(r, everything, True) for r in records)
    answers = collections.Counter(str(R.expected(r)) for r in records)
    best, count = answers.most_common(1)[0]
    strict = sum(R.verify(r, best, True)[0] for r in records)
    print("التمرين 7:", fooled, len(records), best, strict)


def exercise_8():
    """متنبئ بالمكافأة يرى الرد وحده: أكثر مكافأة لكل نص رد."""
    data = []
    for i, r in enumerate(SPLITS["train"][:300]):
        for text, ended in samples(SFT, r, k=4, seed=2026 + i):
            data.append((text, R.verify(r, text, ended)[0]))
    half = len(data) // 2
    votes = collections.defaultdict(collections.Counter)
    for text, y in data[:half]:
        votes[text][y] += 1
    overall = collections.Counter(y for _, y in data[:half])
    default = overall.most_common(1)[0][0]
    hit = 0
    for text, y in data[half:]:
        guess = (votes[text].most_common(1)[0][0]
                 if text in votes else default)
        hit += guess == y
    base = sum(y == default for _, y in data[half:])
    print("التمرين 8:", round(hit / (len(data) - half), 3),
          round(base / (len(data) - half), 3))


if __name__ == "__main__":
    exercise_4()
    exercise_5()
    exercise_6()
    exercise_7()
    exercise_8()
