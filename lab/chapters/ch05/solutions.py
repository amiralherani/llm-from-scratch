"""حلول تمارين الفصل الخامس التي تحتاج إلى شيفرة: 5 و6 و7 و8.

    python solutions.py        # من مجلد lab/chapters/ch05
"""
from collections import Counter

from bigram import BOS, EOS, MERGES, batches, encode, generate, load_data, show, train


def exercise_5(V=8192, reference=12_884_352):
    n = V * V
    return n, n * 4 / 2**20, n * 16 / 2**30, round(n / reference, 1)


def exercise_6(model):
    start = [BOS] + encode("الذكاء الاصطناعي", MERGES)
    return {t: show(generate(model, start, 24, temperature=t, seed=2027))
            for t in (0.5, 0.8, 2.0)}


def accuracy(model, seqs):
    right = total = 0
    for x, y, _ in batches(seqs):
        keep = y != -100
        right += int((model(x).argmax(dim=-1) == y)[keep].sum())
        total += int(keep.sum())
    return right, total


def exercise_8(data):
    def triples(seqs):
        for s in seqs:
            full = [BOS, BOS] + s + [EOS]
            yield from zip(full[:-2], full[1:-1], full[2:])
    seen = Counter(triples(data["train"]))
    val = list(triples(data["val"]))
    return sum(1 for t in val if t not in seen), len(val)


if __name__ == "__main__":
    import torch
    data = load_data()
    model, _ = train(data)
    print("5:", exercise_5())
    for t, text in exercise_6(model).items():
        print("6:", t, repr(text))
    with torch.no_grad():
        print("7:", accuracy(model, data["val"]), accuracy(model, data["train"]))
    print("8:", exercise_8(data))
