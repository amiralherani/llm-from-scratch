"""حلول تمارين الفصل الرابع عشر التي تحتاج إلى شيفرة: 5 إلى 8.

    python solutions.py        # من مجلد lab/chapters/ch14
"""
import copy
import time

import torch
from torch import nn

from gqa import GroupedAttention, bigram, compare, fit, make_kv, use_gqa


def exercise_5():
    """بذرتان أخريان: 2029 و2030."""
    return {k: round(v[1], 3) for k, v in compare(seeds=(2029, 2030)).items()}


def exercise_6(reps=30):
    """زمن خطوة تدريب واحدة (تمرير أمامي وخلفي) بالمللي ثانية."""
    torch.set_num_threads(1)
    data = bigram.load_data()
    x, y, mask = next(bigram.batches(data["train"]))
    out = {}
    for n_kv in (4, 2, 1):
        model = make_kv(n_kv)
        for _ in range(5):
            s, n = bigram.nll(model(x, mask), y)
            (s / n).backward()
        t = time.perf_counter()
        for _ in range(reps):
            s, n = bigram.nll(model(x, mask), y)
            (s / n).backward()
        out[n_kv] = round((time.perf_counter() - t) / reps * 1000, 1)
    return out


def mean_pool(model, n_kv):
    """مثل use_gqa، لكن مصفوفة كل مجموعة متوسط رؤوسها (Ainslie وآخرون 2023)."""
    for block in model.blocks:
        attn = block.attn
        d, H = attn.W_k.in_features, attn.n_heads
        d_h, group = d // H, H // n_kv
        for name in ("W_k", "W_v"):
            w = getattr(attn, name).weight.view(n_kv, group, d_h, d).mean(dim=1)
            new = nn.Linear(d, n_kv * d_h, bias=False)
            with torch.no_grad():
                new.weight.copy_(w.reshape(n_kv * d_h, d))
            setattr(attn, name, new)
        attn.__class__ = GroupedAttention
    return model


def exercise_7(n_kv=1, epochs=2):
    """نحوّل نموذجًا مدرّبًا بأربعة رؤوس K/V إلى رأس واحد: قبل تدريب إضافي وبعده."""
    torch.set_num_threads(1)
    data = bigram.load_data()
    trained = make_kv(4)
    fit(trained, data, epochs=40, patience=3)
    out = {"mha": round(bigram.evaluate(trained, data["val"]), 2)}
    for name, convert in (("first", use_gqa), ("mean", mean_pool)):
        model = convert(copy.deepcopy(trained), n_kv)
        before = bigram.evaluate(model, data["val"])
        history, best, _ = fit(model, data, epochs=epochs, lr=1e-3)
        out[name] = (round(before, 2), round(history[-1][2], 2))
    return out


@torch.no_grad()
def exercise_8():
    """في نموذج برأس K/V واحد مدرّب: كم تختلف أوزان انتباه الرؤوس الأربعة؟"""
    torch.set_num_threads(1)
    data = bigram.load_data()
    model = make_kv(1)
    with torch.enable_grad():
        fit(model, data, epochs=40, patience=3)
    x, _, mask = next(bigram.batches(data["val"]))
    h = model.emb(x)
    out = []
    for block in model.blocks:
        _, w = block.attn(block.norm1(h), mask)          # [B, H, T, T]
        tv = [0.5 * (w[:, i] - w[:, j]).abs().sum(-1)[mask].mean().item()
              for i in range(4) for j in range(i + 1, 4)]
        out.append((round(min(tv), 2), round(max(tv), 2)))
        h = block(h, mask)
    return out


if __name__ == "__main__":
    print("5:", exercise_5())
    print("6:", exercise_6())
    print("7:", exercise_7())
    print("8:", exercise_8())
