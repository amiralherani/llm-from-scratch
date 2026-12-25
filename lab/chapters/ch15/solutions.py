"""حلول تمارين الفصل الخامس عشر التي تحتاج إلى شيفرة: 4 إلى 8.

    python solutions.py        # من مجلد lab/chapters/ch15
"""
import math
import time

import torch
import torch.nn.functional as F
from torch import nn

import swiglu as S
from swiglu import ARMS, FeedForward, SwiGLU, bigram, compare, fit, make_ffn, make_kv


def exercise_4(reps=30):
    """زمن خطوة تدريب واحدة لكل ذراع، بالمللي ثانية."""
    torch.set_num_threads(1)
    data = bigram.load_data()
    x, y, mask = next(bigram.batches(data["train"]))
    out = {}
    for kind, f in ARMS:
        model = make_ffn(kind, f)
        for _ in range(5):
            s, n = bigram.nll(model(x, mask), y)
            (s / n).backward()
        t = time.perf_counter()
        for _ in range(reps):
            s, n = bigram.nll(model(x, mask), y)
            (s / n).backward()
        out[kind, f] = round((time.perf_counter() - t) / reps * 1000, 1)
    return out


def exercise_5():
    """بذرتان أخريان للأذرع الأربعة."""
    return {k: round(v[1], 3) for k, v in compare(seeds=(2029, 2030)).items()}


def with_default_bias(model, seed):
    """انحيازات التغذية الأمامية كما يبدؤها PyTorch: منتظمة بين ±1/√عدد المداخل."""
    g = torch.Generator().manual_seed(seed + 1)
    for block in model.blocks:
        for lin in (block.ffn.up, block.ffn.down):
            bound = 1 / math.sqrt(lin.in_features)
            with torch.no_grad():
                lin.bias.copy_((torch.rand(lin.bias.shape, generator=g) * 2 - 1) * bound)
    return model


def exercise_6(seeds=(2026, 2027, 2028, 2029, 2030)):
    """GELU بانحيازات PyTorch الافتراضية بدل الأصفار."""
    torch.set_num_threads(1)
    data = bigram.load_data()
    out = {}
    for seed in seeds:
        for f in (256, 384):
            model = with_default_bias(make_ffn("gelu", f, seed), seed)
            history, best, _ = fit(model, data, epochs=40, patience=3)
            out[f, seed] = round(history[best][2], 3)
    return out


class GLUVariant(SwiGLU):
    """البوابة نفسها بدالة أخرى: None تعني دون دالة (bilinear)."""
    def __init__(self, d, f, act):
        super().__init__(d, f)
        self.act = act

    def forward(self, x):
        g = self.gate(x) if self.act is None else self.act(self.gate(x))
        return self.down(g * self.up(x))


def exercise_7(seeds=(2026, 2027, 2028), f=172):
    """أنواع البوابة: sigmoid (GLU)، ReLU (ReGLU)، GELU (GEGLU)، SiLU (SwiGLU)، ودون دالة."""
    torch.set_num_threads(1)
    data = bigram.load_data()
    acts = {"sigmoid": torch.sigmoid, "relu": F.relu, "gelu": F.gelu, "silu": F.silu, "none": None}
    out = {}
    for name, act in acts.items():
        for seed in seeds:
            model = make_ffn("swiglu", f, seed)
            for block in model.blocks:
                block.ffn.__class__ = GLUVariant
                block.ffn.act = act
            history, best, _ = fit(model, data, epochs=40, patience=3)
            out[name, seed] = round(history[best][2], 3)
    return out


class SiLUFeedForward(FeedForward):
    def forward(self, x):
        return self.down(F.silu(self.up(x)))


def exercise_8(seeds=(2026, 2027, 2028)):
    """SiLU دون بوابة، بعرض 256: هل الفرق من الدالة أم من البوابة؟"""
    torch.set_num_threads(1)
    data = bigram.load_data()
    out = {}
    for seed in seeds:
        model = make_ffn("gelu", 256, seed)
        for block in model.blocks:
            block.ffn.__class__ = SiLUFeedForward
        history, best, _ = fit(model, data, epochs=40, patience=3)
        out[seed] = round(history[best][2], 3)
    return out


if __name__ == "__main__":
    print("4:", exercise_4())
    print("5:", exercise_5())
    print("6:", exercise_6())
    print("7:", exercise_7())
    print("8:", exercise_8())
