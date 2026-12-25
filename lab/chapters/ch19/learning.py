"""عملية التعلّم من الفصل التاسع عشر، كما كُتبت في المتن.

    python learning.py        # من مجلد lab/chapters/ch19: يقارن AdamW بنسخة PyTorch
"""
import copy
import math
import sys
from pathlib import Path

import torch

CH = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(CH / "ch18")]
from engine import (CORPUS, MODERN, STORE, bigram, build, build_store,  # noqa: E402
                    chunk_batches, read, use_doc)


class SGD:
    """الخطوة البسيطة من الفصل الثالث، ومعها زخم إن طلبناه."""

    def __init__(self, params, lr, momentum=0.0):
        self.params = list(params)
        self.lr, self.momentum = lr, momentum
        self.m = [torch.zeros_like(p) for p in self.params]

    def zero_grad(self):
        for p in self.params:
            p.grad = None

    @torch.no_grad()
    def step(self):
        for p, m in zip(self.params, self.m):
            m.mul_(self.momentum).add_(p.grad)
            p.sub_(self.lr * m)


class AdamW:
    """AdamW بأيدينا. correct وdecoupled لتجارب القسم 19.6 فقط."""

    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8,
                 weight_decay=0.01, correct=True, decoupled=True):
        self.params = list(params)
        self.lr, self.eps, self.wd = lr, eps, weight_decay
        self.b1, self.b2 = betas
        self.correct, self.decoupled = correct, decoupled
        self.m = [torch.zeros_like(p) for p in self.params]
        self.v = [torch.zeros_like(p) for p in self.params]
        self.t = 0

    def zero_grad(self):
        for p in self.params:
            p.grad = None

    @torch.no_grad()
    def step(self):
        self.t += 1
        for p, m, v in zip(self.params, self.m, self.v):
            g = p.grad
            if not self.decoupled:
                g = g + self.wd * p                     # L2 داخل التدرّج
            m.mul_(self.b1).add_((1 - self.b1) * g)     # الزخم
            v.mul_(self.b2).add_((1 - self.b2) * g * g)  # حجم التدرّج
            if self.correct:
                m_hat = m / (1 - self.b1 ** self.t)     # تصحيح البداية
                v_hat = v / (1 - self.b2 ** self.t)
            else:
                m_hat, v_hat = m, v
            if self.decoupled:
                p.mul_(1 - self.lr * self.wd)           # الاضمحلال
            p.sub_(self.lr * m_hat / (v_hat.sqrt() + self.eps))


def lr_at(step, total, warmup, peak, low):
    """إحماء خطي إلى peak، ثم انخفاض بجيب التمام إلى low عند total."""
    if step <= warmup:
        return peak * step / warmup
    done = (step - warmup) / (total - warmup)
    return low + (peak - low) * (1 + math.cos(math.pi * done)) / 2


def fit_opt(model, opt, batches, val, epochs=40, patience=3,
            schedule=None):
    """fit_batches من الفصل الثامن عشر، والمُحسِّن والجدولة فيها نمررهما."""
    model.eval()
    best_val, best_epoch = bigram.evaluate(model, val), 0
    best_state = copy.deepcopy(model.state_dict())
    history, step = [], 0
    for epoch in range(1, epochs + 1):
        model.train()
        for x, y in batches(2026 + epoch):
            step += 1
            if schedule is not None:
                opt.lr = schedule(step)
            s, n = bigram.nll(model(x), y)
            opt.zero_grad()
            (s / n).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        model.eval()
        val_loss = bigram.evaluate(model, val)
        history.append(val_loss)
        if val_loss < best_val:
            best_val, best_epoch = val_loss, epoch
            best_state = copy.deepcopy(model.state_dict())
        elif patience is not None and epoch - best_epoch >= patience:
            break
    model.load_state_dict(best_state)
    return best_epoch, best_val, history


OPTIMIZERS = {
    "sgd": lambda p: SGD(p, lr=0.3),
    "momentum": lambda p: SGD(p, lr=0.1, momentum=0.9),
    "no_correct": lambda p: AdamW(p, lr=3e-3, correct=False),
    "l2": lambda p: AdamW(p, lr=3e-3, decoupled=False),
    "adamw": lambda p: AdamW(p, lr=3e-3),
}


def data_and_tokens():
    if not (STORE / "train.bin").exists():
        build_store(CORPUS, STORE)
    return bigram.load_data(), read("train")


def compare(seeds=(2026, 2027, 2028)):
    torch.set_num_threads(1)
    data, tokens = data_and_tokens()
    batches = lambda s: chunk_batches(tokens, seed=s, shift=True)
    out = {}
    for seed in seeds:
        for name, make in OPTIMIZERS.items():
            model = use_doc(build(MODERN, seed))
            out[name, seed] = fit_opt(model, make(model.parameters()),
                                      batches, data["val"])[:2]
    return out


if __name__ == "__main__":
    torch.set_num_threads(1)
    data, tokens = data_and_tokens()
    batches = lambda s: chunk_batches(tokens, seed=s, shift=True)
    ours, theirs = use_doc(build(MODERN)), use_doc(build(MODERN))
    runs = [fit_opt(ours, AdamW(ours.parameters(), lr=3e-3), batches, data["val"]),
            fit_opt(theirs, torch.optim.AdamW(theirs.parameters(), lr=3e-3,
                                              weight_decay=0.01, foreach=False),
                    batches, data["val"])]
    for name, (best, loss, _) in zip(("ours", "torch"), runs):
        print(name, best, round(loss, 4))
