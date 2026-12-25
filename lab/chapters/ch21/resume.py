"""حفظ التدريب واستئنافه من الفصل الحادي والعشرين، كما كُتب في المتن.

    python resume.py               # من مجلد lab/chapters/ch21: يدرّب متصلًا، ثم يوقف ويستأنف
    python resume.py --resume F    # يكمل التدريب من الملف F في عملية جديدة
"""
import copy
import math
import os
import sys
from pathlib import Path

import torch

CH = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(CH / "ch20")]
from mixed import (MODERN, AdamW, bigram, build, chunk_batches,  # noqa: E402
                   data_and_tokens, lr_at, use_doc)

EPOCHS, PER_EPOCH, LR = 15, 15, 3e-3
TOTAL = EPOCHS * PER_EPOCH


def schedule(step):
    return lr_at(step, TOTAL, PER_EPOCH, LR, LR / 10)


def fresh(seed=2026):
    """كل ما يتغير أثناء التدريب، في قاموس واحد."""
    model = use_doc(build(MODERN, seed))
    return {"model": model, "opt": AdamW(model.parameters(), lr=LR),
            "epoch": 1, "done": 0, "step": 0,
            "best_val": math.inf, "best_epoch": 0, "best_state": None}


def train_from(state, tokens, val, stop_at=None):
    """يدرّب من حيث تقول state. يتوقف بعد الخطوة stop_at إن أعطيناها."""
    model, opt = state["model"], state["opt"]
    for epoch in range(state["epoch"], EPOCHS + 1):
        model.train()
        batches = chunk_batches(tokens, seed=2026 + epoch, shift=True)
        for i, (x, y) in enumerate(batches):
            if i < state["done"]:
                continue                       # دفعة درّبنا عليها قبل الحفظ
            state["step"] += 1
            opt.lr = schedule(state["step"])
            s, n = bigram.nll(model(x), y)
            opt.zero_grad()
            (s / n).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            state["done"] = i + 1
            if state["step"] == stop_at:
                return state
        model.eval()
        val_loss = bigram.evaluate(model, val)
        if val_loss < state["best_val"]:
            state["best_val"], state["best_epoch"] = val_loss, epoch
            state["best_state"] = copy.deepcopy(model.state_dict())
        state["epoch"], state["done"] = epoch + 1, 0
    return state


def opt_state(opt):
    return {"t": opt.t, "lr": opt.lr, "m": opt.m, "v": opt.v}


def load_opt_state(opt, saved):
    opt.t, opt.lr = saved["t"], saved["lr"]
    for mine, theirs in zip(opt.m + opt.v, saved["m"] + saved["v"]):
        mine.copy_(theirs)


def save(state, path):
    """يكتب في ملف مؤقت، ثم يستبدله بالملف دفعة واحدة."""
    blob = {k: v for k, v in state.items() if k not in ("model", "opt")}
    blob["model"] = state["model"].state_dict()
    blob["opt"] = opt_state(state["opt"])
    blob["rng"] = torch.get_rng_state()
    tmp = path.with_suffix(".tmp")
    torch.save(blob, tmp)
    os.replace(tmp, path)


def load(path, seed=2026):
    blob = torch.load(path, weights_only=True)
    state = fresh(seed)
    state["model"].load_state_dict(blob["model"])
    load_opt_state(state["opt"], blob["opt"])
    torch.set_rng_state(blob["rng"])
    for key in ("epoch", "done", "step", "best_val", "best_epoch", "best_state"):
        state[key] = blob[key]
    return state


def same_weights(a, b):
    return all(torch.equal(p, q) for p, q in zip(a.parameters(), b.parameters()))


if __name__ == "__main__":
    torch.set_num_threads(1)
    data, tokens = data_and_tokens()
    if "--resume" in sys.argv:
        path = Path(sys.argv[sys.argv.index("--resume") + 1])
        state = train_from(load(path), tokens, data["val"])
        torch.save(state["model"].state_dict(), path.with_suffix(".final"))
        print("resumed", state["best_epoch"], round(state["best_val"], 2))
    else:
        whole = train_from(fresh(), tokens, data["val"])
        print("whole", whole["best_epoch"], round(whole["best_val"], 2))
