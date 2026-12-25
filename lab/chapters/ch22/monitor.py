"""مراقبة التدريب من الفصل الثاني والعشرين، كما كُتبت في المتن.

    python monitor.py         # من مجلد lab/chapters/ch22: يدرّب ثلاثة تدريبات ويكتب سجلاتها
"""
import csv
import math
import statistics
import sys
from pathlib import Path

import torch

CH = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(CH / "ch20")]
from mixed import (MODERN, AdamW, bigram, build, chunk_batches,  # noqa: E402
                   data_and_tokens, lr_at, use_doc)

LOGS = CH.parent / "data/logs"


def grad_norm(model):
    return math.sqrt(sum(float(p.grad.pow(2).sum()) for p in model.parameters()))


def weight_norm(model):
    return math.sqrt(sum(float(p.detach().pow(2).sum()) for p in model.parameters()))


def train_logged(model, opt, tokens, data, epochs, log, schedule=None,
                 clip=1.0):
    """يدرّب ويكتب في log سطرًا لكل خطوة وسطرًا لكل دورة."""
    fields = ["epoch", "step", "lr", "loss", "grad_norm", "update",
              "train", "val"]
    with open(log, "w", newline="") as f:
        writer = csv.DictWriter(f, fields)
        writer.writeheader()
        step = 0
        for epoch in range(1, epochs + 1):
            model.train()
            for x, y in chunk_batches(tokens, seed=2026 + epoch, shift=True):
                step += 1
                if schedule is not None:
                    opt.lr = schedule(step)
                s, n = bigram.nll(model(x), y)
                opt.zero_grad()
                (s / n).backward()
                norm = grad_norm(model)
                if clip is not None:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
                before = [p.detach().clone() for p in model.parameters()]
                opt.step()
                moved = math.sqrt(sum(float((p.detach() - b).pow(2).sum())
                                      for p, b in zip(model.parameters(), before)))
                writer.writerow({"epoch": epoch, "step": step, "lr": opt.lr,
                                 "loss": s.item() / n, "grad_norm": norm,
                                 "update": moved / weight_norm(model)})
                if not math.isfinite(s.item()):
                    return
            model.eval()
            writer.writerow({"epoch": epoch, "step": step,
                             "train": bigram.evaluate(model, data["train"]),
                             "val": bigram.evaluate(model, data["val"])})
            f.flush()


def read_log(log):
    steps, epochs = [], []
    with open(log, newline="") as f:
        for row in csv.DictReader(f):
            row = {k: float(v) for k, v in row.items() if v != ""}
            (epochs if "val" in row else steps).append(row)
    return steps, epochs


def memorizing(epochs, delta=0.01, patience=2):
    """أول دورة في سلسلة: التحقق أسوأ من أفضله بأكثر من delta، والتدريب أحسن."""
    best, streak = epochs[0], []
    for e in epochs:
        if e["val"] < best["val"]:
            best, streak = e, []
        elif (e["val"] - best["val"] > delta
              and best["train"] - e["train"] > delta):
            streak.append(int(e["epoch"]))
            if len(streak) == patience:
                return streak[0]
        else:
            streak = []
    return None


def warnings(steps, window=20, factor=5, max_update=0.1):
    """خطوات بنسبة تحديث كبيرة، وخطوات قفز فيها طول التدرّج فوق factor × الوسيط."""
    big_update, spike = [], []
    for i, s in enumerate(steps):
        recent = [r["grad_norm"] for r in steps[max(0, i - window):i]]
        if s["update"] > max_update:
            big_update.append(int(s["step"]))
        typical = statistics.median(recent) if recent else None
        if typical is not None and s["grad_norm"] > factor * typical:
            spike.append(int(s["step"]))
    return big_update, spike


RUNS = {"healthy": dict(epochs=15, lr=3e-3, cosine=True),
        "memorize": dict(epochs=40, lr=3e-3, cosine=False),
        "explode": dict(epochs=15, lr=3e-2, cosine=False, clip=None)}


def run(name, tokens, data, seed=2026):
    cfg = RUNS[name]
    total = cfg["epochs"] * 15
    lr = cfg["lr"]
    schedule = (lambda k: lr_at(k, total, 15, lr, lr / 10)) if cfg["cosine"] else None
    model = use_doc(build(MODERN, seed))
    LOGS.mkdir(parents=True, exist_ok=True)
    log = LOGS / f"{name}.csv"
    train_logged(model, AdamW(model.parameters(), lr=lr), tokens, data,
                 cfg["epochs"], log, schedule, cfg.get("clip", 1.0))
    return read_log(log)


if __name__ == "__main__":
    torch.set_num_threads(1)
    data, tokens = data_and_tokens()
    for name in RUNS:
        steps, epochs = run(name, tokens, data)
        print(name, len(steps), round(epochs[-1]["val"], 3))
