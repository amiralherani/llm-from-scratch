"""قوانين التوسع من الفصل الحادي والأربعين، كما كُتبت في المتن.

    python scaling.py           # من مجلد lab/chapters/ch41: الشبكة والاختبار
    python scaling.py --grid    # الشبكة وحدها

كل تجربة تُحفظ في data/scaling/runs.json حين تنتهي. فإن قطعت التشغيل
وأعدته، أكمل من حيث وقف ولم يُعِد ما انتهى.
"""
import json
import math
import sys
import time
from pathlib import Path

import torch

CH = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(CH / "ch22"), str(CH / "ch23")]
import pretrain as P  # noqa: E402

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")   # طرفية Windows

# العرض d: (الكتل، رؤوس الاستعلام، رؤوس المفاتيح والقيم، عرض الشبكة الأمامية)
SHAPES = {12: (2, 2, 1, 32), 16: (2, 2, 1, 44), 24: (2, 2, 1, 64),
          32: (2, 2, 1, 86), 48: (2, 4, 2, 128), 64: (2, 4, 2, 172),
          80: (3, 4, 2, 214), 96: (3, 4, 2, 256), 104: (4, 4, 2, 280),
          128: (4, 4, 2, 344)}
GRID = {3e11: (12, 16, 24, 32, 48),
        1e12: (16, 24, 32, 48, 64),
        3e12: (32, 48, 64, 80, 96)}
TEST = {1e13: (48, 64, 80, 96)}
NOISE = {1e12: (24, 32, 48)}
SEED, SEEDS = 2026, (2027, 2028)
BIG = 128                   # شكل النموذج الجديد من الفصل الثامن والثلاثين
BIG_STEPS = 3860            # دورتان من تدريبه
OUT = P.LAB / "data/scaling/runs.json"
PREDICTION = OUT.parent / "prediction.json"


def shape(d):
    L, heads, kv, f = SHAPES[d]
    return dict(P.CFG, d=d, L=L, n_heads=heads, n_kv=kv, f=f)


def per_token(cfg):
    """المَعلَمات التي تدخل في ضرب لكل توكن: كل شيء إلا جدول التضمين."""
    total = sum(p.numel() for p in P.build(cfg).parameters())
    return total - cfg["V"] * cfg["d"]


def steps_for(cfg, C):
    """عدد الخطوات الذي ينفق C = 6ND، بدفعات P.BATCH × P.T."""
    return round(C / (6 * per_token(cfg)) / (P.BATCH * P.T))


def train_budget(cfg, tokens, C, seed=SEED, lr=P.LR):
    """ندرّب نموذجًا جديدًا بحساب C، ثم نقيس متوسط التحقق باللغتين."""
    steps = steps_for(cfg, C)
    torch.manual_seed(seed)
    model = P.use_doc(P.build(cfg, seed))
    opt = P.AdamW(model.parameters(), lr=lr)
    warm = max(1, steps // 10)
    step, epoch = 0, 0
    while step < steps:
        epoch += 1
        for x, y in P.chunk_batches(tokens, P.T, P.BATCH, seed=seed + epoch,
                                    shift=True):
            step += 1
            opt.lr = P.lr_at(step, steps, warm, lr, lr / 10)
            s, n = P.bigram.nll(model(x), y)
            opt.zero_grad()
            (s / n).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if step == steps:
                break
    val = P.val_losses(model)
    D = steps * P.BATCH * P.T
    return {"N": per_token(cfg), "D": D, "steps": steps,
            "epochs": round(D / len(tokens), 2),
            "loss": (val["ar"] + val["en"]) / 2}


def vertex(points):
    """رأس القطع المكافئ المارّ بثلاث نقاط (x, y)."""
    (x1, y1), (x2, y2), (x3, y3) = points
    den = (x1 - x2) * (x1 - x3) * (x2 - x3)
    a = (x3 * (y2 - y1) + x2 * (y1 - y3) + x1 * (y3 - y2)) / den
    b = (x3 * x3 * (y1 - y2) + x2 * x2 * (y3 - y1) + x1 * x1 * (y2 - y3)) / den
    c = y1 - a * x1 * x1 - b * x1
    x = -b / (2 * a)
    return x, a * x * x + b * x + c


def optimum(rows):
    """أفضل حجم لميزانية واحدة: القطع المكافئ في log N حول أقل خسارة."""
    rows = sorted(rows, key=lambda r: r["N"])
    i = min(range(len(rows)), key=lambda k: rows[k]["loss"])
    assert 0 < i < len(rows) - 1, "أقل خسارة على طرف الصف: أضف حجمًا"
    x, loss = vertex([(math.log(r["N"]), r["loss"]) for r in rows[i - 1:i + 2]])
    return math.exp(x), loss


def line(xs, ys):
    """أصغر المربعات لخط مستقيم: الميل والمقطع."""
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    k = (sum((x - mx) * (y - my) for x, y in zip(xs, ys))
         / sum((x - mx) ** 2 for x in xs))
    return k, my - k * mx


def power_law(pairs):
    """y = A · x^k من أزواج (x, y) بخط في اللوغاريتمين."""
    k, b = line([math.log(x) for x, _ in pairs], [math.log(y) for _, y in pairs])
    return math.exp(b), k


def key(C, d, seed):
    return f"{C:.3g} {d} {seed}"


def load(path=OUT):
    return json.loads(path.read_text()) if path.exists() else {}


def by_budget(done, budgets, seed=SEED):
    return {C: [done[key(C, d, seed)] for d in ds] for C, ds in budgets.items()}


def plan(test=True):
    jobs = [(C, d, SEED) for C, ds in GRID.items() for d in ds]
    jobs += [(C, d, s) for C, ds in NOISE.items() for d in ds for s in SEEDS]
    if test:
        jobs += [(C, d, SEED) for C, ds in TEST.items() for d in ds]
    return jobs


def run(jobs, path=OUT):
    done = load(path)
    tokens = P.read("train")
    path.parent.mkdir(parents=True, exist_ok=True)
    for C, d, seed in jobs:
        if key(C, d, seed) in done:
            continue
        t0 = time.time()
        row = train_budget(shape(d), tokens, C, seed)
        row["seconds"] = round(time.time() - t0)
        done[key(C, d, seed)] = row
        path.write_text(json.dumps(done, indent=1))
        print(f"C={C:.2e}  d={d:<3} seed={seed}  N={row['N']:>7,}  "
              f"D={row['D']:>10,}  loss={row['loss']:.4f}  {row['seconds']}s",
              flush=True)
    return done


def big_budget():
    """حساب النموذج الجديد في الفصل الثامن والثلاثين: 6 · N · D."""
    return 6 * per_token(shape(BIG)) * BIG_STEPS * P.BATCH * P.T


def law(done, budgets):
    """N_opt = A · C^k من أفضل حجم في كل ميزانية."""
    best = {C: optimum(rows)[0] for C, rows in by_budget(done, budgets).items()}
    return power_law(list(best.items()))


def nearest(N):
    """الشكل الذي يقترب عدد مَعلَماته من N أكثر من غيره."""
    return min(SHAPES, key=lambda d: abs(math.log(per_token(shape(d)) / N)))


def big_plan(done):
    """بعد الاختبار: القانون بالميزانيات الأربع يختار حجمًا لحساب الفصل 38."""
    A, k = law(done, {**GRID, **TEST})
    C = big_budget()
    return [(C, nearest(A * C ** k), SEED), (C, BIG, SEED)]


def freeze(done, path=PREDICTION):
    """نكتب التنبؤ من الشبكة وحدها، قبل أي تجربة اختبار، ولا نعيد كتابته."""
    if path.exists():
        return json.loads(path.read_text())
    A, k = law(done, GRID)
    out = {"A": A, "k": k,
           "predict": {f"{C:.3g}": A * C ** k for C in TEST},
           "sizes": {f"{C:.3g}": list(ds) for C, ds in TEST.items()}}
    path.write_text(json.dumps(out, indent=1))
    return out


def report(done):
    best = {C: optimum(rows) for C, rows in by_budget(done, GRID).items()}
    for C, (N, loss) in best.items():
        print(f"C={C:.0e}  N_opt={N:>9,.0f}  D/N={C / 6 / N / N:5.1f}  "
              f"loss={loss:.3f}")
    A, k = law(done, GRID)
    print(f"N_opt = {A:.3g} · C^{k:.3f}")
    if not all(key(C, d, SEED) in done for C, ds in TEST.items() for d in ds):
        return
    for C in TEST:
        N, loss = optimum(by_budget(done, TEST)[C])
        print(f"C={C:.0e}  predicted N_opt={A * C ** k:,.0f}  "
              f"measured {N:,.0f}  loss={loss:.3f}")
    A, k = law(done, {**GRID, **TEST})
    C = big_budget()
    print(f"four budgets: N_opt = {A:.3g} · C^{k:.3f};  "
          f"at C={C:.3g}: {A * C ** k:,.0f}")
    for job in big_plan(done):
        if key(*job) in done:
            row = done[key(*job)]
            print(f"C={C:.3g}  d={job[1]}  N={row['N']:,}  "
                  f"epochs={row['epochs']}  loss={row['loss']:.4f}")


if __name__ == "__main__":
    done = run(plan(test=False))
    freeze(done)
    if "--grid" not in sys.argv:
        done = run(plan(test=True))
        done = run(big_plan(done))
    report(done)
