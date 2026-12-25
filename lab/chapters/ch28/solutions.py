"""حلول تمارين الفصل الثامن والعشرين البرمجية. حاول بنفسك قبل القراءة.

    python solutions.py       # من مجلد lab/chapters/ch28

يحتاج إلى أوزان الفصل الخامس والعشرين، ويأخذ نحو عشر دقائق:
أكثر التمارين تدرّب من جديد.
"""
import collections
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import grpo as G  # noqa: E402

S, R, I = G.S, G.R, G.I
SPLITS = I.build()
TRAIN = SPLITS["train"]


def mean_reward(hist, a, b):
    return round(sum(r["reward"] for r in hist[a:b]) / (b - a), 3)


def mean_mixed(hist, a, b):
    return round(sum(r["mixed"] for r in hist[a:b]) / (b - a), 3)


def exercise_4():
    """تحديث واحد: النسبة واحد في كل توكن، فلا شيء يُقصّ."""
    model = S.load_sft()
    ref = G.frozen(model)
    opt = S.AdamW(model.parameters(), lr=G.LR)
    g = torch.Generator().manual_seed(4)
    row = G.step_once(model, ref, opt, TRAIN[:16], g, inner=1)
    print("التمرين 4:", row["clipped"], row["kl"])


def exercise_5():
    """أربع عيّنات بدل ثمانٍ."""
    saved = G.rollout.__defaults__
    G.rollout.__defaults__ = (4,) + saved[1:]
    try:
        hist = G.train_grpo(S.load_sft(), TRAIN, steps=150, every=150)
    finally:
        G.rollout.__defaults__ = saved
    print("التمرين 5:", mean_mixed(hist, 0, 25),
          mean_mixed(hist, 125, 150), mean_reward(hist, 0, 25),
          mean_reward(hist, 125, 150))


def exercise_6():
    """أفضلية بلا قسمة على الانحراف المعياري، كما في Dr. GRPO."""
    saved = G.advantages

    def centered(rewards, delta=1e-6):
        m = sum(rewards) / len(rewards)
        return [r - m for r in rewards]

    G.advantages = centered
    try:
        hist = G.train_grpo(S.load_sft(), TRAIN, steps=150, every=150)
    finally:
        G.advantages = saved
    base = G.train_grpo(S.load_sft(), TRAIN, steps=150, every=150)
    print("التمرين 6:", mean_reward(hist, 125, 150),
          mean_reward(base, 125, 150))
    print("  [0,1,0,0,0,0,0,0]:", [round(a, 3) for a in
          centered([0, 1, 0, 0, 0, 0, 0, 0])][:2],
          [round(a, 3) for a in saved([0, 1, 0, 0, 0, 0, 0, 0])][:2])


def exercise_7():
    """GRPO على الجمع وحده."""
    adds = [r for r in TRAIN if r["task"] == "add"]
    val = [r for r in SPLITS["val"] if r["task"] == "add"]
    sft = S.load_sft()
    before = R.signal(sft, val)["add"]
    model = S.load_sft()
    hist = G.train_grpo(model, adds, steps=150, every=150)
    after = R.signal(model.eval(), val)["add"]
    print("التمرين 7:", mean_reward(hist, 0, 25),
          mean_reward(hist, 125, 150), before[:2], after[:2],
          hist[-1]["val"]["add"])


def exercise_8():
    """بالمعدل الكبير: متوسط المكافأة لكل مهمة، كل 25 خطوة."""
    seen = []
    saved = G.score

    def recorder(record, out):
        r = saved(record, out)
        seen.append((record["task"], r))
        return r

    G.score = recorder
    try:
        G.train_grpo(S.load_sft(), TRAIN, lr=1e-3, every=300)
    finally:
        G.score = saved
    per = G.PROMPTS * G.K * 25
    for task in ("copy", "next"):
        row = []
        for i in range(0, len(seen), per):
            chunk = [r for t, r in seen[i:i + per] if t == task]
            row.append(round(sum(chunk) / len(chunk), 2))
        print("التمرين 8:", task, row)


if __name__ == "__main__":
    exercise_4()
    exercise_5()
    exercise_6()
    exercise_7()
    exercise_8()
