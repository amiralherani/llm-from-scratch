"""المكافآت القابلة للتحقق من الفصل السابع والعشرين، كما كُتبت في المتن.

    python reward.py     # من مجلد lab/chapters/ch27

يقيس إشارة التعلم على أسئلة التدريب والتحقق.

المتحقق يقرأ رد النموذج نصًا، ويعطيه 1 أو 0. لا ينفّذ شيئًا من الرد،
ولا يقرأ ملفًا، ولا يتصل بأحد.
"""
import collections
import math
import re
import sys
from pathlib import Path

import torch

CH = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(CH / "ch25"), str(CH / "ch26"), str(CH / "ch27")]
import sft as S  # noqa: E402
from dpo import sample  # noqa: E402

C, I = S.C, S.I
DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹",
                       "01234567890123456789")
INTEGER = re.compile(r"0|[1-9][0-9]{0,3}")
MAX_CHARS = 32


def as_integer(text):
    """العدد الصحيح الذي في الرد، أو None إن لم يكن الرد عددًا وحده."""
    text = text.translate(DIGITS)
    if INTEGER.fullmatch(text):
        return int(text)
    return None


def numbers_in(question):
    """الأعداد المكتوبة في السؤال، بالترتيب."""
    found = re.findall(r"\d+", question.translate(DIGITS))
    return [int(n) for n in found]


def expected(record):
    """الجواب الصحيح محسوبًا من السؤال نفسه، لا منقولًا من البيانات."""
    q = record["messages"][-2]["content"]
    task, nums = record["task"], numbers_in(q)
    if task == "add":
        return nums[0] + nums[1]
    if task == "next":
        return nums[0] + 1
    if task == "max":
        return max(nums)
    return record["messages"][-1]["content"]


def verify(record, text, ended):
    """1 إذا كان الرد صحيحًا ومكتوبًا كما نطلب، وإلا 0، ومعه السبب."""
    if not ended:
        return 0, "لم يتوقف"
    if len(text) > MAX_CHARS or "\ufffd" in text:
        return 0, "صيغة"
    want = expected(record)
    if isinstance(want, int):
        got = as_integer(text)
        if got is None:
            return 0, "صيغة"
        return (1, "صحيح") if got == want else (0, "خطأ")
    return (1, "صحيح") if text == want else (0, "خطأ")


def naive(record, text, ended):
    """مكافأة ساذجة: هل يظهر الجواب الصحيح في أي موضع من الرد؟"""
    return int(str(expected(record)) in text)


def group(model, record, k=8, temperature=1.0, seed=0, n_new=12):
    """k ردود بالعيّنة على سؤال واحد، ومكافأة كل رد."""
    g = torch.Generator().manual_seed(seed)
    prompt = record["messages"][:-1]
    out = []
    for _ in range(k):
        text = sample(model, prompt, temperature, g, n_new)
        ended = text is not None
        out.append(verify(record, text or "", ended)[0])
    return out


def signal(model, records, k=8, temperature=1.0, seed=2026):
    """لكل مهمة: متوسط المكافأة، وpass@k، ونسبة المجموعات المختلطة."""
    stats = collections.defaultdict(lambda: [0, 0, 0, 0])
    for i, r in enumerate(records):
        rewards = group(model, r, k, temperature, seed + i)
        s = stats[r["task"]]
        s[0] += sum(rewards)
        s[1] += any(rewards)
        s[2] += 0 < sum(rewards) < k
        s[3] += 1
    return {t: (round(a / (n * k), 3), round(b / n, 3),
                round(c / n, 3), n)
            for t, (a, b, c, n) in stats.items()}


def spread(rewards):
    """الانحراف المعياري لمكافآت المجموعة: صفر حين تتساوى كلها."""
    m = sum(rewards) / len(rewards)
    return math.sqrt(sum((r - m) ** 2 for r in rewards) / len(rewards))


if __name__ == "__main__":
    splits = I.build()
    model = S.load_sft()
    for name in ("train", "val"):
        print(name, signal(model, splits[name]))
