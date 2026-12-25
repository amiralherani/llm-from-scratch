"""بيانات التعليمات من الفصل الرابع والعشرين، كما كُتبت في المتن.

    python instructions.py     # من مجلد lab/chapters/ch24: يكتب الأقسام في lab/data/instructions

نوعان من المحادثات: أربعون كتبها المؤلف بيده في الطبعة الأولى، ومحادثات
نولّدها بقواعد، لكل منها جواب واحد صحيح نستطيع أن نتحقق منه.
"""
import collections
import hashlib
import json
import sys
from pathlib import Path

CH = Path(__file__).resolve().parents[1]
LAB = CH.parent
OUT = LAB / "data/instructions"
ORIGINAL = LAB / "project/data/ch24"
LICENSE = "أمثلة تعليمية أصلية لهذا الكتاب، بلا نص من طرف ثالث"

WORDS = [
    ("شمس", "sun"), ("قمر", "moon"), ("ماء", "water"), ("كتاب", "book"),
    ("بيت", "house"), ("باب", "door"), ("شجرة", "tree"), ("بحر", "sea"),
    ("قطة", "cat"), ("كلب", "dog"), ("طائر", "bird"), ("سمكة", "fish"),
    ("حليب", "milk"), ("خبز", "bread"), ("تفاحة", "apple"), ("سيارة", "car"),
    ("طريق", "road"), ("مدينة", "city"), ("مدرسة", "school"),
    ("معلم", "teacher"), ("طالب", "student"), ("قلم", "pen"),
    ("ورقة", "paper"), ("طاولة", "table"), ("كرسي", "chair"),
    ("نافذة", "window"), ("نهر", "river"), ("جبل", "mountain"),
    ("نجمة", "star"), ("سماء", "sky"), ("مطر", "rain"), ("ريح", "wind"),
    ("نار", "fire"), ("ذهب", "gold"), ("حديد", "iron"), ("ملح", "salt"),
    ("سكر", "sugar"), ("قهوة", "coffee"), ("شاي", "tea"),
    ("صديق", "friend"), ("أم", "mother"), ("أب", "father"),
    ("أخ", "brother"), ("أخت", "sister"), ("طفل", "child"), ("يد", "hand"),
    ("عين", "eye"), ("رأس", "head"), ("قلب", "heart"), ("يوم", "day"),
    ("ليل", "night"), ("صباح", "morning"), ("سنة", "year"),
    ("أسبوع", "week"), ("حديقة", "garden"), ("زهرة", "flower"),
    ("حصان", "horse"), ("جمل", "camel"), ("سفينة", "ship"),
    ("سوق", "market"),
]

PROMPTS = {
    "add": ("كم يساوي {a} + {b}؟", "What is {a} + {b}?"),
    "next": ("ما العدد الذي يأتي بعد {a}؟", "What number comes after {a}?"),
    "max": ("أيهما أكبر: {a} أم {b}؟", "Which is larger: {a} or {b}?"),
    "copy": ("اكتب هذه الكلمة كما هي: {w}", "Repeat this word exactly: {w}"),
    "translate": ("ترجم إلى الإنجليزية: {w}", "Translate into Arabic: {w}"),
}
SYSTEM = ("أجب برقم فقط.", "Reply with a number only.")


def chat(user, answer, system=None):
    messages = [{"role": "system", "content": system}] if system else []
    return messages + [{"role": "user", "content": user},
                       {"role": "assistant", "content": answer}]


def record(task, group, lang, messages):
    return {"id": f"{group}-{lang}", "group": group, "task": task,
            "lang": lang, "messages": messages,
            "source": "generated-ch24", "license": LICENSE}


def generated():
    """كل مسألة باللغتين، في مجموعة واحدة."""
    out = []
    for a in range(10):
        for b in range(a, 10):
            group = f"add-{a}-{b}"
            for x, y in {(a, b), (b, a)}:
                for k, lang in enumerate(("ar", "en")):
                    system = SYSTEM[k] if (a + b) % 2 else None
                    q = PROMPTS["add"][k].format(a=x, b=y)
                    out.append(record("add", group, lang,
                                      chat(q, str(x + y), system)))
    for a in range(99):
        for k, lang in enumerate(("ar", "en")):
            q = PROMPTS["next"][k].format(a=a)
            out.append(record("next", f"next-{a}", lang, chat(q, str(a + 1))))
    for a in range(15):
        for b in range(a + 1, 15):
            for x, y in ((a, b), (b, a)):
                for k, lang in enumerate(("ar", "en")):
                    q = PROMPTS["max"][k].format(a=x, b=y)
                    out.append(record("max", f"max-{a}-{b}", lang,
                                      chat(q, str(b))))
    for ar, en in WORDS:
        group = f"word-{en}"
        for k, (lang, w) in enumerate((("ar", ar), ("en", en))):
            q = PROMPTS["copy"][k].format(w=w)
            out.append(record("copy", group, lang, chat(q, w)))
            q = PROMPTS["translate"][k].format(w=w)
            other = en if lang == "ar" else ar
            out.append(record("translate", group, lang, chat(q, other)))
    return out


def original():
    """الأربعون من الطبعة الأولى، بصيغة سجلاتنا."""
    out = []
    for split in ("train", "val", "test"):
        path = ORIGINAL / f"{split}.jsonl"
        for line in path.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            out.append({"id": r["id"], "group": r["group_id"],
                        "task": "authored", "lang": r["language"],
                        "messages": r["messages"],
                        "source": "authored-ch24", "license": LICENSE})
    return out


def split_of(group):
    """القسم من بصمة المجموعة: النظيران باللغتين في القسم نفسه دائمًا."""
    r = int(hashlib.sha256(group.encode()).hexdigest(), 16) % 10
    return {0: "val", 1: "test"}.get(r, "train")


def build():
    splits = collections.defaultdict(list)
    for r in original() + generated():
        splits[split_of(r["group"])].append(r)
    return dict(splits)


def write(splits, out=OUT):
    out.mkdir(parents=True, exist_ok=True)
    for name, records in splits.items():
        with open(out / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")


def read(name, out=OUT):
    with open(out / f"{name}.jsonl", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


if __name__ == "__main__":
    splits = build()
    write(splits)
    for name in ("train", "val", "test"):
        print(name, len(splits[name]))
    sys.exit(0)
