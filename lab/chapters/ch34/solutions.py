"""حلول تمارين الفصل الرابع والثلاثين التي تحتاج إلى تشغيل.

    python solutions.py       # من مجلد lab/chapters/ch34

الأرقام تختلف من جهاز إلى آخر، لأن كل جهاز درّب نماذجه بنفسه.
"""
import collections
import random
import statistics
import time

import torch

import harness as H

E, S, R, I, C, Q = H.E, H.S, H.R, H.I, H.C, H.Q
SP, K, D, P = H.SP, H.K, H.D, H.P
HELDOUT = H.load_heldout()
MODELS = E.load_models()
MODELS["grpo4"] = Q.quantized(MODELS["grpo"], 4, 32)
THIRD = {"add": ("اجمع {a} و{b}.", "Add {a} and {b}."),
         "next": ("ما الذي بعد {a}؟", "What comes right after {a}?"),
         "max": ("اختر الأكبر: {a}، {b}", "Pick the larger: {a}, {b}"),
         "copy": ("انسخ: {w}", "Copy: {w}"),
         "translate": ("بالإنجليزية، {w} هي", "In Arabic, {w} is")}


def both_languages(rows):
    """عدد المجموعات التي أصاب فيها النموذج السؤالين باللغتين."""
    groups = collections.defaultdict(list)
    for x in rows.values():
        groups[x["group"]].append(x["greedy"])
    return sum(all(v) for v in groups.values())


def exercise_4():
    for name, m in MODELS.items():
        if name == "base":
            continue
        rows = H.run(m, HELDOUT)
        print("تمرين 4:", name, sum(x["greedy"] for x in rows.values()),
              both_languages(rows))


def doc_bits(model, tokens, table):
    """البتات لكل بايت لكل وثيقة وحدها، بنوافذ من 128 داخلها."""
    t = [int(x) for x in tokens]
    starts = [i for i, x in enumerate(t) if x == C.BOS] + [len(t)]
    out = []
    with torch.no_grad():
        for a, b in zip(starts, starts[1:]):
            doc, nats, size = t[a:b], 0.0, 0
            for i in range(0, len(doc) - 1, 128):
                x = torch.tensor([doc[i:i + 128]])
                y = torch.tensor(doc[i + 1:i + 129])
                scores = model(x)[0, :len(y)].double()
                logp = torch.log_softmax(scores, -1)
                nats -= logp.gather(1, y.unsqueeze(1)).sum().item()
                size += sum(len(table.get(v, b"")) for v in y.tolist())
            if size >= 200:
                out.append(nats / 0.6931471805599453 / size)
    return out


def exercise_5():
    table = P.build_table(P.load_merges())
    for lang in ("ar", "en"):
        bits = doc_bits(MODELS["base"], S.read(f"{lang}_test"), table)
        print("تمرين 5:", lang, len(bits), round(min(bits), 2),
              round(statistics.median(bits), 2), round(max(bits), 2))


def exercise_6():
    chats = [C.encode_chat(r["messages"], S.ENC)[0]
             for r in I.build()["train"]]
    draft = SP.Bigram(SP.bigram_counts([t for c in chats for t in c],
                                       V=C.V_CHAT))
    grpo = MODELS["grpo"]
    same = 0
    for r in HELDOUT:
        ref, _ = K.generate_cached(grpo, D.ask(r), 12, temperature=0)
        same += SP.speculative(grpo, draft, D.ask(r), 12)[0] == ref
    t0 = time.perf_counter()
    for r in HELDOUT:
        SP.speculative(grpo, draft, D.ask(r), 12)
    ms = (time.perf_counter() - t0) / len(HELDOUT) * 1000
    alone = H.cost(grpo, HELDOUT)
    print("تمرين 6:", same, len(HELDOUT), round(alone, 2), round(ms, 2))


def reword(r, templates):
    """السؤال نفسه بصياغة أخرى: الأعداد أو الكلمة نفسها."""
    q = r["messages"][-2]["content"]
    k = 0 if r["lang"] == "ar" else 1
    nums = R.numbers_in(q)
    if r["task"] in ("add", "max"):
        text = templates[r["task"]][k].format(a=nums[0], b=nums[1])
    elif r["task"] == "next":
        text = templates["next"][k].format(a=nums[0])
    else:
        text = templates[r["task"]][k].format(w=q.split(": ")[-1])
    out = dict(r, id=r["id"] + "-w", messages=[
        {"role": "user", "content": text}, r["messages"][-1]])
    return out


def exercise_7():
    third = [reword(r, THIRD) for r in HELDOUT]
    digest = H.freeze(third, H.OUT / "third")
    old = [r["messages"][-2]["content"]
           for part in I.build().values() for r in part]
    found = H.nearest(third, old)
    print("تمرين 7:", digest[:16], sum(s for s, _ in found),
          round(max(j for _, j in found), 2))
    for name in ("sft", "dpo", "more", "grpo"):
        rows = H.run(MODELS[name], third)
        print("تمرين 7:", name, sum(x["greedy"] for x in rows.values()),
              sum(H.echo(r) for r in third))


def exercise_8(seed=2026):
    splits = I.build()
    tasks = [r for r in splits["train"] if r["task"] in H.NEW]
    both = splits["train"] + [reword(r, H.NEW) for r in tasks]
    random.Random(seed).shuffle(both)
    model = S.load_sft()
    S.finetune(model, S.encode_all(both), S.encode_all(splits["val"]),
               epochs=1)
    model.eval()
    rows = H.run(model, HELDOUT)
    old = H.run(model, splits["test"])
    print("تمرين 8:", sum(x["greedy"] for x in rows.values()),
          sum(x["greedy"] for x in old.values()))


if __name__ == "__main__":
    exercise_4()
    exercise_5()
    exercise_6()
    exercise_7()
    exercise_8()
