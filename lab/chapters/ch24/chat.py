"""صيغة المحادثة من الفصل الرابع والعشرين، كما كُتبت في المتن.

نضيف إلى مفردات الفصل الثالث والعشرين ثلاثة توكنات لا يكتبها أي نص:
توكن لكل دور. والرسالة: توكن دورها، ثم توكنات نصها، ثم EOS.
"""
import math
import sys
from pathlib import Path

import torch

CH = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(CH / "ch23"), str(CH / "ch24")]
from corpus import BOS, EOS, Encoder, load_merges  # noqa: E402
from mini_bpe import PAD, build_table  # noqa: E402
from pretrain import CFG  # noqa: E402

SYSTEM, USER, ASSISTANT = 2048, 2049, 2050
ROLE_ID = {"system": SYSTEM, "user": USER, "assistant": ASSISTANT}
ROLE_OF = {i: r for r, i in ROLE_ID.items()}
V_CHAT = 2051
MAX_TOKENS = 128
IGNORE = -100


def check_order(messages, complete=True):
    """system اختياري أولًا، ثم user وassistant بالتناوب."""
    roles = [m["role"] for m in messages]
    if roles and roles[0] == "system":
        roles = roles[1:]
    expected = ["user", "assistant"] * len(roles)
    if not roles or roles != expected[:len(roles)]:
        raise ValueError(f"ترتيب الأدوار غير مقبول: {roles}")
    if complete and roles[-1] != "assistant":
        raise ValueError("المحادثة للتدريب تنتهي برد assistant")
    if not complete and roles[-1] != "user":
        raise ValueError("بداية التوليد تنتهي برسالة user")


def encode_chat(messages, enc, complete=True, max_tokens=MAX_TOKENS):
    """يعيد التوكنات، ولكل توكن: هل نتعلم أن نتنبأ به؟"""
    check_order(messages, complete)
    ids, learn = [BOS], [False]
    for m in messages:
        body = enc(m["content"]) + [EOS]
        mine = m["role"] == "assistant"
        ids += [ROLE_ID[m["role"]]] + body
        learn += [False] + [mine] * len(body)
    if not complete:
        ids.append(ASSISTANT)
        learn.append(False)
    if len(ids) > max_tokens:
        raise ValueError(f"المحادثة {len(ids)} توكنًا، والحد {max_tokens}")
    return ids, learn


def decode_chat(ids, merges):
    """العكس: من التوكنات إلى الرسائل، أو خطأ إن لم تكن الصيغة صيغتنا."""
    table = build_table(merges)
    if not ids or ids[0] != BOS:
        raise ValueError("المحادثة تبدأ بـBOS")
    messages, i = [], 1
    while i < len(ids):
        if ids[i] not in ROLE_OF:
            raise ValueError(f"توقعنا توكن دور في الموضع {i}")
        end = ids.index(EOS, i + 1)
        body = ids[i + 1:end]
        if any(t not in table for t in body):
            raise ValueError(f"توكن خاص داخل نص الرسالة قبل {end}")
        text = b"".join(table[t] for t in body).decode("utf-8")
        messages.append({"role": ROLE_OF[ids[i]], "content": text})
        i = end + 1
    return messages


def collate(encoded):
    """دفعة من محادثات بأطوال مختلفة: نحشو في آخر كل صف."""
    T = max(len(ids) for ids, _ in encoded) - 1
    x = torch.full((len(encoded), T), PAD)
    y = torch.full((len(encoded), T), IGNORE)
    for row, (ids, learn) in enumerate(encoded):
        n = len(ids) - 1
        x[row, :n] = torch.tensor(ids[:-1])
        target = [t if ok else IGNORE for t, ok in zip(ids[1:], learn[1:])]
        y[row, :n] = torch.tensor(target)
    return x, y


def add_tokens(model, n):
    """يضيف n صفًا إلى التضمين والإخراج، بمتوسط الصفوف القديمة."""
    old_emb, old_head = model.emb.weight.data, model.head.weight.data
    V, d = old_emb.shape
    model.emb = torch.nn.Embedding(V + n, d)
    model.head = torch.nn.Linear(d, V + n, bias=False)
    with torch.no_grad():
        model.emb.weight[:V] = old_emb
        model.head.weight[:V] = old_head
        model.emb.weight[V:] = old_emb.mean(dim=0)
        model.head.weight[V:] = old_head.mean(dim=0)
    model.cfg["V"] = V + n
    return model


def assistant_loss(model, x, y):
    """متوسط الخسارة على توكنات assistant وحدها، والأوزان ثابتة."""
    model.eval()
    with torch.no_grad():
        scores = model(x)
        loss = torch.nn.functional.cross_entropy(
            scores.reshape(-1, scores.shape[-1]), y.reshape(-1),
            ignore_index=IGNORE, reduction="sum")
    return loss.item() / (y != IGNORE).sum().item()


def reply(model, merges, messages, n_new=40, temperature=0.8, seed=2026):
    """يولّد رد assistant حتى EOS، أو حتى n_new توكنًا.

    بدرجة حرارة 0 نأخذ أعلى توكن احتمالًا في كل خطوة، فلا عشوائية.
    """
    enc = Encoder(merges)
    ids, _ = encode_chat(messages, enc, complete=False)
    g = torch.Generator().manual_seed(seed)
    out = []
    model.eval()
    with torch.no_grad():
        for _ in range(n_new):
            scores = model(torch.tensor([ids + out]))[0, -1].double()
            scores[[PAD, BOS]] = -math.inf
            if temperature == 0:
                nxt = scores.argmax().item()
            else:
                p = torch.softmax(scores / temperature, dim=0)
                nxt = torch.multinomial(p, 1, generator=g).item()
            if nxt == EOS:
                return decode_text(out, merges), True
            out.append(nxt)
    return decode_text(out, merges), False


def decode_text(ids, merges):
    table = build_table(merges)
    names = {SYSTEM: "<system>", USER: "<user>", ASSISTANT: "<assistant>"}
    parts = [names.get(t, table.get(t, b""))
             for t in ids]
    return b"".join(p.encode() if isinstance(p, str) else p
                    for p in parts).decode("utf-8", errors="replace")


__all__ = ["CFG", "Encoder", "load_merges"]
