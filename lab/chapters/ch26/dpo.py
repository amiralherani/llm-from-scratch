"""المواءمة بالتفضيلات (DPO) من الفصل السادس والعشرين، كما كُتبت في المتن.

    python dpo.py        # من مجلد lab/chapters/ch26: يبني الأزواج ويدرّب ويحفظ في lab/data/dpo

نبدأ من أوزان الفصل الخامس والعشرين. والزوج: الجواب الصحيح مفضَّل،
وجواب خاطئ كتبه النموذج نفسه مرفوض.
"""
import copy
import math
import random
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

CH = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(CH / "ch25"), str(CH / "ch26")]
import sft as S  # noqa: E402

C, I = S.C, S.I
OUT = S.LAB / "data/dpo"
BETA, LR, EPOCHS, BATCH, WARMUP = 0.1, 3e-4, 10, 16, 10


def sample(model, messages, temperature, g, n_new=12):
    """رد بالعيّنة: النص، أو None إن لم يتوقف."""
    ids, _ = C.encode_chat(messages, S.ENC, complete=False)
    out = []
    with torch.no_grad():
        for _ in range(n_new):
            scores = model(torch.tensor([ids + out]))[0, -1].double()
            scores[[C.PAD, C.BOS]] = -math.inf
            p = torch.softmax(scores / temperature, dim=0)
            nxt = torch.multinomial(p, 1, generator=g).item()
            if nxt == C.EOS:
                return C.decode_text(out, S.MERGES)
            out.append(nxt)
    return None


def clean_text(text):
    """نص نستطيع أن نكتبه رسالة: بلا نصف حرف، ولا توكن دور، ولا فراغ."""
    return text.strip() != "" and "\ufffd" not in text and "<" not in text


def make_pairs(model, records, seed=2026, tries=8):
    """لكل سؤال: الجواب الصحيح، وجواب خاطئ من النموذج نفسه."""
    g = torch.Generator().manual_seed(seed)
    model.eval()
    pairs = []
    for r in records:
        prompt, right = r["messages"][:-1], r["messages"][-1]["content"]
        wrong, how = None, "greedy"
        text, ended = S.answer(model, prompt)
        if ended and text != right:
            wrong = text
        else:
            how = "sampled"
            for _ in range(tries):
                text = sample(model, prompt, 1.0, g)
                if text is not None and text != right:
                    wrong = text
                    break
        if wrong is not None and clean_text(wrong):
            pairs.append({"prompt": prompt, "chosen": right,
                          "rejected": wrong, "task": r["task"],
                          "lang": r["lang"], "how": how})
    return pairs


def encode_pair(pair):
    """المحادثة مرتين: مرة بالمفضَّل، ومرة بالمرفوض."""
    out = []
    for side in ("chosen", "rejected"):
        messages = pair["prompt"] + [{"role": "assistant",
                                      "content": pair[side]}]
        out.append(C.encode_chat(messages, S.ENC))
    return out


def seq_logp(model, x, y):
    """مجموع log احتمال توكنات الرد، لكل صف: [B]."""
    logp = F.log_softmax(model(x), dim=-1)
    keep = y != C.IGNORE
    picked = logp.gather(-1, y.clamp(min=0).unsqueeze(-1)).squeeze(-1)
    return (picked * keep).sum(dim=1)


def dpo_terms(policy, ref, encoded, beta=BETA, alpha=0.0, prefer=True):
    """خسارة DPO لدفعة أزواج، ومعها ما نراقبه.

    alpha: وزن خسارة الضبط على الجواب المفضَّل، تُضاف إلى DPO.
    prefer=False: خسارة الضبط وحدها، بلا DPO: تجربة المقارنة.
    """
    xc, yc = C.collate([c for c, _ in encoded])
    xr, yr = C.collate([r for _, r in encoded])
    pc, pr = seq_logp(policy, xc, yc), seq_logp(policy, xr, yr)
    with torch.no_grad():
        rc, rr = seq_logp(ref, xc, yc), seq_logp(ref, xr, yr)
    z = beta * ((pc - rc) - (pr - rr))
    loss = F.softplus(-z).mean() if prefer else 0 * z.sum()
    stats = {"loss": F.softplus(-z).mean().item(), "acc": ((z > 0).float() + 0.5 * (z == 0).float()).mean().item(),
             "chosen": (pc - rc).mean().item(),
             "rejected": (pr - rr).mean().item()}
    if alpha:
        loss = loss - alpha * pc.sum() / (yc != C.IGNORE).sum()
    return loss, stats


def evaluate_pairs(policy, ref, encoded, beta=BETA):
    policy.eval()
    with torch.no_grad():
        _, stats = dpo_terms(policy, ref, encoded, beta)
    return stats


def train_dpo(policy, ref, train, val, records, beta=BETA, lr=LR,
              epochs=EPOCHS, seed=2026, out=None, alpha=0.0, prefer=True):
    """يدرّب السياسة، ويقيس بعد كل دورة: أزواج التحقق، والمطابقة التامة
    على أسئلة التحقق records. ويحفظ الأوزان ذات أعلى مطابقة."""
    torch.manual_seed(seed)
    opt = S.AdamW(policy.parameters(), lr=lr)
    total = epochs * math.ceil(len(train) / BATCH)
    step = 0

    def measure(epoch):
        row = dict(epoch=epoch, **evaluate_pairs(policy, ref, val, beta))
        row["match"] = S.score(S.accuracy(policy, records))
        return row

    history = [measure(0)]
    best = history[0]["match"]
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
        torch.save(policy.state_dict(), out / "best.pt")
    for epoch in range(1, epochs + 1):
        order = list(range(len(train)))
        random.Random(seed + epoch).shuffle(order)
        policy.train()
        for i in range(0, len(order), BATCH):
            step += 1
            opt.lr = S.lr_at(step, total, WARMUP, lr, lr / 10)
            loss, _ = dpo_terms(policy, ref,
                                [train[j] for j in order[i:i + BATCH]],
                                beta, alpha, prefer)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            opt.step()
        history.append(measure(epoch))
        if out is not None and history[-1]["match"] > best:
            best = history[-1]["match"]
            torch.save(policy.state_dict(), out / "best.pt")
    return history


def frozen(model):
    ref = copy.deepcopy(model).eval()
    for p in ref.parameters():
        p.requires_grad_(False)
    return ref


if __name__ == "__main__":
    splits = I.build()
    sft = S.load_sft()
    train = [encode_pair(p) for p in make_pairs(sft, splits["train"])]
    val = [encode_pair(p) for p in make_pairs(sft, splits["val"], seed=1)]
    history = train_dpo(S.load_sft(), frozen(sft), train, val,
                        splits["val"], alpha=1.0, out=OUT)
    best = max(history, key=lambda row: row["match"])
    print("best", best["epoch"], round(best["match"], 3))
