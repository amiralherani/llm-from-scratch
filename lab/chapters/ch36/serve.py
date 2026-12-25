"""محرك التشغيل من الفصل السادس والثلاثين، كما كُتب في المتن.

    python serve.py       # من مجلد lab/chapters/ch36

يخدم طلبات كثيرة بثلاث طرق: واحدًا بعد واحد، ودفعات ثابتة، ودفعات
مستمرة، ويقيس الزمن والذاكرة لكل طلب. و`serve` هنا فيها خياران زائدان
للتمارين: وقت وصول لكل طلب، ومهلة بالخطوات.
"""
import math
import random
import sys
import time
from pathlib import Path

import torch

CH = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(CH / "ch31")]
import cache as K  # noqa: E402
from rope import rope_angles, rotate  # noqa: E402

D, S, C = K.D, K.S, K.C
CONTEXT, MAX_NEW = D.CONTEXT, 64


def admit(ids, max_new, vocab, context=CONTEXT, cap=MAX_NEW):
    """هل نقبل الطلب؟ ولماذا لا."""
    if not ids:
        return False, "بلا توكنات"
    if any(not 0 <= t < vocab for t in ids):
        return False, "توكن خارج المفردات"
    if not 1 <= max_new <= cap:
        return False, "طول التوليد خارج الحد"
    if len(ids) + max_new > context:
        return False, "أطول من السياق"
    return True, "مقبول"


def request(rid, ids, max_new):
    return {"id": rid, "ids": list(ids), "max_new": max_new, "out": [],
            "k": None, "v": None, "length": 0, "why": None,
            "first": None, "done": None}


def pick(scores, r=None):
    """أعلى توكن، بعد منع الحشو وبداية الوثيقة كما في الفصل 30.
    وإن كان للطلب درجة حرارة ومولد، سحبنا بهما."""
    if r is None or not r.get("temperature"):
        return D.distribution(scores, temperature=0).argmax().item()
    p = D.distribution(scores, temperature=r["temperature"])
    return torch.multinomial(p, 1, generator=r["g"]).item()


def finished(r):
    if r["out"] and r["out"][-1] == C.EOS:
        r["why"] = "eos"
    elif len(r["out"]) == r["max_new"]:
        r["why"] = "max_new"
    return r["why"] is not None


def prefill(model, r):
    """نمرر السؤال كله مرة واحدة، ونحفظ ذاكرته، ونأخذ أول توكن."""
    cache = K.new_cache(model)
    scores = K.forward_cached(model, torch.tensor([r["ids"]]), cache)
    r["k"], r["v"] = cache["k"], cache["v"]
    r["length"] = cache["length"]
    r["out"].append(pick(scores[0, -1], r))


def stack(parts):
    """ذاكرات بأطوال مختلفة في موتر واحد، وقناع لما هو حقيقي منها."""
    L = max(p.shape[2] for p in parts)
    B, n, d = len(parts), parts[0].shape[1], parts[0].shape[3]
    out = torch.zeros(B, n, L, d)
    valid = torch.zeros(B, L, dtype=torch.bool)
    for b, p in enumerate(parts):
        out[b, :, :p.shape[2]] = p[0]
        valid[b, :p.shape[2]] = True
    return out, valid


def decode_step(model, reqs):
    """خطوة واحدة لكل الطلبات معًا: توكن جديد لكل منها."""
    B = len(reqs)
    x = torch.tensor([[r["out"][-1]] for r in reqs])
    pos = torch.tensor([r["length"] for r in reqs])
    h = model.emb(x)
    for i, block in enumerate(model.blocks):
        a = block.attn
        cos, sin = rope_angles(CONTEXT, a.d_h)
        cos, sin = cos[pos][:, None, None], sin[pos][:, None, None]
        n = block.norm1(h)
        heads = lambda z: z.view(B, 1, -1, a.d_h).transpose(1, 2)
        q, k, v = heads(a.W_q(n)), heads(a.W_k(n)), heads(a.W_v(n))
        q, k = rotate(q, cos, sin), rotate(k, cos, sin)
        for b, r in enumerate(reqs):
            r["k"][i] = torch.cat([r["k"][i], k[b:b + 1]], dim=2)
            r["v"][i] = torch.cat([r["v"][i], v[b:b + 1]], dim=2)
        keys, valid = stack([r["k"][i] for r in reqs])
        values, _ = stack([r["v"][i] for r in reqs])
        g = a.n_heads // keys.shape[1]
        keys = keys.repeat_interleave(g, 1)
        values = values.repeat_interleave(g, 1)
        scores = q @ keys.transpose(-2, -1) / math.sqrt(a.d_h)
        scores = scores.masked_fill(~valid[:, None, None, :], -math.inf)
        out = torch.softmax(scores, dim=-1) @ values
        h = h + a.W_o(out.transpose(1, 2).reshape(B, 1, -1))
        h = h + block.ffn(block.norm2(h))
    logits = model.head(model.norm(h))[:, 0]
    for b, r in enumerate(reqs):
        r["length"] += 1
        r["out"].append(pick(logits[b], r))


def reserve(r, model):
    """أكبر ذاكرة قد يحتاج إليها الطلب، بالبايت، إن بلغ حده."""
    a = model.blocks[0].attn
    n_kv = a.W_k.out_features // a.d_h
    tokens = len(r["ids"]) + r["max_new"]
    return tokens * len(model.blocks) * 2 * n_kv * a.d_h * 4


def serve(model, reqs, slots, refill=True, budget=None, arrive=None,
          deadline=None):
    """يخدم الطلبات. refill=False: لا نملأ الدفعة حتى تفرغ كلها.
    arrive: وقت وصول كل طلب بالثواني. deadline: أكثر الخطوات لطلب."""
    queue, active, done = list(reqs), [], []
    used = peak = steps = rows = 0
    trace = []
    t0 = time.perf_counter()
    model.eval()
    with torch.no_grad():
        while queue or active:
            joining = refill or not active
            now = time.perf_counter() - t0
            while joining and queue and len(active) < slots:
                r = queue[0]
                if arrive is not None and arrive[r["id"]] > now:
                    break
                need = reserve(r, model)
                full = budget is not None and used + need > budget
                if full and active:
                    break
                queue.pop(0)
                used += need
                prefill(model, r)
                r["first"] = time.perf_counter() - t0
                if finished(r):
                    r["done"] = r["first"]
                    used -= need
                    done.append(r)
                else:
                    active.append(r)
            if not active:
                if queue and arrive is not None:
                    wait = arrive[queue[0]["id"]] - now
                    time.sleep(max(0.0, wait))
                continue
            peak = max(peak, used)
            trace.append([r["id"] for r in active])
            decode_step(model, active)
            steps, rows = steps + 1, rows + len(active)
            for r in list(active):
                over = finished(r)
                if not over and deadline is not None \
                        and len(r["out"]) - 1 >= deadline:
                    r["why"], over = "deadline", True
                if over:
                    r["done"] = time.perf_counter() - t0
                    active.remove(r)
                    used -= reserve(r, model)
                    done.append(r)
    total = time.perf_counter() - t0
    return {"seconds": total, "steps": steps, "rows": rows,
            "peak": peak, "done": done, "trace": trace}


def percentile(values, p):
    """القيمة التي يقع تحتها p من القيم، بعد ترتيبها."""
    xs = sorted(values)
    return xs[min(len(xs) - 1, int(p * len(xs)))]


def report(res, slots):
    """التوكنات في الثانية، وزمن أول توكن والإنهاء، والانشغال."""
    done = res["done"]
    made = sum(len(r["out"]) for r in done)
    return {"tok_s": made / res["seconds"],
            "first_p50": percentile([r["first"] for r in done], 0.5),
            "done_p50": percentile([r["done"] for r in done], 0.5),
            "done_p95": percentile([r["done"] for r in done], 0.95),
            "steps": res["steps"],
            "busy": res["rows"] / max(1, res["steps"] * slots),
            "peak": res["peak"]}


def workload(n=None, seed=36):
    """بدايات التحقق باللغتين، ولكل طلب طول توليد من 8 إلى 64."""
    rng = random.Random(seed)
    docs = [p for lang in ("ar", "en") for p, _ in D.openings(lang)]
    docs = docs[:n] if n else docs
    return [request(i, p, rng.choice((8, 16, 32, 64)))
            for i, p in enumerate(docs)]


if __name__ == "__main__":
    base = S.load_model(S.RUNS / "best.pt").eval()
    for name, slots, refill in (("one", 1, True), ("static", 8, False),
                                ("continuous", 8, True)):
        res = serve(base, workload(), slots, refill)
        made = sum(len(r["out"]) for r in res["done"])
        print(name, round(made / res["seconds"]), res["steps"])
