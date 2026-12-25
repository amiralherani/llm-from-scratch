"""CH33 — نواة قبول وتصحيح السحب التخميني، على توزيع الفعل FP64."""
from __future__ import annotations

import torch

_NORMALIZATION_ATOL = 1e-12


def _validate_distribution(probs: torch.Tensor, name: str) -> None:
    if not isinstance(probs, torch.Tensor):
        raise TypeError(f"{name} must be a tensor")
    if (probs.ndim != 1 or probs.numel() == 0
            or probs.device.type != "cpu" or probs.layout != torch.strided
            or probs.dtype != torch.float64):
        raise ValueError(f"{name} must be a nonempty dense CPU FP64 vector")
    if not torch.isfinite(probs).all().item() or (probs < 0.0).any().item():
        raise ValueError(f"{name} must contain finite nonnegative probabilities")
    if abs(probs.sum().item() - 1.0) > _NORMALIZATION_ATOL:
        raise ValueError(f"{name} must sum to one")


def _validate_pair(p: torch.Tensor, q: torch.Tensor) -> None:
    _validate_distribution(p, "target probabilities")
    _validate_distribution(q, "draft probabilities")
    if p.shape != q.shape:
        raise ValueError("target and draft probabilities must share vocabulary")


@torch.inference_mode()
def acceptance_probability(p: torch.Tensor, q: torch.Tensor, token: int) -> float:
    """إذا كان x ~ q فاقبل باحتمال min(1,p[x]/q[x]).

    p وq هما التوزيعان بعد كافة مرشحات sampling؛ لا يجوز استعمال
    logits أو softmax مختلف عن توزيع السحب. الحالات الصفرية مشمولة:
    q[x]==0 يعني أن x لم يكن ممكن الاقتراح أصلًا وهو خطأ.
    """
    _validate_pair(p, q)
    if type(token) is not int or not 0 <= token < p.numel():
        raise ValueError("proposal token must be a valid vocabulary ID")
    px, qx = float(p[token].item()), float(q[token].item())
    if qx <= 0.0:
        raise ValueError("proposed token has no draft probability mass")
    # المقارنة قبل القسمة تجنب overflow عندما q صغيرة جدًا.
    if px >= qx:
        return 1.0
    return px / qx


@torch.inference_mode()
def correction_distribution(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """عند الرفض، اسحب من [p-q]_+ مقسومًا على مجموعها.

    لا تصحيح من p مباشرة ولا من argmax. إذا تساويا فلا احتمال للرفض؛
    طلب هذا التوزيع حين لا توجد كتلة موجبة خطأ في المحرك أو مدخلاته.
    """
    _validate_pair(p, q)
    residual = (p.detach() - q.detach()).clamp_min(0.0)
    mass = residual.sum()
    if mass.item() <= 0.0:
        raise ValueError("correction distribution has no positive residual mass")
    # اجعل القاسم tensor (لا reciprocal Python قد يفقد القيم subnormal).
    result = torch.div(residual, mass)
    _validate_distribution(result, "correction distribution")
    return result


@torch.inference_mode()
def draw_distribution(probs: torch.Tensor, generator: torch.Generator) -> int:
    """سحب واحد من توزيع مُحَقَّق، باستعمال مولد CPU محلي."""
    _validate_distribution(probs, "sampling probabilities")
    if not isinstance(generator, torch.Generator) or generator.device.type != "cpu":
        raise ValueError("generator must be a local CPU torch.Generator")
    token = int(torch.multinomial(probs, 1, generator=generator).item())
    if probs[token].item() <= 0.0:
        raise RuntimeError("sampler returned token outside support")
    return token
