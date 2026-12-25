"""CH20 — فحص التدرجات الكثيفة ومعيارها الكلي وقصّها بعد فك القياس.

هذا المسار التعليمي يفحص كل تدرج قبل أي تعديل. يدعم FP32 وFP64
ومعاملات وتدرجات متجاورة في الذاكرة على CPU/CUDA؛ لا sparse أو DDP.
"""
from __future__ import annotations

from collections.abc import Iterable
import math

import torch
from torch import Tensor


def _storage_key(t: Tensor) -> tuple[str, int]:
    return str(t.device), t.untyped_storage().data_ptr()


def _validate_dense(t: Tensor, name: str) -> None:
    if not isinstance(t, Tensor) or t.dtype not in (torch.float32, torch.float64):
        raise TypeError(f"{name} must be a floating FP32/FP64 tensor")
    if (t.device.type not in ("cpu", "cuda") or t.layout != torch.strided
            or t.numel() == 0 or not t.is_contiguous()):
        raise ValueError(f"{name} must be dense contiguous nonempty CPU/CUDA tensor")


def _unique_parameters(parameters: Iterable[Tensor]) -> tuple[Tensor, ...]:
    params = tuple(parameters)
    if not params:
        raise ValueError("expected nonempty parameters")
    ids, storages = set(), set()
    for p in params:
        _validate_dense(p, "parameter")
        if not p.is_leaf:
            raise ValueError("parameters must be leaf tensors")
        key = _storage_key(p)
        if id(p) in ids or key in storages:
            raise ValueError("duplicate parameter or shared parameter storage")
        ids.add(id(p))
        storages.add(key)
    return params


def validate_gradients(parameters: Iterable[Tensor], *, require_all: bool = True,
                       check_finite: bool = True) -> tuple[Tensor, ...]:
    """تعيد التدرجات نفسها بعد فحص الشكل والنوع والجهاز وعدم مشاركة التخزين.

    المعاملات المربوطة مثل embedding/head يجب أن تظهر مرة واحدة فقط.
    require_all=False يتخطى None؛ ولا يسمح بأن تغيب كل التدرجات.
    check_finite=False يفحص البنية فقط، ليتمكن scaler من رصد overflow.
    """
    if type(require_all) is not bool or type(check_finite) is not bool:
        raise ValueError("validation flags must be booleans")
    params = _unique_parameters(parameters)
    used = {_storage_key(p) for p in params}
    grads = []
    for p in params:
        g = p.grad
        if g is None:
            if require_all:
                raise RuntimeError("missing gradient for parameter")
            continue
        _validate_dense(g, "gradient")
        if g.shape != p.shape or g.dtype != p.dtype or g.device != p.device:
            raise ValueError("gradient must match parameter shape, dtype and device")
        key = _storage_key(g)
        if key in used:
            raise ValueError("gradient shares storage with a parameter or another gradient")
        used.add(key)
        grads.append(g)
    if not grads:
        raise ValueError("no gradients to validate")
    if check_finite and any(not torch.isfinite(g).all().item() for g in grads):
        raise FloatingPointError("nonfinite gradient")
    return tuple(grads)


def _norm(grads: tuple[Tensor, ...]) -> float:
    # لا نربع g مباشرةً: نحسب max(abs(g)) ثم نجمع مربعات نسب <=1.
    peak = max(float(g.detach().abs().amax().item()) for g in grads)
    if peak == 0:
        return 0.0
    # تحويل كل تدرج مؤقتًا إلى FP64، لا concatenation لجميع المعاملات.
    parts = (float((g.detach().to(torch.float64) / peak).square().sum().item())
             for g in grads)
    norm = peak * math.sqrt(math.fsum(parts))
    if not math.isfinite(norm):
        raise FloatingPointError("global gradient norm exceeds FP64 range")
    return norm


@torch.no_grad()
def global_grad_norm(parameters: Iterable[Tensor], *, require_all: bool = True) -> float:
    """معيار L2 على جميع عناصر التدرجات الفريدة، قبل القص."""
    return _norm(validate_gradients(parameters, require_all=require_all))


def _positive_real(value, name: str) -> float:
    if type(value) not in (float, int):
        raise ValueError(f"{name} must be a finite positive real")
    try:
        x = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} must be finite") from exc
    if not math.isfinite(x) or x <= 0:
        raise ValueError(f"{name} must be a finite positive real")
    return x


@torch.no_grad()
def clip_grad_norm_(parameters: Iterable[Tensor], max_norm: float,
                    *, require_all: bool = True) -> float:
    """قصّ L2 الكلي في مكانه؛ تعيد الدالة معيار ما قبل القص.

    نحسب معامل القص بدقة FP64؛ عند كونه دون النطاق العادي نستعمل
    (g/norm)*max_norm لتجنّب انخفاضه إلى صفر مبكرًا. تُجهّز المرشحات
    قبل النسخ، ولا تُعدّل أي معاملات أو تدرجات عند فشل الفحص.
    """
    threshold = _positive_real(max_norm, "max_norm")
    grads = validate_gradients(parameters, require_all=require_all)
    norm = _norm(grads)
    if norm <= threshold:
        return norm
    factor = threshold / norm
    if factor >= torch.finfo(torch.float64).tiny:
        candidates = [(g.detach().to(torch.float64) * factor).to(g.dtype) for g in grads]
    else:
        # قد لا يمثل FP64 معامل القص نفسه، بينما يمثل الناتج لبعض العناصر.
        candidates = [(g.detach().to(torch.float64) / norm * threshold).to(g.dtype)
                      for g in grads]
    if any(not torch.isfinite(c).all().item() for c in candidates):
        raise FloatingPointError("nonfinite clipped gradient")
    for g, candidate in zip(grads, candidates):
        g.copy_(candidate)
    return norm
