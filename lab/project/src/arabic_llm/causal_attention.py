"""الانتباه الذاتي السببي متعدد الرؤوس من عمليات الموترات (CH08)."""
from __future__ import annotations

import math
import torch
from torch import nn

from .attention import (
    QKVProjection, _FLOAT_DTYPES, _LOW_DTYPES,
    _require_finite, _require_mask, _without_autocast,
)


def _require_head_tensor(tensor: torch.Tensor, name: str) -> None:
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor")
    if tensor.dtype not in _FLOAT_DTYPES:
        raise TypeError(f"{name} must use float16, bfloat16, float32 or float64")
    if tensor.layout != torch.strided or tensor.device.type == "meta":
        raise ValueError(f"{name} must be a materialized dense strided tensor")
    if tensor.ndim != 4 or tensor.numel() == 0:
        raise ValueError(f"{name} must have a nonempty rank-4 shape [B,H,T,D]")
    _require_finite(tensor, name)


def causal_scaled_dot_product_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    valid_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """انتباه ذاتي سببي مع قطر شامل، وقناع صلاحية اختياري.

    q,k: [B,H,T,Dk]، v: [B,H,T,Dv].
    valid_mask: [B,T]، True تعني موضعًا صالحًا كمفتاح واستعلام.
    أي صف استعلام غير صالح (حتى دفعة فارغة من الرموز) ينتج أصفارًا.
    نعيد (context [B,H,T,Dv], weights [B,H,T,T]) بالنوع الأصلي.
    الحساب FP16/BF16 داخليًا FP32، والمرور غير مقطوع الحشو مدعوم.
    لا يوجد Dropout أو KV cache أو offsets أو رؤوس K/V مجمعة.
    """
    for tensor, name in ((q, "q"), (k, "k"), (v, "v")):
        _require_head_tensor(tensor, name)
    b, h, t, dk = q.shape
    if k.shape != q.shape or v.shape[:3] != (b, h, t):
        raise ValueError("incompatible shapes: expected q,k=[B,H,T,Dk], v=[B,H,T,Dv]")
    if q.dtype != k.dtype or q.dtype != v.dtype:
        raise TypeError("q, k and v must have the same dtype")
    if q.device != k.device or q.device != v.device:
        raise ValueError("q, k and v must be on the same device")
    _require_mask(valid_mask, (b, t), q.device, "valid_mask")

    dtype = q.dtype
    work_dtype = torch.float32 if dtype in _LOW_DTYPES else dtype
    with _without_autocast(q.device):
        qw, kw, vw = (x.to(work_dtype) for x in (q, k, v))
        # |q_i·k_j| / √Dk؛ الحجب يُطبَّق قبل التطبيع.
        dots = qw @ kw.transpose(-2, -1)
        _require_finite(dots, "dot products")
        scores = dots / math.sqrt(dk)
        _require_finite(scores, "attention scores")

        # [1,1,T,T]؛ True iff j <= i، ثم حجب الاستعلام والمفتاح.
        pos = torch.arange(t, device=q.device)
        keep = (pos[:, None] >= pos[None, :])[None, None, :, :]
        if valid_mask is not None:
            keep = keep & valid_mask[:, None, :, None] & valid_mask[:, None, None, :]

        # صف الحشو الكامل ليس توزيعًا احتماليًا؛ لا نطرح -inf من -inf.
        masked_scores = scores.masked_fill(~keep, float("-inf"))
        has_key = keep.any(dim=-1, keepdim=True)
        row_max = masked_scores.amax(dim=-1, keepdim=True)
        row_max = torch.where(has_key, row_max, torch.zeros_like(row_max))
        shifted = masked_scores - row_max
        _require_finite(shifted.masked_fill(~keep, 0.0), "shifted valid attention scores")
        numerator = torch.exp(shifted)  # المواقع المحجوبة تمامًا تساوي صفرًا
        denominator = numerator.sum(dim=-1, keepdim=True)
        _require_finite(denominator, "softmax denominator")
        denominator = torch.where(has_key, denominator, torch.ones_like(denominator))
        weights = numerator / denominator  # صف بلا مفاتيح: 0/1
        _require_finite(weights, "attention weights")

        context = weights @ vw
        _require_finite(context, "attention context")
        context, weights = context.to(dtype), weights.to(dtype)
        _require_finite(context, "returned attention context")
        _require_finite(weights, "returned attention weights")
    return context, weights


class CausalMultiHeadAttention(nn.Module):
    """رؤوس متعددة كاملة؛ أربع مصفوفات [d,d] بلا انحيازات.

    المدخل [B,T,d]؛ الرأس الواحد بعرض Dh=d/H.
    خرج السياق [B,T,d]، وأوزان الانتباه [B,H,T,T].
    """

    def __init__(
        self,
        embedding_dim: int,
        num_heads: int,
        *,
        seed: int = 2026,
        dtype: torch.dtype = torch.float32,
        device: str | torch.device = "cpu",
    ) -> None:
        super().__init__()
        if type(embedding_dim) is not int or embedding_dim <= 0:
            raise ValueError("embedding_dim must be a positive integer")
        if type(num_heads) is not int or num_heads <= 0:
            raise ValueError("num_heads must be a positive integer")
        if embedding_dim % num_heads != 0:
            raise ValueError("embedding_dim must be divisible by num_heads")
        self.embedding_dim = embedding_dim
        self.num_heads = num_heads
        self.head_dim = embedding_dim // num_heads
        # إعادة استعمال وحدة الإسقاط من CH07، مع زيادة عرضها الكلي إلى d.
        self.qkv = QKVProjection(
            embedding_dim, embedding_dim, embedding_dim,
            bias=False, seed=seed, dtype=dtype, device=device,
        )
        # تيار مختلف محليًا لـ W_O؛ لا نغيّر مولد العشوائية العام.
        rng = torch.Generator(device="cpu").manual_seed(seed ^ 0x4F5554)
        init_dtype = torch.float64 if dtype == torch.float64 else torch.float32
        w = torch.randn(
            (embedding_dim, embedding_dim), generator=rng, dtype=init_dtype, device="cpu",
        ).mul_(1.0 / math.sqrt(embedding_dim)).to(dtype=dtype, device=device)
        _require_finite(w, "out_weight initialization")
        self.out_weight = nn.Parameter(w)

    def forward(
        self,
        x: torch.Tensor,
        *,
        valid_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """نقسم Q/K/V، نربط الرؤوس، ثم نسقط على عرض النموذج."""
        q, k, v = self.qkv(x)
        b, t, d = x.shape
        _require_mask(valid_mask, (b, t), x.device, "valid_mask")

        def split(z: torch.Tensor) -> torch.Tensor:
            # [B,T,d] -> [B,T,H,Dh] -> [B,H,T,Dh]
            return z.reshape(b, t, self.num_heads, self.head_dim).transpose(1, 2)

        context, weights = causal_scaled_dot_product_attention(
            split(q), split(k), split(v), valid_mask=valid_mask,
        )
        # transpose يغيّر ترتيب المحاور؛ reshape تؤمّن التخزين اللازم.
        merged = context.transpose(1, 2).reshape(b, t, d)
        QKVProjection._check_parameter(self.out_weight, (d, d), x, "out_weight")
        work_dtype = torch.float32 if x.dtype in _LOW_DTYPES else x.dtype
        with _without_autocast(x.device):
            out = merged.to(work_dtype) @ self.out_weight.to(work_dtype).T
            _require_finite(out, "output projection matmul")
            out = out.to(x.dtype)
            _require_finite(out, "returned output projection")
        if valid_mask is not None:
            out = out.masked_fill(~valid_mask[:, :, None], 0.0)
        return out, weights
