"""CH13: تضمين الموضع الدوراني من العمليات المثلثية، دون معاملات قابلة للتعلم."""
from __future__ import annotations

import math
import torch
from torch import nn

from .attention import _LOW_DTYPES, _require_finite, _without_autocast
from .causal_attention import _require_head_tensor


class RotaryEmbedding(nn.Module):
    """دوران الأزواج المتجاورة من كل رأس على المحور الأخير.

    x: [B,H,T,Dh]؛ المواضع الفيزيائية offset..offset+T-1.
    theta_i=base**(-2*i/Dh)، لكل زوج (2*i,2*i+1).
    نحسب الجيب وجيب التمام عند الطلب، بلا جداول محفوظة أو معاملات.
    FP64 للمدخل FP64، وإلا FP32 داخليًا، مع إخراج بالنوع الأصلي.
    """
    def __init__(
        self, head_dim: int, max_context: int = 128, *, base: float = 10000.0,
    ) -> None:
        super().__init__()
        if type(head_dim) is not int or head_dim <= 0 or head_dim % 2:
            raise ValueError("head_dim must be a positive even integer")
        if type(max_context) is not int or not 1 <= max_context < 2**63:
            raise ValueError("max_context must be a positive int64-range integer")
        if type(base) not in (int, float):
            raise ValueError("base must be a finite real number greater than one")
        try:
            base_value = float(base)
        except (OverflowError, ValueError) as exc:
            raise ValueError("base must be a finite real number greater than one") from exc
        if not math.isfinite(base_value) or base_value <= 1:
            raise ValueError("base must be a finite real number greater than one")
        self.head_dim = head_dim
        self.max_context = max_context
        self.base = base_value

    def forward(self, x: torch.Tensor, *, offset: int = 0) -> torch.Tensor:
        _require_head_tensor(x, "x")
        if x.shape[-1] != self.head_dim:
            raise ValueError("x last dimension must equal head_dim")
        t = x.shape[-2]
        if type(offset) is not int or offset < 0:
            raise ValueError("offset must be a nonnegative integer")
        if offset + t > self.max_context:
            raise ValueError("offset + sequence length exceeds max_context")
        work_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
        with _without_autocast(x.device):
            # فهارس صحيحة أولاً، ثم التحويل إلى دقة حساب الزوايا.
            positions = (torch.arange(t, dtype=torch.long, device=x.device) + offset).to(work_dtype)
            i = torch.arange(self.head_dim // 2, dtype=work_dtype, device=x.device)
            inv_freq = torch.exp(-math.log(self.base) * (2.0 * i / self.head_dim))
            _require_finite(inv_freq, "inverse frequencies")
            if (inv_freq <= 0).any().item():
                raise ValueError("inverse frequency underflow in the working dtype")
            angles = positions[:, None] * inv_freq[None, :]       # [T,Dh/2]
            _require_finite(angles, "rotary angles")
            c, s = angles.cos(), angles.sin()
            pairs = x.to(work_dtype).reshape(*x.shape[:-1], self.head_dim // 2, 2)
            a, b = pairs.unbind(-1)
            # [B,H,T,Dh/2]، نبث مصفوفة الزوايا على B,H.
            rotated = torch.stack((a*c - b*s, a*s + b*c), dim=-1).reshape(x.shape)
            _require_finite(rotated, "rotated coordinates")
            result = rotated.to(x.dtype)
            _require_finite(result, "returned rotary coordinates")
        return result
