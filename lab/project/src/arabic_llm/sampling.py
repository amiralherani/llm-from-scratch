"""CH30: توزيع الفعل المستقل عن النموذج، دون تغيير مسارات CH22–29."""
from __future__ import annotations

from dataclasses import dataclass
import math

import torch


def _finite_number(value: int | float, name: str) -> float:
    if type(value) not in (int, float):
        raise TypeError(f"{name} must be numeric (not bool)")
    try:
        result = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} must be finite") from exc
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


@dataclass(frozen=True, slots=True)
class SamplingConfig:
    """العقد: greedy عند الصفر، وإلا top-k ثم temperature ثم top-p.

    حدود k النهائية تعتمد على V ودعم الرموز؛ تتحقق عند حساب التوزيع.
    """

    temperature: float = 0.0
    top_k: int | None = None
    top_p: float = 1.0

    def __post_init__(self) -> None:
        temperature = _finite_number(self.temperature, "temperature")
        if temperature < 0.0:
            raise ValueError("temperature must be nonnegative")
        top_p = _finite_number(self.top_p, "top_p")
        if not 0.0 < top_p <= 1.0:
            raise ValueError("top_p must be in (0,1]")
        if self.top_k is not None:
            if type(self.top_k) is not int:
                raise TypeError("top_k must be an integer or None (not bool)")
            if self.top_k < 1:
                raise ValueError("top_k must be positive")
        object.__setattr__(self, "temperature", temperature)
        object.__setattr__(self, "top_p", top_p)


def token_distribution(
    logits: torch.Tensor,
    config: SamplingConfig,
    *,
    pad_id: int = 256,
    bos_id: int = 257,
) -> torch.Tensor:
    """حوّل logits [V] إلى احتمالات فعل مستقلة FP64 على CPU.

    نرفض المدخل غير المنتهي قبل القناع، ولا نغيّر logits الأصلي.
    يحافظ الفرز المستقر على أصغر ID عند تعادل logit على حد top-k،
    أو تعادل الاحتمال على حد top-p. يشمل nucleus رمز عبور الكتلة؛
    لا نعيد أخذ عينة إن اختير EOS. عند p=1 لا فرز ولا إعادة تطبيع إضافية.
    """
    if not isinstance(config, SamplingConfig):
        raise TypeError("expected a SamplingConfig")
    if not isinstance(logits, torch.Tensor):
        raise TypeError("logits must be a tensor")
    if logits.ndim != 1 or logits.numel() < 3:
        raise ValueError("logits must have shape [V] with V >= 3")
    if logits.device.type != "cpu" or logits.layout != torch.strided:
        raise ValueError("logits must be a dense CPU tensor")
    if logits.dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
        raise ValueError("logits must have a supported floating dtype")
    v = logits.numel()
    if (type(pad_id) is not int or type(bos_id) is not int
            or not 0 <= pad_id < v or not 0 <= bos_id < v or pad_id == bos_id):
        raise ValueError("PAD and BOS must be distinct IDs within vocabulary")
    if config.top_k is not None and config.top_k > v - 2:
        raise ValueError("top_k must be within [1,V-2]")
    row = logits.detach().to(torch.float64).clone()
    if not torch.isfinite(row).all().item():
        raise ValueError("logits must be finite")
    row[[pad_id, bos_id]] = -torch.inf

    if config.temperature == 0.0:
        # argmax يختار أول موضع للأكبر، ولا نطبق المرشحين على greedy.
        probs = torch.zeros_like(row)
        probs[row.argmax()] = 1.0
        return probs

    if config.top_k is not None:
        ranked = torch.argsort(row, descending=True, stable=True)
        row[ranked[config.top_k:]] = -torch.inf

    peak = row.max()
    shifted = row - peak
    # نحافظ على مسار CH22–29 المعتاد. فقط في FP64 المتطرف قد
    # يفيض الطرح السالب مع T كبيرة؛ نعالج المواضع المتأثرة بعد القسمة.
    scaled = shifted / config.temperature
    if config.temperature > 1.0:
        overflow = torch.isfinite(row) & torch.isneginf(shifted)
        if overflow.any().item():
            scaled[overflow] = (row[overflow] / config.temperature
                                - peak / config.temperature)
    probs = torch.softmax(scaled, dim=-1)
    if not torch.isfinite(probs).all().item() or probs.sum().item() <= 0.0:
        raise ValueError("invalid generation probabilities")

    if config.top_p < 1.0:
        # نفرز الكتلة، لا معرّفات الرموز؛ ونبقي أول رمز يعبر العتبة.
        ranked = torch.argsort(probs, descending=True, stable=True)
        sorted_probs = probs[ranked]
        cumulative = sorted_probs.cumsum(dim=0)
        cutoff = int(torch.searchsorted(cumulative, config.top_p, right=False).item()) + 1
        # قد تُنقص دقة FP64 مجموع الكتلة قليلًا عن 1. لا نضيف
        # رموزًا صفرية الاحتمال، ونحفظ كامل الدعم الموجب عند اللزوم.
        count_positive = int((sorted_probs > 0).sum().item())
        cutoff = min(cutoff, count_positive)
        kept = ranked[:cutoff]
        nucleus = torch.zeros_like(probs)
        nucleus[kept] = probs[kept]
        mass = nucleus.sum()
        if not torch.isfinite(mass).item() or mass.item() <= 0.0:
            raise ValueError("empty nucleus distribution")
        probs = nucleus / mass

    return probs


def sample_token(
    logits: torch.Tensor,
    config: SamplingConfig,
    *,
    generator: torch.Generator,
    pad_id: int = 256,
    bos_id: int = 257,
) -> int:
    """اختيار token واحد؛ مولد CPU محلي يملكه الطالب أو محرك التوليد."""
    if not isinstance(generator, torch.Generator) or generator.device.type != "cpu":
        raise ValueError("generator must be a local CPU torch.Generator")
    probs = token_distribution(logits, config, pad_id=pad_id, bos_id=bos_id)
    if config.temperature == 0.0:
        return int(probs.argmax().item())
    return int(torch.multinomial(probs, 1, generator=generator).item())
