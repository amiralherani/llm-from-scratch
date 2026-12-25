"""CH05: نموذج Bigram تعليمي، خسارة الرمز التالي وتوليد رموز قابل للتكرار."""
from __future__ import annotations

import math
from collections.abc import Iterable

import torch
from torch import nn
from torch.nn import functional as F

from .tensor_batch import IGNORE_INDEX


class BigramLM(nn.Module):
    """نموذج ماركوف من الرتبة الأولى؛ لكل رمز صف من V درجات خام.

    weight[i,j] درجة الرمز التالي j عند رؤية الرمز i؛ لا مواضع ولا انتباه.
    يبدأ الوزن بصفر لكي يكون خط الأساس المنتظم دقيقًا (NLL = ln(V)).
    """

    def __init__(self, vocab_size: int) -> None:
        super().__init__()
        if type(vocab_size) is not int or vocab_size < 1:
            raise ValueError("vocab_size must be a positive integer")
        self.vocab_size = vocab_size
        self.weight = nn.Parameter(torch.zeros((vocab_size, vocab_size),
                                                dtype=torch.float32, device="cpu"))

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """[B,T] -> [B,T,V] بفهرسة الصفوف؛ الناتج logits لا probabilities."""
        if not isinstance(input_ids, torch.Tensor):
            raise TypeError("input_ids must be a tensor")
        if input_ids.dtype != torch.long:
            raise TypeError("input_ids must use torch.long")
        if input_ids.layout != torch.strided:
            raise ValueError("input_ids must be a dense strided tensor")
        if input_ids.ndim != 2 or input_ids.numel() == 0:
            raise ValueError("input_ids must have nonempty shape [B,T]")
        if input_ids.device != self.weight.device or input_ids.device.type == "meta":
            raise ValueError("input_ids and weight must share a non-meta device")
        if input_ids.min().item() < 0 or input_ids.max().item() >= self.vocab_size:
            raise ValueError("input token ID out of range")
        return self.weight[input_ids]


def next_token_nll(
    logits: torch.Tensor, labels: torch.Tensor
) -> tuple[torch.Tensor, int]:
    """مجموع السالب للوغاريتم الطبيعي للاحتمال + عدد الأهداف الصالحة.

    logits:[B,T,V]، labels:[B,T]؛ التجاهل عند IGNORE_INDEX=-100 فقط.
    المخرجات الخام إلى F.cross_entropy المستقرة (log-softmax + NLL)،
    وليست احتمالات بعد softmax. FP16/BF16 يرتقيان إلى FP32 لتجميع الخسارة.
    لا نحذف أي فئة من مقام softmax، ولا نستخدم متوسط الدفعات غير الموزون.
    """
    if not isinstance(logits, torch.Tensor) or not isinstance(labels, torch.Tensor):
        raise TypeError("logits and labels must be tensors")
    if logits.dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
        raise TypeError("logits must use a supported floating dtype")
    if labels.dtype != torch.long:
        raise TypeError("labels must use torch.long")
    if logits.layout != torch.strided or labels.layout != torch.strided:
        raise ValueError("logits and labels must be dense strided tensors")
    if logits.ndim != 3 or labels.ndim != 2 or tuple(logits.shape[:2]) != tuple(labels.shape):
        raise ValueError("expected logits [B,T,V] and labels [B,T]")
    if logits.numel() == 0 or logits.device != labels.device or logits.device.type == "meta":
        raise ValueError("expected nonempty tensors on the same non-meta device")
    if not torch.isfinite(logits).all().item():
        raise ValueError("logits must be finite")
    valid = labels != IGNORE_INDEX
    valid_count = int(valid.sum().item())
    if not valid_count:
        raise ValueError("at least one valid target is required")
    targets = labels[valid]
    vocab_size = logits.shape[-1]
    if targets.min().item() < 0 or targets.max().item() >= vocab_size:
        raise ValueError("target token ID out of range")

    # الخسارة المستقرة: logsumexp(row)-row[target]، محسوبة بدالة PyTorch.
    work_logits = logits.float() if logits.dtype in (torch.float16, torch.bfloat16) else logits
    total_nll = F.cross_entropy(work_logits.reshape(-1, vocab_size),
                                labels.reshape(-1),
                                ignore_index=IGNORE_INDEX, reduction="sum")
    if not torch.isfinite(total_nll).item():
        raise ValueError("nonfinite NLL; check the numerical scale")
    return total_nll, valid_count


def _checked_ids(ids: Iterable[int], vocab_size: int, name: str) -> list[int]:
    if isinstance(ids, (str, bytes, bytearray)):
        raise TypeError(f"{name} must be an iterable of integer IDs")
    try:
        result = list(ids)
    except TypeError as exc:
        raise TypeError(f"{name} must be an iterable of integer IDs") from exc
    if any(type(x) is not int or not 0 <= x < vocab_size for x in result):
        raise ValueError(f"{name} contains an invalid token ID")
    return result


@torch.no_grad()
def generate_ids(
    model: BigramLM,
    prompt_ids: Iterable[int],
    *,
    max_new_tokens: int,
    temperature: float = 1.0,
    seed: int = 2026,
    forbidden_ids: Iterable[int] = (),
    eos_id: int | None = None,
) -> list[int]:
    """توليد تسلسلي على CPU باستخدام آخر رمز فقط (حالة Bigram).

    نعيد نسخة من الموجّه ومعه الرموز الجديدة بما فيها EOS إن وصلت.
    الموجّه لا يُفرَّغ ولا يُعدَّل؛ إذا انتهى أصلاً بـ EOS نعيده كما هو.
    forbidden_ids تمنع الرموز *الجديدة* فقط، لا تغير خسارة التدريب.
    temperature موجبة (صفر غير مدعوم)؛ العشوائية من مولّد محلي لا عام.
    """
    if not isinstance(model, BigramLM):
        raise TypeError("model must be BigramLM")
    if model.weight.device.type != "cpu":
        raise ValueError("CH05 generation requires a CPU model")
    if type(max_new_tokens) is not int or max_new_tokens < 0:
        raise ValueError("max_new_tokens must be a nonnegative integer")
    if type(seed) is not int or not 0 <= seed < 2**63:
        raise ValueError("seed must be an integer in [0, 2**63)")
    if type(temperature) not in (int, float):
        raise TypeError("temperature must be numeric")
    try:
        temperature = float(temperature)
    except OverflowError as exc:
        raise ValueError("temperature must be finite and positive") from exc
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be finite and positive")
    vocab_size = model.vocab_size
    result = _checked_ids(prompt_ids, vocab_size, "prompt_ids")
    if not result:
        raise ValueError("prompt_ids must not be empty")
    forbidden = set(_checked_ids(forbidden_ids, vocab_size, "forbidden_ids"))
    if len(forbidden) == vocab_size:
        raise ValueError("cannot forbid every token ID")
    if eos_id is not None and (type(eos_id) is not int or not 0 <= eos_id < vocab_size):
        raise ValueError("eos_id must be None or a valid token ID")
    if eos_id in forbidden:
        raise ValueError("eos_id must not be forbidden")
    if eos_id is not None and result[-1] == eos_id:
        return result

    rng = torch.Generator(device="cpu").manual_seed(seed)
    blocked = sorted(forbidden)
    divisor = torch.tensor(temperature, dtype=torch.float64)
    for _ in range(max_new_tokens):
        # لا حاجة لتمرير تاريخ الموجّه كله: يتعلم Bigram الشرط على آخر رمز.
        last = torch.tensor([[result[-1]]], dtype=torch.long)
        row = model(last)[0, 0].to(torch.float64)
        if not torch.isfinite(row).all().item():
            raise ValueError("generation logits must be finite")
        # clone ضرورية إذا كانت أوزان النموذج أصلاً float64.
        row = row.clone()
        if blocked:
            row[blocked] = -torch.inf
        # نطرح الأكبر قبل قسمة الحرارة لتجنب overflow؛ قد يصير الصغير -inf.
        probabilities = torch.softmax((row - row.max()) / divisor, dim=-1)
        if not torch.isfinite(probabilities).all().item() or probabilities.sum().item() <= 0:
            raise ValueError("invalid sampling probabilities")
        token_id = int(torch.multinomial(probabilities, 1, generator=rng).item())
        result.append(token_id)
        if eos_id is not None and token_id == eos_id:
            break
    return result
