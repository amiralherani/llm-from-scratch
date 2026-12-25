"""CH25 — الضبط الموجه لرموز جواب المساعد فقط، مع تراكم FP32 موزون.

يظل سياق المحادثة كاملاً في attention؛ يُستبعد من الخسارة وحدها.
لا تُزاح الأهداف مجددًا: ChatBatch أنجز إزاحة الخطوة التالية في CH24.
"""
from __future__ import annotations
from collections.abc import Iterable, Sized
from dataclasses import dataclass
from itertools import islice
import math

import torch
from torch import Tensor
import torch.nn.functional as F

from .accumulation import (
    AccumulationEpochMetrics, WindowMetrics, _is_numeric_error, _positive_norm,
)
from .adamw import ReferenceAdamW
from .chat_batch import ChatBatch, chat_forward, validate_chat_batch
from .gradients import clip_grad_norm_, global_grad_norm
from .lr_schedule import WarmupCosineSchedule
from .packed_decoder import PackedDecoderLM
from .pretrain_steps import _finite_params, _ownership, _parameters, _temporary_mode
from .tensor_batch import IGNORE_INDEX


def make_sft_labels(batch: ChatBatch) -> Tensor:
    """[B,T]؛ الأهداف المنتقاة أصلية، وما عداها -100، بلا تعديل الدفعة."""
    validate_chat_batch(batch)
    if batch.assistant_candidate_count <= 0:
        raise ValueError("SFT requires at least one assistant target")
    return batch.target_ids.masked_fill(~batch.assistant_candidate_mask, IGNORE_INDEX)


def sft_nll(logits: Tensor, batch: ChatBatch) -> tuple[Tensor, int, Tensor]:
    """أعد (مجموع NLL قابل للاشتقاق، عدد أهداف المساعد، المتوسط القابل للاشتقاق)."""
    labels = make_sft_labels(batch)
    if not isinstance(logits, Tensor):
        raise TypeError("logits must be a tensor")
    if logits.shape != (*labels.shape, batch.vocab_size):
        raise ValueError("expected logits [B,T,V] matching chat batch")
    if logits.dtype not in (torch.float32, torch.float64):
        raise TypeError("SFT reference accepts FP32 or FP64 logits")
    if logits.device != labels.device or logits.layout != torch.strided:
        raise ValueError("logits and labels must be dense on the same device")
    if not torch.isfinite(logits).all().item():
        raise FloatingPointError("nonfinite logits, including ignored positions")
    count = int((labels != IGNORE_INDEX).sum().item())
    # لا one-hot ولا softmax مسبقًا؛ CE تحسب log-softmax عددياً باستقرار.
    total = F.cross_entropy(
        logits.reshape(-1, batch.vocab_size), labels.reshape(-1),
        ignore_index=IGNORE_INDEX, reduction="sum",
    )
    if not torch.isfinite(total).item() or total.detach().item() < 0:
        raise FloatingPointError("nonfinite or negative SFT NLL")
    return total, count, total / count


@dataclass(frozen=True)
class SFTMetrics:
    target_count: int
    sum_nll: float
    mean_nll: float
    ppl: float
    batches: int
    examples: int
    valid_target_count: int

    @property
    def perplexity(self) -> float:
        return self.ppl


def _fp32_params(model: PackedDecoderLM) -> tuple[torch.nn.Parameter, ...]:
    params = _parameters(model)
    if any(p.dtype != torch.float32 for p in model.parameters()):
        raise ValueError("CH25 model parameters must be FP32")
    return params


def _check_batch(model: PackedDecoderLM, batch: ChatBatch) -> None:
    validate_chat_batch(batch, max_context=model.config.context_length)
    if batch.vocab_size != model.config.vocab_size:
        raise ValueError("chat vocabulary size does not match model")
    if batch.input_ids.device != model.token_embedding.weight.device:
        raise ValueError("batch and model must be on the same device")
    if batch.assistant_candidate_count <= 0:
        raise ValueError("SFT requires at least one assistant target")


def evaluate_sft(model: PackedDecoderLM, batches: Iterable[ChatBatch]) -> SFTMetrics:
    """قياس ثابت دون gradients، مجمّع على كل رموز إجابات المساعد."""
    _fp32_params(model)
    _finite_params(model.parameters())
    count = examples = valid_count = 0
    sums: list[float] = []
    with torch.no_grad(), _temporary_mode(model, training=False):
        for batch in batches:
            logits = chat_forward(model, batch)
            total, n, _ = sft_nll(logits, batch)
            sums.append(float(total.item()))
            count += n
            examples += len(batch.encodings)
            valid_count += batch.target_count
    if not count:
        raise ValueError("empty SFT evaluation")
    summed = math.fsum(sums)
    mean = summed / count
    # انفجار PPL لا يُعرض كأنه نتيجة قياس صالحة.
    ppl = math.exp(mean)
    if not math.isfinite(ppl):
        raise FloatingPointError("nonfinite SFT perplexity")
    return SFTMetrics(count, summed, mean, ppl, len(sums), examples, valid_count)


class SFTTrainer:
    """تحديث واحد لكل نافذة؛ مقام موحد لجميع الدفعات، وجدولة حسب نجاح التحديث.

    لا نعيد استخدام عزم pretraining. المسار FP32 بلا AMP/LossScaler.
    لا يشمل استئناف حالة تدريب SFT؛ لا ضمان rollback لأعطال الجهاز أثناء النسخ.
    """

    def __init__(self, model: PackedDecoderLM, optimizer: ReferenceAdamW,
                 schedule: WarmupCosineSchedule, *, accumulation_steps: int = 1,
                 max_grad_norm: float | None = None):
        if type(optimizer) is not ReferenceAdamW:
            raise TypeError("CH25 requires ReferenceAdamW")
        _ownership(model, optimizer)
        _fp32_params(model)
        if optimizer.state:
            raise ValueError("SFT requires a fresh optimizer without pretraining state")
        if not isinstance(schedule, WarmupCosineSchedule):
            raise TypeError("expected WarmupCosineSchedule")
        if type(accumulation_steps) is not int or accumulation_steps <= 0:
            raise ValueError("accumulation_steps must be a positive integer")
        self.model, self.optimizer, self.schedule = model, optimizer, schedule
        self.accumulation_steps = accumulation_steps
        self.max_grad_norm = None if max_grad_norm is None else _positive_norm(max_grad_norm)
        self._completed_updates = self._attempted_windows = 0

    @property
    def completed_updates(self) -> int:
        return self._completed_updates

    @property
    def attempted_windows(self) -> int:
        return self._attempted_windows

    def train_window(self, batches: Iterable[ChatBatch]) -> WindowMetrics:
        window = tuple(islice(batches, self.accumulation_steps + 1))
        if not 1 <= len(window) <= self.accumulation_steps:
            raise ValueError("window must contain 1..accumulation_steps microbatches")
        next_update = self.completed_updates + 1
        lr = self.schedule.lr_at(next_update)
        params = _ownership(self.model, self.optimizer)
        _fp32_params(self.model)
        if not torch.is_grad_enabled() or torch.is_inference_mode_enabled():
            raise RuntimeError("SFT training requires autograd")
        for batch in window:
            _check_batch(self.model, batch)
        # معامل غير منتهٍ في البداية = خطأ نقطة بداية، لا نافذة قابلة للتخطي.
        _finite_params(self.model.parameters())
        target_count = sum(batch.assistant_candidate_count for batch in window)

        attempt = self.attempted_windows + 1
        sums: list[float] = []
        grad_norm = clipped_norm = None
        stage = "forward/backward"
        old_lrs = tuple(group["lr"] for group in self.optimizer.param_groups)
        self.optimizer.zero_grad(set_to_none=True)
        try:
            with _temporary_mode(self.model, training=True):
                for batch in window:
                    logits = chat_forward(self.model, batch)
                    total, count, _ = sft_nll(logits, batch)
                    if count != batch.assistant_candidate_count:
                        raise RuntimeError("inconsistent assistant target count")
                    sums.append(float(total.detach().item()))
                    # ∇ L = Σ_i ∇ NLL_i / Σ_i n_i (لا متوسط لمتوسطات الدفعات).
                    (total / target_count).backward()

                stage = "gradient norm/clipping"
                if self.max_grad_norm is None:
                    grad_norm = global_grad_norm(params, require_all=True)
                    clipped_norm = grad_norm
                else:
                    grad_norm = clip_grad_norm_(params, self.max_grad_norm, require_all=True)
                    clipped_norm = global_grad_norm(params, require_all=True)
                stage = "optimizer candidate"
                for group in self.optimizer.param_groups:
                    group["lr"] = lr
                self.optimizer.step()
        except BaseException as exc:
            for group, previous in zip(self.optimizer.param_groups, old_lrs):
                group["lr"] = previous
            self.optimizer.zero_grad(set_to_none=True)
            if not _is_numeric_error(exc):
                raise
            self._attempted_windows = attempt
            summed = math.fsum(sums) if len(sums) == len(window) else None
            return WindowMetrics(
                attempt, None, lr, len(window), len(sums), target_count,
                summed, None if summed is None else summed / target_count,
                grad_norm, clipped_norm, 1.0, 1.0, True, f"{stage}: {exc}",
            )

        self._completed_updates, self._attempted_windows = next_update, attempt
        summed = math.fsum(sums)
        return WindowMetrics(
            attempt, next_update, lr, len(window), len(sums), target_count,
            summed, summed / target_count, grad_norm, clipped_norm,
            1.0, 1.0, False, None,
        )

    def train_epoch(self, loader: Iterable[ChatBatch]) -> AccumulationEpochMetrics:
        """احسب نافذة الذيل أيضًا، ولا تتقدم الجدولة لنافذة متخطاة."""
        if not isinstance(loader, Sized):
            raise TypeError("train_epoch requires sized iterable")
        expected = len(loader)
        if expected <= 0:
            raise ValueError("empty SFT epoch")
        needed = (expected + self.accumulation_steps - 1) // self.accumulation_steps
        if self.completed_updates + needed > self.schedule.total_steps:
            raise ValueError("remaining schedule cannot fit this SFT epoch")
        # تجربة صغيرة: نتحقق من كل دفعة في الحقبة قبل أي تحديث.
        batches = tuple(islice(loader, expected + 1))
        if len(batches) != expected:
            raise ValueError("loader length mismatch")
        for batch in batches:
            _check_batch(self.model, batch)
        rows = tuple(self.train_window(batches[i:i + self.accumulation_steps])
                     for i in range(0, expected, self.accumulation_steps))
        successes = [row for row in rows if not row.skipped]
        count = sum(row.target_count for row in rows)
        updated = sum(row.target_count for row in successes)
        summed = math.fsum(row.sum_nll for row in successes)
        return AccumulationEpochMetrics(
            rows, len(rows), len(successes), len(rows) - len(successes),
            count, updated, count - updated, summed,
            summed / updated if updated else None,
            successes[0].update if successes else None,
            successes[-1].update if successes else None,
        )
