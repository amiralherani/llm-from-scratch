"""CH19 — خطوة تحديث واحدة، حقبة كاملة وتقويم NLL موزون بالأهداف.

لا AMP أو accumulation أو clipping في هذا الفصل. نترك التدرجات بعد
التحديث للفحص؛ تُمسح قبل backward التالي. لا ننقل الأجهزة تلقائيًا.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Sequence, Sized
from contextlib import contextmanager
from dataclasses import dataclass
import math

import torch
from torch.utils.data import DataLoader

from .lr_schedule import WarmupCosineSchedule
from .packed_data import PackedBatch, PackedDataset, validate_packed_batch
from .packed_decoder import PackedDecoderLM, packed_batch_nll


@dataclass(frozen=True)
class StepMetrics:
    update: int
    lr: float
    target_count: int
    sum_nll: float
    mean_nll: float
    grad_norm: float


@dataclass(frozen=True)
class EpochMetrics:
    steps: tuple[StepMetrics, ...]
    target_count: int
    sum_nll: float
    mean_nll: float
    first_update: int
    last_update: int


@dataclass(frozen=True)
class EvalMetrics:
    target_count: int
    sum_nll: float
    mean_nll: float
    perplexity: float
    batches: int


@contextmanager
def _temporary_mode(model: PackedDecoderLM, *, training: bool):
    # حفظ حالات الوحدات الفرعية أيضًا، لا حالة الجذر وحدها.
    modes = tuple((module, module.training) for module in model.modules())
    try:
        model.train(training)
        yield
    finally:
        for module, mode in modes:
            module.training = mode


def _parameters(model: PackedDecoderLM) -> tuple[torch.nn.Parameter, ...]:
    if not isinstance(model, PackedDecoderLM):
        raise TypeError("expected PackedDecoderLM")
    params = tuple(model.parameters())
    if not params or not any(p.requires_grad for p in params):
        raise ValueError("model needs trainable parameters")
    device, dtype = params[0].device, params[0].dtype
    if device.type == "meta" or dtype not in (torch.float32, torch.float64):
        raise ValueError("CH19 requires dense FP32 or FP64 on a materialized device")
    if any(p.layout != torch.strided or p.device != device or p.dtype != dtype for p in params):
        raise ValueError("all parameters must use the same device and dtype")
    if torch.is_autocast_enabled(device.type):
        raise RuntimeError("autocast is outside CH19; disable it")
    return tuple(p for p in params if p.requires_grad)


def _ownership(model, optimizer) -> tuple[torch.nn.Parameter, ...]:
    params = _parameters(model)
    if not isinstance(optimizer, torch.optim.Optimizer):
        raise TypeError("expected torch.optim.Optimizer")
    owned = tuple(p for group in optimizer.param_groups for p in group["params"])
    # parameters() تعدّ وزن embedding/head المشترك مرة واحدة فقط.
    ids = [id(p) for p in owned]
    if len(ids) != len(set(ids)) or set(ids) != {id(p) for p in params}:
        raise ValueError("optimizer must own each trainable parameter exactly once and no others")
    return params


def _batch(batch: PackedBatch, model: PackedDecoderLM, split: str) -> None:
    if not isinstance(batch, PackedBatch):
        raise TypeError("expected PackedBatch")
    if batch.split != split:
        raise ValueError(f"expected '{split}' batch, got {batch.split!r}")
    # يعاد اشتقاق الموترات من سجل المستندات؛ لا يكفي تغيير اسم القسم.
    validate_packed_batch(batch, max_context=model.config.context_length)
    if batch.vocab_size != model.config.vocab_size:
        raise ValueError("batch vocabulary must match model")
    if batch.input_ids.device != model.token_embedding.weight.device:
        raise ValueError("batch and model must be on same device; call batch.to(device)")


def _finite_params(params) -> None:
    if any(not torch.isfinite(p.detach()).all().item() for p in params):
        raise FloatingPointError("model has a nonfinite parameter")


def _loss(model, batch) -> tuple[torch.Tensor, int, float]:
    total, count = packed_batch_nll(model, batch)
    if type(count) is not int or count <= 0 or count != batch.target_count:
        raise RuntimeError("inconsistent positive target count")
    if total.ndim != 0 or not torch.isfinite(total).item():
        raise FloatingPointError("nonfinite or nonscalar token NLL sum")
    nll = float(total.detach().item())
    if nll < 0:
        raise FloatingPointError("negative NLL")
    return total, count, nll


def _gradient_norm(params) -> float:
    # تراكم مربعات تدرج كل معامل فريد بدقة FP64 قبل أي تحديث.
    norm_sq = torch.zeros((), device=params[0].device, dtype=torch.float64)
    for p in params:
        grad = p.grad
        if grad is None:
            raise RuntimeError("missing gradient for a trainable parameter")
        if grad.layout != torch.strided or grad.shape != p.shape:
            raise ValueError("expected matching dense gradient")
        if not torch.isfinite(grad).all().item():
            raise FloatingPointError("nonfinite gradient")
        norm_sq += grad.detach().to(torch.float64).square().sum()
    result = float(norm_sq.sqrt().item())
    if not math.isfinite(result):
        raise FloatingPointError("nonfinite FP64 gradient norm")
    return result


def _preflight_batches(batches, split: str, model: PackedDecoderLM) -> None:
    if isinstance(batches, DataLoader) and isinstance(batches.dataset, PackedDataset):
        if batches.dataset.split != split:
            raise ValueError(f"expected '{split}' dataset")
    # القائمة/tuple معلومة بالكامل: ارفض الدفعة الخاطئة قبل أي تحديث.
    if isinstance(batches, Sequence):
        for batch in batches:
            _batch(batch, model, split)


def _row_budget(batches) -> Counter | None:
    # في DataLoader من CH18 نعرف الصفوف الأصلية، لا مجموع أهدافها فقط.
    if isinstance(batches, DataLoader) and isinstance(batches.dataset, PackedDataset):
        return Counter(batches.dataset.rows)
    return None


def _consume_rows(remaining: Counter | None, batch: PackedBatch) -> None:
    if remaining is None:
        return
    if not isinstance(batch, PackedBatch):
        raise TypeError("expected PackedBatch")
    received = Counter(batch.rows)
    if any(n > remaining[row] for row, n in received.items()):
        raise RuntimeError("loader repeated a row or yielded a foreign row")
    for row, n in received.items():
        remaining[row] -= n
        if remaining[row] == 0:
            del remaining[row]


class PretrainEngine:
    """تدريب مسبق تعليمي للبيانات train فقط؛ جدول واحد لجميع مجموعات المعاملات.

    completed_updates للسجل ولا يستعيد حالة المحسّن؛ حفظ/استئناف حالة كاملة
    في فصل لاحق. المحسّن المرجعي يفحص التحديثات قبل تثبيتها. لا يمكن ضمان
    rollback لمُحسّن خارجي قد يُغيّر وزنًا ثم يرمي استثناءً.
    """

    def __init__(self, model: PackedDecoderLM, optimizer: torch.optim.Optimizer,
                 schedule: WarmupCosineSchedule, *, completed_updates: int = 0):
        _ownership(model, optimizer)
        if not isinstance(schedule, WarmupCosineSchedule):
            raise TypeError("expected WarmupCosineSchedule")
        if type(completed_updates) is not int or not 0 <= completed_updates <= schedule.total_steps:
            raise ValueError("completed_updates outside schedule")
        self.model, self.optimizer, self.schedule = model, optimizer, schedule
        self._completed_updates = completed_updates

    @property
    def completed_updates(self) -> int:
        return self._completed_updates

    def train_step(self, batch: PackedBatch) -> StepMetrics:
        # افحص الميزانية والملكية والدفعة قبل مسح أي تدرج موجود.
        update = self.completed_updates + 1
        lr = self.schedule.lr_at(update)
        params = _ownership(self.model, self.optimizer)
        if not torch.is_grad_enabled() or torch.is_inference_mode_enabled():
            raise RuntimeError("train_step requires autograd enabled")
        _batch(batch, self.model, "train")
        _finite_params(self.model.parameters())
        with _temporary_mode(self.model, training=True):
            self.optimizer.zero_grad(set_to_none=True)
            total, count, nll = _loss(self.model, batch)
            (total / count).backward()
            norm = _gradient_norm(params)
            # اضبط معدل التحديث رقم update قبل step، لا بعده.
            old_lrs = tuple(group["lr"] for group in self.optimizer.param_groups)
            for group in self.optimizer.param_groups:
                group["lr"] = lr
            try:
                self.optimizer.step()
                _finite_params(self.model.parameters())
            except BaseException:
                for group, previous in zip(self.optimizer.param_groups, old_lrs):
                    group["lr"] = previous
                raise
        self._completed_updates = update
        return StepMetrics(update, lr, count, nll, nll / count, norm)

    def train_epoch(self, loader: Iterable[PackedBatch]) -> EpochMetrics:
        """الحقبة بحجم معلوم؛ لا اقتطاع عند نهاية الجدول ولا إسقاط للذيل.

        نعتمد ترتيب CH18 الحتمي لدى make_packed_loader. إذا خالف iterable
        وعد len() نرفع خطأً بدل إرجاع حقبة ناقصة؛ لا نتراجع عن خطوات نجحت.
        """
        if not isinstance(loader, Sized):
            raise TypeError("train_epoch requires a sized iterable")
        expected = len(loader)
        if expected <= 0:
            raise ValueError("empty training epoch")
        if self.completed_updates + expected > self.schedule.total_steps:
            raise ValueError("remaining schedule cannot fit a complete epoch")
        _preflight_batches(loader, "train", self.model)
        remaining = _row_budget(loader)
        steps = []
        for batch in loader:
            if len(steps) == expected:
                raise RuntimeError("loader yielded more batches than len(loader)")
            _consume_rows(remaining, batch)
            steps.append(self.train_step(batch))
        if len(steps) != expected:
            raise RuntimeError("loader yielded fewer batches than len(loader)")
        if remaining:
            raise RuntimeError("loader omitted dataset rows")
        count = sum(m.target_count for m in steps)
        nll = math.fsum(m.sum_nll for m in steps)
        if isinstance(loader, DataLoader) and isinstance(loader.dataset, PackedDataset):
            if count != loader.dataset.target_count:
                raise RuntimeError("epoch did not cover the dataset target count")
        return EpochMetrics(tuple(steps), count, nll, nll / count, steps[0].update, steps[-1].update)


@torch.no_grad()
def evaluate_packed(model: PackedDecoderLM, batches: Iterable[PackedBatch]) -> EvalMetrics:
    """تقويم val فقط؛ مجموع NLL / مجموع الأهداف، ثم exp؛ لا تحديث ولا grad."""
    _parameters(model)
    _finite_params(model.parameters())
    _preflight_batches(batches, "val", model)
    remaining = _row_budget(batches)
    sums, targets = [], 0
    with _temporary_mode(model, training=False):
        for batch in batches:
            _consume_rows(remaining, batch)
            _batch(batch, model, "val")
            _, count, nll = _loss(model, batch)
            targets += count
            sums.append(nll)
    if not targets:
        raise ValueError("empty validation")
    if isinstance(batches, Sized) and len(sums) != len(batches):
        raise RuntimeError("validation iterable length changed or disagrees with len()")
    if remaining:
        raise RuntimeError("validation loader omitted dataset rows")
    if isinstance(batches, DataLoader) and isinstance(batches.dataset, PackedDataset):
        if targets != batches.dataset.target_count:
            raise RuntimeError("validation did not cover the dataset target count")
    total = math.fsum(sums)
    mean = total / targets
    try:
        ppl = math.exp(mean)
    except OverflowError as exc:
        raise FloatingPointError("perplexity overflow") from exc
    if not math.isfinite(ppl):
        raise FloatingPointError("nonfinite perplexity")
    return EvalMetrics(targets, total, mean, ppl, len(sums))
