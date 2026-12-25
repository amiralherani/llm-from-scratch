"""CH11: تدريب وتقييم النموذج الكلاسيكي؛ وحدات قابلة لإعادة الاستخدام."""
from __future__ import annotations

from collections.abc import Iterable
import math

import torch

from .bigram import next_token_nll
from .classical_decoder import ClassicalDecoderLM
from .tensor_batch import NextTokenBatch, validate_batch
from .tokenizer import ByteBPETokenizer


def masked_next_token_nll(
    logits: torch.Tensor, labels: torch.Tensor,
) -> tuple[torch.Tensor, int]:
    """مجموع NLL على الأهداف غير -100 وعددها؛ إعادة استعمال دالة CH05.

    لا نطبّق Softmax منفصلاً ولا نحذف PAD/BOS من مقام التوزيع.
    التحقق من محتوى دفعة CH04 (ومنها حظر PAD/BOS كأهداف) يجري قبل الاستدعاء.
    """
    return next_token_nll(logits, labels)


def _check_model(model: ClassicalDecoderLM) -> None:
    if not isinstance(model, ClassicalDecoderLM):
        raise TypeError("expected ClassicalDecoderLM")
    if model.config.pad_id != ByteBPETokenizer.PAD_ID:
        raise ValueError("model pad_id must match CH04 reserved PAD ID")


def _checked_targets(model: ClassicalDecoderLM, batch: NextTokenBatch) -> torch.Tensor:
    validate_batch(batch, max_context=model.config.max_context)
    if batch.vocab_size != model.config.vocab_size:
        raise ValueError("batch vocabulary size does not match model")
    if batch.input_ids.device != model.token_embedding.weight.device:
        raise ValueError("model and batch must be on the same device")
    return batch.labels[batch.valid_mask]


def _checked_nll(
    model: ClassicalDecoderLM, batch: NextTokenBatch, targets: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    logits = model(batch.input_ids, valid_mask=batch.valid_mask)
    nll_sum, count = masked_next_token_nll(logits, batch.labels)
    if count != targets.numel() or count <= 0:
        raise RuntimeError("loss and batch disagree on valid target count")
    return logits, nll_sum, count


def _training_modes(model: ClassicalDecoderLM) -> list[tuple[torch.nn.Module, bool]]:
    # احفظ حتى وحدات فرعية ذات أوضاع مختلفة عند المستدعي.
    return [(module, module.training) for module in model.modules()]


def _restore_modes(modes: list[tuple[torch.nn.Module, bool]]) -> None:
    for module, training in modes:
        module.training = training


def _mean_nll(losses: list[float], count: int) -> tuple[float, float]:
    if count <= 0:
        raise ValueError("at least one valid target is required")
    nll_sum = math.fsum(losses)
    mean_nll = nll_sum / count
    if not math.isfinite(nll_sum) or not math.isfinite(mean_nll):
        raise ValueError("nonfinite NLL")
    return nll_sum, mean_nll


@torch.no_grad()
def evaluate_classical(
    model: ClassicalDecoderLM, batches: Iterable[NextTokenBatch],
) -> dict[str, float | int]:
    """قياس ثابت للأوزان: مجموع خسائر الأهداف مقسوماً على مجموع عددها.

    لا تحديث أو تصفير للتدرجات ولا تغيير دائم لأوضاع الوحدات.
    """
    _check_model(model)
    modes = _training_modes(model)
    losses: list[float] = []
    targets_seen = correct = 0
    model.eval()
    try:
        for batch in batches:
            targets = _checked_targets(model, batch)
            logits, nll_sum, count = _checked_nll(model, batch, targets)
            predicted = logits.argmax(dim=-1)[batch.valid_mask]
            correct += int((predicted == targets).sum().item())
            targets_seen += count
            losses.append(float(nll_sum.item()))
        total, mean = _mean_nll(losses, targets_seen)
        try:
            perplexity = math.exp(mean)
        except OverflowError as exc:
            raise ValueError("nonfinite perplexity") from exc
        if not math.isfinite(perplexity):
            raise ValueError("nonfinite perplexity")
        return {
            "nll_sum": total,
            "target_tokens": targets_seen,
            "mean_nll": mean,
            "perplexity": perplexity,
            "top1_accuracy": correct / targets_seen,
        }
    finally:
        _restore_modes(modes)


def _gradient_clip_value(gradient_clip: float | None) -> float | None:
    if gradient_clip is None:
        return None
    if (type(gradient_clip) not in (float, int)
            or not math.isfinite(gradient_clip) or gradient_clip <= 0):
        raise ValueError("gradient_clip must be None or a finite positive number")
    return float(gradient_clip)


def _trainable_params(
    model: ClassicalDecoderLM, optimizer: torch.optim.Optimizer,
) -> list[torch.nn.Parameter]:
    if not isinstance(optimizer, torch.optim.Optimizer):
        raise TypeError("expected a torch optimizer")
    params = [p for p in model.parameters() if p.requires_grad]
    opt_params = [p for group in optimizer.param_groups for p in group["params"]]
    if (not params or len(params) != len(opt_params)
            or {id(p) for p in params} != {id(p) for p in opt_params}):
        raise ValueError("optimizer must cover exactly the model's trainable parameters")
    return params


def train_classical_epoch(
    model: ClassicalDecoderLM, batches: Iterable[NextTokenBatch],
    optimizer: torch.optim.Optimizer, *, gradient_clip: float | None = 1.0,
) -> dict[str, float | int]:
    """مرور تدريبي واحد: تحديث واحد لكل دفعة؛ لا يختار الدفعات ولا يقسمها.

    mean_nll متوسط أهداف التنبؤ *قبل* تحديث كل دفعة، لا تقييم أوزان النهاية.
    gradient_norm_* إحصاءات معيار L2 الشامل قبل القص. لا استرجاع تلقائي
    لحالة المحسّن عند فشل تحديث؛ يُوقف التدريب بخطأ صريح.
    """
    _check_model(model)
    clip = _gradient_clip_value(gradient_clip)
    params = _trainable_params(model, optimizer)
    modes = _training_modes(model)
    losses: list[float] = []
    norms: list[float] = []
    targets_seen = steps = clipped_steps = 0
    model.train()
    try:
        for batch in batches:
            targets = _checked_targets(model, batch)
            optimizer.zero_grad(set_to_none=True)
            _, nll_sum, count = _checked_nll(model, batch, targets)
            loss = nll_sum / count
            if not torch.isfinite(loss).item():
                raise ValueError("nonfinite training loss")
            observed = float(nll_sum.detach().item())
            loss.backward()
            # افحص كل معامل قبل لمس حالة AdamW.
            if any(p.grad is None or not torch.isfinite(p.grad).all().item()
                   for p in params):
                raise ValueError("missing or nonfinite gradient")
            if clip is not None:
                # ترجع دالة PyTorch المعيار قبل إجراء القص.
                norm = torch.nn.utils.clip_grad_norm_(
                    params, max_norm=clip, error_if_nonfinite=True,
                )
                norm_value = float(norm.item())
                clipped_steps += int(norm_value > clip)
            else:
                # حساب مرجعي بلا قص؛ FP64 يمنع فيضان التربيع في FP32.
                norm_value = math.sqrt(math.fsum(
                    float(p.grad.detach().double().square().sum().item()) for p in params
                ))
            if not math.isfinite(norm_value):
                raise ValueError("nonfinite total gradient norm")
            if any(not torch.isfinite(p.grad).all().item() for p in params):
                raise ValueError("nonfinite gradient after clipping")
            optimizer.step()
            if any(not torch.isfinite(p).all().item() for p in params):
                raise ValueError("nonfinite parameter after optimizer step")
            losses.append(observed)
            norms.append(norm_value)
            targets_seen += count
            steps += 1
        total, mean = _mean_nll(losses, targets_seen)
        return {
            "nll_sum": total,
            "target_tokens": targets_seen,
            "mean_nll": mean,
            "optimizer_steps": steps,
            "gradient_norm_max": max(norms),
            "gradient_norm_mean": math.fsum(norms) / steps,
            "clipped_steps": clipped_steps,
        }
    except Exception:
        # لا تدع تدرجاً جزئياً أو فاسداً يستعمله المستدعي بعد الخطأ.
        optimizer.zero_grad(set_to_none=True)
        raise
    finally:
        _restore_modes(modes)
