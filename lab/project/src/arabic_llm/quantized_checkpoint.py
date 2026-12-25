"""CH32: حاوية أوزان مكمّمة، ومرجع فك تكميم كامل إلى FP32.

نعيد استخدام حاوية CH21 ثنائية خام مع JSON وSHA-256 بلا pickle. لا نحفظ
نسخة FP32 للمصفوفات المخزنة بأكواد INT8/INT4. يُعاد بناء نموذج FP32 مستقل
عند التحميل؛ ليس لدينا نواة ضرب مصفوفات int4 ولا ذاكرة تشغيل مكمّمة. شواهد
SHA-256 تتحقق من اتساق الحاوية، لا توقيع هوية أو إثبات اشتقاقها من المصدر.
يقدّم المستدعي إعداد النموذج وبصمتي المصدر المتوقعتين من سجل موثوق مستقل.
"""
from __future__ import annotations

import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import torch

from .checkpoint_io import read_checkpoint, write_checkpoint
from .model_config import ModelConfig
from .packed_decoder import PackedDecoderLM
from .precision import PrecisionPolicy
from .sft_checkpoint import _canonical, _validate_weights, _weights_digest, model_digest
from .training_checkpoint import _check_cpu_model
from .weight_quantization import QuantizedMatrix, quantize_matrix, dequantize_matrix, validate_quantized_matrix


_FORMAT = "arabic_llm.quantized_weights"
_VERSION = 1
_ARCH = {"base": 10000.0, "eps": 1e-5, "backend": "sdpa_math", "dtype": "float32"}


def _binding(config, bits, group_size, source_checkpoint_sha256, source_model_sha256):
    """تثبيت المعمارية والإعداد والنسب من خارج الملف المراد تحميله."""
    if type(config) is not ModelConfig or config.binding_mode != "frozen":
        raise ValueError("quantized checkpoint requires a frozen ModelConfig")
    if type(bits) is not int or bits not in (4, 8):
        raise ValueError("bits must be 4 or 8")
    if type(group_size) is not int or group_size < 2 or group_size % 2:
        raise ValueError("group_size must be a positive even integer >= 2")
    for value in (source_checkpoint_sha256, source_model_sha256):
        if type(value) is not str or re.fullmatch(r"[0-9a-f]{64}", value) is None:
            raise ValueError("expected lowercase source SHA-256 digest")
    return {
        "format": _FORMAT,
        "version": _VERSION,
        "kind": "quantized_weights_only",
        "resumable": False,
        "bits": bits,
        "group_size": group_size,
        "source_checkpoint_sha256": source_checkpoint_sha256,
        "source_model_sha256": source_model_sha256,
        "model_config": config.to_dict(),
        "tokenizer_sha256": config.tokenizer_sha256,
        "architecture": dict(_ARCH),
    }


def _new_fp32_model(config):
    # معاملات عادية لها version counters حتى لو كان المستدعي في inference_mode.
    with torch.inference_mode(False):
        m = PackedDecoderLM(config, seed=0, device="cpu", dtype=torch.float32,
                            backend=_ARCH["backend"], base=_ARCH["base"], eps=_ARCH["eps"])
        return m.requires_grad_(False).eval()


def _bytes(tensor):
    return tensor.numel() * tensor.element_size()


def _keys(expected):
    """أسماء متوقعة مستقلّة عن metadata/الأكواد الواردة."""
    keys = set()
    for name, template in expected.items():
        if template.ndim == 2:
            keys.update(("codes/" + name, "scales/" + name))
        elif template.ndim == 1:
            keys.add("fp32/" + name)
        else:
            raise ValueError("only rank-2 matrices and rank-1 FP32 weights are supported")
    return keys


def _reconstruct(expected, tensors, bits, group_size):
    """نفك الترميز ونعيد المحاسبة من الأشكال والموترات، لا من ادعاءات الملف."""
    if set(tensors) != _keys(expected):
        raise ValueError("quantized checkpoint tensor names mismatch")
    rebuilt = {}
    stats = {
        "original_parameter_count": 0,
        "original_fp32_bytes": 0,
        "quantized_matrix_count": 0,
        "passthrough_tensor_count": 0,
        "quantized_parameters": 0,
        "passthrough_parameters": 0,
        "padding_values": 0,
        "code_bytes": 0,
        "scale_bytes": 0,
        "passthrough_bytes": 0,
    }
    for name, template in expected.items():
        stats["original_parameter_count"] += template.numel()
        stats["original_fp32_bytes"] += _bytes(template)
        if template.ndim == 2:
            rows, cols = template.shape
            q = QuantizedMatrix(rows=rows, cols=cols, bits=bits, group_size=group_size,
                                codes=tensors["codes/" + name], scales=tensors["scales/" + name])
            validate_quantized_matrix(q)
            rebuilt[name] = dequantize_matrix(q)
            stats["quantized_matrix_count"] += 1
            stats["quantized_parameters"] += template.numel()
            groups = (cols + group_size - 1) // group_size
            stats["padding_values"] += rows * (groups * group_size - cols)
            stats["code_bytes"] += _bytes(q.codes)
            stats["scale_bytes"] += _bytes(q.scales)
        else:
            w = tensors["fp32/" + name]
            # نُبقي معاملات التطبيع FP32 كما هي، ونفحصها قبل جمع الحسابات.
            if (w.shape != template.shape or w.dtype != torch.float32
                    or w.device.type != "cpu" or w.layout != torch.strided
                    or not torch.isfinite(w).all().item()):
                raise ValueError("FP32 passthrough shape/dtype/device/value mismatch")
            rebuilt[name] = w.detach().clone()
            stats["passthrough_tensor_count"] += 1
            stats["passthrough_parameters"] += template.numel()
            stats["passthrough_bytes"] += _bytes(w)
    _validate_weights(rebuilt, expected)
    stats["payload_bytes"] = sum(stats[k] for k in ("code_bytes", "scale_bytes", "passthrough_bytes"))
    if stats["payload_bytes"] != sum(_bytes(t) for t in tensors.values()):
        raise ValueError("quantized payload accounting mismatch")
    stats["compression_ratio"] = stats["original_fp32_bytes"] / stats["payload_bytes"]
    return rebuilt, stats


def save_quantized_checkpoint(
    path: str | Path, model: PackedDecoderLM, *, bits: int, group_size: int,
    source_checkpoint_sha256: str, source_model_sha256: str,
    tokenizer_path: str | Path | None = None,
) -> dict:
    """أنشئ حاوية جديدة حصراً؛ لا تستبدل أي وزن قديم، حتى لو كان صالحاً.

    نتحقق من أن النموذج المعطى هو نفسه صاحب بصمة الأوزان المتوقعة. بصمة
    ملف المصدر يأتي بها المستدعي بعد فحص الملف الأصلي (ليس جزءاً من مدخلات
    هذه الدالة). لا ننقل وضع train أو grad أو حالة محسّن. افتراضنا هو
    نموذج ثابت لا يتغير من خيط تنفيذ آخر أثناء تحويله.
    """
    destination = Path(path)
    if destination.is_symlink() or destination.exists():
        raise FileExistsError(f"quantized checkpoint destination already exists: {destination}")
    _check_cpu_model(model, PrecisionPolicy("fp32"))
    if (model.backend, model.base, model.eps) != (_ARCH["backend"], _ARCH["base"], _ARCH["eps"]):
        raise ValueError("quantized checkpoint model execution contract mismatch")
    metadata = _binding(model.config, bits, group_size, source_checkpoint_sha256, source_model_sha256)
    if tokenizer_path is not None:
        model.config.validate_tokenizer(tokenizer_path)
    if model_digest(model) != source_model_sha256:
        raise ValueError("source model digest mismatch")
    expected = _new_fp32_model(model.config).state_dict()
    weights = dict(model.state_dict())
    _validate_weights(weights, expected)
    _keys(expected)
    tensors = {}
    for name, weight in weights.items():
        if weight.ndim == 2:
            q = quantize_matrix(weight, bits=bits, group_size=group_size)
            tensors["codes/" + name] = q.codes
            tensors["scales/" + name] = q.scales
        else:
            tensors["fp32/" + name] = weight.detach().clone()
    rebuilt, stats = _reconstruct(expected, tensors, bits, group_size)
    metadata.update(stats=stats, quantized_payload_sha256=_weights_digest(tensors),
                    reconstructed_model_sha256=_weights_digest(rebuilt))
    if model_digest(model) != source_model_sha256:
        raise ValueError("source model changed during quantization")
    # كتابة CH21 في مسار مؤقت مستقل، ثم link ذري يفشل إذا ظهرت وجهة جديدة.
    # لا نعد بضمان استمرار الملف عند انقطاع الطاقة، ولا نستخدم استبدال الوجهة.
    with TemporaryDirectory(prefix=".ch32_", dir=destination.parent) as temp:
        scratch = Path(temp) / "quantized.ckpt"
        write_checkpoint(scratch, metadata, tensors)
        os.link(scratch, destination)
    return metadata


def load_quantized_checkpoint(
    path: str | Path, *, model_config: ModelConfig, bits: int, group_size: int,
    source_checkpoint_sha256: str, source_model_sha256: str,
    tokenizer_path: str | Path | None = None,
) -> tuple[PackedDecoderLM, dict]:
    """أعد نموذج CPU/FP32 كاملًا مستقلاً في eval مع requires_grad=False.

    قدّم الإعداد وبصمات النسب من سجل خارجي لا من الحاوية غير الموثوقة.
    يعيد الفاحص قراءة كل بايت ويتحقق من البنية والأكواد وحساب الأحجام
    وبصمتين؛ هذا اتساق داخلي، لا مصادقة رقمية. عند تمرير tokenizer_path
    نتحقق من بايتاته وقاموسه أيضًا؛ وإلا ربط البصمة عبر الإعداد فقط.
    """
    binding = _binding(model_config, bits, group_size, source_checkpoint_sha256, source_model_sha256)
    if tokenizer_path is not None:
        model_config.validate_tokenizer(tokenizer_path)
    metadata, tensors = read_checkpoint(path)
    extra = {"stats", "quantized_payload_sha256", "reconstructed_model_sha256"}
    if set(metadata) != set(binding) | extra or _canonical({k: metadata[k] for k in binding}) != _canonical(binding):
        raise ValueError("quantized checkpoint lineage binding mismatch")
    if _weights_digest(tensors) != metadata["quantized_payload_sha256"]:
        raise ValueError("quantized payload digest mismatch")
    model = _new_fp32_model(model_config)
    with torch.inference_mode(False):
        rebuilt, stats = _reconstruct(model.state_dict(), tensors, bits, group_size)
        if _canonical(stats) != _canonical(metadata["stats"]):
            raise ValueError("quantized checkpoint stats mismatch")
        if _weights_digest(rebuilt) != metadata["reconstructed_model_sha256"]:
            raise ValueError("reconstructed model digest mismatch")
        model.load_state_dict(rebuilt, strict=True)
    if model_digest(model) != metadata["reconstructed_model_sha256"]:
        raise ValueError("loaded model digest mismatch")
    return model, metadata
