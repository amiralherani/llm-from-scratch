"""CH18: نموذج CH16/17 نفسه، مع عزل المقاطع عند حزم مستندات مختلفة."""
from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from .attention import QKVProjection, _LOW_DTYPES, _require_finite, _require_mask, _require_tensor, _without_autocast
from .causal_attention import _require_head_tensor
from .classical_decoder import ClassicalDecoderLM, _mask_positions
from .classical_training import masked_next_token_nll
from .efficient_attention import _validate_inputs
from .gqa_attention import GQACausalAttention
from .model_config import ModelConfig
from .modern_decoder import ModernDecoderBlock, ModernDecoderLM
from .rope import RotaryEmbedding

if TYPE_CHECKING:
    from .packed_data import PackedBatch


PACKED_BACKENDS = ("sdpa_math", "sdpa_auto")


def _check_packed_backend(backend: str) -> None:
    if type(backend) is not str or backend not in PACKED_BACKENDS:
        raise ValueError(f"packed backend must be one of {PACKED_BACKENDS}")


def _check_ids(value: torch.Tensor, name: str, *, shape=None, device=None) -> None:
    if not isinstance(value, torch.Tensor) or value.dtype != torch.long:
        raise TypeError(f"{name} must use torch.long")
    if value.layout != torch.strided or value.device.type == "meta" or value.ndim != 2 or value.numel() == 0:
        raise ValueError(f"{name} must be a materialized nonempty dense [B,T] tensor")
    if shape is not None and value.shape != shape:
        raise ValueError(f"{name} must have shape {shape}")
    if device is not None and value.device != device:
        raise ValueError(f"{name} must be on the same device as the inputs")


def _validate_layout(
    segment_ids: torch.Tensor, valid_mask: torch.Tensor | None,
    position_ids: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """أرقام مقاطع متزايدة من الصفر، لا فجوات أو عودة لمقطع سابق، ثم حشو -1."""
    _check_ids(segment_ids, "segment_ids")
    b, t = segment_ids.shape
    _require_mask(valid_mask, (b, t), segment_ids.device, "valid_mask")
    if (segment_ids < -1).any().item():
        raise ValueError("invalid segment ID (padding is -1)")
    valid = segment_ids >= 0
    if valid_mask is not None and not torch.equal(valid_mask, valid):
        raise ValueError("valid_mask must match segment_ids >= 0")
    if ((~valid[:, :-1]) & valid[:, 1:]).any().item():
        raise ValueError("packed rows require contiguous right padding")
    # بداية كل مقطع تغيّر ID، ومجموع البدايات يعطي ID المتوقع.
    starts = torch.cat((valid[:, :1], valid[:, 1:] & segment_ids[:, 1:].ne(segment_ids[:, :-1])), dim=1)
    expected_segments = (starts.long().cumsum(dim=1) - 1).masked_fill(~valid, -1)
    if not torch.equal(segment_ids, expected_segments):
        raise ValueError("segment_ids must enumerate contiguous segments 0,1,... per row")
    absolute = torch.arange(t, dtype=torch.long, device=segment_ids.device)[None, :].expand(b, t)
    last_start = torch.where(starts, absolute, 0).cummax(dim=1).values
    positions = (absolute - last_start).masked_fill(~valid, -1)
    if position_ids is not None:
        _check_ids(position_ids, "position_ids", shape=(b, t), device=segment_ids.device)
        if not torch.equal(position_ids, positions):
            raise ValueError("position_ids must reset to 0 at every segment and equal -1 on padding")
    return valid, positions


def _logical_keep(segment_ids: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    t = segment_ids.shape[1]
    pos = torch.arange(t, device=segment_ids.device)
    return ((pos[:, None] >= pos[None, :])[None, None, :, :]
            & segment_ids[:, None, :, None].eq(segment_ids[:, None, None, :])
            & valid[:, None, :, None] & valid[:, None, None, :])


def packed_causal_mask(
    segment_ids: torch.Tensor, valid_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """القناع المنطقي [B,1,T,T]: يسمح فقط داخل المقطع نفسه وفي الماضي/الحاضر.

    استعلامات الحشو صفوف False كاملة. لا تمرر مباشرةً إلى softmax غير آمن.
    داخليًا نسمح مؤقتًا بقطر الصف المحجوب ثم نصفر السياق والتدرج.
    """
    valid, _ = _validate_layout(segment_ids, valid_mask)
    return _logical_keep(segment_ids, valid)


def _safe_keep(logical: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    t = valid.shape[-1]
    # نعطي الاستعلام المحجوب مفتاحه الشكلي هو نفسه، لا مفتاح مستند آخر.
    return logical | ((~valid[:, None, :, None]) & torch.eye(t, device=valid.device, dtype=torch.bool)[None, None])


def rotate_packed_positions(
    rope: RotaryEmbedding, x: torch.Tensor, position_ids: torch.Tensor,
) -> torch.Tensor:
    """نفس معادلة RoPE من CH13 عند فهرس محلي لكل مثال: [B,H,T,Dh].

    PAD (-1) يُعامل زاويًا كموضع صفر فقط؛ الإدخال والخروج يحجبان في النموذج.
    لا معاملات أو جداول دائمة إضافية، وغالبًا نستهلك مؤقتًا [B,T,Dh/2].
    """
    if not isinstance(rope, RotaryEmbedding):
        raise TypeError("rope must be a RotaryEmbedding")
    _require_head_tensor(x, "x")
    b, _, t, dh = x.shape
    if dh != rope.head_dim or t > rope.max_context:
        raise ValueError("x is incompatible with RotaryEmbedding")
    _check_ids(position_ids, "position_ids", shape=(b, t), device=x.device)
    if ((position_ids < -1) | (position_ids >= rope.max_context)).any().item():
        raise ValueError("position IDs exceed RoPE domain")
    work_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
    with _without_autocast(x.device):
        positions = position_ids.clamp_min(0).to(work_dtype)
        i = torch.arange(dh // 2, dtype=work_dtype, device=x.device)
        inv_freq = torch.exp(-math.log(rope.base) * (2.0 * i / dh))
        _require_finite(inv_freq, "inverse frequencies")
        if (inv_freq <= 0).any().item():
            raise ValueError("inverse frequency underflow in the working dtype")
        angles = positions[:, None, :, None] * inv_freq[None, None, None, :]
        _require_finite(angles, "rotary angles")
        c, s = angles.cos(), angles.sin()
        a, d = x.to(work_dtype).reshape(*x.shape[:-1], dh // 2, 2).unbind(-1)
        rotated = torch.stack((a*c - d*s, a*s + d*c), dim=-1).reshape(x.shape)
        _require_finite(rotated, "rotated coordinates")
        result = rotated.to(x.dtype)
        _require_finite(result, "returned rotary coordinates")
    return result


def _context(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, *,
    safe_keep: torch.Tensor, valid: torch.Tensor, backend: str,
) -> torch.Tensor:
    _check_packed_backend(backend)
    _validate_inputs(q, k, v, valid)
    g = q.shape[1] // k.shape[1]
    dtype = q.dtype
    work_dtype = torch.float32 if dtype in _LOW_DTYPES else dtype
    with _without_autocast(q.device):
        qw, kw, vw = q.to(work_dtype), k.to(work_dtype), v.to(work_dtype)
        # GQA: نفس ترتيب المجموعات في CH17، تكرار مؤقت في واجهة SDPA فقط.
        if g != 1:
            kw = kw.repeat_interleave(g, dim=1)
            vw = vw.repeat_interleave(g, dim=1)
        def calculate() -> torch.Tensor:
            return F.scaled_dot_product_attention(qw, kw, vw, attn_mask=safe_keep,
                                                  dropout_p=0.0, is_causal=False)
        if backend == "sdpa_math":
            with sdpa_kernel(SDPBackend.MATH):
                context = calculate()
        else:
            context = calculate()
        # يحجب صف الحشو نفسه وتدرجه؛ مفتاح الحشو ممنوع على أي استعلام صالح.
        context = context.masked_fill(~valid[:, None, :, None], 0.0)
        _require_finite(context, "packed SDPA context")
        result = context.to(dtype)
        _require_finite(result, "returned context")
        return result


def packed_grouped_sdpa(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, *,
    segment_ids: torch.Tensor, valid_mask: torch.Tensor | None = None,
    backend: str = "sdpa_math",
) -> torch.Tensor:
    """انتباه مجمّع مع عزل المقاطع؛ Q/K مفترض تدويرهما محليًا إن كان مطلوبًا.

    نستخدم قناعًا صريحًا كثيفًا، لا نضمن kernel مدمجًا أو تكلفة خطية. مسار
    math افتراضي متحكم فيه؛ auto اختياري لا يعني بالضرورة FlashAttention.
    """
    valid, _ = _validate_layout(segment_ids, valid_mask)
    keep = _safe_keep(_logical_keep(segment_ids, valid), valid)
    return _context(q, k, v, safe_keep=keep, valid=valid, backend=backend)


class PackedGQACausalAttention(nn.Module):
    """ننقل الإسقاطات بدون معاملات جديدة؛ ندوّر Q/K محليًا ونحجب بين المقاطع."""
    def __init__(self, source: GQACausalAttention, *, backend: str = "sdpa_math") -> None:
        super().__init__()
        _check_packed_backend(backend)
        if not isinstance(source, GQACausalAttention):
            raise TypeError("source must be a GQACausalAttention")
        self.embedding_dim = source.embedding_dim
        self.num_heads = source.num_heads
        self.num_kv_heads = source.num_kv_heads
        self.head_dim = source.head_dim
        self.group_size = source.group_size
        self.qkv = source.qkv
        self.rope = source.rope
        self.out_weight = source.out_weight
        self.backend = backend
        self.train(source.training)

    def forward(self, x: torch.Tensor, *, position_ids: torch.Tensor,
                safe_keep: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        q, k, v = self.qkv(x)
        b, t, d = x.shape
        def split(z: torch.Tensor, h: int) -> torch.Tensor:
            return z.reshape(b, t, h, self.head_dim).transpose(1, 2)
        q_rot = rotate_packed_positions(self.rope, split(q, self.num_heads), position_ids)
        k_rot = rotate_packed_positions(self.rope, split(k, self.num_kv_heads), position_ids)
        context = _context(q_rot, k_rot, split(v, self.num_kv_heads), safe_keep=safe_keep,
                           valid=valid_mask, backend=self.backend)
        merged = context.transpose(1, 2).reshape(b, t, d)
        QKVProjection._check_parameter(self.out_weight, (d, d), x, "out_weight")
        work_dtype = torch.float32 if x.dtype in _LOW_DTYPES else x.dtype
        with _without_autocast(x.device):
            out = merged.to(work_dtype) @ self.out_weight.to(work_dtype).T
            _require_finite(out, "output projection matmul")
            out = out.to(x.dtype)
            _require_finite(out, "returned output projection")
        return _mask_positions(out, valid_mask)


class PackedDecoderBlock(nn.Module):
    """نعيد بناء واجهة الكتلة من CH16 بنفس ترتيب وأسماء الوحدات والمعاملات."""
    def __init__(self, source: ModernDecoderBlock, *, backend: str = "sdpa_math") -> None:
        super().__init__()
        self.config = source.config
        self.embedding_dim = source.embedding_dim
        self.norm1 = source.norm1
        self.attention = PackedGQACausalAttention(source.attention, backend=backend)
        self.norm2 = source.norm2
        self.ffn = source.ffn
        self.train(source.training)

    def forward(self, x: torch.Tensor, *, position_ids: torch.Tensor,
                safe_keep: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        _require_tensor(x, "x")
        x = _mask_positions(x, valid_mask)
        with _without_autocast(x.device):
            a = self.attention(self.norm1(x), position_ids=position_ids,
                               safe_keep=safe_keep, valid_mask=valid_mask)
            x = x + a
            _require_finite(x, "attention residual")
            x = _mask_positions(x, valid_mask)
            x = x + self.ffn(self.norm2(x), valid_mask=valid_mask)
            _require_finite(x, "FFN residual")
        return _mask_positions(x, valid_mask)


class PackedDecoderLM(ModernDecoderLM):
    """واجهة حزم صارمة بنفس تهيئة CH16 وstate_dict ووزن الرأس المربوط.

    كل مقطع متصل يعادل استدعاء نموذج مستقل يبدأ موضعيًا من الصفر؛ لا يصل
    الانتباه أو تدرجه إلى مقطع آخر. لا يُسمح باستدعاء forward من دون IDs
    المقاطع والمواضع؛ valid_mask يحدد الحشو ولا يكفي وحده لعزل المستندات.
    """
    def __init__(self, config: ModelConfig, *, backend: str = "sdpa_math", seed: int = 2026,
                 base: float = 10000.0, eps: float = 1e-5, dtype: torch.dtype = torch.float32,
                 device: str | torch.device = "cpu") -> None:
        _check_packed_backend(backend)
        super().__init__(config, seed=seed, base=base, eps=eps, dtype=dtype, device=device)
        for i, block in enumerate(self.blocks):
            self.blocks[i] = PackedDecoderBlock(block, backend=backend)

    @property
    def backend(self) -> str:
        return self.blocks[0].attention.backend

    def set_attention_backend(self, backend: str) -> None:
        """يبدل آلية التنفيذ فقط، ولا يمس المعاملات أو عقد العزل."""
        _check_packed_backend(backend)
        for block in self.blocks:
            block.attention.backend = backend

    def forward(self, input_ids: torch.Tensor, *, segment_ids: torch.Tensor,
                position_ids: torch.Tensor, valid_mask: torch.Tensor | None = None) -> torch.Tensor:
        _check_ids(input_ids, "input_ids")
        b, t = input_ids.shape
        if t > self.config.context_length:
            raise ValueError("sequence length exceeds context_length")
        if input_ids.device != self.token_embedding.weight.device:
            raise ValueError("input_ids and model must be on the same device")
        _check_ids(segment_ids, "segment_ids", shape=(b, t), device=input_ids.device)
        _check_ids(position_ids, "position_ids", shape=(b, t), device=input_ids.device)
        valid, positions = _validate_layout(segment_ids, valid_mask, position_ids)
        if not torch.equal(valid, input_ids.ne(self.pad_id)):
            raise ValueError("PAD positions must exactly match segment and position padding")
        # قناع منطقي واحد لكل الطبقات؛ safe_keep نسخة للحساب المدمج.
        keep = _safe_keep(_logical_keep(segment_ids, valid), valid)
        with _without_autocast(input_ids.device):
            _require_finite(self.token_embedding.weight, "token embedding weight")
            x = self.token_embedding(input_ids)
            for block in self.blocks:
                x = block(x, position_ids=positions, safe_keep=keep, valid_mask=valid)
            x = _mask_positions(self.final_norm(x), valid)
            weight = self.lm_head_weight
            ClassicalDecoderLM._check_weight(weight, (self.config.vocab_size, self.config.d_model), x, "lm head weight")
            work_dtype = torch.float32 if x.dtype in _LOW_DTYPES else x.dtype
            logits = x.to(work_dtype) @ weight.to(work_dtype).T
            _require_finite(logits, "LM head output")
            logits = logits.to(x.dtype)
            _require_finite(logits, "returned logits")
        return _mask_positions(logits, valid)

    def forward_batch(self, batch: PackedBatch) -> torch.Tensor:
        """المدخل المفضل للتدريب: تحقق من عقد البيانات والتقسيم قبل forward."""
        from .packed_data import validate_packed_batch
        validate_packed_batch(batch, max_context=self.config.context_length)
        if batch.vocab_size != self.config.vocab_size:
            raise ValueError("batch vocabulary size does not match model")
        return self(batch.input_ids, segment_ids=batch.segment_ids,
                    position_ids=batch.position_ids, valid_mask=batch.valid_mask)


def packed_batch_nll(model: PackedDecoderLM, batch: PackedBatch) -> tuple[torch.Tensor, int]:
    """مجموع السالب اللوغاريتمي للأهداف وعددها، تجنب متوسط متوسطات الدفعات."""
    if not isinstance(model, PackedDecoderLM):
        raise TypeError("expected a PackedDecoderLM")
    logits = model.forward_batch(batch)
    total, count = masked_next_token_nll(logits, batch.labels)
    if count <= 0 or count != int(batch.valid_mask.sum().item()):
        raise RuntimeError("loss and packed target counts disagree")
    return total, count
