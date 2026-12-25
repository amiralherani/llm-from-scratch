"""CH10: نموذج لغوي سببي كامل، جمعٌ تراكمي للبنات CH06–CH09."""
from __future__ import annotations

from dataclasses import dataclass
import torch
from torch import nn
from .attention import (
    _FLOAT_DTYPES, _LOW_DTYPES, _require_finite, _require_mask,
    _require_tensor, _without_autocast,
)
from .causal_attention import CausalMultiHeadAttention
from .embedding import TokenEmbedding
from .feedforward import FeedForward
from .normalization import LayerNorm


def _check_positive_int(value: int, name: str) -> None:
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive integer")


def _check_seed(seed: int) -> None:
    if type(seed) is not int or not 0 <= seed < 2**63:
        raise ValueError("seed must be an integer in [0, 2**63)")


def _derive_seed(seed: int, offset: int) -> int:
    # التفاف حتمي يحافظ على المجال المقبول للمولد المحلي.
    return (seed + offset) % (2**63)


def _check_dtype_device(
    dtype: torch.dtype, device: str | torch.device,
) -> torch.device:
    if dtype not in _FLOAT_DTYPES:
        raise ValueError("dtype must be float16, bfloat16, float32 or float64")
    target = torch.device(device)
    if target.type == "meta":
        raise ValueError("meta device is not supported by this educational module")
    return target


def _normal_weight(
    shape: tuple[int, int], *, seed: int, dtype: torch.dtype,
    device: torch.device,
) -> nn.Parameter:
    # مولد محلي على CPU؛ لا نتلاعب بالبذرة العامة.
    rng = torch.Generator(device="cpu").manual_seed(seed)
    work_dtype = torch.float64 if dtype == torch.float64 else torch.float32
    weight = torch.randn(shape, generator=rng, dtype=work_dtype, device="cpu")
    weight = weight.mul_(0.02).to(dtype=dtype, device=device)
    _require_finite(weight, "weight initialization")
    return nn.Parameter(weight)


def _mask_positions(x: torch.Tensor, valid_mask: torch.Tensor | None) -> torch.Tensor:
    """يحافظ على مواضع الحشو صفرية، مهما أصبحت انحيازات الطبقات."""
    if valid_mask is None:
        return x
    return x.masked_fill(~valid_mask.unsqueeze(-1), 0.0)


@dataclass(frozen=True)
class ClassicalConfig:
    """ميزانية CH10 التعليمية؛ منفصلة عن المعمارية الحديثة المستهدفة."""
    vocab_size: int = 768
    max_context: int = 128
    embedding_dim: int = 64
    num_heads: int = 4
    hidden_dim: int = 256
    num_layers: int = 2
    pad_id: int = 256

    def __post_init__(self) -> None:
        for name in (
            "vocab_size", "max_context", "embedding_dim", "num_heads",
            "hidden_dim", "num_layers",
        ):
            _check_positive_int(getattr(self, name), name)
        if self.embedding_dim % self.num_heads:
            raise ValueError("embedding_dim must be divisible by num_heads")
        if type(self.pad_id) is not int or not 0 <= self.pad_id < self.vocab_size:
            raise ValueError("pad_id must be an integer in [0, vocab_size)")

    @property
    def expected_parameter_count(self) -> int:
        v, t, d, f, l = (
            self.vocab_size, self.max_context, self.embedding_dim,
            self.hidden_dim, self.num_layers,
        )
        # 4 إسقاطات انتباه؛ مصفوفتا FFN وانحيازاهما؛ تطبيعان تآلفيان.
        per_block = 4 * d**2 + 2 * d * f + f + d + 4 * d
        # تضمين الرموز والمواضع + الكتل + التطبيع الأخير + رأس مستقل.
        return 2 * v * d + t * d + l * per_block + 2 * d


class DecoderBlock(nn.Module):
    """كتلة سببية ذات مسارين متبقيين (Pre-LayerNorm).

    [B,T,d] -> [B,T,d]؛ لا dropout ولا ربط أوزان بين الكتل.
    """
    def __init__(
        self, embedding_dim: int, num_heads: int, hidden_dim: int, *,
        seed: int = 2026, dtype: torch.dtype = torch.float32,
        device: str | torch.device = "cpu",
    ) -> None:
        super().__init__()
        _check_seed(seed)
        target = _check_dtype_device(dtype, device)
        self.embedding_dim = embedding_dim
        self.norm1 = LayerNorm(embedding_dim, dtype=dtype, device=target)
        self.attention = CausalMultiHeadAttention(
            embedding_dim, num_heads, seed=seed, dtype=dtype, device=target,
        )
        self.norm2 = LayerNorm(embedding_dim, dtype=dtype, device=target)
        self.ffn = FeedForward(
            embedding_dim, hidden_dim, bias=True, approximate="none",
            seed=_derive_seed(seed, 1), dtype=dtype, device=target,
        )

    def forward(
        self, x: torch.Tensor, *, valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        _require_tensor(x, "x")
        b, t, d = x.shape
        if d != self.embedding_dim:
            raise ValueError("x last dimension must equal embedding_dim")
        _require_mask(valid_mask, (b, t), x.device, "valid_mask")
        x = _mask_positions(x, valid_mask)
        with _without_autocast(x.device):
            # المسار الأول: التطبيع يسبق الانتباه، والجمع خارج الانتباه.
            attention_out, _ = self.attention(self.norm1(x), valid_mask=valid_mask)
            x = x + attention_out
            _require_finite(x, "attention residual")
            x = _mask_positions(x, valid_mask)
            # المسار الثاني: شبكة موضعية، ثم جمع بالمسار المتبقي ذاته.
            x = x + self.ffn(self.norm2(x), valid_mask=valid_mask)
            _require_finite(x, "FFN residual")
            x = _mask_positions(x, valid_mask)
        return x


class ClassicalDecoderLM(nn.Module):
    """Transformer سببي من الرموز إلى درجات كل مفردة بلا Softmax نهائي.

    [B,T] -> [B,T,d] -> L كتل -> [B,T,V].
    الموضع المطلق هو الفهرس الفيزيائي 0..T-1، لا ترتيب الرموز بعد حذف PAD.
    يقبل القناع الصريح فقط إذا طابق input_ids != pad_id.
    """
    def __init__(
        self, config: ClassicalConfig, *, seed: int = 2026,
        dtype: torch.dtype = torch.float32,
        device: str | torch.device = "cpu",
    ) -> None:
        super().__init__()
        if not isinstance(config, ClassicalConfig):
            raise TypeError("config must be a ClassicalConfig")
        _check_seed(seed)
        target = _check_dtype_device(dtype, device)
        self.config = config
        v, d, t = config.vocab_size, config.embedding_dim, config.max_context

        self.token_embedding = TokenEmbedding(
            v, d, pad_id=config.pad_id, seed=seed, dtype=dtype, device=target,
        )
        self.position_weight = _normal_weight(
            (t, d), seed=_derive_seed(seed, 1), dtype=dtype, device=target,
        )
        # لكل كتلة معاملات خاصة وتيار مستقل للبذور، لا نسخ لنفس الطبقة.
        self.blocks = nn.ModuleList([
            DecoderBlock(
                d, config.num_heads, config.hidden_dim,
                seed=_derive_seed(seed, 3 + 2 * i), dtype=dtype, device=target,
            )
            for i in range(config.num_layers)
        ])
        self.final_norm = LayerNorm(d, dtype=dtype, device=target)
        # الرأس مستقل عن تضمين الرموز؛ W_LM:[V,d] بلا انحياز.
        self.lm_head_weight = _normal_weight(
            (v, d), seed=_derive_seed(seed, 2), dtype=dtype, device=target,
        )

    def forward(
        self, input_ids: torch.Tensor, *,
        valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if not isinstance(input_ids, torch.Tensor):
            raise TypeError("input_ids must be a torch.Tensor")
        if input_ids.dtype != torch.long:
            raise TypeError("input_ids must have dtype torch.long")
        if input_ids.layout != torch.strided or input_ids.device.type == "meta":
            raise ValueError("input_ids must be a materialized dense strided tensor")
        if input_ids.ndim != 2 or input_ids.numel() == 0:
            raise ValueError("input_ids must be nonempty with shape [B,T]")
        b, t = input_ids.shape
        if t > self.config.max_context:
            raise ValueError("sequence length exceeds max_context")
        if input_ids.device != self.token_embedding.weight.device:
            raise ValueError("input_ids and model must be on the same device")
        _require_mask(valid_mask, (b, t), input_ids.device, "valid_mask")
        inferred_mask = input_ids.ne(self.config.pad_id)
        if valid_mask is None:
            valid_mask = inferred_mask
        elif not torch.equal(valid_mask, inferred_mask):
            raise ValueError("valid_mask must equal input_ids != pad_id")

        with _without_autocast(input_ids.device):
            # القيم الفيزيائية 0..T-1. قطع جدول المواضع لا ينسخ المعامل.
            tokens = self.token_embedding(input_ids)  # [B,T,d]
            self._check_weight(
                self.position_weight, (self.config.max_context, self.config.embedding_dim),
                tokens, "position_weight",
            )
            x = tokens + self.position_weight[:t].unsqueeze(0)  # [B,T,d]
            _require_finite(x, "token + position embedding")
            x = _mask_positions(x, valid_mask)

            for block in self.blocks:
                x = block(x, valid_mask=valid_mask)
            x = _mask_positions(self.final_norm(x), valid_mask)
            self._check_weight(
                self.lm_head_weight, (self.config.vocab_size, self.config.embedding_dim),
                x, "lm_head_weight",
            )
            # الحساب الموسع لا يعني تدريبًا بالدقة المختلطة (موضوع لاحق).
            work_dtype = torch.float32 if x.dtype in _LOW_DTYPES else x.dtype
            logits = x.to(work_dtype) @ self.lm_head_weight.to(work_dtype).T
            _require_finite(logits, "LM head output")
            logits = logits.to(x.dtype)
            _require_finite(logits, "returned logits")
            return _mask_positions(logits, valid_mask)

    @staticmethod
    def _check_weight(
        weight: torch.Tensor, shape: tuple[int, int], x: torch.Tensor,
        name: str,
    ) -> None:
        if weight.layout != torch.strided or weight.shape != shape:
            raise ValueError(f"{name} must have dense shape {shape}")
        if weight.device != x.device:
            raise ValueError(f"{name} and input must be on the same device")
        if weight.dtype != x.dtype:
            raise TypeError(f"{name} and input must have the same dtype")
        _require_finite(weight, name)
