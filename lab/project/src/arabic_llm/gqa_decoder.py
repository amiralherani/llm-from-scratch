"""CH14: نموذج تراكمي RMSNorm + RoPE + GQA، مع إبقاء GELU."""
from __future__ import annotations

import torch

from .classical_decoder import ClassicalConfig, _derive_seed
from .rope_decoder import RoPEDecoderLM
from .gqa_attention import GQACausalAttention


class GQADecoderLM(RoPEDecoderLM):
    """يستبدل انتباه CH13 فقط؛ لا يغير رأس اللغة أو البيانات أو خسارة التدريب.

    لا ذاكرة KV، ولا استيراد صامت لأوزان CH13. مصفوفات K/V أصغر عند Hkv<Hq.
    """

    def __init__(
        self,
        config: ClassicalConfig,
        *,
        num_kv_heads: int = 2,
        base: float = 10000.0,
        seed: int = 2026,
        dtype: torch.dtype = torch.float32,
        device: str | torch.device = "cpu",
    ) -> None:
        if not isinstance(config, ClassicalConfig):
            raise TypeError("config must be a ClassicalConfig")
        if type(num_kv_heads) is not int or num_kv_heads <= 0:
            raise ValueError("num_kv_heads must be a positive integer")
        if config.num_heads % num_kv_heads != 0:
            raise ValueError("config.num_heads must be divisible by num_kv_heads")
        super().__init__(config, base=base, seed=seed, dtype=dtype, device=device)
        self.num_kv_heads = num_kv_heads
        for i, block in enumerate(self.blocks):
            block.attention = GQACausalAttention(
                config.embedding_dim, config.num_heads, num_kv_heads, config.max_context,
                base=base, seed=_derive_seed(seed, 3 + 2*i), dtype=dtype, device=device,
            )

    @property
    def expected_parameter_count(self) -> int:
        cfg = self.config
        kv_width = self.num_kv_heads * (cfg.embedding_dim // cfg.num_heads)
        removed = 2 * cfg.num_layers * cfg.embedding_dim * (cfg.embedding_dim-kv_width)
        return super().expected_parameter_count - removed
