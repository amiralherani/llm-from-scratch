"""CH12: نموذج مقارنة حصرية للتطبيع؛ ليس النموذج الحديث النهائي."""
from __future__ import annotations

import torch

from .classical_decoder import ClassicalConfig, ClassicalDecoderLM
from .rmsnorm import RMSNorm


class RMSNormAblation(ClassicalDecoderLM):
    """يغير كل مواضع LayerNorm إلى RMSNorm ويترك تهيئة بقية المعاملات كما هي.

    نفس إعداد ClassicalConfig ونفس البذور ونفس eps=1e-5؛ المواضع المطلقة
    والانتباه السببي وGELU والانحيازات الأخرى والرأس المستقل كلها كما كانت.
    لا يُحفظ بهذا النموذج checkpoint الفصل الحادي عشر: صيغة الأوزان
    القديمة وعقدها خاصان بـ LayerNorm، وأسماء المعاملات هنا تختلف.
    """

    def __init__(
        self, config: ClassicalConfig, *, seed: int = 2026,
        dtype: torch.dtype = torch.float32,
        device: str | torch.device = "cpu",
    ) -> None:
        super().__init__(config, seed=seed, dtype=dtype, device=device)
        d = config.embedding_dim
        for block in self.blocks:
            block.norm1 = RMSNorm(d, eps=1e-5, dtype=dtype, device=device)
            block.norm2 = RMSNorm(d, eps=1e-5, dtype=dtype, device=device)
        self.final_norm = RMSNorm(d, eps=1e-5, dtype=dtype, device=device)

    @property
    def expected_parameter_count(self) -> int:
        """ميزانية هذا النموذج، لا الميزانية الكلاسيكية التي يخزنها config."""
        cfg = self.config
        return cfg.expected_parameter_count - (2 * cfg.num_layers + 1) * cfg.embedding_dim
