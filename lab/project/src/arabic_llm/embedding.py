"""طبقة تضمين الرموز التعليمية من اختيار صفوف مصفوفة الأوزان."""

from __future__ import annotations

import math

import torch
from torch import nn


_ALLOWED_DTYPES = (torch.float16, torch.bfloat16, torch.float32, torch.float64)


class TokenEmbedding(nn.Module):
    """مصفوفة E قابلة للتعلم بشكل [V, d] دون استخدام nn.Embedding.

    اختيار الصفوف بفهارس IDs هو التنفيذ الفعلي. عند وجود PAD، يبدأ
    صفه عند الصفر ويُحجب في المخرج، فلا تسهم مواضع PAD في تدرج E.
    ليست هذه معايرة عامة لجميع المحسّنات أو تحديثات الوزن الخارجية.
    """

    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int,
        *,
        pad_id: int | None = None,
        seed: int = 2026,
        init_std: float = 0.02,
        dtype: torch.dtype = torch.float32,
        device: torch.device | str = "cpu",
    ) -> None:
        super().__init__()
        if type(vocab_size) is not int or vocab_size <= 0:
            raise ValueError("vocab_size must be a positive integer")
        if type(embedding_dim) is not int or embedding_dim <= 0:
            raise ValueError("embedding_dim must be a positive integer")
        if pad_id is not None and (type(pad_id) is not int or not 0 <= pad_id < vocab_size):
            raise ValueError("pad_id must be None or an integer in [0, vocab_size)")
        if type(seed) is not int or not 0 <= seed < 2**63:
            raise ValueError("seed must be an integer in [0, 2**63)")
        if type(init_std) not in (int, float) or not 0 < init_std:
            raise ValueError("init_std must be finite and positive")
        try:
            std = float(init_std)
        except OverflowError as exc:
            raise ValueError("init_std must be finite and positive") from exc
        if not math.isfinite(std):
            raise ValueError("init_std must be finite and positive")
        if dtype not in _ALLOWED_DTYPES:
            raise ValueError("dtype must be float16, bfloat16, float32 or float64")
        target = torch.device(device)
        if target.type == "meta":
            raise ValueError("meta device is not supported by this educational module")

        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.pad_id = pad_id

        # مولد محلي على CPU: لا نعدل حالة مولد العشوائية العام.
        rng = torch.Generator(device="cpu")
        rng.manual_seed(seed)
        work_dtype = torch.float64 if dtype == torch.float64 else torch.float32
        initial = torch.randn(
            (vocab_size, embedding_dim), generator=rng,
            dtype=work_dtype, device="cpu",
        ).mul_(std).to(dtype=dtype)
        if not torch.isfinite(initial).all().item():
            raise ValueError("initialization produced nonfinite weights")
        if pad_id is not None:
            initial[pad_id].zero_()
        # التسجيل مرة واحدة؛ كل صف جزء من مصفوفة المعاملات نفسها.
        self.weight = nn.Parameter(initial.to(device=target))

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        """[T] -> [T,d] أو [B,T] -> [B,T,d]؛ لا يغير IDs."""
        if not isinstance(ids, torch.Tensor):
            raise TypeError("ids must be a torch.Tensor")
        if ids.dtype != torch.long:
            raise TypeError("ids must have dtype torch.long")
        if ids.layout != torch.strided:
            raise ValueError("ids must be a dense strided tensor")
        if ids.ndim not in (1, 2) or ids.numel() == 0:
            raise ValueError("ids must be nonempty with shape [T] or [B,T]")
        if ids.device != self.weight.device:
            raise ValueError("ids and embedding weight must be on the same device")
        # لا نسمح بفهرسة Python السالبة؛ لا قص للمعرفات ولا تحويل خفي للنوع.
        if ids.min().item() < 0 or ids.max().item() >= self.vocab_size:
            raise ValueError("token ID out of range")

        result = self.weight[ids]
        if self.pad_id is not None:
            # يحجب الناتج، ويجعل تدرج مواضع PAD صفرًا حتى لو تغير صفها خارجيًا.
            result = result.masked_fill(ids.eq(self.pad_id).unsqueeze(-1), 0.0)
        return result

    @torch.no_grad()
    def zero_pad_row_(self) -> TokenEmbedding:
        """إسقاط صريح اختياري بعد تحديث خارجي أو تحميل وزن، دون تغيير هوية المعامل."""
        if self.pad_id is not None:
            self.weight[self.pad_id].zero_()
        return self


def masked_mean(embeddings: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
    """متوسط تعليمي [B,T,d]+[B,T] -> [B,d]؛ True تعني موضعًا صالحًا.

    المتوسط ليس تمثيلًا سياقيًا من Transformer. نرفض الصف الذي لا يحتوي
    أي توكن صالح، ونراكم FP16/BF16 في float32 ثم نعيد نوع المدخل.
    """
    if not isinstance(embeddings, torch.Tensor) or not isinstance(valid_mask, torch.Tensor):
        raise TypeError("embeddings and valid_mask must be torch tensors")
    if embeddings.layout != torch.strided or valid_mask.layout != torch.strided:
        raise ValueError("embeddings and valid_mask must be dense strided tensors")
    if embeddings.dtype not in _ALLOWED_DTYPES or valid_mask.dtype != torch.bool:
        raise TypeError("expected floating embeddings and bool valid_mask")
    if (
        embeddings.ndim != 3
        or valid_mask.ndim != 2
        or tuple(embeddings.shape[:2]) != tuple(valid_mask.shape)
        or embeddings.numel() == 0
    ):
        raise ValueError("expected nonempty shapes [B,T,d] and [B,T]")
    if embeddings.device != valid_mask.device or embeddings.device.type == "meta":
        raise ValueError("embeddings and valid_mask must share a non-meta device")

    counts = valid_mask.sum(dim=1)
    if (counts == 0).any().item():
        raise ValueError("each row must contain at least one valid token")
    # نستخدم masked_fill بدل الضرب في قناع (فـ NaN*0 لا يساوي صفرًا).
    values = embeddings.masked_fill(~valid_mask.unsqueeze(-1), 0.0)
    accumulation_dtype = torch.float64 if embeddings.dtype == torch.float64 else torch.float32
    sums = values.sum(dim=1, dtype=accumulation_dtype)
    return (sums / counts.to(dtype=accumulation_dtype).unsqueeze(-1)).to(embeddings.dtype)
