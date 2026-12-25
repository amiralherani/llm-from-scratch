"""CH24 — جسر المحادثات إلى موترات التنبؤ بالرمز التالي، دون حساب خسارة SFT."""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from enum import IntEnum

import torch

from .chat_template import ChatSpan, EncodedChat, decode_chat, encode_chat
from .tensor_batch import IGNORE_INDEX, load_frozen_tokenizer
from .tokenizer import ByteBPETokenizer

PAD = ByteBPETokenizer.PAD_ID
BOS = ByteBPETokenizer.BOS_ID
EOS = ByteBPETokenizer.EOS_ID
PAD_METADATA = -1


class TargetRole(IntEnum):
    PAD = PAD_METADATA
    SYSTEM = 0
    USER = 1
    ASSISTANT = 2


class TargetKind(IntEnum):
    PAD = PAD_METADATA
    HEADER = 0
    CONTENT = 1
    EOT = 2


@dataclass(frozen=True)
class ChatBatch:
    """X/Y مزاحتان رمزًا واحدًا؛ الأهداف الصالحة غير مقنّعة بعد.

    target_role_ids وtarget_kind_ids يصفان Y لا X.
    assistant_candidate_mask يعرّف مرشحي CH25 (محتوى assistant وEOT) فقط؛
    لا يطبّق خسارة أو يبدّل target_ids. كل صف محادثة مستقلة بلا packing.
    """

    input_ids: torch.Tensor
    target_ids: torch.Tensor
    valid_mask: torch.Tensor
    target_role_ids: torch.Tensor
    target_kind_ids: torch.Tensor
    assistant_candidate_mask: torch.Tensor
    segment_ids: torch.Tensor
    position_ids: torch.Tensor
    lengths: torch.Tensor
    vocab_size: int
    max_context: int
    encodings: tuple[EncodedChat, ...]
    tokenizer: ByteBPETokenizer
    tokenizer_merges: tuple[tuple[int, int], ...]

    @property
    def target_count(self) -> int:
        return int(self.valid_mask.sum().item())

    @property
    def assistant_candidate_count(self) -> int:
        return int(self.assistant_candidate_mask.sum().item())

    def to(self, device: str | torch.device) -> ChatBatch:
        """نقل مع الاحتفاظ بعقد المحادثة الأصلي وإعادة فحصه."""
        validate_chat_batch(self)
        values = [getattr(self, name).to(device=device) for name, _ in _TENSOR_FIELDS]
        result = ChatBatch(*values, self.vocab_size, self.max_context, self.encodings,
                           self.tokenizer, self.tokenizer_merges)
        validate_chat_batch(result)
        return result


_TENSOR_FIELDS = (
    ("input_ids", torch.long),
    ("target_ids", torch.long),
    ("valid_mask", torch.bool),
    ("target_role_ids", torch.long),
    ("target_kind_ids", torch.long),
    ("assistant_candidate_mask", torch.bool),
    ("segment_ids", torch.long),
    ("position_ids", torch.long),
    ("lengths", torch.long),
)


def _check_context(max_context: int) -> None:
    # حد محافظ على السلسلة الكاملة بما فيها BOS وEOT الأخير.
    if type(max_context) is not int or max_context < 2:
        raise ValueError("max_context must be an integer >= 2")


def _check_vocab_size(vocab_size: int) -> None:
    if type(vocab_size) is not int or not (
        ByteBPETokenizer.BASE_VOCAB_SIZE <= vocab_size <= torch.iinfo(torch.long).max
    ):
        raise ValueError("invalid vocab_size")


_ROLE_IDS = {
    "system": int(TargetRole.SYSTEM),
    "user": int(TargetRole.USER),
    "assistant": int(TargetRole.ASSISTANT),
}
_KIND_IDS = {
    "header": int(TargetKind.HEADER),
    "content": int(TargetKind.CONTENT),
    "eos": int(TargetKind.EOT),
}


def _target_fields(encoded: EncodedChat, *, tokenizer: ByteBPETokenizer,
                   max_context: int) -> tuple[list[int], list[int]]:
    """استرجع الملكية من قالب canonical بعد فحص السجل المرسل."""
    if type(encoded) is not EncodedChat:
        raise TypeError("expected EncodedChat provenance")
    if type(encoded.mode) is not str or encoded.mode != "complete":
        raise ValueError("only complete conversations are valid training candidates")
    if type(encoded.ids) is not tuple or not 2 <= len(encoded.ids) <= max_context:
        raise ValueError("complete sequence outside max_context; no truncation")
    if type(encoded.spans) is not tuple or not encoded.spans:
        raise ValueError("encoded spans must be a nonempty immutable tuple")
    # مساواة dataclass وحدها لا ترفض bool الذي يساوي 0 أو 1.
    for span in encoded.spans:
        if (type(span) is not ChatSpan or type(span.start) is not int
                or type(span.end) is not int or type(span.kind) is not str
                or (span.role is not None and type(span.role) is not str)
                or (span.message_index is not None and type(span.message_index) is not int)):
            raise ValueError("noncanonical span field types")
    # القالب نفسه يتحقق من الرؤوس، وUTF-8، وEOS الحقيقي، وBOS وPAD،
    # والتناوب، ثم نعيد الترميز لمقارنة الملكية والحدود كذلك.
    messages = decode_chat(tokenizer, encoded.ids, max_tokens=max_context)
    canonical = encode_chat(tokenizer, messages, max_tokens=max_context)
    if canonical != encoded:
        raise ValueError("encoding provenance differs from canonical chat template")
    roles = [_ROLE_IDS[r] for r in canonical.token_roles[1:]]
    kinds = [_KIND_IDS[k] for k in canonical.token_kinds[1:]]
    if len(roles) != len(encoded.ids) - 1 or len(kinds) != len(roles):
        raise RuntimeError("canonical token ownership inconsistent")
    return roles, kinds


def _derive(encodings: tuple[EncodedChat, ...], *, vocab_size: int,
            max_context: int, tokenizer: ByteBPETokenizer) -> dict[str, list]:
    _check_vocab_size(vocab_size)
    _check_context(max_context)
    if not isinstance(tokenizer, ByteBPETokenizer) or tokenizer.vocab_size != vocab_size:
        raise ValueError("tokenizer and batch vocabulary must match")
    if type(encodings) is not tuple or not encodings:
        raise ValueError("batch requires a nonempty immutable tuple of encodings")
    metadata = [_target_fields(x, tokenizer=tokenizer, max_context=max_context)
                for x in encodings]
    lengths = [len(x.ids) - 1 for x in encodings]
    t = max(lengths)
    reference: dict[str, list] = {name: [] for name, _ in _TENSOR_FIELDS}
    reference["lengths"] = lengths
    for encoded, (role_ids, kind_ids), length in zip(encodings, metadata, lengths):
        n_pad = t - length
        candidate = [
            role == TargetRole.ASSISTANT and kind in (TargetKind.CONTENT, TargetKind.EOT)
            for role, kind in zip(role_ids, kind_ids)
        ]
        # موضع i يتنبأ بالرمز ids[i+1]؛ الملكية تنسب إلى هذا الهدف.
        reference["input_ids"].append(list(encoded.ids[:-1]) + [PAD] * n_pad)
        reference["target_ids"].append(list(encoded.ids[1:]) + [IGNORE_INDEX] * n_pad)
        reference["valid_mask"].append([True] * length + [False] * n_pad)
        reference["target_role_ids"].append(role_ids + [PAD_METADATA] * n_pad)
        reference["target_kind_ids"].append(kind_ids + [PAD_METADATA] * n_pad)
        reference["assistant_candidate_mask"].append(candidate + [False] * n_pad)
        # صف واحد لكل محادثة؛ لا نصفر الموضع عند EOT الوسيط.
        reference["segment_ids"].append([0] * length + [PAD_METADATA] * n_pad)
        reference["position_ids"].append(list(range(length)) + [PAD_METADATA] * n_pad)
    return reference


def collate_chat_encodings(encodings: Iterable[EncodedChat], *, vocab_size: int,
                           max_context: int, device: str | torch.device = "cpu",
                           tokenizer: ByteBPETokenizer | None = None) -> ChatBatch:
    """إزاحة وحشو يميني بلا اقتطاع؛ يعاد فحص canonical لكل صف.

    إذا لم يمرَّر tokenizer نستعمل مرمّز CH02 المجمد وتحقق بصمته.
    max_context يشمل BOS وEOS الأخير قبل الإزاحة (حد محافظ).
    """
    if isinstance(encodings, (str, bytes, bytearray)):
        raise TypeError("encodings must contain complete EncodedChat records")
    if tokenizer is None:
        tokenizer = load_frozen_tokenizer()
    rows = tuple(encodings)
    reference = _derive(rows, vocab_size=vocab_size, max_context=max_context, tokenizer=tokenizer)
    values = [torch.tensor(reference[name], dtype=dtype, device=device)
              for name, dtype in _TENSOR_FIELDS]
    result = ChatBatch(*values, vocab_size, max_context, rows, tokenizer, tokenizer.merges)
    validate_chat_batch(result)
    return result


def validate_chat_batch(batch: ChatBatch, *, max_context: int | None = None) -> None:
    """أعد اشتقاق كل موتر من السجلات الأصلية بعد تحقق القالب."""
    if not isinstance(batch, ChatBatch):
        raise TypeError("expected ChatBatch")
    _check_context(batch.max_context)
    if max_context is not None:
        _check_context(max_context)
    if (not isinstance(batch.tokenizer, ByteBPETokenizer)
            or type(batch.tokenizer_merges) is not tuple
            or batch.tokenizer.merges != batch.tokenizer_merges):
        raise ValueError("tokenizer changed after collation")
    cap = batch.max_context if max_context is None else min(max_context, batch.max_context)
    reference = _derive(batch.encodings, vocab_size=batch.vocab_size,
                        max_context=cap, tokenizer=batch.tokenizer)
    if not isinstance(batch.input_ids, torch.Tensor):
        raise TypeError("input_ids must be tensor")
    device = batch.input_ids.device
    for name, dtype in _TENSOR_FIELDS:
        z = getattr(batch, name)
        if not isinstance(z, torch.Tensor):
            raise TypeError(f"{name} must be tensor")
        if z.dtype != dtype:
            raise TypeError(f"{name} dtype mismatch")
        if z.device != device or z.device.type == "meta" or z.layout != torch.strided:
            raise ValueError("all batch tensors must be materialized dense tensors on the same device")
        expected = torch.tensor(reference[name], dtype=dtype, device=device)
        if z.shape != expected.shape or not torch.equal(z, expected):
            raise ValueError(f"{name} contradicts complete-chat provenance")


def chat_forward(model, batch: ChatBatch) -> torch.Tensor:
    """Forward فقط: جسر إلى PackedDecoderLM دون خسارة أو تحديث وزن."""
    from hashlib import sha256
    import json
    from .packed_decoder import PackedDecoderLM

    if not isinstance(model, PackedDecoderLM):
        raise TypeError("expected PackedDecoderLM")
    validate_chat_batch(batch, max_context=model.config.context_length)
    if batch.vocab_size != model.config.vocab_size:
        raise ValueError("chat vocabulary size does not match model")
    if model.config.binding_mode == "frozen":
        tok = batch.tokenizer
        payload = {
            "format": tok.FORMAT, "version": tok.VERSION,
            "special_tokens": {"pad": tok.PAD_ID, "bos": tok.BOS_ID, "eos": tok.EOS_ID},
            "vocab_size": tok.vocab_size, "merges": tok.merges,
        }
        canonical = (json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8")
        if sha256(canonical).hexdigest() != model.config.tokenizer_sha256:
            raise ValueError("frozen model/tokenizer SHA-256 mismatch")
    # forward_batch في CH18 يتطلب EOS وحيدًا عند نهاية الوثيقة؛
    # نمرر Layout مستقلاً لكل محادثة ويحفظ EOS بين الأدوار.
    return model(batch.input_ids, segment_ids=batch.segment_ids,
                 position_ids=batch.position_ids, valid_mask=batch.valid_mask)
