"""CH25: توليد إكمال المساعد وفق قالب CH24 الحقيقي دون تغيير EOS التاريخي."""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Sequence

import torch

from .chat_template import Message, encode_prompt
from .packed_decoder import PackedDecoderLM
from .packed_generation import StopReason, _validate_model_tokenizer, _next_token, _decode
from .tokenizer import ByteBPETokenizer


@dataclass(frozen=True, slots=True)
class ChatGenerationResult:
    """text لبايتات الإجابة الجديدة، دون رؤوس أو تاريخ أو EOS نهائي.

    generated_ids لا تُعدّل حتى إن تعذّر عرضها بترميز UTF-8 الصارم.
    """
    prompt_ids: tuple[int, ...]
    generated_ids: tuple[int, ...]
    ids: tuple[int, ...]
    text: str
    utf8_valid: bool
    stop_reason: StopReason


@torch.inference_mode()
def generate_chat(model: PackedDecoderLM, tokenizer: ByteBPETokenizer,
                  messages: Sequence[Message], *, max_new_tokens: int = 32,
                  temperature: float = 0.0, top_k: int | None = None,
                  seed: int = 2026, tokenizer_path: str | Path | None = None) -> ChatGenerationResult:
    """امتداد generate_packed عبر رأس مساعد مفتوح من encode_prompt.

    مدخل النموذج [1,T] بمقطع واحد؛ المواضع [1,T] من 0 إلى T-1؛
    نختار من logits[0,-1,:] ذات الشكل [V]. لا تقسيم التاريخ عند EOS.
    تفضيل أسباب التوقف: EOS الذي خرج للتو، ثم حد السياق، ثم حد الميزانية.
    """
    dtype = _validate_model_tokenizer(model, tokenizer, tokenizer_path)
    if model.config.binding_mode != "frozen":
        raise ValueError("chat generation requires a frozen tokenizer")
    if type(max_new_tokens) is not int or max_new_tokens < 0:
        raise ValueError("max_new_tokens must be a nonnegative integer")
    if type(seed) is not int or not 0 <= seed < 2**63:
        raise ValueError("seed must be an integer in [0,2**63)")
    if type(temperature) not in (float, int):
        raise TypeError("temperature must be numeric")
    try:
        temperature = float(temperature)
    except OverflowError as exc:
        raise ValueError("temperature must be finite and nonnegative") from exc
    if not math.isfinite(temperature) or temperature < 0:
        raise ValueError("temperature must be finite and nonnegative")
    v = model.config.vocab_size
    if top_k is not None and (type(top_k) is not int or not 1 <= top_k <= v - 2):
        raise ValueError("top_k must be within [1,V-2]")

    context = model.config.context_length
    prompt_ids = encode_prompt(tokenizer, messages, max_tokens=context).ids
    ids = list(prompt_ids)
    bos, pad, eos = tokenizer.BOS_ID, tokenizer.PAD_ID, tokenizer.EOS_ID
    if (not ids or ids[0] != bos
            or any(type(i) is not int or not 0 <= i < v or i in (bos, pad) for i in ids[1:])):
        raise ValueError("encoded chat violates token contract")
    rng = torch.Generator(device="cpu").manual_seed(seed)
    flags = [(module, module.training) for module in model.modules()]
    try:
        model.eval()
        for _ in range(min(max_new_tokens, context - len(ids))):
            x = torch.tensor([ids], dtype=torch.long)
            segments = torch.zeros_like(x)
            positions = torch.arange(x.shape[1], dtype=torch.long).unsqueeze(0)
            valid = torch.ones_like(x, dtype=torch.bool)
            logits = model(x, segment_ids=segments, position_ids=positions, valid_mask=valid)
            if (not isinstance(logits, torch.Tensor)
                    or logits.shape != (1, len(ids), v)
                    or logits.dtype != dtype or logits.device.type != "cpu"
                    or logits.layout != torch.strided):
                raise ValueError("generation logits must match CPU [1,T,V] and model dtype")
            # لا نعتبر EOS الموجود في التاريخ سببًا للتوقف.
            token = _next_token(logits[0, -1], temperature=temperature, top_k=top_k,
                                generator=rng, pad_id=pad, bos_id=bos)
            ids.append(token)
            if token == eos:
                break
    finally:
        for module, training in flags:
            module.training = training

    generated = tuple(ids[len(prompt_ids):])
    if generated and generated[-1] == eos:
        reason: StopReason = "eos"
    elif len(ids) == context:
        reason = "context_limit"
    else:
        reason = "max_new_tokens"
    text, utf8_valid = _decode(tokenizer, generated)
    return ChatGenerationResult(prompt_ids, generated, tuple(ids), text, utf8_valid, reason)
