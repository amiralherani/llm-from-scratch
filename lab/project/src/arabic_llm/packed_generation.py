"""CH22: مسار توليد مرجعي للنموذج المحزوم؛ بلا KV Cache أو نافذة منزلقة."""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal

import torch

from .packed_decoder import PackedDecoderLM
from .tokenizer import ByteBPETokenizer


StopReason = Literal["eos", "context_limit", "max_new_tokens"]


@dataclass(frozen=True, slots=True)
class GenerationResult:
    """نحتفظ بالمعرّفات الأصلية حتى إن أخفق عرض البايتات كنص UTF-8.

    text للإكمال وحده، وfull_text للموجّه والإكمال. يحتوي ids على BOS
    الابتدائي وEOS النهائي إن اختير؛ لا يظهر أيّ منهما في النص المفكوك.
    """
    prompt_ids: tuple[int, ...]
    generated_ids: tuple[int, ...]
    ids: tuple[int, ...]
    text: str
    full_text: str
    utf8_valid: bool
    full_utf8_valid: bool
    stop_reason: StopReason


def _validate_model_tokenizer(
    model: PackedDecoderLM, tokenizer: ByteBPETokenizer,
    tokenizer_path: str | Path | None,
) -> torch.dtype:
    if not isinstance(model, PackedDecoderLM):
        raise TypeError("expected a PackedDecoderLM")
    if not isinstance(tokenizer, ByteBPETokenizer):
        raise TypeError("expected a ByteBPETokenizer")
    cfg = model.config
    if tokenizer.vocab_size != cfg.vocab_size:
        raise ValueError("tokenizer vocabulary does not match model")
    if ((tokenizer.PAD_ID, tokenizer.BOS_ID, tokenizer.EOS_ID) != (256, 257, 258)
            or tokenizer.PAD_ID != model.pad_id):
        raise ValueError("special token IDs do not match model contract")

    if cfg.binding_mode == "frozen":
        # الهاش رابط للملف لا لعدد مفرداته فقط. إذا لم يُعط المسار،
        # نختبر التسلسل القياسي الذي يكتبه save نفسه في ملف موقت.
        if tokenizer_path is None:
            with TemporaryDirectory(prefix="arabic_llm_generation_") as temp:
                snapshot = Path(temp) / "tokenizer.json"
                tokenizer.save(snapshot)
                bound = cfg.validate_tokenizer(snapshot)
        else:
            bound = cfg.validate_tokenizer(tokenizer_path)
        if bound.merges != tokenizer.merges:
            raise ValueError("tokenizer mapping differs from the bound artifact")
    elif tokenizer_path is not None:
        raise ValueError("design_only model cannot verify a tokenizer artifact")

    # المسار المرجعي الحالي CPU فقط. لا ننقل الأوزان ولا نغيّر دقتها.
    dtype = model.token_embedding.weight.dtype
    if dtype not in (torch.float32, torch.float64, torch.float16, torch.bfloat16):
        raise ValueError("unsupported parameter dtype in generation")
    for name, weight in model.named_parameters():
        if (weight.device.type != "cpu" or weight.dtype != dtype
                or weight.layout != torch.strided):
            raise ValueError(f"generation requires homogeneous dense CPU parameters: {name}")
    return dtype


def _decode(tokenizer: ByteBPETokenizer, ids: tuple[int, ...]) -> tuple[str, bool]:
    try:
        return tokenizer.decode(ids), True
    except UnicodeDecodeError:
        # لا نحذف بايتًا غير صالح بصمت. تبقى معرّفاته متاحة في النتيجة.
        return tokenizer.decode(ids, errors="replace"), False


def _next_token(
    logits: torch.Tensor, *, temperature: float, top_k: int | None,
    generator: torch.Generator, pad_id: int, bos_id: int,
) -> int:
    row = logits.to(torch.float64).clone()
    if not torch.isfinite(row).all().item():
        raise ValueError("generation logits must be finite")
    row[[pad_id, bos_id]] = -torch.inf

    if temperature == 0.0:
        # argmax يعيد أول موضع للأكبر؛ إذن يكسر التعادل بأصغر ID.
        return int(row.argmax().item())
    if top_k is not None:
        # فرز مستقر للاحتفاظ بأصغر المعرّفات عند التعادل على حد k.
        ranked = torch.argsort(row, descending=True, stable=True)
        row[ranked[top_k:]] = -torch.inf
    # طرح القيمة العظمى أولاً يمنع overflow الموجب حتى مع حرارة صغيرة.
    probs = torch.softmax((row - row.max()) / temperature, dim=-1)
    if not torch.isfinite(probs).all().item() or probs.sum().item() <= 0:
        raise ValueError("invalid generation probabilities")
    return int(torch.multinomial(probs, 1, generator=generator).item())


@torch.inference_mode()
def generate_packed(
    model: PackedDecoderLM, tokenizer: ByteBPETokenizer, prompt: str, *,
    max_new_tokens: int = 32, temperature: float = 0.0,
    top_k: int | None = None, seed: int = 2026,
    tokenizer_path: str | Path | None = None,
) -> GenerationResult:
    """توليد أحادي التسلسل بالنموذج نفسه المستخدم للفقد والتدريب المحزوم.

    إدخال واحد في المقطع 0: input_ids:[1,T]، segment_ids:[1,T] كلها
    أصفار، position_ids:[1,T] من صفر إلى T-1، valid_mask كلها True.
    نختار من آخر صف من logits:[1,T,V]. يعاد الحساب الكامل في كل دورة.
    temperature=0 يختار greedy (لا يتأثر بـ top_k)؛ الحرارة الموجبة
    تعني sampling محلي البذرة. الحتمية مرجعية لنفس بيئة التنفيذ.
    لا نسمح بإخراج PAD أو BOS. EOS يوقف التوليد (حتى لو كان آخر مكان).
    ترتيب أسباب التوقف: eos ثم context_limit ثم max_new_tokens.
    لا نقبل موجّهًا يتجاوز السياق ولا نحذف أي بادئة إذا نفد السياق.
    يخدم design_only اختبارات الحجم فقط؛ frozen يتحقق من رابط الملف أيضًا.
    """
    dtype = _validate_model_tokenizer(model, tokenizer, tokenizer_path)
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

    # لا EOS للموجه؛ نريد التنبؤ بالرمز التالي مباشرةً. الموجّه الفارغ = BOS.
    prompt_ids = tuple(tokenizer.encode(prompt, add_bos=True))
    context = model.config.context_length
    if len(prompt_ids) > context:
        raise ValueError("prompt with BOS exceeds context_length")
    bos, pad, eos = tokenizer.BOS_ID, tokenizer.PAD_ID, tokenizer.EOS_ID
    if (not prompt_ids or prompt_ids[0] != bos
            or any(type(i) is not int or not 0 <= i < v or i in (bos, pad, eos)
                   for i in prompt_ids[1:])):
        raise ValueError("encoded prompt violates token contract")
    ids = list(prompt_ids)
    rng = torch.Generator(device="cpu").manual_seed(seed)

    # حفظ وضع كل وحدة على حدة؛ model.train(old_flag) يمحو أوضاع الأبناء المختلفة.
    flags = [(module, module.training) for module in model.modules()]
    try:
        model.eval()
        limit = min(max_new_tokens, context - len(ids))
        for _ in range(limit):
            x = torch.tensor([ids], dtype=torch.long)
            segments = torch.zeros_like(x)
            positions = torch.arange(x.shape[1], dtype=torch.long).unsqueeze(0)
            valid = torch.ones_like(x, dtype=torch.bool)
            logits = model(x, segment_ids=segments, position_ids=positions,
                           valid_mask=valid)
            if (not isinstance(logits, torch.Tensor)
                    or logits.shape != (1, len(ids), v)
                    or logits.dtype != dtype or logits.device.type != "cpu"
                    or logits.layout != torch.strided):
                raise ValueError("generation logits must match CPU [1,T,V] and model dtype")
            token = _next_token(logits[0, -1], temperature=temperature, top_k=top_k,
                                generator=rng, pad_id=pad, bos_id=bos)
            ids.append(token)
            if token == eos:
                break
    finally:
        for module, training in flags:
            module.training = training

    generated = tuple(ids[len(prompt_ids):])
    full = tuple(ids)
    if generated and generated[-1] == eos:
        reason: StopReason = "eos"
    elif len(ids) == context:
        reason = "context_limit"
    else:
        reason = "max_new_tokens"
    text, valid_utf8 = _decode(tokenizer, generated)
    full_text, full_valid_utf8 = _decode(tokenizer, full)
    return GenerationResult(prompt_ids, generated, full, text, full_text,
                            valid_utf8, full_valid_utf8, reason)
