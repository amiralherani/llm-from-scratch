"""CH35 — حلقة محلية محدودة؛ سلطة التنفيذ للمضيف لا للنص المُولَّد.

لا نضيف دورًا أو رمزًا جديدًا إلى CH24. نتيجة الأداة تظهر في رسالة user
ينشئها المضيف، مع أصل مستقل في السجل لا يمكن تزويره بكتابة JSON.
المولد callback من المضيف؛ لا يتيح التصميم إيقافه إذا علق أو عزله بنظام التشغيل.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from typing import Callable

from .chat_template import Message, encode_prompt
from .tokenizer import ByteBPETokenizer
from .tool_runtime import Call, Final, ProtocolError, ToolPolicy, execute_call, parse_envelope, tool_result_json

MAX_INPUT_BYTES = 4096
_MAX_CONTEXT = 16384
_MAX_TURNS = 32
_MAX_NEW_PER_TURN = 1024
_MAX_TOTAL_NEW = 8192
_SEED_MODULUS = 2**63


def _bounded_integer(value: object, minimum: int, maximum: int, name: str) -> None:
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValueError(f"{name} must be an integer in [{minimum},{maximum}]")


@dataclass(frozen=True, slots=True)
class AgentLimits:
    context_length: int
    max_turns: int
    max_tool_calls: int
    max_new_tokens_per_turn: int
    max_total_new_tokens: int

    def __post_init__(self) -> None:
        _bounded_integer(self.context_length, 1, _MAX_CONTEXT, "context_length")
        _bounded_integer(self.max_turns, 1, _MAX_TURNS, "max_turns")
        _bounded_integer(self.max_tool_calls, 0, _MAX_TURNS, "max_tool_calls")
        _bounded_integer(self.max_new_tokens_per_turn, 1, _MAX_NEW_PER_TURN,
                         "max_new_tokens_per_turn")
        _bounded_integer(self.max_total_new_tokens, 1, _MAX_TOTAL_NEW,
                         "max_total_new_tokens")


@dataclass(frozen=True, slots=True)
class GenerationTurn:
    """وصلة من المحرك؛ generated_ids تشمل EOS، ويعاد فكها للتحقق من النص."""
    prompt_ids: tuple[int, ...]
    generated_ids: tuple[int, ...]
    text: str
    utf8_valid: bool
    stop_reason: str
    forward_calls: int = 0
    forward_token_positions: int = 0
    peak_cache_bytes: int = 0

    @classmethod
    def from_result(cls, result: object) -> GenerationTurn:
        """استعمل نتيجة CachedInferenceEngine من CH31 دون استيراد Torch هنا."""
        if result.ids != result.prompt_ids + result.generated_ids:
            raise ValueError("engine result does not preserve prompt + completion")
        return cls(result.prompt_ids, result.generated_ids, result.text,
                   result.utf8_valid, result.stop_reason, result.forward_calls,
                   result.forward_token_positions, result.peak_cache_bytes)


Generate = Callable[[tuple[int, ...], int, int], GenerationTurn]


@dataclass(frozen=True, slots=True)
class MessageRecord:
    """trusted_origin يحدد منشأ الرسالة، لا سلطة تعليماتها على السياسة."""
    origin: str
    role: str
    content: str
    turn_index: int

    @property
    def trusted_origin(self) -> bool:
        return self.origin in ("host_system", "host_tool")

    def to_dict(self) -> dict:
        return dict(asdict(self), trusted_origin=self.trusted_origin)


@dataclass(frozen=True, slots=True)
class TurnRecord:
    turn_index: int
    seed: int
    prompt_ids: tuple[int, ...]
    max_new_tokens: int
    generated_ids: tuple[int, ...] | None = None
    text: str | None = None
    utf8_valid: bool | None = None
    generation_stop_reason: str | None = None
    forward_calls: int | None = None
    forward_token_positions: int | None = None
    peak_cache_bytes: int | None = None
    observed_tokens: int | None = None
    charged_tokens: int = 0
    action_type: str | None = None
    tool: str | None = None
    outcome: str = "pending"
    tool_result: str | None = None

    def to_dict(self) -> dict:
        data = asdict(self)
        data["prompt_ids"] = list(self.prompt_ids)
        if self.generated_ids is not None:
            data["generated_ids"] = list(self.generated_ids)
        return data


@dataclass(frozen=True, slots=True)
class AgentResult:
    status: str
    stop_reason: str
    answer: str | None
    turns: tuple[TurnRecord, ...]
    events: tuple[MessageRecord, ...]
    tool_calls: int
    generated_tokens: int
    charged_tokens: int
    prompt_tokens: int
    forward_calls: int
    forward_token_positions: int
    peak_cache_bytes: int
    unknown_work_turns: int

    def to_dict(self) -> dict:
        data = asdict(self)
        data["turns"] = [t.to_dict() for t in self.turns]
        data["events"] = [m.to_dict() for m in self.events]
        return data


def _validate_initial_text(text: object, name: str) -> None:
    if type(text) is not str or not text or len(text.encode("utf-8")) > MAX_INPUT_BYTES:
        raise ValueError(f"{name} must be nonempty UTF-8, at most {MAX_INPUT_BYTES} bytes")


def _safe_text(text: object) -> str | None:
    if type(text) is not str:
        return None
    try:
        return text if len(text.encode("utf-8")) <= 65536 else None
    except UnicodeEncodeError:
        return None


def _nonnegative_integer_or_none(value: object) -> int | None:
    return value if type(value) is int and value >= 0 else None


def _capture(turn: TurnRecord, got: GenerationTurn) -> TurnRecord:
    """حفظ العمل المرصود حتى لو انتهى التحقق إلى الرفض."""
    gen = got.generated_ids
    n = len(gen) if type(gen) is tuple else None
    ids = (gen if n is not None and n <= _MAX_TOTAL_NEW and
           all(type(i) is int for i in gen) else None)
    # عند غياب عداد موثوق نحجز كامل ما أُذن به بدل ادعاء صفر عمل.
    return replace(
        turn,
        generated_ids=ids,
        text=_safe_text(got.text),
        utf8_valid=got.utf8_valid if type(got.utf8_valid) is bool else None,
        generation_stop_reason=_safe_text(got.stop_reason),
        forward_calls=_nonnegative_integer_or_none(got.forward_calls),
        forward_token_positions=_nonnegative_integer_or_none(got.forward_token_positions),
        peak_cache_bytes=_nonnegative_integer_or_none(got.peak_cache_bytes),
        observed_tokens=n,
        charged_tokens=n if n is not None else turn.max_new_tokens,
    )


def _validate_generation(turn: TurnRecord, got: GenerationTurn,
                         tokenizer: ByteBPETokenizer) -> str | None:
    """None = خروج كامل صالح للـparser، وإلا رمز توقف ثابت دون تنفيذ."""
    ids = turn.generated_ids
    if (
        type(got.prompt_ids) is not tuple or got.prompt_ids != turn.prompt_ids
        or any(type(i) is not int for i in got.prompt_ids)
        or ids is None or not 1 <= len(ids) <= turn.max_new_tokens
        or any(not 0 <= t < tokenizer.vocab_size
               or t in (tokenizer.PAD_ID, tokenizer.BOS_ID) for t in ids)
        or tokenizer.EOS_ID in ids[:-1]
        or turn.text is None or turn.utf8_valid is None
        or turn.forward_calls is None or turn.forward_token_positions is None
        or turn.peak_cache_bytes is None
    ):
        return "invalid_generation"
    # العداد صفري في fixture فقط؛ المحرك الحقيقي يعيد عدادات المرور والمواضع.
    finished = ids[-1] == tokenizer.EOS_ID
    if finished:
        if got.stop_reason != "eos":
            return "invalid_generation"
        payload = ids[:-1]
    else:
        if got.stop_reason not in ("max_new_tokens", "context_limit") or len(ids) != turn.max_new_tokens:
            return "invalid_generation"
        payload = ids
    try:
        decoded = tokenizer.decode(payload, skip_special_tokens=False, errors="strict")
    except UnicodeDecodeError:
        return "invalid_utf8"
    if not got.utf8_valid or decoded != got.text:
        return "invalid_generation"
    if not finished:
        # حتى كائن JSON كامل نحويًا لا ينفذ عند توقف حد الميزانية.
        return "missing_eos"
    return None


def run_agent(
    tokenizer: ByteBPETokenizer,
    user_text: str,
    *,
    generate: Generate,
    policy: ToolPolicy,
    limits: AgentLimits,
    system_text: str | None = None,
    seed: int = 202635,
) -> AgentResult:
    """حلقة تسلسلية قصيرة: توليد -> تحقق -> أداة -> نتيجة -> توليد.

    لا تعديل أوزان ولا إعادة محاولة ولا إصلاح JSON، ولا أخذ صلاحية من
    النص. يجب أن يطابق context_length حد المحرك الحقيقي عند ربطه به.
    تستهلك الرموز الجديدة كلها، بما فيها EOS، من الحصة الكلية. إذا لم
    يتسع السياق لحصة الدور min(الباقي، حد الدور)، نتوقف قبل المولد.
    """
    if not isinstance(tokenizer, ByteBPETokenizer):
        raise TypeError("tokenizer must be ByteBPETokenizer")
    if not callable(generate):
        raise TypeError("generate must be a host callback")
    if type(policy) is not ToolPolicy or type(limits) is not AgentLimits:
        raise TypeError("policy and limits must be host-created typed objects")
    _bounded_integer(seed, 0, _SEED_MODULUS-1, "seed")
    _validate_initial_text(user_text, "user_text")
    if system_text is not None:
        _validate_initial_text(system_text, "system_text")

    history: list[Message] = []
    events: list[MessageRecord] = []
    turns: list[TurnRecord] = []
    calls = 0

    def append(origin: str, role: str, content: str, turn_index: int) -> None:
        history.append(Message(role, content))
        events.append(MessageRecord(origin, role, content, turn_index))

    def finish(reason: str, answer: str | None = None) -> AgentResult:
        # مجموع العمل المعروف؛ unknown_work_turns يوضح أن الاستثناء لا
        # يبرهن غياب الحساب. charged_tokens يحتسب الحجز الاحتياطي.
        return AgentResult(
            status="final" if reason == "final" else "stopped",
            stop_reason=reason, answer=answer,
            turns=tuple(turns), events=tuple(events), tool_calls=calls,
            generated_tokens=sum(t.observed_tokens or 0 for t in turns),
            charged_tokens=sum(t.charged_tokens for t in turns),
            prompt_tokens=sum(len(t.prompt_ids) for t in turns),
            forward_calls=sum(t.forward_calls or 0 for t in turns),
            forward_token_positions=sum(t.forward_token_positions or 0 for t in turns),
            peak_cache_bytes=max((t.peak_cache_bytes or 0 for t in turns), default=0),
            unknown_work_turns=sum(
                t.forward_calls is None or t.forward_token_positions is None
                or t.peak_cache_bytes is None or t.observed_tokens is None for t in turns
            ),
        )

    if system_text is not None:
        append("host_system", "system", system_text, 0)
    append("user_input", "user", user_text, 0)

    while True:
        if len(turns) >= limits.max_turns:
            return finish("turn_limit")
        remaining = limits.max_total_new_tokens - sum(t.charged_tokens for t in turns)
        if remaining <= 0:
            return finish("token_limit")
        budget = min(remaining, limits.max_new_tokens_per_turn)
        try:
            prompt = encode_prompt(tokenizer, tuple(history),
                                   max_tokens=limits.context_length).ids
        except ValueError as exc:
            if str(exc).startswith("chat exceeds max_tokens"):
                return finish("context_limit")
            return finish("prompt_error")
        if len(prompt) + budget > limits.context_length:
            return finish("context_limit")
        index = len(turns) + 1
        turn_seed = (seed + index - 1) % _SEED_MODULUS
        turn = TurnRecord(index, turn_seed, prompt, budget)
        try:
            got = generate(prompt, budget, turn_seed)
        except Exception:
            # قد يكون callback قد نفّذ بعض الحساب. الحصة كاملة محجوزة.
            turns.append(replace(turn, outcome="generation_error", charged_tokens=budget))
            return finish("generation_error")
        if type(got) is not GenerationTurn:
            turns.append(replace(turn, outcome="invalid_generation", charged_tokens=budget))
            return finish("invalid_generation")
        turn = _capture(turn, got)
        failure = _validate_generation(turn, got, tokenizer)
        if failure is not None:
            turns.append(replace(turn, outcome=failure))
            return finish(failure)

        try:
            action = parse_envelope(got.text)
        except ProtocolError as exc:
            turns.append(replace(turn, outcome=exc.code))
            return finish(exc.code)

        # النص الأصلي دون إصلاح؛ CH24 قد يعيد ترميز البايتات بنفس BPE
        # قانونيًا للدور اللاحق. تبقى المعرفات الأصلية محفوظة في TurnRecord.
        append("model", "assistant", got.text, index)
        if type(action) is Final:
            turns.append(replace(turn, action_type="final", outcome="final"))
            return finish("final", action.answer)
        if type(action) is not Call:
            turns.append(replace(turn, outcome="tool_error"))
            return finish("tool_error")

        turn = replace(turn, action_type="call", tool=action.tool)
        if calls >= limits.max_tool_calls:
            turns.append(replace(turn, outcome="tool_limit"))
            return finish("tool_limit")
        try:
            # policy تصريح ثابت من المضيف، وليس حقلاً في رسالة النموذج.
            result = execute_call(action, policy)
        except ProtocolError as exc:
            turns.append(replace(turn, outcome=exc.code))
            return finish(exc.code)
        except Exception:
            turns.append(replace(turn, outcome="tool_error"))
            return finish("tool_error")
        # الأداة نقية ومحلية. بعد تنفيذها قد تنفد الميزانية؛ يحتفظ السجل
        # بالنتيجة دون استدعاء آخر، ولا نعتبر الجلسة قد أعادت جوابًا.
        calls += 1
        try:
            content = tool_result_json(result)
            append("host_tool", "user", content, index)
        except Exception:
            turns.append(replace(turn, outcome="tool_error"))
            return finish("tool_error")
        turns.append(replace(turn, outcome="executed", tool_result=content))
