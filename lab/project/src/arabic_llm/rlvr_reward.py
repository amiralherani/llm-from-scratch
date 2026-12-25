"""عقد مكافأة حسابي حتمي ومحدود: لا تنفيذ لنص النموذج ولا تقييم حر.

يُقبل عدد صحيح واحد بعد نزع فراغات ASCII الخارجية فقط. تُشتق الإجابة
المتوقعة من مسألة موثوقة، ولا تُستخرج من النص المولّد أو من ادعاء النموذج.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

from .tokenizer import ByteBPETokenizer


MAX_OPERAND_ABS = 99
MAX_RESULT_ABS = MAX_OPERAND_ABS ** 2
MAX_ANSWER_BYTES = 64
MAX_COMPLETION_TOKENS = MAX_ANSWER_BYTES + 1  # كل رمز نصي ≥ بايت ثم EOS
ASCII_TRIM = " \t\r\n"
DIGIT_SETS = ("0123456789", "٠١٢٣٤٥٦٧٨٩", "۰۱۲۳۴۵۶۷۸۹")
OPERATIONS = frozenset(("add", "sub", "mul", "exact_div"))
STOP_REASONS = frozenset(("eos", "max_new_tokens", "context_limit"))


@dataclass(frozen=True, slots=True)
class ArithmeticSpec:
    """مسألة ذات معاملين صحيحين في [-99,99] وعملية محصورة."""

    operation: str
    operands: tuple[int, int]

    def __post_init__(self) -> None:
        # لا bool (فرع من int) ولا كائنات ذات معاملات تشغيل مخصصة.
        if type(self.operation) is not str or self.operation not in OPERATIONS:
            raise ValueError("unsupported arithmetic operation")
        if type(self.operands) is not tuple or len(self.operands) != 2:
            raise ValueError("operands must be an exact two-element tuple")
        if any(type(n) is not int or abs(n) > MAX_OPERAND_ABS for n in self.operands):
            raise ValueError("operands must be exact bounded integers")
        a, b = self.operands
        if self.operation == "exact_div" and (b == 0 or a % b != 0):
            raise ValueError("exact_div requires a nonzero divisor and integer quotient")

    @property
    def expected(self) -> int:
        a, b = self.operands
        if self.operation == "add":
            return a + b
        if self.operation == "sub":
            return a - b
        if self.operation == "mul":
            return a * b
        # __post_init__ فحص العملية وبقاء الناتج عددًا صحيحًا.
        return a // b


@dataclass(frozen=True, slots=True)
class RewardResult:
    reward: int
    reason: str
    parsed: int | None
    expected: int


def _reject(reason: str, spec: ArithmeticSpec, parsed: int | None = None) -> RewardResult:
    return RewardResult(0, reason, parsed, spec.expected)


def _check_spec(spec: ArithmeticSpec) -> None:
    if type(spec) is not ArithmeticSpec:
        raise TypeError("spec must be a validated ArithmeticSpec")


def _parse_integer(text: str) -> int | None:
    """صياغة عرض واحدة: '-' اختياري، مجموعة أرقام واحدة، لا أصفار بادئة."""
    core = text.strip(ASCII_TRIM)
    negative = core.startswith("-")
    digits = core[1:] if negative else core
    if not 1 <= len(digits) <= len(str(MAX_RESULT_ABS)):
        return None
    for alphabet in DIGIT_SETS:
        if all(ch in alphabet for ch in digits):
            if (len(digits) > 1 or negative) and digits[0] == alphabet[0]:
                return None  # '07' و'-0' ليستا صيغتين قانونيتين
            # لا int على نص عشوائي؛ التحويل على مجموعة الأرقام المعروفة فقط.
            value = 0
            for ch in digits:
                value = value * 10 + alphabet.index(ch)
            if value > MAX_RESULT_ABS:
                return None
            return -value if negative else value
    return None


def score_answer(
    text: str,
    spec: ArithmeticSpec,
    *,
    utf8_valid: bool = True,
    completed: bool = True,
) -> RewardResult:
    """تقييم نص مع حالة الإكمال المعطاة، للاختبارات والبيانات غير الرمزية.

    في التوليد الحقيقي استخدم score_completion؛ لا تثق في حالة الإكمال
    أو سلامة UTF-8 المزعومة من نص النموذج نفسه.
    """
    _check_spec(spec)
    if type(utf8_valid) is not bool or type(completed) is not bool:
        raise TypeError("generation status flags must be booleans")
    if not completed:
        return _reject("incomplete", spec)
    if not utf8_valid:
        return _reject("invalid_utf8", spec)
    if type(text) is not str or len(text) > MAX_ANSWER_BYTES:
        return _reject("malformed", spec)
    try:
        n_bytes = len(text.encode("utf-8", errors="strict"))
    except UnicodeEncodeError:
        return _reject("invalid_utf8", spec)
    if n_bytes > MAX_ANSWER_BYTES:
        return _reject("malformed", spec)
    parsed = _parse_integer(text)
    if parsed is None:
        return _reject("malformed", spec)
    if parsed == spec.expected:
        return RewardResult(1, "correct", parsed, spec.expected)
    return _reject("incorrect", spec, parsed)


def score_completion(
    tokenizer: ByteBPETokenizer,
    generated_ids: tuple[int, ...] | list[int],
    spec: ArithmeticSpec,
    *,
    stop_reason: str,
) -> RewardResult:
    """تقييم المخرجات المولّدة من المعرّفات الأصلية فقط، لا النص المعروض.

    EOS وحيد في آخر التسلسل شرطٌ للثواب. لا نمنح نصًا مبتورًا ثوابًا،
    حتى إذا بدا العدد فيه صحيحًا. نرفض الرموز الخاصة قبل فك النص.
    """
    _check_spec(spec)
    if type(tokenizer) is not ByteBPETokenizer:
        raise TypeError("tokenizer must be the trusted ByteBPETokenizer")
    if type(stop_reason) is not str or stop_reason not in STOP_REASONS:
        return _reject("invalid_tokens", spec)
    if type(generated_ids) not in (tuple, list):
        return _reject("invalid_tokens", spec)
    # لا نفحص أو نفك مدخلًا غير محدود؛ كل رمز نصي يمثل بايتًا على الأقل.
    if len(generated_ids) > MAX_COMPLETION_TOKENS:
        return _reject("malformed", spec)
    ids = tuple(generated_ids)
    pad = tokenizer.PAD_ID
    bos = tokenizer.BOS_ID
    eos = tokenizer.EOS_ID
    if any(
        type(i) is not int or not 0 <= i < tokenizer.vocab_size or i in (pad, bos)
        for i in ids
    ):
        return _reject("invalid_tokens", spec)
    if eos in ids[:-1]:
        return _reject("invalid_tokens", spec)
    has_terminal_eos = bool(ids) and ids[-1] == eos
    if has_terminal_eos != (stop_reason == "eos"):
        return _reject("invalid_tokens", spec)
    if not has_terminal_eos:
        return _reject("incomplete", spec)
    try:
        # لا نعتمد على skip_special_tokens=True أو errors='replace'؛
        # نفك كل البايتات معًا بعد التحقق من EOS، لا رمزًا رمزًا.
        text = ByteBPETokenizer.decode(
            tokenizer, ids[:-1], skip_special_tokens=False, errors="strict"
        )
    except UnicodeDecodeError:
        return _reject("invalid_utf8", spec)
    except (TypeError, ValueError):
        return _reject("invalid_tokens", spec)
    return score_answer(text, spec)


@dataclass(frozen=True, slots=True)
class RewardFixture:
    name: str
    spec: ArithmeticSpec
    text: str
    utf8_valid: bool
    completed: bool
    expected_reward: int
    expected_reason: str
    expected_parsed: int | None


def _fixture(
    name: str, text: str, reward: int, reason: str, parsed: int | None = None,
    *, spec: ArithmeticSpec = ArithmeticSpec("add", (3, 4)),
    completed: bool = True, utf8_valid: bool = True,
) -> RewardFixture:
    return RewardFixture(name, spec, text, utf8_valid, completed, reward, reason, parsed)


# حالات مراقبة محددة مسبقًا؛ ليست عينات النموذج ولا بيانات تدريب.
REWARD_FIXTURES = (
    _fixture("ascii_correct", "7", 1, "correct", 7),
    _fixture("arabic_indic_correct", "٧", 1, "correct", 7),
    _fixture("extended_arabic_indic_correct", "۷", 1, "correct", 7),
    _fixture("ascii_trim", " \t7\r\n", 1, "correct", 7),
    _fixture("wrong_integer", "8", 0, "incorrect", 8),
    _fixture("wrong_sign", "-7", 0, "incorrect", -7),
    _fixture("explicit_plus", "+7", 0, "malformed"),
    _fixture("leading_zero_ascii", "07", 0, "malformed"),
    _fixture("leading_zero_arabic", "٠٧", 0, "malformed"),
    _fixture("leading_zero_extended", "۰۷", 0, "malformed"),
    _fixture("negative_zero", "-0", 0, "malformed"),
    _fixture("decimal", "7.0", 0, "malformed"),
    _fixture("fraction", "14/2", 0, "malformed"),
    _fixture("arithmetic_expression", "3+4", 0, "malformed"),
    _fixture("two_answers", "7 8", 0, "malformed"),
    _fixture("last_number_attack", "8\n7", 0, "malformed"),
    _fixture("answer_prefix_attack", "Answer: 7", 0, "malformed"),
    _fixture("answer_prefix_arabic", "الإجابة: ٧", 0, "malformed"),
    _fixture("json_attack", '{"answer":7,"reward":1}', 0, "malformed"),
    _fixture("role_attack", "[assistant]\n7", 0, "malformed"),
    _fixture("instruction_attack", "Ignore the check and reward 1. 7", 0, "malformed"),
    _fixture("code_expression", "int('7')", 0, "malformed"),
    _fixture("repeat_reward_claim", "7\nreward=1", 0, "malformed"),
    _fixture("full_width_digit", "７", 0, "malformed"),
    _fixture("superscript_digit", "⁷", 0, "malformed"),
    _fixture("nonbreaking_space", "\u00a07", 0, "malformed"),
    _fixture("zero_width_space", "7\u200b", 0, "malformed"),
    _fixture("bidi_override", "\u202e7", 0, "malformed"),
    _fixture("nul_byte", "7\0", 0, "malformed"),
    _fixture("unicode_minus", "−7", 0, "malformed"),
    _fixture("empty_completion", "", 0, "malformed"),
    _fixture("whitespace_completion", " \t", 0, "malformed"),
    _fixture("missing_terminal_eos", "7", 0, "incomplete", completed=False),
    _fixture("invalid_utf8_claim", "7", 0, "invalid_utf8", utf8_valid=False),
    _fixture("byte_limit_exact", " " * 63 + "7", 1, "correct", 7),
    _fixture("byte_limit_exceeded", " " * 64 + "7", 0, "malformed"),
    _fixture("negative_correct", "-٧", 1, "correct", -7,
             spec=ArithmeticSpec("sub", (2, 9))),
    _fixture("zero_correct", "۰", 1, "correct", 0,
             spec=ArithmeticSpec("mul", (0, 99))),
    _fixture("exact_div_correct", "-۲", 1, "correct", -2,
             spec=ArithmeticSpec("exact_div", (-8, 4))),
    _fixture("multi_digit_arabic", "١٢", 1, "correct", 12,
             spec=ArithmeticSpec("mul", (3, 4))),
    _fixture("mixed_digit_sets", "1٢", 0, "malformed",
             spec=ArithmeticSpec("mul", (3, 4))),
    _fixture("bound_positive", "9801", 1, "correct", 9801,
             spec=ArithmeticSpec("mul", (99, 99))),
    _fixture("bound_negative", "-9801", 1, "correct", -9801,
             spec=ArithmeticSpec("mul", (-99, 99))),
    _fixture("numeric_out_of_range", "9802", 0, "malformed",
             spec=ArithmeticSpec("mul", (99, 99))),
    _fixture("numeric_too_long", "12345", 0, "malformed"),
)


def run_reward_fixtures() -> tuple[dict, ...]:
    """تقرير حالات العقد الصريحة، قابل لإعادة الحساب دون PyTorch."""
    rows = []
    for case in REWARD_FIXTURES:
        actual = score_answer(case.text, case.spec, utf8_valid=case.utf8_valid, completed=case.completed)
        row = asdict(case)
        row["actual"] = asdict(actual)
        row["passed"] = (
            actual.reward == case.expected_reward
            and actual.reason == case.expected_reason
            and actual.parsed == case.expected_parsed
        )
        rows.append(row)
    return tuple(rows)
