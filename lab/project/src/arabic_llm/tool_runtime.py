"""CH35: بروتوكول JSON مغلق ومُنفِّذ أدوات محلية بلا صلاحيات خارجية.

النص المولَّد بيانات غير موثوقة؛ لا نُحوّله إلى كود أو اسم دالة ديناميكي.
المضيف وحده ينشئ السياسة. هذا ليس sandbox عامًا لدوال Python.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from types import MappingProxyType
from typing import Literal, Mapping
import unicodedata


VERSION = 1
MAX_INPUT_BYTES = 1024
MAX_DEPTH = 2
MAX_ANSWER_BYTES = 256
MAX_OPERAND = 10_000
TOOL_NAMES = frozenset(("add", "mul", "lookup"))
# بيانات تعليمية اصطناعية ثابتة؛ لا ملفات أو شبكة أو أسرار.
LOOKUP_TABLE = MappingProxyType({"red": "#ff0000", "blue": "#0000ff"})


ERROR_CODES = frozenset((
    "utf8", "size", "control", "depth", "json", "duplicate_key", "nonfinite",
    "number", "schema", "version", "unknown_tool", "args", "denied",
))


class ProtocolError(ValueError):
    """خطأ مكشوف للمضيف برمز ثابت؛ لا يعيد النص غير الموثوق."""
    def __init__(self, code: str) -> None:
        if code not in ERROR_CODES:
            raise ValueError("unknown protocol error code")
        self.code = code
        super().__init__(code)


def _bad(code: str) -> None:
    raise ProtocolError(code)


def _utf8_len(value: str) -> int:
    try:
        return len(value.encode("utf-8", errors="strict"))
    except UnicodeError:
        raise ProtocolError("utf8") from None


def _unsafe_char(char: str) -> bool:
    # لا محارف تحكم/تنسيق خفية أو surrogate أو محارف غير معيّنة،
    # ولا فواصل أسطر/فقرات Unicode. العربية والتشكيل الطبيعيان صالحان.
    return unicodedata.category(char) in (
        "Cc", "Cf", "Cs", "Cn", "Zl", "Zp",
    )


def _check_string(value: str) -> None:
    _utf8_len(value)
    if any(_unsafe_char(c) for c in value):
        _bad("control")


def _check_shape(text: str) -> None:
    """نحد العمق قبل json.loads، مع احترام السلاسل والـescape."""
    depth = 0
    in_string = escaped = False
    for c in text:
        if in_string:
            if escaped:
                escaped = False
            elif c == "\\":
                escaped = True
            elif c == '"':
                in_string = False
            # المحارف الخام في السلسلة نفسها لا تُقبل.
            elif _unsafe_char(c):
                _bad("control")
        elif c == '"':
            in_string = True
        elif c in "{[":
            depth += 1
            if depth > MAX_DEPTH:
                _bad("depth")
        elif c in "}]":
            depth -= 1
            if depth < 0:
                _bad("json")
        elif _unsafe_char(c) and c not in "\t\r\n":
            # الفراغات الثلاثة هي whitespace JSON قانونية خارج سلسلة.
            _bad("control")
    # لا نحاول إصلاح JSON مشوه: المحلل يحسم تطابق الأقواس/الاقتباس.


def _pairs(pairs: list[tuple[str, object]]) -> dict:
    result = {}
    for key, val in pairs:
        _check_string(key)
        if key in result:
            _bad("duplicate_key")
        result[key] = val
    return result


def _parse_constant(_: str) -> object:
    _bad("nonfinite")


def _parse_float(_: str) -> object:
    _bad("number")


def _parse_int(value: str) -> int:
    # حد معقول للتعابير المسموح بها (الإشارة + خمسة أرقام).
    if len(value.lstrip("-")) > 5:
        _bad("number")
    return int(value)


def _check_decoded(value: object) -> None:
    """تحقق نصوص JSON بعد فك escape، بما فيها القيم في الحقول المرفوضة."""
    if type(value) is str:
        _check_string(value)
    elif type(value) is list:
        for element in value:
            _check_decoded(element)
    elif type(value) is dict:
        for element in value.values():
            _check_decoded(element)


def _validate_tool(tool: object) -> None:
    if type(tool) is not str or tool not in TOOL_NAMES:
        _bad("unknown_tool")


def _validate_args(tool: str, args: object) -> None:
    # فقط dict حقيقية أو proxy مولّدة في Call؛ لا mapping ديناميكي.
    if type(args) not in (dict, MappingProxyType):
        _bad("args")
    if tool in ("add", "mul"):
        if set(args) != {"a", "b"}:
            _bad("args")
        if any(type(args[k]) is not int or abs(args[k]) > MAX_OPERAND
               for k in ("a", "b")):
            _bad("args")
    elif tool == "lookup":
        if set(args) != {"key"}:
            _bad("args")
        if type(args["key"]) is not str or args["key"] not in LOOKUP_TABLE:
            _bad("args")
    else:
        _bad("unknown_tool")


def _validate_answer(answer: object) -> None:
    if type(answer) is not str:
        _bad("schema")
    # طول المحارف حد أدنى لطول UTF-8، قبل تخصيص مصفوفة البايتات.
    if len(answer) > MAX_ANSWER_BYTES or _utf8_len(answer) > MAX_ANSWER_BYTES:
        _bad("size")
    _check_string(answer)
    if not answer.strip():
        _bad("schema")


@dataclass(frozen=True, slots=True)
class Call:
    tool: str
    args: Mapping

    def __post_init__(self) -> None:
        _validate_tool(self.tool)
        _validate_args(self.tool, self.args)
        # نسخة مستقلة غير قابلة للتحوير بعد الفحص (كل القيم scalar).
        object.__setattr__(self, "args", MappingProxyType(dict(self.args)))

    @property
    def type(self) -> Literal["call"]:
        return "call"

    def to_dict(self) -> dict:
        return {"v": VERSION, "type": self.type, "tool": self.tool,
                "args": dict(self.args)}


@dataclass(frozen=True, slots=True)
class Final:
    answer: str

    def __post_init__(self) -> None:
        _validate_answer(self.answer)

    @property
    def type(self) -> Literal["final"]:
        return "final"

    def to_dict(self) -> dict:
        return {"v": VERSION, "type": self.type, "answer": self.answer}


@dataclass(frozen=True, slots=True)
class ToolPolicy:
    """قدرات الجلسة يحددها المضيف فقط، ولا يستمدها من نص النموذج."""
    allowed_tools: frozenset[str]

    def __post_init__(self) -> None:
        names = self.allowed_tools
        if type(names) not in (frozenset, set, tuple, list):
            _bad("schema")
        for name in names:
            _validate_tool(name)
        object.__setattr__(self, "allowed_tools", frozenset(names))


@dataclass(frozen=True, slots=True)
class ToolResult:
    tool: str
    value: int | str

    def __post_init__(self) -> None:
        _validate_tool(self.tool)
        if self.tool in ("add", "mul"):
            limit = (MAX_OPERAND * 2 if self.tool == "add"
                     else MAX_OPERAND ** 2)
            if type(self.value) is not int or abs(self.value) > limit:
                _bad("args")
        elif type(self.value) is not str or self.value not in LOOKUP_TABLE.values():
            _bad("args")

    def to_dict(self) -> dict:
        return {"v": VERSION, "type": "result", "tool": self.tool,
                "value": self.value}


def parse_envelope(text: str) -> Call | Final:
    """رسالة JSON واحدة؛ فصل taxonomy الأخطاء عن النص غير الموثوق."""
    if type(text) is not str:
        _bad("schema")
    if len(text) > MAX_INPUT_BYTES or _utf8_len(text) > MAX_INPUT_BYTES:
        _bad("size")
    _check_shape(text)
    try:
        obj = json.loads(text, object_pairs_hook=_pairs,
                         parse_constant=_parse_constant, parse_float=_parse_float,
                         parse_int=_parse_int)
    except (json.JSONDecodeError, RecursionError):
        raise ProtocolError("json") from None
    _check_decoded(obj)
    if type(obj) is not dict:
        _bad("schema")
    if type(obj.get("v")) is not int or obj["v"] != VERSION:
        _bad("version")
    kind = obj.get("type")
    if kind == "call":
        if set(obj) != {"v", "type", "tool", "args"}:
            _bad("schema")
        _validate_tool(obj["tool"])
        _validate_args(obj["tool"], obj["args"])
        return Call(obj["tool"], obj["args"])
    if kind == "final":
        if set(obj) != {"v", "type", "answer"}:
            _bad("schema")
        return Final(obj["answer"])
    _bad("schema")


def execute_call(call: Call, policy: ToolPolicy) -> ToolResult:
    """مُرسِل ساكن للأدوات الثلاث؛ لا eval/exec/getattr أو كود مقدم من نموذج."""
    if type(call) is not Call or type(policy) is not ToolPolicy:
        _bad("schema")
    _validate_tool(call.tool)
    _validate_args(call.tool, call.args)
    if call.tool not in policy.allowed_tools:
        _bad("denied")
    if call.tool == "add":
        return ToolResult(call.tool, call.args["a"] + call.args["b"])
    if call.tool == "mul":
        return ToolResult(call.tool, call.args["a"] * call.args["b"])
    if call.tool == "lookup":
        return ToolResult(call.tool, LOOKUP_TABLE[call.args["key"]])
    _bad("unknown_tool")


def canonical_json(data: object) -> str:
    """ترميز قياسي محلي قابل لإعادة الإنتاج، لا يدّعي تطبيق RFC 8785."""
    output = json.dumps(data, sort_keys=True, separators=(",", ":"),
                        ensure_ascii=False, allow_nan=False)
    _utf8_len(output)
    return output


def tool_result_json(result: ToolResult) -> str:
    if type(result) is not ToolResult:
        _bad("schema")
    return canonical_json(result.to_dict())
