"""CH32 — تكميم أوزان متماثل على مجموعات داخل كل صف، وحزم INT4 حقيقي.

الرموز المادية uint8 ذات انحياز ترميزي qmax (ليس zero-point مكتسبًا):
q_signed ∈ [-qmax,+qmax] -> code=q_signed+qmax. نترك رمز all-ones
محجوزًا. نخزّن INT8 في بايت واحد وINT4 في نصف بايت (الأسبق في low nibble).
الموازين FP32، وإسقاط الأبعاد الأصلية بعد فك التكميم. هذا ضغط تخزين
weight-only، لا kernel لحساب الدوت برودكت بأعداد صحيحة.
"""
from __future__ import annotations

from dataclasses import dataclass
import torch

DEFAULT_GROUP_SIZE = 32
# أصغر FP32 موجب على منصة IEEE-754 مع denormals مفعلة.
_MIN_FP32 = 2.0 ** -149
_MAX_FP32 = torch.finfo(torch.float32).max


def _qmax(bits: int) -> int:
    if type(bits) is not int or bits not in (4, 8):
        raise ValueError("bits must be the integer 4 or 8")
    return (1 << (bits - 1)) - 1


def _geometry(rows: int, cols: int, bits: int, group_size: int) -> tuple[int, int, int]:
    limit = _qmax(bits)
    if any(type(x) is not int or x <= 0 for x in (rows, cols)):
        raise ValueError("rows and cols must be positive integers")
    if type(group_size) is not int or group_size < 2 or group_size % 2:
        raise ValueError("group_size must be a positive even integer >= 2")
    groups = (cols + group_size - 1) // group_size
    return limit, groups, groups * group_size


@dataclass(frozen=True, slots=True)
class QuantizedMatrix:
    """وصف المصفوفة وحمولتها الفيزيائية، دون نسخة FP32 من الأوزان.

    codes: [rows, groups, group_size] (8 bit) or [..., group_size//2] (4 bit).
    scales: [rows, groups], FP32.
    rows وcols أبعاد المصدر؛ توسعة الأعمدة فقط والقص عند فك التكميم.
    frozen تمنع تغيير الحقول، لا تمنع الكتابة داخل الموترات؛ لذا نتحقق
    من الحمولة عند الاستعمال. nbytes حجم الموترات، لا الميتاداتا أو RSS.
    """

    rows: int
    cols: int
    bits: int
    group_size: int
    codes: torch.Tensor
    scales: torch.Tensor

    @property
    def nbytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in (self.codes, self.scales))


def _unpack_codes(q: QuantizedMatrix) -> torch.Tensor:
    # تُستدعى بعد فحص الأنواع والشكل. ترتيب النصفين صريح ومستقل عن endian.
    if q.bits == 8:
        return q.codes
    lo = q.codes & 0x0F
    hi = q.codes >> 4
    return torch.stack((lo, hi), dim=-1).reshape(q.rows, q.scales.shape[1], q.group_size)


def _validate_tensor(value: torch.Tensor, dtype: torch.dtype, shape: tuple[int, ...], name: str) -> None:
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"{name} must be a Tensor")
    if (value.is_nested or value.layout != torch.strided or value.device.type != "cpu"
            or value.dtype != dtype or tuple(value.shape) != shape
            or not value.is_contiguous() or value.is_conj() or value.is_neg()):
        raise ValueError(f"invalid {name} shape, dtype, device, or layout")


@torch.no_grad()
def validate_quantized_matrix(q: QuantizedMatrix) -> None:
    """فحص صارم حتى للحمولات المصنوعة يدويًا أو المقروءة من ملف."""
    if type(q) is not QuantizedMatrix:
        raise TypeError("expected QuantizedMatrix")
    limit, groups, padded_cols = _geometry(q.rows, q.cols, q.bits, q.group_size)
    units = q.group_size if q.bits == 8 else q.group_size // 2
    _validate_tensor(q.codes, torch.uint8, (q.rows, groups, units), "codes")
    _validate_tensor(q.scales, torch.float32, (q.rows, groups), "scales")
    if not torch.isfinite(q.scales).all().item() or (q.scales <= 0).any().item():
        raise ValueError("scales must be finite and strictly positive")
    unpacked = _unpack_codes(q)
    if (unpacked > 2 * limit).any().item():
        raise ValueError("reserved all-ones code is not allowed")
    pad = padded_cols - q.cols
    if pad and (unpacked.reshape(q.rows, padded_cols)[:, q.cols:] != limit).any().item():
        raise ValueError("padding must use the canonical zero code")
    zeros = (unpacked == limit).all(dim=-1)
    if (q.scales[zeros] != 1).any().item():
        raise ValueError("all-zero groups must use scale=1")


@torch.no_grad()
def quantize_matrix(weight: torch.Tensor, bits: int, group_size: int = DEFAULT_GROUP_SIZE) -> QuantizedMatrix:
    """W[R,C] FP32 -> QuantizedMatrix.

    نحسب m=max |w| للمجموعة بـFP64. للمجموعة غير الصفرية s=m/qmax،
    مع أرضية 2^-149؛ نخزّن s في FP32 مع التقريب إلى الأعلى إذا كان
    s المحفوظ لا يغطي m (s*qmax<m). هكذا لا يصبح مقياس صغير صفرًا
    ولا تقع قمة المجموعة في clamp بسبب تقريب المقياس. للمجموعة الصفرية
    s=1. Signed q=clip(round_even(w/s),-qmax,qmax) بـFP64.
    """
    if not isinstance(weight, torch.Tensor):
        raise TypeError("weight must be a Tensor")
    if (weight.is_nested or weight.layout != torch.strided or weight.device.type != "cpu"
            or weight.dtype != torch.float32 or weight.ndim != 2
            or weight.is_conj() or weight.is_neg()):
        raise ValueError("weight must be a dense CPU FP32 matrix")
    rows, cols = weight.shape
    limit, groups, padded_cols = _geometry(rows, cols, bits, group_size)
    if not torch.isfinite(weight).all().item():
        raise ValueError("weight contains nonfinite values")
    # لا نعدّل معلمات المصدر ولا نحفظ grad. التقسيم يحترم حدود الصفوف.
    wide = weight.detach().to(dtype=torch.float64)
    if padded_cols > cols:
        pad = torch.zeros((rows, padded_cols - cols), dtype=torch.float64)
        wide = torch.cat((wide, pad), dim=1)
    wide = wide.reshape(rows, groups, group_size)
    maximum = wide.abs().amax(dim=-1)
    desired = (maximum / limit).clamp_min(_MIN_FP32)
    desired = torch.where(maximum == 0, torch.ones_like(desired), desired)
    scales = desired.to(dtype=torch.float32)
    # قد تُدوّر cast إلى الأسفل؛ nextafter تحرّك المقياس بمقدار ULP واحد فقط.
    # موازين subnormal مسموحة؛ إذا كانت منصة ما تصفّر denormals نفشل بوضوح.
    under = scales.to(torch.float64) * limit < maximum
    scales = torch.where(under, torch.nextafter(scales, torch.full_like(scales, float("inf"))), scales)
    if (not torch.isfinite(scales).all().item() or (scales <= 0).any().item()
            or (scales.to(torch.float64) * limit < maximum).any().item()):
        raise ValueError("cannot represent positive covering FP32 scales (check denormal support)")
    signed = torch.round(wide / scales.to(torch.float64).unsqueeze(-1)).clamp(-limit, limit)
    offset = (signed.to(torch.int16) + limit).to(torch.uint8)
    if bits == 4:
        # كل بايت = code_j | (code_{j+1} << 4).
        codes = (offset[..., 0::2] | (offset[..., 1::2] << 4)).contiguous()
    else:
        codes = offset.contiguous()
    result = QuantizedMatrix(rows, cols, bits, group_size, codes, scales.contiguous())
    validate_quantized_matrix(result)
    return result


@torch.no_grad()
def dequantize_matrix(q: QuantizedMatrix) -> torch.Tensor:
    """التوسع الحقيقي مجددًا إلى FP32؛ حذف padding بعد الحساب.

    ضرب FP64 يحول دون overflow وسيط، ثم نقيّد الناتج إلى المجال المحدود
    FP32 قبل cast. قد يتجاوز maxabs بسبب تقريب s إلى الأعلى بضعة ULP
    عند القيم القصوى؛ clamp إلى حد FP32 لا يزيد الخطأ عن القمة المصدرية.
    لا ندّعي أن هذه النسخة العائمة تستخدم حسابات GEMM صحيحة.
    """
    validate_quantized_matrix(q)
    limit = _qmax(q.bits)
    signed = _unpack_codes(q).to(torch.float64) - limit
    values = (signed * q.scales.to(torch.float64).unsqueeze(-1)).clamp(-_MAX_FP32, _MAX_FP32)
    w = values.reshape(q.rows, -1)[:, :q.cols].to(dtype=torch.float32).contiguous()
    if not torch.isfinite(w).all().item():
        raise ValueError("nonfinite dequantized weights")
    return w
