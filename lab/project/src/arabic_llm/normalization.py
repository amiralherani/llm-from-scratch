"""تطبيع الطبقة (LayerNorm) من الصفر على البعد الأخير فقط."""
from __future__ import annotations

import math

import torch
from torch import nn


_FLOAT_DTYPES = (torch.float16, torch.bfloat16, torch.float32, torch.float64)
_LOW_DTYPES = (torch.float16, torch.bfloat16)


def _require_finite(value: torch.Tensor, name: str) -> None:
    # فحص تعليمي متعمد؛ item() قد يزامن الجهاز ولا يناسب مسار الإنتاج السريع.
    if not torch.isfinite(value).all().item():
        raise ValueError(f"{name} contains nonfinite values")


class LayerNorm(nn.Module):
    """طبّع كل متجه من العرض d مستقلاً عن المتجهات في الأبعاد السابقة.

    x_hat = (x - mean(x)) * rsqrt(mean((x - mean(x))**2) + eps)
    y = weight * x_hat + bias عند affine=True.

    تصحيح التباين صفر (population variance). تُحسب إحصاءات FP16 وBF16
    والتحويل التآلفي في FP32، ثم يعاد خرج بنفس نوع المدخل. لا نستدعي
    عمليات LayerNorm المدمجة، ونتبع فحوصًا صارمة للتعليم لا للسرعة.
    لا يدّعي هذا المسار تغطية كامل المدى المحدود لأنواع floating-point:
    نرفض فيض الحساب أو عدم صلاحية epsilon صراحةً بدل إخفاء الخلل.
    """

    def __init__(
        self,
        embedding_dim: int,
        eps: float = 1e-5,
        *,
        affine: bool = True,
        dtype: torch.dtype = torch.float32,
        device: str | torch.device = "cpu",
    ) -> None:
        super().__init__()
        if type(embedding_dim) is not int or embedding_dim <= 0:
            raise ValueError("embedding_dim must be a positive integer")
        if type(eps) not in (int, float):
            raise ValueError("eps must be a finite positive number")
        try:
            eps_value = float(eps)
        except (OverflowError, ValueError) as exc:
            raise ValueError("eps must be a finite positive number") from exc
        if not math.isfinite(eps_value) or eps_value <= 0:
            raise ValueError("eps must be a finite positive number")
        if type(affine) is not bool:
            raise ValueError("affine must be a bool")
        if dtype not in _FLOAT_DTYPES:
            raise ValueError("dtype must be float16, bfloat16, float32 or float64")
        target = torch.device(device)
        if target.type == "meta":
            raise ValueError("meta device is not supported by this educational module")

        self.embedding_dim = embedding_dim
        self.eps = eps_value
        self.affine = affine
        if affine:
            self.weight = nn.Parameter(torch.ones(embedding_dim, dtype=dtype, device=target))
            self.bias = nn.Parameter(torch.zeros(embedding_dim, dtype=dtype, device=target))
        else:
            self.register_parameter("weight", None)
            self.register_parameter("bias", None)

    def _check_parameter(self, parameter: torch.Tensor, x: torch.Tensor, name: str) -> None:
        if parameter.shape != (self.embedding_dim,) or parameter.layout != torch.strided:
            raise ValueError(f"{name} must have dense shape [{self.embedding_dim}]")
        if parameter.device != x.device:
            raise ValueError(f"{name} and input must be on the same device")
        if parameter.dtype != x.dtype and not (
            x.dtype in _LOW_DTYPES and parameter.dtype == torch.float32
        ):
            raise TypeError(f"{name} dtype is incompatible with input dtype")
        _require_finite(parameter, name)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """[... , d] -> [... , d]؛ تطبيع مستقل لكل آخر بُعد."""
        if not isinstance(x, torch.Tensor):
            raise TypeError("x must be a torch.Tensor")
        if x.dtype not in _FLOAT_DTYPES:
            raise TypeError("x must use float16, bfloat16, float32 or float64")
        if x.layout != torch.strided or x.device.type == "meta":
            raise ValueError("x must be a materialized dense strided tensor")
        if x.ndim == 0 or x.numel() == 0 or x.shape[-1] != self.embedding_dim:
            raise ValueError(f"x must have a nonempty shape [..., {self.embedding_dim}]")
        _require_finite(x, "x")

        # التحويل يحافظ على autograd؛ لا نستخدم detach أو ننقل البيانات إلى CPU.
        work_dtype = torch.float32 if x.dtype in _LOW_DTYPES else x.dtype
        work = x.to(work_dtype)
        # نفحص بعد التحويل؛ قد تكون eps موجبة في Python ولكنها صفر/inf في FP32.
        eps_tensor = torch.tensor(self.eps, dtype=work_dtype, device=x.device)
        _require_finite(eps_tensor, "eps in statistics dtype")
        if eps_tensor.item() <= 0:
            raise ValueError("eps underflow in statistics dtype")

        mean = work.mean(dim=-1, keepdim=True)
        _require_finite(mean, "mean")
        centered = work - mean
        _require_finite(centered, "centered input")
        variance = centered.square().mean(dim=-1, keepdim=True)
        # هذا الفحص ضروري لأن rsqrt(inf)=0 وقد يخفي فيض التباين.
        _require_finite(variance, "variance")
        denominator = variance + eps_tensor
        _require_finite(denominator, "variance + eps")
        inv_std = torch.rsqrt(denominator)
        _require_finite(inv_std, "inverse standard deviation")
        normalized = centered * inv_std
        _require_finite(normalized, "normalized input")

        if self.affine:
            self._check_parameter(self.weight, x, "weight")
            self._check_parameter(self.bias, x, "bias")
            normalized = normalized * self.weight.to(work_dtype) + self.bias.to(work_dtype)
            _require_finite(normalized, "affine output")

        result = normalized.to(x.dtype)
        # قد يكون الخرج صالحًا في FP32 ويصبح inf بعد الرجوع إلى FP16.
        _require_finite(result, "output")
        return result
