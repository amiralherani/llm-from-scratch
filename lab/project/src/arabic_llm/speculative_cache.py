"""CH33 — ذاكرة KV ذات تراجع صريح عن لاحقة التخمين المرفوضة."""
from __future__ import annotations

import torch

from .kv_cache import KVCache


class RollbackKVCache(KVCache):
    """امتداد CH31 دون تغيير المرجع التاريخي.

    بعد اقتراح لاحقة قد يرفض الهدف بعض التوكنات. نحتفظ ببادئة متصلة
    فقط، وننسخ K بعد RoPE وV كما هما دون إعادة تدوير أو إسقاط. النسخة
    المضغوطة تمنع الاحتفاظ بتخزين لاحقة مرفوضة عن طريق view.
    تكلفة التراجع O(L*B*Hkv*retained*Dh)، وقد يحتاج مؤقتًا إلى
    تخزين القديم والجديد. لا يساوي nbytes ذروة ذاكرة المخصص.
    يُحفظ عقد CH31: النموذج CPU/FP32/eval ثابت، لا مشاركة متزامنة.
    """

    @torch.inference_mode()
    def truncate(self, length: int) -> None:
        """أبق أول length مواضع، وارفض أي محاولة لإطالة الذاكرة.

        truncate(0) يعادل reset ويتيح جلسة جديدة حتى إذا تغير النموذج.
        عند طول موجب نفحص إصدار النموذج قبل النسخ وبعده. لا نعتمد
        حالة جزئية عند الخطأ؛ لا نخزن logits أو قائمة IDs نيابة عن المحرك.
        """
        if type(length) is not int or not 0 <= length <= self._length:
            raise ValueError("truncate length must be an integer in [0, cache length]")
        if length == 0:
            self.reset()
            return
        revision = self._model_revision()
        if revision != self._revision:
            raise ValueError("model changed since prefill; reset KVCache first")
        if length == self._length:
            return
        # clone(memory_format=...) يفرض تخزينًا مستقلاً ومضغوطًا، لا view.
        new_layers = tuple(
            (
                k[:, :, :length, :].clone(memory_format=torch.contiguous_format),
                v[:, :, :length, :].clone(memory_format=torch.contiguous_format),
            )
            for k, v in self._layers
        )
        if self._model_revision() != revision:
            raise ValueError("model changed during truncate; no KV commit")
        self._layers = new_layers
        self._length = length
        # تبقى batch_size وrevision كما هما.
