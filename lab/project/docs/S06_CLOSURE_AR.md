# إغلاق الجزء السادس S06 — التشغيل والوكلاء والتقييم (CH30–36)
**2026-12-23 | S06 v1.0**
الجزء يحمل وزن CH28 GRPO التاريخي الثابت لا اختيارًا حسب الدقة؛ كل الأوزان السابقة محفوظة. لا تدريب أو تعديل من نتائج held-out.

| الفصل | الإضافة المثبتة | حدود الاستنتاج |
|---|---|---|
| 30 | greedy/temperature/top-k/top-p/EOS ومحرك inference | لا زيادة معرفة مثبتة |
| 31 | KV cache وprefill/decode وقناع causal | المواضع أقل لا يعني wall speed |
| 32 | INT8/4 group32، 167168/93440 B مقابل 591104، تطابق IDs 168/168 و160/168 | استعادة FP32، لا integer GEMM |
| 33 | speculative؛ 8/8 greedy؛ 8 طلبات CPU 61.18ms مقابل 144.34ms | التخميني أبطأ في هذه التجربة |
| 34 | 24 مهمة holdout، 144 توليدًا/48 passage، صفر صحيح | لا تعميم أو benchmark تجاري |
| 35 | Tool policy، 31/31 fixture، 11 تنفيذًا/6 final؛ 8 GRPO فعلية صفر نجاح | fixture لا يثبت قدرة الأدوات |
| 36 | CLI/HTTP loopback/FIFO/مهلة/recovery؛ 8 HTTP200 و2 HTTP422، 18/18 parity، 24/24 assertions | serial لا tensor batch، ليست hard realtime |

L2/d64/Hq4/Hkv2/Dh16/SwiGLU192/V768/T128، RoPE/RMSNorm/weight tying، 147776 معلمة. SHA ملف CH28 GRPO b45c65dcfa22110d801929eb63f02fe7384491b38f3845737f7c94271ab3e1a5 وموتراته a6b0647be7ce7ef6c3bb426f076d626252180bcc3e5a4cfa0436eae4fd730ab5. CPU FP32؛ INT4/INT8 في CH32 تجربة منفصلة.

**الحكم:** التنفيذ والاختبار وإعادة الإنتاج الهندسية منفصلة عن الكفاءة اللغوية. فشل الحساب والأدوات محفوظ. لا ادعاء نموذج تجاري أو قدرات تنافسية. CH37 دمج في بيئة نظيفة قبل تدريب CH38. لا تشغيل شبكة عامة أو أدوات خارجية.
