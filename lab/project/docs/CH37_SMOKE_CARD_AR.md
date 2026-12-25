# بطاقة نموذج التكامل CH37 (Smoke Model)
**23 ديسمبر 2026 — ليس وزن الإصدار النهائي**
- decoder-only، V512 فعلي (253 merges)، ctx128، L2/d64/Hq4/Hkv2/Dh16/SwiGLU192، RMSNorm/RoPE، GQA، weight tying بلا bias. 131392 معلمة FP32 (525568 byte payload). CPU Linux، Python3.12.16، torch2.5.1+cpu.
- 40 نصًا أصليًا تعليميًا ثنائي اللغة (20 مجموعة)، 28/6/6 وثيقة، BPE train-only، 3072 هدف train/epoch و725 val/pass؛ test خام مرئي لا benchmark أعمى؛ لا encode/test forward أو تدريب على كتب خارجية.
- 14/14 تحديثًا خلال حقبتين، 6144 هدفًا؛ train NLL 6.250351→6.037127، val 6.241532→6.095073. لا انتقاء، نقطة طرفية. لا ادعاء جودة.
- SHA المرمّز ad872e4e0c84c94d52bcfdee108787256f0bd7b22fca9646557fe912eae66dbd؛ initial tensor 6f0127d863ef3da141bfca2f8d4d55ed98671b24b491ab224fe096f4cb5e3206؛ final tensor af3cdfd0699d3118d3e2e10fd06193f85d2443cfd071a6682ad5f06da0911c2f؛ CH21 checkpoint 1,611,488B SHA 90f8e28e251bf3f2c121299149bc41a3604f62b18d729adb2304418061a58196.
- 4/4 tensors logits و4/4 generation قبل/بعد التحميل حرفيًا؛ 25/25 greedy في cache/full، 403→172 موضعًا، 65024 B peak stored KV؛ HTTP 4×200 و2×422، CLI مستقل مطابق. NLL مرجع مستقل FP64 على 3797 هدف train/val (أقصى فرق mean 1.24135e-8).
- نص عربي فعلي "....ي.ي." وإنجليزي "موppfipfipfi" غير مفيدين؛ حالة حد السياق أعطت byte205 غير UTF-8، replacement وutf8_valid=false؛ لا SFT أو assistant. الخدمة serial loopback فقط.
- 12/12 replay byte-identical و37 اختبارًا جديدًا، 1782 مجموعًا (1781 pass، 1 CUDA skip). بيئة جديدة بتثبيت 10 wheels hash lock، wheels ليست مرفقة؛ اعتماديات خارجية فقط لا API خارجية.
