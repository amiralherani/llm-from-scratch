# تسليم CH30 → CH31 (KV Cache)

الوزن artifacts/ch28_grpo.ckpt؛ SHA الملف b45c65dcfa22110d801929eb63f02fe7384491b38f3845737f7c94271ab3e1a5، SHA أوزان النموذج a6b0647be7ce7ef6c3bb426f076d626252180bcc3e5a4cfa0436eae4fd730ab5. لا تغيير أو اختيار جديد.

المسار المرجعي src/arabic_llm/inference_engine.py وsrc/arabic_llm/sampling.py. فصل next_logits يسمح ببناء cache إضافي؛ لا تعدّل التاريخي. تخزين K بعد RoPE وV، لا Q، لكل طبقة، بمواضع مطلقة صحيحة ودون تكرار RoPE على K المخزن. شكل [B,H_kv,T,D_head] لكل K/V لكل طبقة، لا H_q. GQA وmask واعٍ بـprefill/decode/chunk، لا قناع مربع تلقائي عند اختلاف Q/K. حدود السياق وreset بين الطلبات.

بوابة CH31: parity logits وIDs مع full-prefix بنفس البذور والإعدادات؛ أطوال وchunks وbatches والأخطاء/reset؛ لا تعديل للأوزان أو المرمز، لا تقييم test أو انتقاء أو claims جودة. خط أساس 168 مسار val: 354 forward و17,899 token positions full prefix (ليست زمنًا)، كلها EOS وscore=0. ميّز prefill وdecode، وقس الزمن والذاكرة عند إجراء مقارنة؛ لا تدّع تسارعًا من عدد المواضع وحده.
