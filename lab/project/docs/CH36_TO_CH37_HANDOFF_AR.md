# CH36 → CH37 — بداية المشروع الختامي S07
**S06 مغلق بعد اجتياز بوابة الفصل. S07 لم ينفذ بعد.**
- Tiny Frozen ضعيف على CH29/34/35. لا تستخدم test التاريخي لاختيار hyperparameter أو وزن. CH28 GRPO نقطة تاريخية لا «أفضل نموذج». جميع Base/SFT/DPO/Bootstrap/GRPO محفوظة.
- CH37: اجمع مسار العينة المصرح بها → tokenizer → model config → تدريب smoke مصغر → checkpoint وتحميل → استدلال وتقييم في بيئة نظيفة. سجل الأدلة وافصل مسار smoke عن وزن الطالب الفعلي. لا تبدأ CH38 تلقائيًا أو تدخل المكتبة الكبيرة دون تراخيص وفصل البيانات. CPU ثابت وGPU حسب التوفر. لا تعديل غير موثق للفصول السابقة.
- CH36: L2 d64 Hq4 Hkv2 Dh16 V768 context128، RMSNorm/RoPE/GQA/SwiGLU/weight tying، 147776 معلمة. ملف SHA b45c65dcfa22110d801929eb63f02fe7384491b38f3845737f7c94271ab3e1a5 وtensor SHA a6b0647be7ce7ef6c3bb426f076d626252180bcc3e5a4cfa0436eae4fd730ab5. توسعة الأحجام تحتاج إعدادًا وتدريبًا مثبتًا.
- CH36: 8/10 HTTP200 و2/10 HTTP422، 18 قرار greedy و319 موضع cache مقابل 587 full-prefix، 63,488 B قمة مخزنة. HTTP fixture 200/504/200 و24/24 assertions عملية. لا ادعاء جودة أو sandbox أو hard realtime أو إنتاجية.
- CH37–40: استنساخ البيئة وend-to-end، تدريب نهائي بعينة موثقة، ضبط ومقارنة heldout جديدة مقفلة، بطاقة نموذج وبيانات وإعادة الإنتاج وإصدار كامل. اقرأ docs/S06_CLOSURE_AR.md وbook/MASTER_ROADMAP_AR.md.
