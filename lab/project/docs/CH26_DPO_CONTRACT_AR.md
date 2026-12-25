# عقد CH26 — DPO الأساسي

## الحدود
- نموذج Tiny Frozen من CH25؛ 147,776 معاملًا، V768، سياق128، RMSNorm، RoPE، GQA، SwiGLU. CPU FP32.
- وزن البداية للسياسة والمرجع هو ملف SFT نفسه بالبصمة، ومرجع مستقل مجمّد eval مع no_grad. لا مشاركة تخزين ولا محسن للمرجع.
- 40 زوجًا عربيًا/إنجليزيًا (24/8/8)، اختيارات تعليمية مؤلفة؛ موجه مطابق في الزوج، CH24 framing، قناع لمحتوى الاستجابة ونهاية الدور، لا assistant سابق في prompt. test schema/hash فقط.
- summed sequence logp وDPO loss -logsigmoid(beta*(policy_gap-reference_gap)), متوسط على الأزواج. لا normalization بالطول أو exp(loss) كتقدير PPL. دقة margin بتعادل نصف فوز. لا KL كامل مقاس.

## التدريب
- beta=.2؛ 16 حقبة، batch=4، accum=2، 48 نافذة مخططة، 384 تعرضًا لزوج. AdamW جديد؛ LR .0005 إلى .00005، warmup4، grad clip .5، decay .01. FP32 CPU.
- النوافذ المجمعة موزونة بعدد الأزواج. numerical skip لا يقدّم الساعة. Fail closed عند خلل البنية أو المرجع أو بداية غير منتهية. لا ضمان hardware rollback.
- تقييم ثابت train/val baseline وبعد كل حقبة؛ الاختيار أقل Val loss في الحقب المدربة (أقدم عند التعادل). لا tuning على test؛ لا توليد كأساس للاختيار.

## حاوية DPO
- DPOBinding يحدد ModelConfig، tokenizer، template، manifest، fingerprint، SFT checkpoint، reference model digest، DPO config، beta والحقبة والتحديثات وأقل خسارة val.
- save_dpo_checkpoint / load_dpo_checkpoint يستخدمان ZIP/JSON/raw CH21، الأسماء والأشكال والنوع والبصمات وأوزان finite. توقع مستقل لا يستخرج من الملف ذاته.
- وزن سياسة فقط؛ لا optimizer / RNG / schedule / reference tensors، ولا استئناف. لا pickle.
- ليس ضمانًا لصحة الجواب أو الأمان أو التعميم. تقرير التدريب وبطاقة النموذج يوثقان المقاييس والأخطاء الفعلية.
