# بطاقة النموذج الأساسي التعليمي — Tiny Frozen CH23

النوع: decoder-only autoregressive Transformer؛ 147,776 معلمة فريدة، V=768، C=128، d=64، طبقتان، Q=4، KV=2، رأس 16، FFN=192. RMSNorm / RoPE / GQA / SwiGLU. مرمز Byte-BPE الذي بُني من الصفر في CH01–02، ووثائق تعليمية عربية وإنجليزية أصلية من عقد CH04؛ لا تدريب على مكتبة خارج العينة المجمدة.

الأوزان: artifacts/ch23_pretrained.ckpt، SHA-256=6ba366c843259fc90214cd70d19788e6af9e768edb67bd388f79dc9538fe13d5، 1,808,097 بايت. حاوية بيانات JSON وموترات خام دون pickle؛ تحقق من سلامة الملف والربط وفق CH21. تتضمن حالة النموذج وAdamW والجدولة والمؤشر وRNG، وليست ضمانًا أمنيًا مطلقًا.

التدريب من تهيئة عشوائية seed=2028، FP32 CPU، خيط واحد، 12 حقبة و94 تحديثًا ناجحًا، 138,264 هدف تدريب متكرر. اختيار val NLL دون استعمال test. الوثائق قصيرة ومحدودة المواضيع، والنموذج ليس LLM إنتاجيًا أو مساعدًا محاذى؛ الإكمال قد يكون مكررًا أو غير نحوي أو غير صحيح UTF-8. لا تعتمد عليه في الإجابات والقرارات. Reference Frozen الأكبر لم يدرب هنا.

التقييم: artifacts/ch23_train_report.json وartifacts/ch23_heldout_report.json. التشغيل: `python scripts/run_ch23.py --generate-from artifacts/ch23_pretrained.ckpt`. عند الانتقال إلى SFT نحمل الأوزان بعقد جديد ولا نخلط test المجمد مع التعليمات.
