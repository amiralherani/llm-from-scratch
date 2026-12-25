# CH24 — عقد قالب المحادثة وبيانات التعليمات

- S05/CH24 v0.1.0؛ S05 مفتوحة حتى CH29؛ الأوزان هي CH23 الأصلية دون تحديث، V=768 وC=128. لا إعادة fit للمرمّز أو توسعة Embedding.
- قالب الإصدار 1: BOS=257 مرة واحدة، عناوين system/user/assistant مرمزة مستقلًا، محتوى UTF-8 مرمّز مستقلًا، EOS=258 نهاية كل رسالة، PAD=256 للحشو فقط. نظام اختياري أولًا؛ user/assistant بالتناوب؛ المحادثة المكتملة تنتهي assistant؛ prompt ينتهي user ورأس assistant مفتوح.
- رؤوس prefix-free؛ الفك على حدود IDs الفعلية لا النص المرئي، UTF-8 strict وcanonical re-encode. خزّن spans نصف مفتوحة وrole/kind/message_index. تحقق بنيوي لا ضمان أمان prompt injection أو التزام سلوكي.
- لا اقتطاع؛ طول المحادثة الكاملة أو prompt ≤128 مع كل التأطير. عرض X/Y بإزاحة +1، [B,T]؛ metadata على y؛ مرشحات assistant content/EOS فقط، مع الاحتفاظ بجميع الأهداف الصحيحة. PAD target=-100، pad role/kind/position/segment=-1، no cross-chat packing. لا SFT loss أو backward أو update حتى CH25.
- 40 محادثة تعليمية أصلية (20 عربية، 20 إنجليزية، 20 مجموعات ثنائية)، تدريب28/تحقق6/اختبار6. مجموعات غير متداخلة؛ تحقق نصي مطبع من تكرار الطلبات والمحادثات وبصمات corpus السابق، لا ادعاء كشف إعادة الصياغة الدلالية.
- ملفات DATA وmanifest في data/ch24. كل split له encoding JSONL منفصل. roundtrip كامل وموجه لكل 40، لا forward على val/test. فحص وزن CH23 فعليًا على مثالين train؛ shape [2,29,768]، max_abs_diff=0 على المواقع الصحيحة مع صف مفرد، 0 updates، fixed hash.
- configs/data/ch24.json يربط tokenizer والmanifest وcheckpoint وتقرير CH23. بعد إغلاق هذا الفصل لا تغيّر split أو قالب أو بصمة ضمنيًا. CH25: تحميل أوزان CH23، إنشاء optimizer/schedule مستقل، تدريب assistant-only على train وتقويم val؛ لا اختبار CH23 المحجوز أو instruction test في tuning.
- الأدلة: artifacts/ch24_report.json وch24_chat_template.json وch24_*_encodings.jsonl وch24_independent_audit.json؛ خمسة ملفات byte-identical في replay و61 اختبارًا جديدًا؛ لا دليل جودة أو CUDA أو تدريب جديد.
