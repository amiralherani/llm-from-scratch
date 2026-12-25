# تسليم CH33 → CH34 — Evaluation Harness

- الهدف الأصلي artifacts/ch28_grpo.ckpt SHA b45c65dcfa22110d801929eb63f02fe7384491b38f3845737f7c94271ab3e1a5، model SHA a6b0647be7ce7ef6c3bb426f076d626252180bcc3e5a4cfa0436eae4fd730ab5؛ draft artifacts/ch32_int4.ckpt SHA d5fbaee845d8cab2b72ccb8ce29cf6c1bc7b66ff8fad7ab92f84925c61644e2c، model SHA 3d4408e7a443e63278811102f6af20322083b99f3c1753b3969e87f4735743d7.
- حافظ على النموذج والمرمّز وCH30/31/32/33. لا تحسين أو اختيار في test المستهلك CH27.
- CH34: تقييم موحد، schema versioned ومجموعة held-out جديدة أصلية مستقلة قبل النتائج، تقسيم group-wise، حراسة تلوث وhashes، دقة/تغطية/توقف/invalid outputs، NLL/PPL للنصوص إن سمح العقد، مقاييس عربية/إنجليزية، اختبارات أمان بسيطة دون ادعاء مواءمة.
- افصل التوليد عن إعادة قياس السجلات، سجل budget وكل فشل/timeout/عدم اكتمال، قارن الموجه والبذور والوزن نفسه. لا انتقاء من test أو تعميم من عينة صغيرة.
- فصل gate جودة النموذج عن gate سلامة الهندسة. حافظ على فروق forward/positions/time/bytes.

بوابة CH33: 168 val، 8/8 greedy exact، 114/160 sampled IDs، 342/348 قبول، 3 رفض/تصحيح، 6 discard لكل cache، 0 bonus فعلي، 171 target و519 draft، 17,502 موضعًا، 55,296 B أقصى combined KV؛ 0 صحيح. قياس greedy CPU 61.18/144.34ms (أبطأ 2.36×، same outputs). 1,502 اختبارًا (1,501 نجاحًا، 1 CUDA متخطى)، 3/3 replay حرفي، 36 حالة Fraction TV=0، كامل قرارات full-prefix متطابقة؛ لا أوزان جديدة. artifacts/ch33_report.json، ch33_qa.json وch33_benchmark.json. لا تستخدم اختيار الطريقة من test؛ CH34 يفصل نتائج الجودة من سلامة محرك التوليد.
