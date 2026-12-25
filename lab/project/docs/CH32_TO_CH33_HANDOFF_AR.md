# تسليم CH32 → CH33 (Speculative Decoding)

- الأصل artifacts/ch28_grpo.ckpt SHA-256 b45c65dcfa22110d801929eb63f02fe7384491b38f3845737f7c94271ab3e1a5، model SHA a6b0647be7ce7ef6c3bb426f076d626252180bcc3e5a4cfa0436eae4fd730ab5، مسار اختيار زمني. حافظ على الأصل وملفات CH32 المكممة.
- الهدف المفضل CH33: التحقق من greedy speculative decoding أولًا، ثم sampling مع قاعدة min(1,p/q) وتوزيع التصحيح max(p-q,0) وإصدار bonus token إذا قُبلت كل المقترحات. لا تدّع التكافؤ إذا نفذت greedy فقط.
- افصل draft عن target ولا تختَر draft من الأداء على test؛ يمكن اختيار نسخة INT4 من المصدر وفق قاعدة مسبقة للتعليم أو نموذج مصغر مستقل. تساوي tokenizer/vocab وchat framing إلزامي.
- قياس عدد forward للهدف وللمسودة، tokens المقترحة/المقبولة، التسارع الزمني منفصل، لا اعتبار قبول التوكن تحسين جودة. التعامل مع rollback للـKV عند رفض المقترح، EOS والسياق. CH31 لا يدعم rollback الجزئي داخليًا؛ استحدث مسارًا مستقلًا أو أعد بناء cache بوضوح وقِس ثمنه.
- لا تقييم جديد على test المستهلك، لا تدريب أو تغيير الأوزان. تحقق رياضي على توزيعات صغيرة، واختبارات logits/IDs على val الموروثة، لا claim توزيع من عينات قليلة.

بوابة CH32: INT8 payload 167,168 B، file 179,750 B، SHA-256 186f65852594d30ca05edc920b01096f5de2991273e8f61e2b9368fc1af5a21a؛ INT4 payload 93,440 B، file 106,013 B، SHA-256 d5fbaee845d8cab2b72ccb8ce29cf6c1bc7b66ff8fad7ab92f84925c61644e2c. بصمات model المستعاد INT8 01c02c83216baab56ef406a8866c6b6d0bd0f9a5dcd5e1425bd2043491b12e5d؛ INT4 3d4408e7a443e63278811102f6af20322083b99f3c1753b3969e87f4735743d7. 168/168 و160/168 تطابق IDs مع الأصل؛ 0 صحيح؛ 1,445 اختبارًا (1,444 نجاحًا و1 CUDA متخطى)، 5/5 replay. التخزين مكمم، تنفيذ fp32؛ لا تفترض أن INT4 draft أسرع من target دون قياس.
