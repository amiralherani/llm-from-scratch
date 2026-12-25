# عقد CH33 — Speculative Decoding

- الهدف GRPO FP32 الموروث CH28/CH31؛ المسودة CH32 INT4 بعد فكها إلى FP32، مستقلة عن الهدف وتحمل المرمّز والمعمارية نفسها. اختيار ثابت تعليمي، لا انتقاء على val/test؛ لا وزن جديد ولا تدريب.
- CPU FP32 sdpa_math، single request، السياق المشترك، لا PAD/BOS في التوليد. gamma=4 للتجربة. لا تفترض أن INT4 runtime أرخص من FP32.
- q,p توزيعان بعد كافة مرشحات SamplingConfig. greedy argmax؛ sampling قبول min(1,p[x]/q[x]) وu<alpha، ثم تصحيح normalize(max(p−q,0)) عند أول رفض. q[x]=0 خطأ. إذا قُبل الكل يمكن إصدار bonus من p التالية بشرط EOS/السياق/الميزانية.
- عند رفض الرمز i تبقى السابقة الملتزمة والمقترحات المقبولة قبله؛ لاحقة المرشحات بما فيها المرفوض تُقص من caches المستقلتين. التحقق يستعمل logits التي تتنبأ بالرمز المتوقع، لا logits الصف ذاته بعد إدخاله.
- RollbackKVCache.truncate(n) ينسخ بادئة K/V إلى تخزين مستقل مضغوط ويتحقق من revision. n=0 reset. لا تعديل CH31، لا مقاطع أو مشاركة متزامنة.
- تتبع كل forward ومواضع الإدخال الفعلية منفصلين، proposal/accept/discard/correction/bonus/rollback/cache. nbytes هو حمولة K/V فقط، لا RSS ولا المؤقتات.
- تحقق greedy بالـIDs مقابل CH31. لا نطلب تطابق sampled paths لنفس seed؛ السحب من q وuniform وresidual يغير RNG. البرهان في الحساب المثالي؛ اختلاف FP32 قد يغير التوزيع العددي، ولا يستدل على تطابق توزيعي للـLLM من 160 عينة.
- val موروثة فقط، نفس 168 إعدادًا/بذرة، لا tuning/test جديد. زمن منفصل لنفس greedy outputs على CPU؛ لا تعميم إلى GPU.
