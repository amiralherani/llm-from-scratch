# عقد التكامل CH19 — التحديث والجدولة
- المرجع المعماري: PackedDecoderLM، CH18، نفس ملفات model_config والمُرمِّز المجمد.
- ReferenceAdamW يرث Optimizer؛ dense FP32/64، حالات مستقلة لكل معامل فريد، مصحح الانحياز بعدد التدرجات الموجودة، decay مفصول، مرشحات مفحوصة قبل التثبيت. لا sparse/AMP/fused. لا نقل حالة بين PyTorch والتنفيذ المرجعي؛ اختبار round-trip داخل المحسن نفسه.
- WarmupCosineSchedule ثابت بالإعداد N/W/peak/min، lr_at(k) يبدأ من 1. الخطوة W عند peak، N عند min إن N>1، N=1 عند peak. مع W=0 تبدأ 1 عند peak. لا warm restarts.
- PretrainEngine.train_step(batch): train فقط، NLL المتوسط على الأهداف الصالحة؛ backward، معيار عالمي، LR قبل التحديث؛ تقدم العداد بعد نجاحه. StepMetrics(update,lr,target_count,sum_nll,mean_nll,grad_norm).
- train_epoch(loader): Sized، لا قطع الحقبة عند انتهاء الجدول، عد الصفوف في PackedDataset؛ EpochMetrics.steps, target_count, sum_nll, mean_nll, first_update, last_update. الخطوات الناجحة قبل مخالفة لاحقة تبقى مثبتة.
- evaluate_packed(model,batches) val فقط، دون تدرج أو تحديث، استعادة أنماط الوحدات. EvalMetrics(target_count,sum_nll,mean_nll,perplexity,batches). مجموع NLL / مجموع الأهداف.
- ترقيم التحديث العالمي مستقل من حالة المحسن لكل موتر؛ completed_updates ليس استئنافًا كاملًا للملفات أو RNG. CH20 يفصل micro-batch عن التحديث الحقيقي ويضيف AMP/accumulation/clipping؛ CH21 مسؤول عن الاستئناف.
- المحسن التعليمي يجمع مرشحات التحديث ثم يثبتها بعد التحقق؛ لا ضمان rollback عتادي أو لمُحسّن خارجي. لا ضمان تغطية دلالية للبيانات المخصصة غير الموثوقة.
- بوابة الإصدار: 70 اختبارًا جديدًا، 861 تراكميًا، 120 زوج تحديث، Decimal مستقل + finite difference في 20 إحداثيًا، إعادة ملفات التقرير والسجل. CPU فقط؛ لا استنتاج جودة لغوية أو سرعة GPU.
