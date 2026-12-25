# عقد CH27 — المكافأة الحسابية القابلة للتحقق

## مصدر المسألة
- ArithmeticSpec(operation, operands) كائن ثابت؛ معاملان صحيحان في [-99,99]، add/sub/mul/exact_div. القسمة على غير صفر وبناتج صحيح. الإجابة تحسب من العمليات المعلنة لا من موجه أو جواب مولد. لا eval/exec.
- RLVRRecord يربط العملية والمعاملات والنتيجة والموجه المشتق؛ مجموعة واحدة للمسألة الثنائية؛ فصل المفاتيح التبادلية وتطابق JSON وmanifest SHA. 24 train/8 val/8 test؛ test schema/hash فقط، بلا tokenizer أو forward. المطابقة المعجمية ليست إثبات استقلال دلالي.

## صحة الناتج
- score_answer(text,spec,utf8_valid,completed) للمختبر؛ score_completion(tokenizer, generated_ids, spec, stop_reason) في التوليد الحقيقي. RewardResult(reward, reason, parsed, expected).
- جواب واحد بصيغة integer canonical: 1–4 أرقام من مجموعة واحدة (ASCII/Arabic-Indic/Extended Arabic-Indic)، قيمة مطلقة ≤9801، '-' ASCII اختيارية، لا + ولا أصفار بادئة ولا -0. ASCII space/tab/CR/LF الخارجية فقط. لا تطبيع Unicode شامل، لا نص إضافي، حجم UTF-8 ≤64 بايت. قيد التوليد 8 رموز، وقيد المتحقق العام 65 رمزًا شامل EOS.
- generated_ids أصلية لا النص المعروض: PAD/BOS/خارج V/نوع غير integer أو EOS داخلي أو اختلاف EOS/status رفض invalid_tokens؛ توقف غير EOS ومطابق للحالة incomplete؛ UTF-8 غير سليم invalid_utf8؛ خروج عن شكل العدد malformed؛ عدد صالح لكنه غير مطابق incorrect؛ صالح ومكتمل ومطابق correct.
- reward=1 فقط لــ correct، وإلا صفر. لا تنفيذ نص ولا I/O في المتحقق. لا fallback جزئي. الإدخال الموثوق spec/IDs وحالة التوقف من المولد، لا ادعاءات النص. ليست آلية عزل لتنفيذ برامج غير موثوقة؛ لا برامج تُنفّذ أصلًا.
- الموجه يطلب العدد الصحيح فقط؛ قواعد parser أدق من النص الظاهر. قد يرفض صياغات بديلة صحيحة رياضيًا، لذلك النتائج تختبر العقد لا جميع الإجابات الصحيحة بشريًا.

## القياس
- الأوزان السابقة دون تغيير: CH23 base، CH25 SFT، CH26 DPO المختار. CPU FP32، سياق128، V768. لكل سجل train/val: greedy و4 عينات T1/full allowable distribution مع منع BOS/PAD، max_new_tokens=8؛ نفس البذرة لكل سجل/ترتيب عبر الأوزان، لا تعديل للمسائل بعد النتائج.
- العدد المخطط 480 محاولة =3×32×5. تقارير reason والتوزيع حسب النموذج/split/method؛ مجموعات العينات mixed/all-zero/all-one. الحساب لا يعني تدريب policy.
- CH28 candidate: SFT/DPO فقط؛ أكبر عدد مجموعات train sampled ذات تباين، ثم عدد الصحيح، ثم SFT. لا اختيار وفق val أو test. ليس معيار تفوق لغة أو حساب عام. log-probs اللاحقة تستخدم الدعم نفسه المسموح (BOS/PAD محظوران) وتفرق بين greedy وsampling.
- مقياس الصحة لا يكشف سلاسل التفكير أو يثبت تعميمًا. لا ادعاء GRPO أو RL training قبل الفصل 28.
