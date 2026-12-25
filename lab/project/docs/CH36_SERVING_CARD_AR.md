# بطاقة الخدمة — CH36 / S06
**23 ديسمبر 2026 | البروتوكول 1**
- استدلال تعليمي محلي، عربية/إنجليزية، CPU FP32، greedy، استرداد عملية عند الفشل.
- CH28 GRPO التاريخي، 147,776 معلمة، L2/d64/Hq4/Hkv2/Dh16/V768/ctx128؛ 591104 بايت FP32. SHA الملف b45c65dcfa22110d801929eb63f02fe7384491b38f3845737f7c94271ab3e1a5 وموترات a6b0647be7ce7ef6c3bb426f076d626252180bcc3e5a4cfa0436eae4fd730ab5.
- 10 طلبات سياقية مجمدة عبر HTTP: 8 HTTP200 و2 HTTP422؛ 8 EOS وUTF8 صالحة، 18 توكنًا/18 forward، 319 موضعًا (309 prefill/10 decode)، قمة KV مخزنة 63,488 B. تكرار مطابق، لا تدريب أو استخدام historical test. full-prefix: 18/18 و587 موضعًا؛ أدنى فرق top1/top2 0.26884031295776367.
- أجاب النموذج "13" عن 8+9؛ خاطئ. نجح النقل لا المعرفة. سجل الطلبات ليس benchmark معرفة.
- 3 طلبات fixture عبر HTTP: 200/504/200؛ .25s على نوم 5s، E2E .25325s، عامل سابق انتهى ثم PID جديد. 24 تحققًا إضافيًا على عامل اختبار مستقل: .4s على نوم 30s، startup .75s، FIFO/overflow/close. لا تعطل وزن حقيقي. ليست ضمان latency صارمًا.
- startup الأول 5.39859s يشمل بدء العملية وتحميل lineage والتحقق، ثم احتفاظ بـGRPO فقط؛ ليس قياس وزن مستقل.
- لا tensor batching/streaming/TLS/auth/GPU validation/OS sandbox أو نشر عام. 127.0.0.1. لا استدعاء أدوات؛ CH35 منفصل. لا ضمان لسرية محتوى مستخدم محلي.

انظر docs/CH36_SERVING_CONTRACT_AR.md وREADME_AR.md. ملف ch36_timing.json مشاهدات، ch36_process_fixture.json سجل PID/زمن/assertions. التدقيق ومرجع full-prefix في artifacts.
