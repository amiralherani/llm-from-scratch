# صناعة النماذج اللغوية الكبيرة من الصفر

## S07 / CH40 — الإصدار التعليمي الكامل 1.0.0
**23 ديسمبر 2026 | 40/40 فصلًا | S01–S07 مكتملة تأليفًا وتنفيذًا تعليميًا. ليس نموذجًا إنتاجيًا.**
[الفصل 40](book/CH40_AR.md) | [أطلس الأربعين فصلًا](docs/CH40_CURRICULUM_ATLAS_AR.md) | [بطاقة النموذج](docs/CH40_MODEL_CARD_AR.md) | [مختبر الطالب](docs/CH40_STUDENT_LAB_AR.md)

السلالة النهائية CH38→CH39: 918656 معلمة، V1024 وسياق256، L4/d128/GQA4:2/RoPE/RMSNorm/SwiGLU384. Base وSFT وDPO من أوزان الطالب، 298 تحديثًا فعليًا في CH38/39. لا تدريب في CH40 ولا اختيار مرحلة تلقائيًا. المعيار الصارم 0/24 لكل مرحلة و0/6 schema؛ الوزن المرجعي 15.7M لم يدرَّب لغويًا. 12 طلبًا هندسيًا و3 رفض سياق، أدوات مضيف ثابتة منفصلة دون تنفيذ مخرجات النموذج. مرجع مستقل NumPy FP64: 72/72 سلسلة، 1318/1318 قرار greedy، 1044 هدف جواب، max mean NLL delta 7.35e-6. 1921 اختبارًا إجماليًا (1920 نجاحًا، 1 CUDA skip). strict replay CH39 في المضيف الجديد توقف عند baseline لاختلاف البايتات؛ التقييم الحالي بنفس الوزن طابق القرارات والنتائج، 0/3 ملفات stage متطابقة بايتًا، max mean NLL delta 1.3364e-6. لا ادعاء حتمية عبر المنصات.
 
استخدم قفل CH37 وNumPy الاختياري وفق الفصل 40، والـvenv خارج شجرة الإصدار.
```bash
export PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 ATEN_CPU_CAPABILITY=avx2
python scripts/audit_ch40.py --verify-final-manifest
python scripts/run_ch40.py verify
python scripts/run_ch40.py generate --stage base --prompt 'مرحبًا، أهلا!' --max-new-tokens 8
python scripts/run_ch40.py tool-demo
python scripts/run_ch40.py smoke
python scripts/verify_ch40_numpy.py --complete --output /tmp/ch40-new-oracle.json
python -m unittest discover -s tests -v
```
هذا إغلاق التأليف الأساسي لا شهادة تحكيم أكاديمي، ولا طبعة Word/PDF معدة للنشر. أوزان ومصادر وتعليمات المشروع كلها في هذه اللقطة. لا يُنسب للسلالة الختامية تنفيذ RLVR/GRPO أو الكم أو الفك التخميني على هذه الأوزان؛ الفصول التاريخية تتضمن تطبيقات مستقلة.

---

## S07 / CH39 — مواءمة النموذج والتقييم المقارن
**S07/CH39 v0.3.0 — 23 ديسمبر 2026.** 39/40 فصلًا. S07 مفتوح.
[الفصل 39](book/CH39_AR.md) | [بطاقة السلالة](docs/CH39_MODEL_CARD_AR.md) | [بطاقة البيانات](data/ch39/DATACARD_AR.md) | [تسليم CH40](docs/CH39_TO_CH40_HANDOFF_AR.md)

نفس قاعدة CH38 وV1024 والسياق256 و918656 معلمة؛ 48 مجموعة أصلية ثنائية اللغة (30/6/12)، SFT 60/12 وDPO 40/8 داخل split، 24 eval. 90/90 SFT و40/40 DPO، 4980 assistant targets و160 عرض زوج، صفر skip. SFT val NLL 7.681291→1.696494؛ DPO val loss .693147→.634487، relative accuracy 4/8، بعد DPO SFT val NLL 2.393543. Base/SFT/DPO strict 0/24 لكل منها، 0/6 tool schema، UTF8 24/24؛ answer NLL 7.904078→1.758335→2.409190، CH38 raw test NLL 5.698155→7.135811→6.960649. لا ترقية جودة ولا tuning على test؛ تجربة محدودة وغير عمياء، لا تنفيذ أدوات. SFT وDPO weights-only، لا تدريب RLVR/GRPO جديد على السلالة. CPU FP32 فقط، wheel lock CH37.

```bash
export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 ATEN_CPU_CAPABILITY=avx2
python scripts/infer_ch39.py --stage base --prompt 'Reply with ZENO only.'
python scripts/infer_ch39.py --stage sft --prompt 'Reply with ZENO only.'
python scripts/infer_ch39.py --stage dpo --prompt 'Reply with ZENO only.'
python scripts/reproduce_ch39.py
python -m unittest discover -s tests -v
```

التدقيق المستقل: 76 موتر FP32 عبر الوزنَين، 130 نافذة، 72 نتيجة وفك IDs، و229 قرار greedy مرجعي. 50 اختبارًا جديدًا، 1881 إجماليًا (1880 PASS، 1 CUDA skip). إعادة تدريب وتقييم 10/10 ملفات byte-identical. التالي CH40: إغلاق وتعليب السلالة التعليمية لا إخفاء نتيجة الفشل الوظيفي.

---

## S07 / CH38 — التدريب المسبق الختامي التعليمي
**S07/CH38 v0.2.0 — 23 ديسمبر 2026.** 38/40 فصلًا. S07 مفتوح.
[الفصل 38](book/CH38_AR.md) | [بطاقة النموذج](docs/CH38_MODEL_CARD_AR.md) | [بطاقة البيانات](data/ch38/DATACARD_AR.md) | [تسليم CH39](docs/CH38_TO_CH39_HANDOFF_AR.md)

100 وثيقة/50 مجموعة أصلية، 70/16/14؛ BPE train-only V1024 (765 دمجًا)، L4/d128/Hq4/Hkv2/Dh32/SwiGLU384/context256؛ 918656 معلمة جديدة. 168/168 تحديثًا، 12 حقبة، 9200 موضع train/حقبة، 110400 عرض هدف، 2235 val. train NLL 6.962800→4.886078؛ val 6.959264→5.718041، أفضل وصفية epoch8 5.650066؛ النهاية مثبتة مسبقًا (إشارة overfit). CH21 checkpoint 11077640B، midpoint resume update85 exact واستكمال منه. تدقيق 765 merge/115 tensor، NLL FP64 مستقل، 76/76 greedy full-prefix/KV، 5/5 UTF8، 2 context rejects، CLI fresh. التوليد ضعيف، لا assistant أو benchmark. لا وزن تاريخي أو ترميز/تقييم test. مرجع 15.7M طيار اصطناعي فقط، لا وزن مدرب. CPU فقط، wheel lock CH37.

```bash
export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 ATEN_CPU_CAPABILITY=avx2
python scripts/ch38_book_examples.py
python scripts/infer_ch38.py --prompt 'في المختبر' --max-new-tokens 24
python scripts/train_ch38.py --output-dir /tmp/ch38-new-run
python scripts/reproduce_ch38.py
python -m unittest discover -s tests -v
```

QA: 1831 اختبارًا (1830 نجاحًا و1 CUDA skip) في مجلد استخراج مستقل، وإعادة تدريب كاملة 8/8 ملفات byte-identical. التالي CH39: المواءمة والتقييم المقارن دون تلويث test. لا تغيّر tokenizer أو config لهذا الوزن.

---

## S07 / CH37 — ولادة النموذج المتكامل
**S07/CH37 v0.1.0 — 23 ديسمبر 2026.** 37/40 فصلًا. S06 مغلق، S07 مفتوح.
[الفصل 37](book/CH37_AR.md) | [بطاقة Smoke](docs/CH37_SMOKE_CARD_AR.md) | [Data Card](data/ch37/DATACARD_AR.md) | [CH38](docs/CH37_TO_CH38_HANDOFF_AR.md)

40 نصًا أصليًا/20 مجموعة AR+EN، 28/6/6؛ BPE train-only V512 مستقل، L2/d64/Hq4/Hkv2/Dh16/SwiGLU192/context128، 131392 معلمة من عشوائي، 14/14 update/6144 أهداف. train NLL 6.250351→6.037127؛ val 6.241532→6.095073. CH21 terminal 1611488B، 4/4 logits وgeneration reload exact، 25/25 greedy full/KV 403→172 positions، HTTP 4×200/2×422 وCLI مطابق؛ 1 UTF8 invalid، نصوص ضعيفة. لا historical weights/test encode/forwards، لا جودة أو CH38 claims. 37 اختبارًا جديدًا، 1782 إجماليًا (1781 PASS، 1 CUDA skip)، 12/12 replay، تدقيق BPE/61 tensors/ledger ومرجع FP64 NLL على 3797 هدف train/val. venv جديدة hash-locked Linux/CPU. wheels ليست مرفقة؛ راجع configs/capstone. لا GPU/Windows.

```bash
export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 ATEN_CPU_CAPABILITY=avx2
python scripts/check_ch37_environment.py
python scripts/reproduce_ch37.py
python scripts/audit_ch37.py --output /tmp/ch37-audit.json
python scripts/verify_ch37_full_prefix.py --output /tmp/ch37-oracle.json
python -m unittest discover -s tests -v
printf '%s' '{"version":1,"request_id":"demo","prompt":"في المختبر","max_new_tokens":8}' | python scripts/serve_ch37.py generate
```

CH38 التالي: تدريب نموذج الطالب وفق عينة وميزانية موثقتين؛ الهدف المرجعي CH01 هو 15,735,168 معلمة عند V8192، ليس منجزًا في CH37. لا تعرض الخدمة للشبكة العامة.

---

## S06 / CH36 — محرك التشغيل وخدمة الاستدلال المحلية
**S06/CH36 v1.0 — 23 ديسمبر 2026.** إغلاق الجزء السادس (CH30–36)، 36/40 فصلًا.
[الفصل 36](book/CH36_AR.md) | [عقد الخدمة](docs/CH36_SERVING_CONTRACT_AR.md) | [بطاقة الخدمة](docs/CH36_SERVING_CARD_AR.md) | [إغلاق S06](docs/S06_CLOSURE_AR.md) | [CH37](docs/CH36_TO_CH37_HANDOFF_AR.md)

JSON v1 صارم، CLI وHTTP loopback، FIFO bounded pending+active، spawn process واحد مع مهلة startup وgeneration وإلغاء فعلي terminate/join/kill عند الحاجة، ردود منظمة واسترداد، model GRPO مجمد. 10 طلبات HTTP فعلية: 8 قبول/2 رفض context، 18 forward/319 موضعًا، 63488 B KV قمة، full-prefix 18/18 و587 موضعًا؛ تكرار مطابق وCLI smoke حقيقي. اختبار timeout اصطناعي HTTP 200/504/200 و24/24 assertion مستقل للعملية والطابور والإغلاق. لا تحديث وزن/اختيار/اختبار تاريخي/أداة خارجية. 60 اختبارًا جديدًا، 1745 إجماليًا (1744 PASS، 1 CUDA skip)، 3/3 replay حرفي، stdlib audit PASS. batch تسلسلي لا tensor batching، لا مهلة queue-age أو hard realtime أو OS sandbox أو إنتاجية، أو اختبار GPU/Windows. إجابة 8+9 هي 13 خاطئة، نجاح هندسي لا جودة.
 
```bash
export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 ATEN_CPU_CAPABILITY=avx2
printf '%s' '{"version":1,"request_id":"demo","prompt":"What is 8 + 9?","max_new_tokens":12}' | python scripts/serve_ch36.py generate
python scripts/reproduce_ch36.py
python scripts/audit_ch36.py --output /tmp/ch36-audit.json
python scripts/verify_ch36_full_prefix.py --output /tmp/ch36-oracle.json
python scripts/verify_ch36_process.py --output /tmp/ch36-process.json
python -m unittest discover -s tests -v
```

التالي CH37: دمج المشروع الختامي end-to-end في بيئة نظيفة. لا تعرض خدمة CH36 على شبكة عامة.

---

## S06 / CH35 — استدعاء الأدوات وحلقة الوكيل
**S06/CH35 v0.6.0 — 23 ديسمبر 2026.** الجزء السادس مفتوح (CH30–36).

[الفصل 35](book/CH35_AR.md) | [عقد الأدوات](docs/CH35_TOOL_CALLING_CONTRACT_AR.md) | [بطاقة الوكيل](docs/CH35_TOOL_AGENT_CARD_AR.md) | [CH36](docs/CH35_TO_CH36_HANDOFF_AR.md)

JSON v1 مغلق، add/mul/lookup نقية محلية، policy ثابتة منفصلة وقيود سياق/رموز/استدعاءات/أدوار، وledger منشأ host_tool داخل رسالة CH24 user اصطناعية. 31/31 fixture و11 تنفيذًا محليًا، 6 final؛ 8 جلسات GRPO فعلية، 0 tool/0 final/0 joint، 7 schema و1 json، 15 forward/575 موضعًا، 37,888 B peak stored KV؛ مرجع full-prefix 15/15 و1,071 موضعًا. لا تدريب أو external calls أو test تاريخي. لا sandbox OS أو timeout جدار، ولا ادعاء قدرة نموذج أو أمان شامل.
103 اختبارًا جديدًا؛ 1,685 تراكميًا (1,684 نجاحًا، 1 CUDA متخطى)، 4/4 replay حرفي، stdlib audit PASS. إصلاح توافقي واحد للاختبار القديم test_ch34_data (mkdir exist_ok) لوجود data/ch35؛ لا تعديل المنطق أو نتائج CH34.

```bash
export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 ATEN_CPU_CAPABILITY=avx2
python scripts/reproduce_ch35.py
python scripts/audit_ch35.py --output /tmp/ch35-audit.json
python scripts/verify_ch35_full_prefix.py --output /tmp/ch35-oracle.json
python -m unittest discover -s tests -v
```

التالي CH36: CLI وخدمة محلية، batching وحدود السياق وtimeouts.

---

## S06 / CH34 — منظومة تقييم النماذج
**S06/CH34 v0.5.0 — 23 ديسمبر 2026.** الجزء السادس مفتوح (CH30–36).
 
[الفصل 34](book/CH34_AR.md) | [عقد التقييم](docs/CH34_EVALUATION_CONTRACT_AR.md) | [بطاقة النموذج](docs/CH34_MODEL_EVALUATION_CARD_AR.md) | [CH35](docs/CH34_TO_CH35_HANDOFF_AR.md)
 
Holdout جديدة مجمدة 24 سؤالًا/12 مجموعة ثنائية، 8 مقاطع؛ 13,952 مقارنة لفظية مع 16 ملفًا سابقًا، 480 داخلية، لا exact/near عند .65. 6 أوزان مشتركة المعمارية، 144 توليدًا و48 text، جميعها مسجلة؛ 0 صحيح (141 invalid،2 incorrect،1 incomplete)، 22/24 فارغًا في GRPO/INT8/INT4. PPL base 173.35، SFT 256.04، DPO 250.16، GRPO 884.49، INT8 889.97، INT4 1036.27. لا انتقاء أو تدريب، لا ادعاء جودة أو تسريع. 80 اختبارًا جديدًا؛ 1,582 تراكميًا (1,581 ناجحًا،1 CUDA متخطى)، 4/4 replay حرفي، تدقيق stdlib وfull-prefix 247 greedy و3,294 NLL (max Δ2.164e-6) PASS.
 
```bash
export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 ATEN_CPU_CAPABILITY=avx2
python scripts/reproduce_ch34.py
python scripts/audit_ch34.py --output /tmp/ch34-audit.json
python scripts/verify_ch34_full_prefix.py --output /tmp/ch34-oracle.json
python scripts/benchmark_ch34.py --output /tmp/ch34-benchmark.json
python -m unittest discover -s tests -v
```
 
التالي CH35: Tool calling، schema/validator/allowlist.
 
---

## S06 / CH33 — فك الترميز التخميني
**S06/CH33 v0.4.0 — 23 ديسمبر 2026.** الجزء السادس مفتوح (CH30–36).

[الفصل الثالث والثلاثون](book/CH33_AR.md) | [عقد التخميني](docs/CH33_SPECULATIVE_CONTRACT_AR.md) | [التسليم إلى CH34](docs/CH33_TO_CH34_HANDOFF_AR.md)

Target GRPO FP32 + draft INT4 مستعادة FP32 من CH32، gamma4، قناع causal وKV rollback مستقل، greedy verify، sampled rejection min(1,p/q) وresidual، bonus، RNG محلي مفصول، ميزانيات EOS/context. لا تعديل الأوزان أو التدريب أو test جديد.

168 توليدًا val؛ 8/8 greedy exact، 114/160 sampled IDs مثل التاريخ، 342/348 accepted (98.28%)، 3 corrections و6 discarded، لا bonus فعليًا (مغطى بالاختبارات). 171 target و519 draft forward، 17,502 موضعًا إجماليًا؛ مرجع CH31 354/8,586، مرجع حسابي بطول CH33 345/8,577. 0 صحيح. 8 greedy requests مطابقة الزمن CPU: 61.18ms مقابل 144.34ms، التخميني أبطأ 2.36×؛ لا GPU/إنتاجية.

57 اختبارًا جديدًا؛ 1,502 تراكميًا (1,501 نجاحًا و1 CUDA متخطى). 3/3 replay حرفي، stdlib audit PASS، تعداد Fraction كامل 36 حالة/450 تسلسلًا TV=0، مرجع full-prefix لجميع القرارات 329 uniforms/alpha sampled و16 greedy كل نموذج، 332/332 draft draws و3/3 correction؛ max alpha Δ3e-9. لا ادعاء تساوي FP32 العام أو جودة.

```bash
export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 ATEN_CPU_CAPABILITY=avx2
python scripts/reproduce_ch33.py
python scripts/audit_ch33.py --artifacts artifacts --output /tmp/ch33_audit.json
python scripts/verify_ch33_distribution.py --output /tmp/ch33_math.json
python scripts/verify_ch33_real_trace.py --output /tmp/ch33_trace.json
python scripts/benchmark_ch33.py --output /tmp/ch33_timing.json
python -m unittest discover -s tests -v
```

التالي CH34: Evaluation Harness.

---

## S06 / CH32 — تكميم الأوزان INT8/INT4
**S06/CH32 v0.3.0 — 23 ديسمبر 2026.** الجزء السادس مفتوح (CH30–36).

[الفصل الثاني والثلاثون](book/CH32_AR.md) | [عقد التكميم](docs/CH32_QUANTIZATION_CONTRACT_AR.md) | [التسليم إلى CH33](docs/CH32_TO_CH33_HANDOFF_AR.md)

PTQ متماثل group32، scales FP32، offset codes (INT4 اثنان/بايت)، 15 مصفوفة و5 متجهات FP32؛ حاويتان جديدتان من المصدر الثابت CH28 مع الحفاظ على tying. أصل payload 591,104 B؛ INT8 167,168 B (3.536×)، INT4 93,440 B (6.326×). الملفات 599,116→179,750/106,013 B. تحميل يفك التكميم إلى FP32؛ لا integer GEMM ولا ادعاء تسارع أو ضغط RAM.

336 توليدًا على val: تطابق IDs مع CH31 INT8 168/168 وINT4 160/168، جميع stops/rewards ثابتة وصفر صحيح. 6,594,048 logits لكل بديل، RMSE 0.013876/0.290717، Top-1 100%/91.195% على المسار الثابت. cached/full parity ضمن tol. لا test جديد أو تدريب أو انتقاء.

46 اختبارًا جديدًا، 1,445 تراكميًا (1,444 نجاحًا و1 CUDA متخطى). 5/5 ملفات حرفية عند replay بما فيها الوزنَين؛ مدققان stdlib مستقلان يتحققان من الأكواد والمقاييس وبصمات إعادة الاستعادة.

```bash
export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 ATEN_CPU_CAPABILITY=avx2
python scripts/reproduce_ch32.py
python scripts/audit_ch32.py --artifacts artifacts --output /tmp/ch32_audit.json
python scripts/verify_ch32_packing.py --artifacts artifacts --output /tmp/ch32_pack.json
python -m unittest discover -s tests -v
```

التالي CH33: speculative decoding وdraft/target.

---

## S06 / CH31 — ذاكرة المفاتيح والقيم (KV Cache)
**S06/CH31 v0.2.0 — 23 ديسمبر 2026.** الجزء السادس مفتوح (CH30–36).

[الفصل الحادي والثلاثون](book/CH31_AR.md) | [عقد KV](docs/CH31_KV_CACHE_CONTRACT_AR.md) | [التسليم إلى CH32](docs/CH31_TO_CH32_HANDOFF_AR.md)

نواة KVCache لكل جلسة وCachedInferenceEngine: K بعد RoPE، تخزين GQA مضغوط، قناع مستطيل صريح، chunks وbatch متساوي الطول بلا PAD، transaction، reset، حارس تعديل عادي للأوزان. CPU FP32 sdpa_math؛ لا تغيير للأوزان أو الكود التاريخي.

168/168 تطابق مع CH30؛ 354 forward، 17,899→8,586 موضعًا (52.03% أقل)، 8,400 prefill و186 decode. مقارنة 6,594,048 logits بأقصى فرق 3.81e-6؛ KV أقصى 27,136 بايت في العينة و65,536 بايت عند سياق كامل 128. جميعها EOS وصفر صحيح؛ لا تحسن معرفي أو test جديد. قياس زمني اصطناعي منفصل 1.22×/1.68×/2.05× في CPU المعين، لا GPU أو تعميم؛ بايتات KV ليست RSS.

50 اختبارًا جديدًا؛ 1,399 تراكميًا (1,398 نجاحًا و1 CUDA متخطى). 3/3 ملفات مطابقة بايتًا عند replay، تدقيق stdlib PASS.

```bash
export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 ATEN_CPU_CAPABILITY=avx2
python scripts/reproduce_ch31.py
python scripts/audit_ch31.py --artifacts artifacts --output /tmp/ch31_audit.json
python scripts/benchmark_ch31.py --output /tmp/ch31_benchmark.json
python -m unittest discover -s tests -v
```

التالي CH32: التكميم INT8/INT4.

---

## S06 / CH30 — محرك الاستدلال وفك الترميز
**S06/CH30 v0.1.0 — 23 ديسمبر 2026. الجزء السادس مفتوح (CH30–36).**

[الفصل الثلاثون](book/CH30_AR.md) | [عقد الاستدلال](docs/CH30_INFERENCE_CONTRACT_AR.md) | [التسليم إلى CH31](docs/CH30_TO_CH31_HANDOFF_AR.md)

SamplingConfig وtoken_distribution وsample_token، Greedy/Temperature/Top-k/Top-p، CPU FP64 softmax، stable ties، mask BOS/PAD، nucleus inclusive، RNG محلي. InferenceEngine full-prefix يعيد أوضاع eval، يحترم EOS والسياق والميزانية، يحتفظ بـIDs الأصلية، ويعد forward/مواضع الدخل. لا KV Cache ولا benchmark سرعة ولا تدريب.

من وزن CH28 GRPO الموروث، 168 توليدًا val حقيقيًا (6 أوضاع)؛ 168 EOS، صفر صحيحة، 167 عددية خاطئة و1 malformed. 354 forward، 17,899 موضع دخل (ليست زمنًا أو FLOPs). 40/40 تطابق CH29 قبل التغييرات في عوامل السحب، لا test scoring أو انتقاء أو تحسين معرفي. 3/3 آثار حرفية عند replay؛ تدقيق stdlib لكل السجلات والنسب والمقاييس، oracle مباشر 12/12 transcript و28 forward، 10 fixture، أقصى فرق احتمالي 1.78e-15، BOS/PAD صفر.

39 اختبارًا جديدًا؛ 1,349 تراكميًا (1,348 نجاحًا و1 CUDA متخطى).

```bash
export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 ATEN_CPU_CAPABILITY=avx2
python scripts/reproduce_ch30.py
python scripts/audit_ch30.py --output /tmp/ch30_audit.json
python scripts/verify_ch30_generation.py --output /tmp/ch30_oracle.json
python -m unittest discover -s tests -v
```

التالي CH31: KV Cache مع parity logits/IDs وprefill/decode.

---

## S05 / CH29 — الإغلاق المقارن لما بعد التدريب والمواءمة
**S05/CH29 v1.0 — 23 ديسمبر 2026. الجزء الخامس مغلق هندسيًا (CH24–29).**

[الفصل التاسع والعشرون](book/CH29_AR.md) | [عقد التقييم](docs/CH29_ALIGNMENT_EVAL_CONTRACT_AR.md) | [وثيقة الإغلاق والتسليم](docs/S05_CLOSURE_HANDOFF_AR.md)

تقييم خمسة أوزان موروثة: Base/SFT/DPO/Bootstrap/GRPO. تثبيت البروتوكول وفحص 137 مرجعًا و800/800 سجل تاريخي قبل فتح test. 1,000 توليد فعلي، 200 test. Base/SFT/DPO صفر في الأقسام كلها؛ Bootstrap وGRPO train greedy 24/24، sampled 81/96، pass@4 24/24؛ val/test 0/8 greedy و0/32 sampled و0/8 pass@4. لكل Bootstrap/GRPO: 36/40 إجابة اختبار عددية خاطئة، و4 malformed، جميعها EOS مكتملة. لا تحسن إضافي مثبت لـGRPO ولا تعميم. **لا تدريب، لا وزن جديد، لا انتقاء بناء على test.** تسليم وزن GRPO النهائي زمنيًا إلى CH30، وحفظ الأوزان الخمسة. Test CH27 مستهلك بعد هذا القياس؛ خصص heldout جديدًا قبل أي tuning مستقبلي.

30 اختبارًا جديدًا؛ 1,310 تراكميًا (1,309 نجاحًا، 1 CUDA متخطى). ثلاثة آثار مطابقة حرفيًا عند replay. تدقيق stdlib مستقل لجميع التوليدات والنسب والمقاييس، ومرجع مباشر 20/20 transcript محددة مسبقًا على test، 63 forward، BOS/PAD صفر.

```bash
export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 ATEN_CPU_CAPABILITY=avx2
python scripts/reproduce_ch29.py
python scripts/audit_ch29.py --output /tmp/ch29_audit.json
python scripts/verify_ch29_generation.py --output /tmp/ch29_oracle.json
python -m unittest discover -s tests -v
```

التالي CH30: هندسة فك الترميز ثم KV Cache والتكميم وفك التشفير التخميني في S06.

---
## S05 / CH28 — التحسين النسبي للسياسة بالمجموعات GRPO
**S05/CH28 v0.5.0 — 23 ديسمبر 2026.** الجزء الخامس مفتوح (CH24–29).

[الفصل الثامن والعشرون](book/CH28_AR.md) | [عقد GRPO](docs/CH28_GRPO_CONTRACT_AR.md) | [بطاقة النموذج](docs/CH28_GRPO_MODEL_CARD_AR.md)

ضابط CH27: 24 مجموعة صفرية، 6 محاولات/0 تحديث. Bootstrap من SFT على 24 مسألة تدريب فقط: 144/144 تحديثًا، NLL 4.122526→0.097561. GRPO أربع جولات، 384 عينة حقيقية، 44/48 تحديثًا و4 تخطيات بسبب غياب الإشارة. المقارنة الثابتة: bootstrap وGRPO كلاهما train greedy 24/24 وsampling 81/96، val greedy 0/8 وsampling 0/32. لا تحسن إضافي مثبت ولا دليل تعميم. أوزان مرحلتين فقط، لا استئناف، لا test scoring.

28 اختبارًا جديدًا؛ 1,280 اختبارًا تراكميًا (1,279 ناجحًا وحالة CUDA واحدة متخطاة). إعادة تشغيل: 8/8 ملفات متطابقة حرفيًا. مرجع FP64 مستقل: أقصى فرق للتدرج التحليلي 1.39e-17، والفروق المحدودة 9.25e-12. تدقيق مستقل بالمكتبة القياسية: كل 384 سجل تدريب و480 سجل تقييم و144 نافذة تأسيس و48 محاولة GRPO ونسب الأوزان. مقارنة زوجية: تحسنت إجابة train واحدة وتراجعت أخرى؛ لا فرق صافٍ.

```bash
export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 ATEN_CPU_CAPABILITY=avx2
python scripts/reproduce_ch28.py
python scripts/audit_ch28.py
python scripts/verify_ch28_grpo.py
python -m unittest discover -s tests -v
```

التالي CH29: إغلاق S05 بالمقارنة المنضبطة قبل فتح الجزء السادس.

---
## S05 / CH27 — عقد المكافآت القابلة للتحقق RLVR

**S05/CH27 v0.4.0 — 23 ديسمبر 2026.** الجزء الخامس مفتوح (CH24–29).

[الفصل السابع والعشرون](book/CH27_AR.md) | [عقد RLVR](docs/CH27_RLVR_CONTRACT_AR.md) | [بطاقة البيانات](data/ch27/DATACARD_AR.md) | [بطاقة التسليم إلى CH28](docs/CH27_RLVR_HANDOFF_AR.md)

متحقق integer محدود من IDs/EOS/UTF-8، بلا تنفيذ للنص. 40 مهمة ثنائية العربية/الإنجليزية (24/8/8)، 45/45 حالات المكافأة. 480 توليدًا حقيقيًا من Base/SFT/DPO: 0 مكافأة 1، 360 malformed و98 incomplete و13 invalid_utf8 و9 incorrect. لا مجموعة samples مختلطة. **SFT مرشح CH28 بكسر التعادل فقط؛ لا إشارة تفضيل أو تحديث أو وزن جديد**. test schema/hash فقط، لم يرمز أو يقاس.

38 اختبارًا جديدًا؛ 1,252 تراكميًا (1,251 ناجحًا و1 CUDA متخطى). 3 آثار متطابقة عند إعادة كاملة؛ مدقق مستقل لكل النتائج ومرجع مباشر لـ16 transcript متطابقة. التالي CH28: GRPO مع ضابط zero-signal وخطة bootstrap معلنة.

```bash
export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python scripts/reproduce_ch27.py
python scripts/audit_ch27.py --output /tmp/ch27_audit.json
python scripts/verify_ch27_generation.py --output /tmp/ch27_generation_oracle.json
python -m unittest discover -s tests -v
```

---

## S05 / CH26 — المواءمة المباشرة بالتفضيلات DPO

**S05/CH26 v0.3.0 — 23 ديسمبر 2026.** الجزء الخامس مفتوح (CH24–29).

[الفصل السادس والعشرون](book/CH26_AR.md) | [عقد DPO](docs/CH26_DPO_CONTRACT_AR.md) | [بطاقة النموذج](docs/CH26_DPO_MODEL_CARD_AR.md) | [بطاقة البيانات](data/ch26/DATACARD_AR.md)

40 زوج تفضيل أصلي بالعربية والإنجليزية (24/8/8)، سياسة ومرجع مستقلان من وزن CH25، مرجع مجمد، beta=.2، 16 حقبة و48/48 تحديثًا ناجحًا، 384 تعرضًا لزوج. الاختيار epoch2 بعد 6 تحديثات: Val loss .673491 مقابل .693147 عند البداية، دقة margin النسبية 6/8؛ نهاية التدريب Val loss .932254 ودقة .375. واضح تدهور val رغم تحسن train. التوليد بعد الاختيار أعاد EOS فارغًا في مثال val الثنائي، لا ادعاء نجاح وظيفي. الوزن المختار فقط، لا استئناف؛ لا test encoding أو scoring.

31 اختبارًا جديدًا؛ 1,214 تراكميًا (1,213 نجاحًا، 1 CUDA متخطى). خمس ملفات تدريب متطابقة حرفيًا في إعادة كاملة؛ مدقق بنيوي مستقل ومرجع عددي FP64. التالي CH27: تأسيس المكافآت القابلة للتحقق (RLVR).

```bash
export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python scripts/reproduce_ch26.py
python scripts/audit_ch26.py --output /tmp/ch26_audit.json
python scripts/verify_ch26_loss.py --output /tmp/ch26_oracle.json
python scripts/run_ch26.py --generate-from artifacts/ch26_dpo.ckpt
python -m unittest discover -s tests -v
```

---

## S05 / CH25 — الضبط الدقيق الموجّه SFT

**S05/CH25 v0.2.0 — 23 ديسمبر 2026.** الجزء الخامس مفتوح (CH24–29).

[الفصل الخامس والعشرون](book/CH25_AR.md) | [عقد SFT](docs/CH25_SFT_CONTRACT_AR.md) | [بطاقة النموذج](docs/CH25_SFT_MODEL_CARD_AR.md)

أوزان CH23 الفعلية، 147,776 معاملًا؛ ضبط كامل بمُحسن جديد، 16 حقبة، 64/64 تحديثًا، 2,464 تعرضًا لأهداف المساعد. أقل Val NLL في epoch16، من 5.936434 إلى 4.517169؛ PPL من 378.582481 إلى 91.575987 للقناع نفسه. لم يُقيّم test. وزن SFT للأوزان فقط؛ لا استئناف. التوليد الحسابي أخطأ (7 بدل 11)، فلا ادعاء تعميم أو قدرة حسابية.

27 اختبارًا جديدًا؛ 1,183 تراكميًا (1,182 نجاحًا وحالة CUDA واحدة متخطاة). خمس آثار تدريب متطابقة حرفيًا عند replay؛ تدقيق مستقل بالمكتبة القياسية ومرجع خسارة FP64. التالي CH26 DPO.

```bash
export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python scripts/reproduce_ch25.py
python scripts/audit_ch25.py --output /tmp/ch25_audit.json
python scripts/verify_ch25_loss.py
python scripts/run_ch25.py --generate-from artifacts/ch25_sft.ckpt --prompt 'احسب 6 + 5.'
python -m unittest discover -s tests -v
```

---

## S05 / CH24 — صيغ المحادثة وبيانات التعليمات

**S05/CH24 v0.1.0 — 23 ديسمبر 2026.** الجزء الخامس مفتوح (CH24–29).

[الفصل الرابع والعشرون](book/CH24_AR.md) | [عقد القالب والبيانات](docs/CH24_CHAT_DATA_CONTRACT_AR.md) | [بطاقة البيانات](data/ch24/DATACARD_AR.md)

40 محادثة أصلية، 20 مجموعة عربية/إنجليزية، train28/val6/test6. BOS/EOS محفوظان، V768 دون إضافة، فك كامل وموجه مطابق لكل سجل. مرشحات assistant: train154/val44/test35. فحص forward من وزن CH23 على مثالين train فقط: [2,29,768]، مطابق منفردًا، دون تحديث. 61 اختبارًا جديدًا، 1,156 تراكميًا (1,155 ناجحًا وCUDA سابق متخطى). خمسة ملفات متطابقة عند الإعادة.

```bash
export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python scripts/reproduce_ch24.py
python scripts/audit_ch24.py --output /tmp/ch24_audit.json
python -m unittest discover -s tests -v
```

---

## S04 / CH23 — إغلاق التدريب والاستقرار

**S04/CH23 v1.0 — 23 ديسمبر 2026.** S04 مغلقة تعليميًا (CH18–23)؛ التالي S05/CH24.

[الفصل الثالث والعشرون](book/CH23_AR.md) | [عقد الإغلاق](docs/CH23_S04_CLOSURE_CONTRACT_AR.md) | [بطاقة النموذج](docs/CH23_MODEL_CARD_AR.md)

تدريب من الصفر: Tiny Frozen 147,776 معاملًا، 12 حقبة و94 تحديثًا و138,264 هدفًا. اختيار epoch12 من val فقط؛ اختبار مستقل 14 وثيقة، 1,467 هدفًا، PPL=190.629582. قياسات موارد ثلاثية منفصلة على CPU. 37 اختبارًا جديدًا (1,095 تراكميًا: 1,094 نجاحًا و1 CUDA متخطى). خمس ملفات حتمية متطابقة عند إعادة التدريب. لا تدريب Reference أو قياس GPU ولا ادعاء جودة اللغة.

```bash
export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python scripts/reproduce_ch23.py
python scripts/audit_ch23.py --output /tmp/ch23_audit.json
python scripts/audit_ch23_profile.py --output /tmp/ch23_resource_audit.json
python scripts/run_ch23.py --generate-from artifacts/ch23_pretrained.ckpt
python scripts/profile_ch23.py --output /tmp/ch23_resource_profile_new.json
# لا إعادة اختيار أو ضبط وفق test؛ للتحقق المستقل فقط:
python scripts/evaluate_ch23.py --output /tmp/ch23_heldout_verify.json
python -m unittest discover -s tests -v
```

---

## S04 / CH22 — مراقبة التدريب وتشخيص الاستقرار

**S04/CH22 v0.5.0 — 23 ديسمبر 2026.** S04 مفتوحة (CH18–23).

[الفصل الثاني والعشرون](book/CH22_AR.md) | [عقد التشخيص](docs/CH22_PRETRAIN_DIAGNOSTICS_CONTRACT_AR.md)

أربع تجارب FP32 CPU، 160 محاولة وتحديثًا ناجحًا على Tiny Frozen (147,776 معاملًا). نقطة حفظ ممثلة محددة سلفًا قابلة للتحميل فعليًا؛ نقيس train وval ولا نرمز test. 70 اختبارًا جديدًا (1058 تراكميًا: 1057 ناجحًا واختبار CUDA متخطى).

```bash
export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python scripts/reproduce_ch22.py
python scripts/probe_ch22_fault.py
python scripts/audit_ch22.py
python scripts/verify_ch22_generation.py
python scripts/run_ch22.py --generate-from artifacts/ch22_pretrained.ckpt
python scripts/run_ch22.py --generate-from artifacts/ch22_pretrained.ckpt --prompt "الذكاء الاصطناعي" --max-new-tokens 16 --temperature 0.8 --top-k 32 --seed 202622
python -m unittest discover -s tests -v
```

---

## S04 / CH21 — حفظ واستعادة التدريب

**S04/CH21 v0.4.0 — 23 ديسمبر 2026.** S04 مفتوحة (CH18–23).

[الفصل الحادي والعشرون](book/CH21_AR.md) | [عقد نقطة الاستعادة](docs/CH21_CHECKPOINT_CONTRACT_AR.md)

```bash
export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python scripts/reproduce_ch21.py
python scripts/audit_ch21.py --output /tmp/ch21_audit.json
cmp artifacts/ch21_independent_audit.json /tmp/ch21_audit.json
python scripts/run_ch21.py --resume-from artifacts/ch21_resume.ckpt --output-dir /tmp/ch21_resumed
python -m unittest discover -s tests -v
```

- 66 اختبارًا جديدًا ناجحًا؛ 987 نجاحًا و1 CUDA متخطى من 988 تراكميًا. 2 مثال تطبيقي ناجحان.
- checkpoint_io: ZIP/JSON/raw دون pickle، SHA لكل payload، bounded IO، atomic replace؛ لا مصادقة منشأ أو ضمان انقطاع الطاقة.
- training_checkpoint: config، optimizer groups/m/v، schedule/scaler/counters، cursor/plan binding/RNG؛ CPU فقط عند حدود النوافذ.
- 16 محاولة و15 تحديثًا ناجحًا؛ 6 محاولة/5 تحديث عند الحفظ؛ عملية جديدة أكملت 10 نوافذ؛ max diff=0.0 وfinal bytes identical. Val NLL=6.499198135922435 في كلا المسارين.
- artifacts/ch21_resume.ckpt (1,808,181 bytes) نقطة وسطية بها 61 موترًا؛ إعادة JSON/CSV/CKPT مطابقة؛ تدقيق مستقل Python stdlib. لا test scoring/استئناف CUDA أو توزيع أو ضمان عبر المنصات.
- التالي CH22: تدريب تجريبي وتشخيص الاستقرار.

---

# صناعة النماذج اللغوية الكبيرة من الصفر
## S04 / CH20 — الدقة المختلطة والتراكم والقص

**S04/CH20 v0.3.0 — 23 ديسمبر 2026.** المرحلة S04 مفتوحة (CH18–23).

[الفصل العشرون](book/CH20_AR.md) | [عقد التراكم](docs/CH20_ACCUMULATION_CONTRACT_AR.md)

```bash
export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python scripts/reproduce_ch20.py
python scripts/audit_ch20.py --output /tmp/ch20_audit.json
cmp artifacts/ch20_independent_audit.json /tmp/ch20_audit.json
python -m unittest discover -s tests -v
```

- 61 حالة اختبار جديدة: 60 ناجحة و1 CUDA متخطى؛ 921 ناجحة و1 متخطى تراكميًا من 922. 4 أمثلة مشغلة من الفصل.
- PrecisionPolicy وLossScaler وglobal_grad_norm وclip_grad_norm_؛ AMP انتقائي فعلي BF16 على CPU؛ الأوزان والتدرجات والزخمان FP32.
- AccumulationEngine: خسارة موزونة بالأهداف، لا إسقاط ذيل، skip بدون تحديث أو تقديم الجدول؛ FP64 مقارنة مستقلة للدفعة الواحدة.
- Tiny Frozen=147776 معاملًا، 16 تحديثًا لكل ذراع و58 micro-batches/23044 هدفًا؛ FP32 final val NLL=6.49889212 وBF16=6.49906875. تقرير JSON/CSV وتدقيق مستقل حتميون.
- لا CUDA FP16 مُثبت، لا checkpoint أو سرعة/ذاكرة مقاسة أو تقييم test. التالي CH21.

---

# صناعة النماذج اللغوية الكبيرة من الصفر
## S04 / CH19 — Backpropagation وAdamW والجدولة

**S04/CH19 v0.2.0 — 23 ديسمبر 2026.** المرحلة S04 مفتوحة (CH18–23).

[الفصل التاسع عشر](book/CH19_AR.md) | [عقد التدريب](docs/CH19_PRETRAIN_CONTRACT_AR.md)

```bash
export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python scripts/reproduce_ch19.py
python scripts/audit_ch19.py --output /tmp/ch19_audit.json
cmp artifacts/ch19_independent_audit.json /tmp/ch19_audit.json
python -m unittest discover -s tests -v
```

- 70 اختبارًا جديدًا، 861 تراكميًا، 4 أمثلة تطبيقية في الفصل.
- ReferenceAdamW، WarmupCosineSchedule، PretrainEngine؛ FP32/64؛ الجدول من 1 إلى N؛ تقويم NLL موزون بعدد الأهداف.
- Tiny Frozen=147776 معاملًا؛ 120 زوج تحديث، مطابق للمرجع PyTorch 2.5.1+cpu، تدقيق Decimal وفروق منتهية. تقرير JSON وسجل CSV حتميان.
- لا AMP أو accumulation أو clipping أو checkpoint أو تقييم test أو قياس GPU. التالي CH20.

---

# صناعة النماذج اللغوية الكبيرة من الصفر
## S04 / CH18 — محرك بيانات التدريب

**S04/CH18 v0.1.0 — 23 ديسمبر 2026.** المرحلة S04 مفتوحة (CH18–23).

[الفصل الثامن عشر](book/CH18_AR.md) | [عقد البيانات المعبأة](docs/CH18_PACKED_DATA_CONTRACT_AR.md)

```bash
export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python scripts/reproduce_ch18.py
python scripts/audit_ch18.py
python -m unittest discover -s tests -v
```

- 100 اختبارًا جديدًا، 791 تراكميًا؛ تدقيق مستقل 30 حالة، جميع أهداف train/val/test البنيوية محفوظة، لا تقييم test.
- packed_data.py: تقطيع أزواج next-token، next-fit greedy، segment_ids وposition_ids، حقول provenance، slot-budget sampler وDataLoader محلي. num_workers=0 مجرب؛ تعثر فحص العامل الإضافي بصلاحيات مشاركة الذاكرة.
- packed_decoder.py: قناع block-diagonal سببي + local RoPE وSDPA math/auto، نفس معاملات CH16/17 وstate_dict. لا تسرب داخل تجربة العزل، لا ادعاء نواة varlen أو GPU. قناع كثيف وتكرار KV مؤقت.
- C128/chunk32 train (epoch0): صفوف 417→104، 11,522 هدفًا. كفاءة خانات 86.35→92.09%، لكن مؤشر عناصر الدرجات الكثيفة 3.54x. هذه أعداد منطقية لا قياس سرعة.
- FP64 دفعة [2,127]، 227 هدفًا: فرق logits 8.88e-16، التدرج 1.25e-16، خطوة AdamW 2.49e-14؛ 195 موضعًا معزولًا ثابتة بعد perturbation. لا checkpoint حديث جديد أو تدريب كامل. CH19: backprop وAdamW وجدولة LR.

---

# صناعة النماذج اللغوية الكبيرة من الصفر
## S03 / CH17 — الانتباه عالي الكفاءة

**S03/CH17 v1.0 — 23 ديسمبر 2026.** إغلاق S03 (CH12–17) على CPU، تعليمي ومشروط بحدود القياس.

[الفصل السابع عشر](book/CH17_AR.md) | [عقد الانتباه المحسن](docs/CH17_EFFICIENT_ATTENTION_CONTRACT_AR.md) | [محضر إغلاق S03](docs/S03_CLOSURE_AR.md)

المعمارية: `EfficientDecoderLM` يحافظ على أوزان CH16 ومفاتيح state_dict وعدّ المعاملات، ويتيح reference، sdpa_math، sdpa_auto، online. مسار online حساب كتلي تعليمي؛ لا يكرر KV ولا ينشئ مصفوفة درجات كاملة إذا كان حجم الكتلة أصغر من T. لا يعادل نواة FlashAttention على GPU. مسار SDPA يكرر KV مؤقتًا ويستخدم قناعًا صريحًا مع الحشو.

```bash
export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python scripts/reproduce_ch17.py
python scripts/audit_ch17.py
python -m unittest discover -s tests -v
# قياس محلي اختياري؛ استخدم مسار إخراج جديد لأن الزمن وRSS غير حتميين
python scripts/run_ch17.py --timing-only --output-dir /tmp/ch17_timing
python scripts/profile_ch17_rss.py --output /tmp/ch17_rss.json
```

- 49 اختبارًا جديدًا، 691 تراكميًا. تدقيق قياسي مستقل لـ220 مشتقة عددية، إعادة تقرير الدقة بتطابق البايتات.
- Tiny Frozen 147776 معاملًا، خطوة AdamW واحدة لكل مسار على دفعة [4,108] (403 أهداف)، أقصى فرق وزن 2.07e-14 في FP64 مقابل CH16. Reference Frozen 12884352، استدلال اصطناعي T=1024، logits [1,1024,768]، فرق 2.62e-6 FP32.
- CPU B=1 وT=1024: وسيط زمن المرجع 211.569 ms، SDPA math 71.555، auto 20.858، online 76.828. القياس للانتباه والتحقق الداخلي فقط، لا تسريع مضمون. profiler: auto رصد مشغل flash_attention_for_cpu في حالة T128 FP32.
- CPU RSS B=2 وT=1024: ارتفاع الذروة وسيط 395.30، 187.59، 30.16، 35.40 MiB بالترتيب نفسه. ليست ذروة ذاكرة موترات أو تدريب أو GPU. ملفات timing وRSS لا تدخل اختبار التطابق البتّي.
- لا تدريب Reference، لا checkpoint جديد، لا AMP، لا GPU. المرحلة S04 تبدأ CH18 بعقد dataset blocks وpacking وdataloader وحدود المستندات.

---

# صناعة النماذج اللغوية الكبيرة من الصفر
## S03 / CH16 — المعمارية الحديثة المرجعية

**S03/CH16 v0.5.0 — 22 ديسمبر 2026.** المرحلة S03 مفتوحة (CH12–17).

[الفصل السادس عشر](book/CH16_AR.md) | [عقد النموذج الحديث](docs/CH16_MODERN_DECODER_CONTRACT_AR.md)

ModernDecoderLM في src/arabic_llm/modern_decoder.py؛ tests/test_modern_decoder.py؛ ملفات الإعداد configs/model وconfigs/tensor/ch16.json؛ artifacts/ch16*.

```bash
export PYTHONPATH=src
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python scripts/reproduce_ch16.py
python scripts/audit_ch16.py
python -m unittest discover -s tests -v
```

- 51 اختبارًا جديدًا (642 تراكميًا). وزن تضمين ورأس لغة واحد مسجل، لا انحيازات خطية.
- Tiny frozen=147776، Reference frozen=12884352، Reference planned=15735168، Tiny planned=131392؛ إنشاء فعلي وأعداد مطابقة. V الفعلي 768.
- تدرج الوزن المربوط يجمع المسارين؛ اختبار PAD وحالة محسّن واحدة، تدقيق scalar وفروق منتهية.
- ثلاث بذور ودورتان لكل ذراع؛ tied=147776 وuntied=196928، متوسط val النهائي 5.889306 مقابل 5.736713. لا تساوي سعة أو حكم عام.
- لا تدريب Reference، لا checkpoint جديد أو KV Cache أو AMP أو قياس GPU. CH17 يبدأ SDPA وbackend سريع مشروط.

---

# صناعة النماذج اللغوية الكبيرة من الصفر
## S03 / CH15 — SiLU وSwiGLU

**S03/CH15 v0.4.0 — 22 ديسمبر 2026.** المرحلة S03 مفتوحة (CH12–17).

[الفصل الخامس عشر](book/CH15_AR.md) | [عقد SwiGLU](docs/CH15_SWIGLU_CONTRACT_AR.md)

المكونات: src/arabic_llm/swiglu.py وswiglu_decoder.py؛ tests/test_swiglu.py؛ configs/tensor/ch15.json؛ artifacts/ch15*.

```bash
export PYTHONPATH=src
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python scripts/reproduce_ch15.py
python scripts/audit_ch15.py
python -m unittest discover -s tests -v
```

- 61 اختبارًا جديدًا (591 تراكميًا). تدقيق مرجعي ومشتقات scalar و56 فرقًا منتهيًا.
- عرض SwiGLU 170 مقابل GELU 256، الانحيازات محفوظة. 189288 بدل 189376 معاملًا؛ باقي المعمارية ثابتة.
- ثلاث بذور ودورتان لكل ذراع، 180 تحديثًا. متوسط val NLL 5.703779 مقابل 5.765330؛ تراجع SwiGLU في العينة المحدودة، لا تعميم.
- تقرير وCSV مطابقان بايتًا ببايت؛ خط أساس GELU مطابق لـCH14.
- لا checkpoint جديد أو KV Cache أو AMP أو قياس GPU. Python 3.12.16، PyTorch 2.5.1+cpu. CH16 يبدأ bias-free وweight tying وReference/Tiny حسب الخطة.

---

# صناعة النماذج اللغوية الكبيرة من الصفر
## S03 / CH14 — الانتباه المجمّع GQA

**S03/CH14 v0.3.0 — 22 ديسمبر 2026.** المرحلة S03 مفتوحة (CH12–17).

[الفصل الرابع عشر](book/CH14_AR.md) | [عقد GQA](docs/CH14_GQA_CONTRACT_AR.md)

ملفات المكوّن: gqa_attention.py وgqa_decoder.py في src/arabic_llm، واختبارات tests/test_gqa.py. إعداد configs/tensor/ch14.json؛ التقارير في artifacts/ch14*.

```bash
export PYTHONPATH=src
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python scripts/reproduce_ch14.py
python scripts/audit_ch14.py
python -m unittest discover -s tests -v
```

- 63 اختبارًا جديدًا (530 تراكميًا). تدقيق مرجعي وتدرجات و72 فرقًا منتهيًا.
- MHA 197568، GQA 189376، MQA 185280 معاملًا. Hq=4,Hkv=2 في GQA؛ لا تكرار صريح لـK/V في مسار الحساب.
- ثلاث بذور ودورتان لكل ذراع، 180 تحديثًا. متوسط val NLL 5.697204 مقابل 5.703779؛ لا تفوق إحصائي.
- تقرير وCSV مطابقان بايتًا ببايت عند الإعادة. السجلات المقارنة لـMHA مطابقة لـCH13.
- لا checkpoint أو KV Cache جديدان؛ ذاكرة KV النظرية لا تساوي ذروة الذاكرة الفعلية. Python 3.12.16، PyTorch 2.5.1+cpu؛ CUDA/Windows غير مختبرين. CH15 يبدأ SwiGLU.

---

# صناعة النماذج اللغوية الكبيرة من الصفر
## S03 / CH13 — RoPE والتجربة المقترنة

**S03/CH13 v0.2.0 — 22 ديسمبر 2026.** المرحلة S03 مفتوحة (CH12–17).

[الفصل الثالث عشر](book/CH13_AR.md) | [عقد RoPE](docs/CH13_ROPE_CONTRACT_AR.md)

أضيفت `rope.py`، `rope_attention.py`، `rope_decoder.py`، والإعداد `configs/tensor/ch13.json`، والتقارير `artifacts/ch13_report.json` و`ch13_ablation_history.csv` و`ch13_scalar_audit.json`.

```bash
export PYTHONPATH=src
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python scripts/reproduce_ch13.py
python scripts/audit_ch13.py
python -m unittest discover -s tests -v
```

- 72 اختبارًا جديدًا؛ 467 تراكميًا؛ مرجع عددي وتدقيق مشتقات مستقل.
- 197568 بدل 205760 معاملًا؛ حذف جدول المواضع وإدراج RoPE على Q وK دون V.
- ثلاث بذور، دورتان لكل ذراع، 180 تحديثًا؛ متوسط NLL للتحقق 5.756971 مقابل 5.697204. لا برهان تفوق عام.
- تقرير وCSV يعادان بتطابق بايتًا ببايت في نفس البيئة. لا checkpoint جديد، لا KV Cache أو اختبار السياق الطويل.
- Python 3.12.16، PyTorch 2.5.1+cpu. Windows/CUDA غير مختبرين. افحص البصمات قبل أي إعادة كتابة. CH14 يبدأ GQA.

---

# صناعة النماذج اللغوية الكبيرة من الصفر
## S03 / CH12 — RMSNorm والمقارنة التجريبية

**S03/CH12 v0.1.0 — 22 ديسمبر 2026.** المرحلة S03 مفتوحة (CH12–17).

[الفصل الثاني عشر](book/CH12_AR.md) | [عقد RMSNorm](docs/CH12_RMSNORM_CONTRACT_AR.md)

ملفات المكوّن: `src/arabic_llm/rmsnorm.py`، `rmsnorm_ablation.py`، `tests/test_rmsnorm.py`. إعداد `configs/tensor/ch12.json`؛ تقارير `artifacts/ch12_report.json` و`ch12_ablation_history.csv` و`ch12_scalar_audit.json`.

```bash
export PYTHONPATH=src
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python scripts/reproduce_ch12.py
python scripts/audit_ch12.py
python -m unittest discover -s tests -v
```

- 44 اختبارًا جديدًا (395 تراكميًا)؛ parity مع PyTorch، وتدقيق scalar وفروق منتهية لـ20 عنصرًا.
- 205760 بدل 206080 معاملًا، تهيئة مشتركة مطابقة؛ تغيّر التطبيع فقط.
- ثلاث بذور، دورتان لكل نسخة، 180 تحديثًا إجمالًا؛ متوسط val NLL النهائي: LayerNorm 5.747778 مقابل RMSNorm 5.756971. لا برهان تفوق.
- تقرير وسجل CSV مطابقان بايتًا ببايت عند الإعادة. أوزان CH11 ثابتة، وتوليدها مطابق. لا checkpoint جديد، لا قياس test أو سرعة GPU أو AMP.
- Python 3.12.16، PyTorch 2.5.1+cpu؛ Windows/CUDA غير مختبرين. تحقق من البصمات قبل برامج إعادة الكتابة. CH13 يبدأ RoPE.

---

# صناعة النماذج اللغوية الكبيرة من الصفر
## S02 / CH11 — تدريب المحوّل الكلاسيكي وحفظه وتوليده

**إصدار إغلاق المرحلة: S02/CH11 v1.0 — 22 ديسمبر 2026.** S02 مكتملة تعليميًا.

[الفصل الحادي عشر](book/CH11_AR.md) | [عقد التدريب](docs/CH11_TRAINING_CONTRACT_AR.md) | [محضر إغلاق S02](docs/S02_CLOSURE_AR.md)

الأوزان والتقرير والسجل في `artifacts/ch11/`، إعداد التجربة في `configs/training/ch11_classical.json`، والشيفرات في `src/arabic_llm/classical_*.py` و`scripts/*ch11.py`.

```bash
export PYTHONPATH=src
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python scripts/generate_ch11.py --prompt "الذكاء الاصطناعي" --greedy
python scripts/reproduce_ch11.py
python scripts/audit_ch11.py
python -m unittest discover -s tests -v
```

التوليد لا يعيد التدريب. للتدريب من الصفر: `python scripts/run_ch11.py --output-dir /tmp/ch11_new`. افحص SHA256SUMS قبل البرامج التي تعيد كتابة التقارير. Python 3.12.16، PyTorch 2.5.1+cpu؛ Windows/CUDA غير مختبرين.

- 73 اختبارًا جديدًا (351 تراكميًا)، 180 تحديثًا، 138264 تعرضًا للأهداف، train NLL=3.965485، val NLL=5.420390، أقل val 5.205205 عند epoch6. حفظنا epoch12 الثابتة مسبقًا.
- تطابق أوزان وتقرير ووصف وسجل الخسارة عند إعادة التدريب. حفظ للاستدلال فقط؛ لا optimizer resume. اختبارات scalar مستقلة للحسابات.
- متن صغير وتوليد ركيك (بعض UTF-8 غير صالح)، لا جودة عامة أو GPU/AMP أو test scoring، ولا ادعاء جاهزية إنتاجية. يبدأ S03 بـRMSNorm.

---

# صناعة النماذج اللغوية الكبيرة من الصفر
## S02 / CH10 — تجميع النموذج اللغوي الكلاسيكي من الصفر

**الإصدار التراكمي:** S02/CH10 v0.6.0 — 22 ديسمبر 2026.
**الحالة:** الفصل العاشر منفذ ومختبر؛ المرحلة S02 (CH05–CH11) مفتوحة.

نضيف `ClassicalDecoderLM` و`DecoderBlock`، ونربط تضمين الرمز والموضع وPre-LayerNorm والانتباه السببي وFFN بالمسارين المتبقيين ثم التطبيع النهائي ورأس لغة مستقل. المسار غير مدرب؛ تدريب Transformer يبدأ في CH11.

### دليل الفصل
- [الفصل العاشر](book/CH10_AR.md)، [عقد النموذج](docs/CH10_CLASSICAL_DECODER_CONTRACT_AR.md).
- `src/arabic_llm/classical_decoder.py`، `tests/test_classical_decoder.py`، `configs/model/ch10_classical.json`.
- `scripts/run_ch10.py`، `scripts/reproduce_ch10.py`، `scripts/audit_ch10.py`.
- `artifacts/ch10_report.json` و`artifacts/ch10_scalar_audit.json`، و`logs/ch10_*`.

### التشغيل من جذر المشروع

```bash
export PYTHONPATH=src
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python scripts/reproduce_ch10.py
python scripts/audit_ch10.py
python -m unittest discover -s tests -v
```

تحقق في Python 3.12.16، PyTorch 2.5.1+cpu؛ راجع requirements-ch03-cpu.txt وlogs/ch10_pip_freeze.txt. في PowerShell استخدم `$env:PYTHONPATH="src"` و`$env:OMP_NUM_THREADS="1"` و`$env:MKL_NUM_THREADS="1"`. Windows/CUDA غير مختبرين هنا. افحص ملف SHA256SUMS قبل إعادة التشغيل؛ بعض سكربتات run/audit تعيد كتابة التقارير.

### نتائج وحدود
- 40 اختبارًا إضافيًا، 278 تراكميًا؛ 206,080 معاملًا (29 موتر معاملات) و824,320 بايت وزن FP32.
- الدفعة الحقيقية: [4,108] → [4,108,64] → [4,108,768]؛ 403 صالحًا و29 حشوًا.
- تغيير التوكن من 581 إلى 0 في الموضع 8: فرق الماضي وبقية العينات صفر؛ فرق الموضع 0.274615؛ قطع البادئة 2.68221e-7 ضمن التسامح.
- مرجع PyTorch الوظيفي FP64: فرق logits 6.59195e-17، أقصى فرق تدرج 4.26326e-14. مرجع scalar مستقل: فرق 1.52656e-16 و87 عنصرًا بفروق منتهية (max abs 4.69485e-8).
- NLL التهيئة 6.66116 nats/token على أول train batch (403 هدفًا)، لا مقياس جودة؛ المرجع المنتظم ln(768)=6.64379. لم تتغير المعاملات بأي خطوة optimizer.
- إعادة تقرير CH10 وتقرير CH09 تطابق بايتًا ببايت. ملاحظة CH05 في CH07 محفوظة؛ الملفات السابقة ثابتة عدا README وCHANGELOG وSHA256SUMS.
- لا تدريب جديد أو توليد أو حفظ أوزان مدربة أو GPU/AMP أو قياس سرعة/ذروة ذاكرة. لا نخلط مواصفة الفصل الكلاسيكية بمواصفة النموذج الحديث في خارطة الطريق.

---

# صناعة النماذج اللغوية الكبيرة من الصفر
## S02 / CH09 — الشبكة الأمامية وGELU

**الإصدار التراكمي:** S02/CH09 v0.5.0 — 22 ديسمبر 2026.
**الحالة:** الفصل التاسع منفذ ومختبر؛ S02 (CH05–CH11) مفتوحة.

نضيف إسقاطًا موسعًا وإسقاط خرج، وتنشيط GELU الدقيق وتقريب tanh، وانحيازات اختيارية وقناع صلاحية. الوحدة موضعية وليست كتلة Transformer كاملة.

### دليل الفصل
- [الفصل التاسع](book/CH09_AR.md)، [العقد الهندسي](docs/CH09_FFN_CONTRACT_AR.md).
- `src/arabic_llm/feedforward.py`، `tests/test_feedforward.py`، `configs/tensor/ch09.json`.
- `scripts/run_ch09.py`، `scripts/reproduce_ch09.py`، `scripts/audit_ch09.py`.
- `artifacts/ch09_report.json`، `logs/ch09_*`.

### التشغيل من جذر المشروع

```bash
export PYTHONPATH=src
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python scripts/reproduce_ch09.py
python scripts/audit_ch09.py
python -m unittest discover -s tests -v
```

راجع بيئة CH03؛ في PowerShell استخدم `$env:PYTHONPATH="src"`. Windows/CUDA غير مختبرين. ابدأ بـreproduce قبل run الذي يعيد كتابة التقرير.

### نتائج وحدود
- 32 اختبارًا إضافيًا؛ 238 تراكميًا. 4 حالات مطابقة GELU و16 حالة FFN؛ مرجع scalar مستقل ومشتقات تحليلية وفروق منتهية على 40 عنصرًا لكل وضع.
- CH04: [4,108,64] → [4,108,256] → [4,108,64]، 403 صالحًا و29 حشوًا. Exact/tanh، bias/no-bias، masked/unmasked.
- 33,088 معاملًا (32,768 وزنًا و320 انحيازًا)؛ 442,368 بايت لكل موتر وسيط FP32. عدد MAC للإسقاطين 14,155,776؛ ليس قياس سرعة أو ذروة ذاكرة.
- تغيير مدخل FFN في موضع واحد لا يغيّر المواضع الأخرى؛ تغيير توكن مستقبل في مسار MHA→FFN لا يغيّر مخرجات الماضي في الاختبار. الانحيازات غير الصفرية في الحشو توضح أهمية القناع.
- لا تحديث أوزان أو تدريب لغة جديد ولا GPU/AMP أو تقييم جودة. تقرير CH09 مطابق بايتًا ببايت في بيئته، وإعادة CH08 مطابقة أيضًا؛ 174 ملفًا سابقًا مطابقًا بايتًا ببايت عدا README وCHANGELOG وmanifest. ظلت ملاحظة CH05 الموثقة في CH07 دون تغيير. CH10 يجمع الاتصالات المتبقية والمواضع ورأس LM.

---

# صناعة النماذج اللغوية الكبيرة من الصفر
## S02 / CH08 — الانتباه السببي متعدد الرؤوس

**الإصدار التراكمي:** S02/CH08 v0.4.0 — 22 ديسمبر 2026.
**الحالة:** الفصل الثامن منفذ ومختبر؛ المرحلة S02 (CH05–CH11) مفتوحة.

نضيف القناع السببي الشامل للقطر وقناع صلاحية المواضع، وأربع مصفوفات إسقاط مستقلة؛ إعادة استخدام QKVProjection من CH07. تدمج الوحدة الرؤوس وتعيد خرجًا بنفس عرض المدخل.

### دليل الفصل
- [الفصل الثامن](book/CH08_AR.md)، [عقد الانتباه](docs/CH08_CAUSAL_MHA_CONTRACT_AR.md).
- `src/arabic_llm/causal_attention.py`، `tests/test_causal_attention.py`، `configs/tensor/ch08.json`.
- `scripts/run_ch08.py`، `scripts/reproduce_ch08.py`، `scripts/audit_ch08.py`.
- `artifacts/ch08_report.json`، `logs/ch08_*`.

### التشغيل من جذر المشروع

```bash
export PYTHONPATH=src
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python scripts/reproduce_ch08.py
python scripts/audit_ch08.py
python -m unittest discover -s tests -v
```

راجع بيئة CH03؛ في PowerShell استخدم `$env:PYTHONPATH="src"`. Windows/CUDA غير مختبرين. ابدأ بـreproduce قبل run الذي يعيد كتابة التقرير.

### نتائج وحدود
- 28 اختبارًا إضافيًا، 206 تراكميًا. مطابقة مرجعي SDPA وMultiheadAttention؛ فحص scalar مستقل وفروق منتهية على 80 عنصرًا (max abs 4.17724e-11).
- CH04: [4,108,64] → Q/K/V [4,4,108,16] → خرج [4,108,64] وأوزان [4,4,108,108]. 403 صالحًا و29 حشوًا.
- تغيير التوكن في الموضع 8 لا يؤثر في خرج/أوزان المواضع 0–7 (فرق صفر). التدرجات من أول موضع إلى المستقبل صفر. تغيير طول البادئة: max abs للخرج 3.57628e-7 ضمن التسامح.
- 16,384 معاملًا؛ مصفوفة الدرجات 746,496 بايت FP32 والأوزان مساوية لها. القناع الكثيف لا يخفض تعقيد O(T²). لا قياس ذروة ذاكرة.
- لا تحديث أوزان أو تدريب لغة جديد أو تجربة GPU/AMP أو تقييم جودة. تقرير CH08 مطابق بايتًا ببايت في بيئته، وإعادة CH07 مطابقة أيضًا. ملاحظة CH05 في CH07 محفوظة دون تعديل؛ 156 ملفًا سابقًا مطابقًا بايتًا ببايت عدا README وCHANGELOG وmanifest.

---

# صناعة النماذج اللغوية الكبيرة من الصفر
## S02 / CH07 — الانتباه من الصفر (Scaled Dot-Product Attention)

**الإصدار التراكمي:** S02/CH07 v0.3.0 — 22 ديسمبر 2026.
**الحالة:** الفصل السابع منفذ ومختبر؛ المرحلة S02 (CH05–CH11) ما تزال مفتوحة.

نضيف QKVProjection بمعاملات مستقلة ودالة انتباه أحادي الرأس غير سببي؛ من المصفوفات وsoftmax المستقر مباشرة. PyTorch SDPA مرجع للتحقق فقط.

### دليل الفصل
- [الفصل السابع](book/CH07_AR.md)، [العقد الهندسي](docs/CH07_ATTENTION_CONTRACT_AR.md).
- `src/arabic_llm/attention.py`، `tests/test_attention.py`، `configs/tensor/ch07.json`.
- `scripts/run_ch07.py`، `scripts/reproduce_ch07.py`، `scripts/audit_ch07.py`.
- `artifacts/ch07_report.json`، `logs/ch07_*`.

### التشغيل من جذر المشروع

```bash
export PYTHONPATH=src
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python scripts/reproduce_ch07.py
python scripts/audit_ch07.py
python -m unittest discover -s tests -v
```

إعداد بيئة CPU سبق في CH03. في PowerShell: `$env:PYTHONPATH="src"`؛ لم نختبر Windows أو CUDA. السكربت run_ch07.py يعيد كتابة التقرير، فاستعمل reproduce_ch07.py أولًا للتحقق من التقرير المرفق.

### نتائج وحدود
- 17 اختبارًا جديدًا، 178 تراكميًا. أربع حالات مطابقة SDPA: masked/unmasked، FP32/FP64، المخرجات والتدرجات.
- مرجع scalar مستقل ومشتقات تحليلية وفروق منتهية في 26 عنصرًا؛ أكبر خطأ مطلق للفروق المنتهية 1.78422e-11.
- دفعة train CH04: [4,108,64] → [4,108,16]، 403 مواضع صالحة و29 حشوًا؛ مصفوفة الأوزان [4,108,108]، خطأ مجموع الصفوف الصالحة الأعظمي 2.38419e-7.
- الحجب: صفوف وأعمدة PAD صفر؛ perturbation لمفاتيح وقيم PAD لا يغيّر السياق الصالح. تغيير توكن مستقبلي يغيّر السياق السابق (0.0179616 أقصى فرق)—ضرورة CH08.
- 3,072 معامل إسقاط؛ 186,624 بايتًا لكل مصفوفة درجات أو أوزان FP32؛ ليس قياسًا لذروة الذاكرة.
- لا تدريب جديد ولا تحديث أوزان؛ لا اختبار GPU/AMP أو قياس جودة. إعادة التقرير مطابقة بايتًا ببايت في البيئة المختبرة. 138 ملفًا سابقًا مطابقًا بايتًا ببايت، عدا README وCHANGELOG وmanifest.
- إعادة CH02/03/04/06 مطابقة؛ إعادة تدريب CH05 قريبة عدديًا لكن أوزانها ليست مطابقة بايتًا ببايت في البيئة المستعادة (max abs 9.54e-7). حافظنا على الأوزان الأصلية ووثقنا الفشل في logs/ch07_previous_replays.txt.

---

# صناعة النماذج اللغوية الكبيرة من الصفر
## S02 / CH06 — هندسة التطبيع: LayerNorm

**الإصدار التراكمي:** S02/CH06 v0.2.0 — 22 ديسمبر 2026.
**الحالة:** الفصل السادس منفذ ومختبر؛ S02/CH05–CH11 ما تزال مفتوحة.

نضيف طبقة LayerNorm من المعادلة مباشرة، دون استخدام nn.LayerNorm في التنفيذ؛ المرجع في الاختبارات فقط. التحقق العددي من المخرجات والتدرجات ودعم FP32/FP64 وFP16/BF16 في تمرير CPU تعليمي.

### دليل الفصل
- [الفصل السادس](book/CH06_AR.md)، [العقد الهندسي](docs/CH06_NORMALIZATION_CONTRACT_AR.md).
- `src/arabic_llm/normalization.py` و `tests/test_normalization.py`.
- `configs/tensor/ch06.json`، `scripts/run_ch06.py` و `scripts/reproduce_ch06.py` و `scripts/audit_ch06.py` و `scripts/probe_ch06_backward.py`.
- `artifacts/ch06_report.json` و `logs/ch06_*`.

### التشغيل
من جذر المشروع بعد إعداد بيئة CPU كما في CH03:

```bash
export PYTHONPATH=src
python scripts/run_ch06.py
python scripts/reproduce_ch06.py
python scripts/audit_ch06.py
python scripts/probe_ch06_backward.py
python -m unittest discover -s tests -v
```

في PowerShell: `$env:PYTHONPATH="src"` (لم نختبر Windows أو CUDA).

### النتائج والحدود
- 22 اختبارًا إضافيًا، 161 تراكميًا؛ 6 حالات parity مع مرجع PyTorch؛ تطابق التقرير بايتًا ببايت بإعادة التشغيل.
- أول دفعة train في CH04: [4,108,64]؛ 403 مواضع صالحة و29 محشوة. متوسط تباين الصفوف بعد LayerNorm مع gamma=1 وbeta=0: 0.9743436575؛ تطابق الصيغة var/(var+eps).
- تدقيق تحليلي مستقل scalar forward/backward وفروق منتهية. اختبار epsilon شديدة الصغر 1e-30 أظهر NaN في backward رغم خرج منتهٍ؛ التشخيص موثق، وليس جزءًا من الإعداد الافتراضي.
- لا تدريب لغة جديدًا أو تغييرًا لأوزان Bigram، ولا اختبار GPU/AMP أو throughput؛ مرجع تعليمي للتحقق من الأبعاد والتدرجات ضمن النطاق المختبر.
- 121 ملفًا سابقًا ظل مطابقًا بايتًا ببايت، وتم تحديث README وCHANGELOG.

---

# صناعة النماذج اللغوية الكبيرة من الصفر
## S02 / CH05 — أول نموذج لغوي حقيقي: Bigram

**الإصدار التراكمي:** S02/CH05 v0.1.0 — 22 ديسمبر 2026.
**الحالة:** الفصل الخامس منفذ ومختبر على CPU؛ المرحلة S02 (CH05–CH11) مفتوحة.

أضيفت مصفوفة Bigram [768,768]، 589,824 معاملًا تعلمت بالفعل من أهداف الرمز التالي، مع خسارة Cross-Entropy، تقييم موزون بعدد الأهداف، خطوط أساس Uniform وUnigram، وعينات توليد وcheckpoint خام قابل للتحميل دون pickle.

### دليل الفصل
- [الفصل الخامس](book/CH05_AR.md)، [بروتوكول التجربة](docs/CH05_EXPERIMENT_PROTOCOL_AR.md).
- `src/arabic_llm/bigram.py`، `bigram_training.py`، `bigram_checkpoint.py`.
- `configs/training/ch05_bigram.json` — تجربة ثابتة.
- `scripts/run_ch05.py` و`scripts/reproduce_ch05.py`، `scripts/audit_ch05.py` و`scripts/generate_ch05.py`.
- `artifacts/ch05/` — أوزان فعلية FP32 وmanifest وتقرير مقاييس وتوليد.
- `logs/ch05_tests.txt` و`logs/ch05_experiment.txt` وسجل الإعادة.

### التشغيل
من جذر المشروع بعد إعداد بيئة CPU كما في CH03:

```bash
export PYTHONPATH=src
python scripts/run_ch05.py
python scripts/reproduce_ch05.py
python scripts/audit_ch05.py
python scripts/generate_ch05.py --prompt "الذكاء الاصطناعي" --seed 2027
python -m unittest discover -s tests -v
```

في PowerShell: `$env:PYTHONPATH="src"` بدل export. لم يُختبر Windows أو CUDA.

### النتائج والحدود
- 25 دورة، 375 خطوة، 288,050 تعرضًا لأهداف التدريب من 116 مستندًا، 14 مستند تحقق.
- NLL التدريب 6.643791 → 2.730456، والتحقق 6.643790 → 5.734948؛ أفضل نقطة تحقق مقاسة في العصر 5 (5.018683)، ثم ارتفاع خسارة التحقق رغم انخفاض خسارة التدريب.
- Unigram smoothing من train فقط: NLL val 5.888180. نقطة التجربة النهائية ثابتة مسبقًا، لا اختيار من val ولا قياس test.
- checkpoint صغير للغة Bigram فقط؛ العينة تعليمية محدودة جدًا، لا انتباه ولا فهم سياق طويل أو ضمان جودة توليد. حفظ الوزن دون optimizer؛ لا استئناف مطابق. 
- 139 اختبارًا تراكمياً، منها 36 جديدة. 97 ملفًا سابقًا ظل مطابقًا بايتًا ببايت، وتم تحديث README وCHANGELOG.

---

# صناعة النماذج اللغوية الكبيرة من الصفر
## S01 / CH04 — عقد المعمارية والميزانية الحاسوبية

**الإصدار التراكمي:** v1.0 — 22 ديسمبر 2026.
**الحالة:** إغلاق تقني للمرحلة التأسيسية S01 (CH01–CH04)، بانتظار المراجعة التحريرية للمؤلف. لا يوجد Transformer مكتمل بعد.

### الملفات الجديدة
- [الفصل الرابع](book/CH04_AR.md)، [إغلاق المرحلة الأولى](docs/S01_CLOSURE_AR.md).
- `src/arabic_llm/model_config.py`، `model_budget.py`، `data_contract.py`.
- `configs/model/{tiny_frozen,reference_frozen,reference_planned}.json`، `configs/data/ch04.json`.
- `scripts/run_ch04.py`، `scripts/reproduce_ch04.py`، `artifacts/ch04_report.json`، سجلات CH04.
- ملفات التصميم الأولى في `configs/` باقية بوصفها خط الأساس التاريخي؛ استخدم الملفات الجديدة في `configs/model/` من CH04 فصاعدًا.

### إعادة التحقق

من جذر المشروع، ببيئة Python/PyTorch CPU كما في تعليمات CH03 أدناه:

```bash
export PYTHONPATH=src
python scripts/run_ch04.py
python scripts/reproduce_ch04.py
python -m unittest discover -s tests -v
python scripts/check_design_budget.py
```

لا حاجة لإعادة تدريب BPE. التحقق من البصمة يتم قبل التحميل. في Windows PowerShell استخدم `$env:PYTHONPATH="src"` بدل export. لم يُختبر Windows أو CUDA في هذا الإصدار.

### النتائج

103 اختبارات تراكمية؛ 37 جديدة. جرد أشكال PyTorch meta يطابق الميزانيات الحسابية لكل التصميمات الثلاثة؛ موتر تضمين فعلي من CH03 بشكل [4,108,64]. كل 144 مستندًا تحققت أطوالها دون اقتطاع أو خلط، مع 14,441 هدفًا. لا يعد هذا تدريبًا لغويًا أو اختبار جودة توليد. ملف 8192 تصميم فقط؛ V الحقيقي 768. الميزانيات ثابتة وتحليلية؛ لم نقس ذروة RAM/VRAM أو سرعة GPU.

---

# صناعة النماذج اللغوية الكبيرة من الصفر
## S01 / CH03 — الموترات والتضمين العددي

**الإصدار التراكمي:** v0.3.0 — 22 ديسمبر 2026.  
**الحالة:** الفصل الثالث جاهز للمراجعة؛ S01 تضم CH01–CH04 ولم تغلق بعد.

أُدخل PyTorch لأول مرة دون إعادة تدريب مرمِّز CH02 أو تغيير بياناته. أضيفت وحدة بناء دفعات next-token ووحدة تضمين تعليمية تُنفذ الفهرسة المباشرة لمعامل E، وتجربة تعلم اصطناعي مستقلة عن أهداف اللغة.

### القراءة والكود

1. [الفصل الثالث](book/CH03_AR.md) — [عقد الأبعاد](docs/CH03_TENSOR_CONTRACT_AR.md).
2. [tensor_batch.py](src/arabic_llm/tensor_batch.py) و[embedding.py](src/arabic_llm/embedding.py).
3. `configs/tensor/ch03.json`، `scripts/run_ch03.py`، `scripts/reproduce_ch03.py`.
4. `artifacts/ch03_report.json`، `logs/ch03_experiment.txt`، `logs/ch03_tests.txt` وبيئة الاختبار ونتائج التكرار في logs/.
5. الفصلان السابقان وجميع ملفات الشيفرة والبيانات والاختبارات التراكمية باقية.

### التثبيت والتشغيل (CPU)

جُرِّب Python 3.12.16 وPyTorch 2.5.1+cpu على Linux. نثبت في بيئة افتراضية جديدة من الفهرس الرسمي؛ لا نرفق البيئة أو wheel داخل الملف المضغوط. بعد فك الضغط، افتح جذر المشروع:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-ch03-cpu.txt
export PYTHONPATH=src
python scripts/run_ch03.py
python scripts/reproduce_ch03.py
python -m unittest discover -s tests -v
python scripts/check_design_budget.py
```

في Windows PowerShell الأوامر المقترحة (لم تُختبر هنا):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-ch03-cpu.txt
$env:PYTHONPATH="src"
$env:PYTHONUTF8="1"
python scripts/run_ch03.py
python scripts/reproduce_ch03.py
python -m unittest discover -s tests -v
python scripts/check_design_budget.py
```

ملف requirements يثبت بناء Torch المختبر؛ وهو مسار CPU المحدد وليس وصفة CUDA. ملف `logs/ch03_pip_freeze.txt` يسجل الحزم الفعلية. قد يظهر تحذير بشأن NumPy الاختياري؛ التجربة لا تستعمل NumPy. لا نضمن تطابق SHA للتقرير في إصدار آخر أو جهاز آخر. تقرير CH03 يقيس التعلم الاصطناعي فقط، ولا توجد أوزان دلالية ولا Transformer. تبقى تعليمات CH02 وCH01 أدناه؛ أعد تنفيذها عند الحاجة وبنفس بروتوكولها.

---

# صناعة النماذج اللغوية الكبيرة من الصفر
## S01 / CH02 — هندسة البيانات وتقييم المرمِّز

**الإصدار التراكمي:** v0.2.0، 22 ديسمبر 2026.  
**الحالة:** CH02 جاهز للمراجعة العلمية؛ S01 تضم CH01–CH04 ولم تغلق بعد.

لم تُعد كتابة Byte-level BPE، بل أضفنا فوق واجهة CH01 خط إعداد بيانات وتجزئة على مستوى المستند والمجموعة، وتجربة اختيار قاموس مستقلة عن test، وملف مرمِّز مختار قابل لإعادة الإنشاء. إن هذا المرمِّز أصل تعليمي فقط، لا أوزان Transformer.

### دليل الفصل الثاني

1. [الفصل الثاني المؤلف](book/CH02_AR.md)، ثم [خارطة الطريق](book/MASTER_ROADMAP_AR.md) والفصل التأسيسي السابق [CH01](book/CH01_AR.md).
2. [بروتوكول CH02](docs/CH02_PROTOCOL_AR.md) وملف `configs/tokenizer/ch02.json`.
3. [وحدة corpus](src/arabic_llm/corpus.py) و[وحدة تقييم المرمِّز](src/arabic_llm/tokenizer_eval.py)، دون مكتبات طرف ثالث.
4. corpus وملفات أقسامه الموثقة داخل `data/ch02/`، مع بيان المصدر والقيود.
5. ملفات `artifacts/tokenizer_ch02.json` و`artifacts/ch02_report.json` و`artifacts/ch02_metrics.csv` و`artifacts/ch02_arabic_probes.json`، وسجلات CH02 في `logs/`.

### إعادة تنفيذ CH02

Python 3.12.x؛ لا يحتاج هذا الفصل GPU أو PyTorch. في Linux/macOS:

```bash
export PYTHONPATH=src
python scripts/run_ch02.py
python scripts/ch02_arabic_probe.py
python scripts/verify_ch02.py
python scripts/reproduce_ch02.py
python -m unittest discover -s tests -v
python scripts/check_design_budget.py
```

في PowerShell:

```powershell
$env:PYTHONPATH = "src"
$env:PYTHONUTF8 = "1"
python scripts/run_ch02.py
python scripts/ch02_arabic_probe.py
python scripts/verify_ch02.py
python scripts/reproduce_ch02.py
python -m unittest discover -s tests -v
python scripts/check_design_budget.py
```

التجربة تثبّت التقسيم ثم تدرّب المرشحين على train وحده. يُختار المرمِّز في val قبل قياس baseline والمختار على test. إعادة التنفيذ تستخدم البروتوكول ذاته، ولا يجوز تغيير المقاسات أو البذرة بعد قراءة اختبار النتائج. القاموس الفعلي يُستعلم من artifact وليس من سقف النموذج الافتراضي. يتضمن `verify_ch02.py` إعادة مستقلة للحسابات والتحقق من SHA-256، وقيم corpus تشخيصية فقط.

لمن يبدأ من الصفر، التعليمات الأصلية للفصل الأول باقية أدناه.

---

# صناعة النماذج اللغوية الكبيرة من الصفر
## S01 / CH01 — أول لبنة حقيقية: Byte-level BPE

**الإصدار:** v0.1.0، 22 ديسمبر 2026.  
**الحالة:** الفصل الأول أُعد للاختبار والمراجعة؛ ليست المرحلة S01 كلها مكتملة.

مستودع تعليمي تراكمي مع كتاب عربي. يبدأ من المرمّز ويحفظ واجهاته، ثم يبني شبكة لغوية صغيرة من الصفر في الفصول اللاحقة. ملفات configs هنا مواصفات تصميمية فقط؛ لا توجد أوزان شبكة لغوية في هذا الإصدار.

## اقرأ بهذا الترتيب

1. [خارطة الطريق الكاملة](book/MASTER_ROADMAP_AR.md) — أربعون فصلًا، سبع مراحل.
2. [الفصل الأول](book/CH01_AR.md) — من النص إلى الرموز وبناء BPE.
3. [شجرة المشروع النهائية](docs/PROJECT_TREE_AR.md) — تصميم مستقبلي، لا يعني أن هذه الملفات كلها موجودة.
4. [الشيفرة الكاملة](src/arabic_llm/tokenizer.py) — اقرأها مع الفصل.
5. [اختبارات الوحدة](tests/test_tokenizer.py) + [اختبارات التكامل](tests/test_integration.py).
6. [وصف البيانات](data/README_AR.md)، [سجل التطوير](CHANGELOG.md)، والسجلات الفعلية في logs/.

## التشغيل من مجلد الحزمة بعد فك الضغط

لا تحتاج PyTorch أو pip لهذا الفصل. جُرّب Python 3.12.16 في بيئة Linux؛ توجيهات PowerShell لتسهيل التشغيل على Windows وليست اختبارًا فعليًا على Windows. استعمل Python 3.12 وتأكد أن الطرفية تبث UTF-8. تجد ناتج الأوامر الفعلي في logs/.

### Linux / macOS

```bash
export PYTHONPATH=src
python scripts/tokenizer_demo.py
python scripts/train_tokenizer_sample.py
python -m unittest discover -s tests -v
python scripts/check_design_budget.py
```

### Windows PowerShell

```powershell
$env:PYTHONPATH = "src"
$env:PYTHONUTF8 = "1"
python scripts/tokenizer_demo.py
python scripts/train_tokenizer_sample.py
python -m unittest discover -s tests -v
python scripts/check_design_budget.py
```

ملف artifacts/tokenizer_sample.json هو نتيجة تدريب BPE على ملفات train، ويحوي معرّفات وقواعد دمج لا معاملات شبكة عصبية. يعاد إنتاجه عند تشغيل train_tokenizer_sample.py. اختبار التكامل يعتمد على وجود هذا الملف المحفوظ؛ لذلك شغّل التمرين قبل الاختبارات إذا حذفته.

## مثال واجهة الدمج

```python
from arabic_llm import ByteBPETokenizer

tok = ByteBPETokenizer().fit(["اللغة العربية لغة جميلة."] * 3, vocab_size=320)
ids = tok.encode("اللغة العربية!", add_bos=True, add_eos=True)
assert tok.decode(ids) == "اللغة العربية!"
print(tok.vocab_size, ids)
```

## حدود صريحة

- الكود تعليمي يعيد مسح الوثائق خلال كل دمج. لا يستخدم مرمّزًا جاهزًا ولا تقنيات تسريع متعددة الخيوط. لا يناسب corpus هائلًا كما هو.
- لا يطبق pre-tokenization بفئات Unicode أو تطبيعًا؛ يسمح بالدمج عبر المسافات داخل المستند فقط، ولا يدمج بين المستندات.
- المعرّفات الأساسية 0–255، الخاصة 256–258، والمتعلمة تبدأ من 259. لا يحتاج المرمّز إلى UNK للنص Unicode القابل لترميز UTF-8.
- JSON للمرمّز تعريف محرَّر محليًا موثوق. يوجد تحقق بنيوي ولا توجد حماية موارد شاملة من ملف عدائي ضخم.
- مقاييس العينة ليست أفضلية لغوية أو مقياس جودة نموذج، ولا توجد نتائج تدريب Transformer.
- المراحل الأحدث قيد التصميم. الاسم والعنوان وعدد الفصول مقترحات تحريرية قابلة للمراجعة.

## التحقق من سلامة الحزمة

SHA256SUMS.txt يغطي ملفات هذه اللقطة (عدا ملف البصمات نفسه). على Linux:
```bash
sha256sum -c SHA256SUMS.txt
```
في Windows يمكن حساب SHA-256 لملف محدد باستخدام Get-FileHash ومقارنة القيمة.
