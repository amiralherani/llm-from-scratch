# أطلس المنهج التنفيذي — الفصول الأربعون
**الجزء السابع | الفصل 40 | دليل تتبع الأصل البرمجي والاختبار والسلالة**

أين أجد الكود الذي درسته؟ وأي جزء انتقل بالفعل إلى سلالة CH38/CH39؟ لا يعني وجود ملف في المستودع أنه استخدم في الأوزان النهائية. هذا إصدار تعليمي لكل الفصول، وليس جمعًا لجميع التقنيات في وزن واحد. اقرأ نص الفصل في `book/CHnn_AR.md` ثم الكود والاختبار المحددين أدناه؛ الملفات تحت `src/arabic_llm/` و`tests/` ما لم يُذكر مسار آخر.

**مفتاح التتبع:** «مرتبط» أي أن المكوّن أو نموذجه الحسابي حاضر في مسار CH38/39 أو في التقييم الختامي؛ «تمهيد» لبنة تعليمية أو تجربة مستقلة ليست أصل الوزن النهائي؛ «تجربة محفوظة» تشغيل على سلالة تاريخية أو إعداد مستقل وليس إثباتًا جديدًا على السلالة الختامية؛ «إصدار» تجميع وتوثيق واختبار هندسي للنتائج.

## S01 — CH01–04 | الأسس والبيئة

| الفصل | المصدر البرمجي | اختبار تمثيلي | علاقة CH40 |
|---|---|---|---|
| CH01: Byte-level BPE | `tokenizer.py` | `test_tokenizer.py` | مرتبط: الخوارزمية نفسها، مرمز CH38 جديد V1024 وليس مرمز العينة الأول |
| CH02: البيانات والتقسيم وتقييم BPE | `corpus.py`, `tokenizer_eval.py` | `test_corpus.py`, `test_tokenizer_eval.py` | مرتبط منهجيًا؛ CH38 يثبت مجموعات وبيانات جديدة، لا قاموس 768 التاريخي |
| CH03: الموترات والتضمين | `tensor_batch.py`, `embedding.py` | `test_tensor_batch.py`, `test_embedding.py` | تمهيد لعقود target والإزاحة والأبعاد؛ CH38 يستخدم دفعات Packed |
| CH04: Config والميزانية والعقود | `model_config.py`, `model_budget.py`, `data_contract.py` | `test_model_config.py`, `test_model_budget.py`, `test_data_contract.py` | مرتبط: Config ومحاسبة المعاملات؛ عقد بيانات CH38 مستقل |

**مخرج المرحلة:** تحويل النص إلى معرّفات قابلة لإعادة البناء وعقود الأبعاد والميزانية. تاريخيًا تحقق 103 اختبارات عند CH04 وتطابقت ميزانية المعمارية مع الجرد. لا وزن Transformer مكتمل هنا. التفاصيل في `docs/S01_CLOSURE_AR.md`.

## S02 — CH05–11 | بناء المحوّل الكلاسيكي

| الفصل | المصدر البرمجي | اختبار تمثيلي | علاقة CH40 |
|---|---|---|---|
| CH05: Bigram | `bigram.py`, `bigram_training.py`, `bigram_checkpoint.py` | `test_bigram.py`, `test_bigram_training.py`, `test_bigram_checkpoint.py` | تمهيد حقيقي؛ خط أساس مستقل |
| CH06: LayerNorm | `normalization.py` | `test_normalization.py` | تمهيد؛ النهائي RMSNorm |
| CH07: Q/K/V والانتباه | `attention.py` | `test_attention.py` | تمهيد حساب الانتباه، GQA/SDPA لاحقًا |
| CH08: السببية وMHA | `causal_attention.py` | `test_causal_attention.py` | تمهيد لفصل الرؤوس والقناع السببي النهائي |
| CH09: FFN/GELU | `feedforward.py` | `test_feedforward.py` | تمهيد؛ النهائي SwiGLU |
| CH10: Classical Decoder | `classical_decoder.py` | `test_classical_decoder.py` | تجربة محفوظة على نموذج كلاسيكي ليس أب CH38 |
| CH11: التدريب والتوليد والحفظ | `classical_training.py`, `classical_generation.py`, `classical_checkpoint.py` | `test_classical_training.py`, `test_classical_generation.py`, `test_classical_checkpoint.py` | تجربة محفوظة؛ أول Transformer مدرَّب لا يورّث أوزانه إلى CH38 |

**مخرج المرحلة:** نموذج كلاسيكي فعلي 206080 معلمة، 180 تحديثًا، انخفض train NLL من 6.653638 إلى 3.965485 وval NLL من 6.649706 إلى 5.420390؛ المخرجات أحيانًا ركيكة أو غير سليمة UTF-8. 351 اختبارًا تاريخيًا. التفاصيل في `docs/S02_CLOSURE_AR.md`.

## S03 — CH12–17 | المعمارية الحديثة

| الفصل | المصدر البرمجي | اختبار تمثيلي | علاقة CH40 |
|---|---|---|---|
| CH12: RMSNorm | `rmsnorm.py`, `rmsnorm_ablation.py` | `test_rmsnorm.py` | مرتبط: Pre-RMSNorm وfinal RMSNorm، ablation تجربة مستقلة |
| CH13: RoPE | `rope.py`, `rope_attention.py`, `rope_decoder.py` | `test_rope.py` | مرتبط: تدوير Q/K ومواضعهما؛ لا learned position embeddings |
| CH14: GQA | `gqa_attention.py`, `gqa_decoder.py` | `test_gqa.py` | مرتبط: 4 رؤوس استعلام و2 رؤوس KV في CH38 |
| CH15: SwiGLU | `swiglu.py`, `swiglu_decoder.py` | `test_swiglu.py` | مرتبط: عرض FFN الداخلي 384، لا GELU نهائي |
| CH16: النموذج الحديث ومشاركة الوزن | `modern_decoder.py` | `test_modern_decoder.py` | مرتبط معماريًا؛ final PackedDecoder يستخدم الوزن المشترك بلا انحيازات، بإعداد جديد |
| CH17: SDPA ومسارات الانتباه | `efficient_attention.py`, `efficient_decoder.py` | `test_efficient_attention.py` | مرتبط: CPU SDPA math هو backend التدريب CH38؛ auto/online مسارا مقارنة لا ادعاء CUDA |

**مخرج المرحلة:** تطابق عددي وتجارب استقلالية ومحاسبة المعاملات؛ 691 اختبارًا عند الإغلاق. النموذج المرجعي ظهر في تجارب اصطناعية، لكن لم يُدرَّب وزن 15.7M في ذلك الفصل أو CH38. الأزمنة القديمة/RSS ليست شهادة نشر. راجع `docs/S03_CLOSURE_AR.md`.

## S04 — CH18–23 | التدريب والاستقرار

| الفصل | المصدر البرمجي | اختبار تمثيلي | علاقة CH40 |
|---|---|---|---|
| CH18: packing والحدود الوثائقية | `packed_data.py`, `packed_decoder.py` | `test_packed_data.py`, `test_packed_decoder.py` | مرتبط: PackedDecoderLM والدفعات المحجوبة حسب الوثيقة في تدريب CH38 |
| CH19: Backprop وAdamW وLR | `adamw.py`, `lr_schedule.py`, `pretrain_steps.py` | `test_adamw.py`, `test_lr_schedule.py`, `test_pretrain_steps.py` | مرتبط: ReferenceAdamW وWarmupCosineSchedule؛ خط تدريب CH38/39 |
| CH20: AMP والتراكم والقص | `accumulation.py`, `amp_packed.py`, `gradients.py`, `precision.py` | `test_accumulation.py`, `test_gradients.py`, `test_precision.py` | مرتبط في التراكم والقص وتطبيع الأهداف؛ FP32 فقط في CH38/39؛ AMP لا اعتماد نهائي |
| CH21: حفظ التدريب واستئنافه | `checkpoint_io.py`, `training_checkpoint.py` | `test_checkpoint_io.py`, `test_training_checkpoint.py` | مرتبط: CH38 checkpoint كامل؛ SFT/DPO حاويات أوزان مختلفة |
| CH22: تشخيص التدريب وتوليد packed | `training_diagnostics.py`, `packed_generation.py` | `test_training_diagnostics.py`, `test_packed_generation.py` | مرتبط: تقييم خسارة التدريب والتحقق، ومرجع الاستدلال؛ حقن الأخطاء تجارب مستقلة |
| CH23: التدريب المسبق وإدارة الاختيار | `heldout_evaluation.py`, `resource_accounting.py`, `scripts/run_ch23.py` | `test_heldout_evaluation.py`, `test_resource_accounting.py`, `test_ch23_eval_gate.py`, `test_ch23_selection.py` | تجربة محفوظة: 147776 معلمة وقاعدة CH25 التاريخية، لا تُحمّل في CH38 |

**مخرج المرحلة:** خط كامل بمواضع صحيحة، حفظ/استعادة وشروط توقف وتشخيص. CH23 من تهيئة عشوائية 12 حقبة/94 نافذة/138264 هدفًا، قيّم الاختبار المنفصل بعد اختيار validation. يختلف بروتوكول الاختيار عن CH38 ذي النقطة الطرفية المحددة سلفًا. راجع `docs/CH23_S04_CLOSURE_CONTRACT_AR.md`.

## S05 — CH24–29 | ما بعد التدريب والمواءمة

| الفصل | المصدر البرمجي | اختبار تمثيلي | علاقة CH40 |
|---|---|---|---|
| CH24: قالب الحوار والتعليمات | `chat_template.py`, `chat_batch.py`, `instruction_data.py` | `test_chat_template.py`, `test_chat_batch.py`, `test_instruction_data.py` | مرتبط: encode_chat/encode_prompt والقناع؛ تعليمات CH39 مجموعة جديدة |
| CH25: SFT | `sft.py`, `sft_checkpoint.py`, `chat_generation.py` | `test_sft.py`, `test_sft_checkpoint.py`, `test_chat_generation.py` | مرتبط: SFTTrainer وassistant-only NLL والحاوية مع مرجع CH38 |
| CH26: DPO | `dpo.py`, `dpo_checkpoint.py`, `preference_data.py` | `test_dpo.py`, `test_dpo_checkpoint.py`, `test_preference_data.py` | مرتبط: تدريب DPO بمرجع SFT المجمّد وبيانات CH39؛ لا وزن قديم |
| CH27: RLVR والمكافآت | `rlvr_data.py`, `rlvr_reward.py` | `test_rlvr_data.py`, `test_rlvr_reward.py` | تجربة محفوظة على سلالة CH23/25، لا RLVR جديد على CH38/39 |
| CH28: GRPO | `grpo.py`, `grpo_rollout.py`, `grpo_checkpoint.py` | `test_grpo.py`, `test_grpo_rollout.py`, `test_grpo_checkpoint.py` | تجربة محفوظة: فرع Bootstrap→GRPO مستقل عن DPO وCH39 |
| CH29: مقارنة المواءمة | `eval_metrics.py`, `scripts/run_ch29.py` | `test_eval_metrics.py`, `test_ch29_gate.py`, `test_ch29_direct_oracle.py`, `test_ch29_audit.py` | تجربة محفوظة: مجموعة اختبار سابقة و5 أوزان؛ لا اختيار لوزن CH39 منها |

**مخرج المرحلة:** فحص SFT وDPO وتحقق RLVR وعمل GRPO على الوزن التاريخي. من 200 توليد test في CH29 لم تظهر إجابة صحيحة؛ لا تحسّن تعميم مثبت من Bootstrap إلى GRPO على الاختبار. لا دمج وزني بين الفروع ولا ادعاء RLHF بشري. راجع `docs/S05_CLOSURE_HANDOFF_AR.md`.

## S06 — CH30–36 | الاستدلال والتكميم والوكلاء والخدمة

| الفصل | المصدر البرمجي | اختبار تمثيلي | علاقة CH40 |
|---|---|---|---|
| CH30: Sampling | `sampling.py`, `inference_engine.py` | `test_sampling.py`, `test_inference_engine.py`, `test_ch30_gate.py` | مرتبط: سياسة greedy في CH39؛ خيارات sampling الأخرى مكونات تعليمية |
| CH31: KV Cache | `kv_cache.py`, `cached_inference_engine.py` | `test_kv_cache.py`, `test_cached_inference_engine.py`, `test_ch31_experiment.py` | مرتبط: الاستدلال المخزَّن في CH38/39 ومقارنته بمرجع full-prefix |
| CH32: INT8/INT4 | `weight_quantization.py`, `quantized_checkpoint.py` | `test_weight_quantization.py`, `test_quantized_checkpoint.py`, `test_ch32_experiment.py` | تجربة محفوظة: تكميم تاريخي مع إعادة بناء FP32؛ لا وزن CH39 مكمم ولا integer GEMM مختبر |
| CH33: Speculative decoding | `speculative_sampling.py`, `speculative_cache.py`, `speculative_engine.py` | `test_speculative_sampling.py`, `test_speculative_cache.py`, `test_speculative_engine.py`, `test_ch33_experiment.py` | تجربة محفوظة على target/draft سابقين؛ لا draft معتمد لهذه السلالة |
| CH34: حزمة التقييم | `evaluation_data.py`, `evaluation_harness.py`, `scripts/run_ch34.py` | `test_ch34_data.py`, `test_ch34_metrics.py`, `test_ch34_runner.py`, `test_ch34_audit.py` | تجربة محفوظة؛ CH39 له مجموعة وبروتوكول تقييم جديدان |
| CH35: استدعاء الأدوات | `tool_runtime.py`, `tool_agent.py` | `test_ch35_tools.py`, `test_ch35_loop.py`, `test_ch35_runner.py`, `test_ch35_audit.py` | مرتبط جزئيًا: parse_envelope في CH39 لفحص غلاف JSON فقط. تنفيذ الأدوات fixture مستقل، لا تنفيذ من توليد CH39 |
| CH36: الخدمة المحلية | `serving_protocol.py`, `serving_model.py`, `serving_worker.py`, `serving_http.py` | `test_ch36_protocol.py`, `test_ch36_model.py`, `test_ch36_worker.py` | تجربة محفوظة: خدمة loopback لسلالة CH28، ثم إعادة الدمج على smoke CH37؛ ليست خدمة إنترنت أو إثبات حمل إنتاجي |

**مخرج المرحلة:** محركات عملية قابلة للاختبار. CH32 خفض أحجام payload إلى 167168 و93440 B لـINT8/INT4 مقابل 591104 B للـFP32 التاريخي؛ لا قياس تسريع integer. CH33 كان مساره التخميني أبطأ في تجربة CPU الفعلية. CH34 صفر صحيح، CH35 fixtures ناجحة دون قدرة وكيل حقيقية، CH36 بروتوكول محلي وطابور تسلسلي. راجع `docs/S06_CLOSURE_AR.md`.

## S07 — CH37–40 | المشروع الختامي

| الفصل | المصدر البرمجي | اختبار تمثيلي | علاقة CH40 |
|---|---|---|---|
| CH37: تجميع smoke مستقل | `capstone_data.py`, `capstone_train.py`, `capstone_inference.py` | `test_ch37_data.py`, `test_ch37_train.py`, `test_ch37_integration.py` | تجربة محفوظة: نموذج 131392 معلمة من الصفر، V512، 14 تحديثًا؛ ليس أب CH38 |
| CH38: التدريب الختامي | `ch38_data.py`, `ch38_train.py`, `ch38_budget.py`, `scripts/train_ch38.py` | `test_ch38_data.py`, `test_ch38_budget.py`, `test_ch38_train.py`, `test_ch38_verify.py` | مرتبط: Base الفعلي 918656 معلمة، V1024، 168 تحديثًا من بذرة جديدة |
| CH39: المواءمة والتقييم | `ch39_data.py`, `ch39_train.py`, `ch39_eval.py`, `scripts/train_ch39.py` | `test_ch39_data.py`, `test_ch39_train.py`, `test_ch39_eval.py`, `test_ch39_audit.py` | مرتبط: 90 SFT ثم 40 DPO على Base CH38، دون ترقية جودة |
| CH40: الإصدار الختامي | `ch40_runtime.py`, `scripts/run_ch40.py`, `scripts/audit_ch40.py` | `test_ch40_runtime.py`, `test_ch40_audit.py` | إصدار: تحميل كل مرحلة صراحة وربط البصمات بمصدرها وتدقيق مستقل، لا تحديث أوزان جديد |

**مخرج المرحلة:** ثلاث حاويات أوزان فعلية مترابطة بنسب معلوم، مرمّز واحد ثابت، بطاقة نموذج وبيانات، وتقارير ومختبر للتكرار. النتيجة الهندسية والمعرفية منفصلتان: 0/24 لكل من Base وSFT وDPO في تقييم CH39، فلا نصنف أيًا منها الأفضل وظيفيًا ولا نحول الإخفاق إلى نجاح تسويقي. انظر `docs/CH40_MODEL_CARD_AR.md` و`docs/CH40_STUDENT_LAB_AR.md`، ثم سجل اختبارات الإصدار.

## شجرتا النسب (لا سهم بينهما)

~~~text
التاريخ التعليمي:
CH11 Classical (مستقل)
CH23 Base V768
    └── CH25 SFT
        ├── CH26 DPO
        └── CH28 Bootstrap → CH28 GRPO → هندسة CH30–36
CH37 smoke V512 (مستقل)

السلالة الختامية:
CH38 random initialization + BPE V1024
    └── CH38 Base terminal
        └── CH39 SFT terminal
            └── CH39 DPO terminal (مرجع SFT مجمّد)

CH40 يسلّم Base وSFT وDPO معًا، بلا دمج أو إعادة تدريب أو اختيار من held-out.
~~~

ما ينبغي أن يسلّمه الطالب: ملفات النماذج وعقودها وبياناتها وبصماتها، وليس جدول مصطلحات فقط. لا تجعل الفوز في اختبار وحدات أو تشغيل CLI بديلًا عن قياس جودة النموذج. احفظ نتائج كل فرع مهما كانت سلبية لتتمكن من مراجعة الأسباب بدل إعادة كتابة تاريخ التجربة.
