# شجرة المستودع النهائية المستهدفة

هذه **شجرة تصميم مستقبلية** لا قائمة ملفات منفذة حاليًا. تتوسع كل مرحلة بإضافة ملفات حقيقية فقط. في CH01 توجد ملفات المرمّز والاختبارات والعينات وملفات التصميم؛ بقية الوحدات تُنفَّذ في الفصول المعنية.

```text
Arabic_LLM_From_Scratch/
├── README_AR.md
├── CHANGELOG.md
├── pyproject.toml                # عند تثبيت بيئة المكونات
├── book/
│   ├── MASTER_ROADMAP_AR.md
│   └── CH01_AR.md ... CH40_AR.md
├── configs/
│   ├── reference.json
│   ├── tiny.json
│   ├── pretrain.json
│   ├── sft.json
│   ├── dpo.json
│   ├── rlvr.json
│   └── serve.json
├── data/
│   ├── sample/                   # عينات تأليفية/مرخصة
│   └── README_AR.md              # manifest, splits, hashes
├── src/arabic_llm/
│   ├── tokenizer.py
│   ├── config.py
│   ├── data.py
│   ├── layers.py
│   ├── attention.py
│   ├── model.py
│   ├── losses.py
│   ├── training.py
│   ├── checkpoint.py
│   ├── alignment/
│   │   ├── sft.py
│   │   ├── dpo.py
│   │   ├── verifier.py
│   │   └── grpo.py
│   ├── inference/
│   │   ├── sampling.py
│   │   ├── kv_cache.py
│   │   ├── quantization.py
│   │   └── speculative.py
│   ├── evaluation.py
│   ├── tools.py
│   └── service.py
├── tests/                        # وحدة + تكامل + regression
├── scripts/                      # train, test, evaluate, generation
├── docs/
│   ├── PROJECT_TREE_AR.md
│   ├── MODEL_SPEC_AR.md
│   ├── MODEL_CARD.md             # فقط بعد وجود نموذج
│   └── DATA_CARD.md
├── artifacts/                    # tokenizer ثم أوزان فعلية
├── logs/                         # سجلات فعلية
└── SHA256SUMS.txt
```

## واجهات الدمج المستهدفة

- المرمّز يحول النص إلى list[int] قبل اعتماد أي مكتبة موترات؛ ويحافظ على UTF-8 صالح في النص الأصلي.
- إدخال النموذج [B,T] من الأعداد الصحيحة ضمن القاموس الفعلي؛ الناتج logits [B,T,V].
- التدريب يدير optimizer/scheduler وcheckpoint خارج المعمارية.
- الاستدلال والتقييم لا يغيران معلمات النموذج.
- نقاط التوسع لا تُجبر على GPU أو backend خاص؛ يظل مسار مرجعي قابل للتدقيق.
- تُحفظ configs وtokenizer والأوزان المطابقة معًا في كل إصدار لاحق.

هذه واجهات مُخططة، وقد توثَّق أي تغييرات لازمة في سجل التطوير؛ المرجع في CH01 هو واجهة المرمّز الفعلية في الكود والاختبارات.
