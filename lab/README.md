<div dir="rtl">

# مختبر كتاب «صناعة النماذج اللغوية الكبيرة من الصفر»

هنا كل الشيفرة التي يبنيها الكتاب، من أول بايت إلى نموذج لغوي مدرَّب.

| المجلد | ما فيه | متى تستعمله |
|---|---|---|
| `chapters/` | دفتر وملفات قصيرة لكل فصل | أثناء القراءة |
| `project/` | المشروع المتراكم: الشيفرة والاختبارات والبيانات والأوزان | عندما يحيلك الفصل إليه |

## ابدأ من هنا

الفصل الأول لا يحتاج إلى تثبيت أي مكتبة، ويكفيه Python 3.10 أو أحدث:

```bash
python lab_check.py
```

ثم اختر ما يناسبك:

- **الأداة التفاعلية:** افتح `chapters/ch01/bpe_playground.html` في المتصفح. تعمل دون إنترنت ودون تثبيت، بالعربية والإنجليزية.
- **التجربة على نص حقيقي:** `python chapters/ch01/real_text.py`.
- **الدفتر:** `chapters/ch01/ch01_lab.ipynb` في Jupyter أو Google Colab.

وللفصل الثاني:

- **التجارب كلها:** `python chapters/ch02/experiments.py` (نحو نصف دقيقة): أثر التكرار، وأثر التسرب، والكلفة النسبية للغات، وتجربة المشروع.
- **حلول التمارين:** `python chapters/ch02/solutions.py`.
- **الدفتر:** `chapters/ch02/ch02_lab.ipynb`.

وللفصل الثالث، بعد تثبيت PyTorch:

- **الدفعة وتجربة التعلم:** `python chapters/ch03/mini_batch.py`.
- **حلول التمارين:** `python chapters/ch03/solutions.py`.
- **الدفتر:** `chapters/ch03/ch03_lab.ipynb`.

وللفصل الرابع: `python chapters/ch04/budget.py` و`python chapters/ch04/solutions.py` والدفتر `chapters/ch04/ch04_lab.ipynb`.

وللفصل الخامس: `python chapters/ch05/bigram.py` يدرّب النموذج الثنائي ويكتب نصًا، و`python chapters/ch05/solutions.py`، والدفتر `chapters/ch05/ch05_lab.ipynb`. يحتاجان إلى PyTorch، ويأخذ التدريب ثوانيَ قليلة.

وللفصل السادس: `python chapters/ch06/norm.py` يشغّل تجربة الطبقات بلا تطبيع ومعه، و`python chapters/ch06/solutions.py`، والدفتر `chapters/ch06/ch06_lab.ipynb`.

وللفصل السابع: `python chapters/ch07/attention.py` يدرّب نموذج «الكيس» ويختبره على أمثلة لم يرها، و`python chapters/ch07/solutions.py`، والدفتر `chapters/ch07/ch07_lab.ipynb`.

وللفصل الثامن: `python chapters/ch08/causal.py` يشغّل تجربة النموذج الغاش والنموذج السببي، وتجربة الرؤوس، و`python chapters/ch08/solutions.py`، والدفتر `chapters/ch08/ch08_lab.ipynb`.

وللفصل التاسع: `python chapters/ch09/ffn.py` يدرّب نموذج «نفس اللغة؟» بالانتباه وحده ومع التغذية الأمامية، و`python chapters/ch09/solutions.py`، والدفتر `chapters/ch09/ch09_lab.ipynb`.

وللفصل العاشر: `python chapters/ch10/transformer.py` يعدّ مَعلَمات أول محوّل كامل ويجرّب ثماني كتل بالتوصيل المتبقي ودونه، و`python chapters/ch10/solutions.py`، والدفتر `chapters/ch10/ch10_lab.ipynb`.

وللفصل الحادي عشر: `python chapters/ch11/training.py` يدرّب المحوّل بالإيقاف المبكر ويولّد نصًا ويجرّب أحجام البيانات، و`python chapters/ch11/solutions.py`، والدفتر `chapters/ch11/ch11_lab.ipynb`. ويكتب الفصل ملف `chapters/ch11/best.pt`، وهو خارج المستودع.

وللفصل الثاني عشر: `python chapters/ch12/rmsnorm.py` يقارن تطبيع الطبقة بـRMSNorm مقارنة مقترنة بثلاث بذور، و`python chapters/ch12/solutions.py` (نحو ست دقائق)، والدفتر `chapters/ch12/ch12_lab.ipynb`.

وللفصل الثالث عشر: `python chapters/ch13/rope.py` يجرّب مهمة المسافة ويقارن جدول المواضع والنموذج دون مواضع وRoPE على المدوّنة (نحو ثلاث دقائق)، و`python chapters/ch13/solutions.py` (نحو خمس دقائق)، والدفتر `chapters/ch13/ch13_lab.ipynb`.

وللفصل الرابع عشر: `python chapters/ch14/gqa.py` يقارن أربعة رؤوس للمفاتيح والقيم ورأسين ورأسًا واحدًا بثلاث بذور (نحو دقيقتين)، و`python chapters/ch14/solutions.py` (نحو أربع دقائق)، والدفتر `chapters/ch14/ch14_lab.ipynb`.

وللفصل الخامس عشر: `python chapters/ch15/swiglu.py` يقارن GELU وSwiGLU بميزانيتين وثلاث بذور (نحو ثلاث دقائق)، و`python chapters/ch15/solutions.py` (نحو عشر دقائق)، والدفتر `chapters/ch15/ch15_lab.ipynb`.

وللفصل السادس عشر: `python chapters/ch16/modern.py` يدرّب الكلاسيكي والحديث وتجارب الإضافة والحذف الثماني بثلاث بذور (نحو سبع دقائق)، و`python chapters/ch16/solutions.py` (نحو ست دقائق)، والدفتر `chapters/ch16/ch16_lab.ipynb`.

وللفصل السابع عشر: `python chapters/ch17/fast.py` يقيس ما يحفظه انتباهنا والدالة المسرّعة وزمنهما بأطوال مختلفة، و`python chapters/ch17/solutions.py` (نحو دقيقة)، والدفتر `chapters/ch17/ch17_lab.ipynb`. والزمن يختلف من جهاز إلى آخر.

وللفصل الثامن عشر: `python chapters/ch18/engine.py` يبني ملفات التوكنات في `data/tokens` ويفحصها، و`python chapters/ch18/solutions.py` (نحو أربع دقائق)، والدفتر `chapters/ch18/ch18_lab.ipynb`. وملفات `data/tokens` تُولَّد ولا تُحفظ في المستودع.

وللفصل التاسع عشر: `python chapters/ch19/learning.py` يدرّب بـAdamW الذي كتبناه وبنسخة PyTorch ويقارنهما، و`python chapters/ch19/solutions.py` (نحو سبع دقائق)، والدفتر `chapters/ch19/ch19_lab.ipynb`.

وللفصل العشرين: `python chapters/ch20/mixed.py` يدرّب بـ32 بتًا وبـbfloat16 وبتراكم التدرّجات بثلاث بذور، و`python chapters/ch20/solutions.py` (نحو ست دقائق)، والدفتر `chapters/ch20/ch20_lab.ipynb`.

وللفصل الحادي والعشرين: `python chapters/ch21/resume.py` يدرّب متصلًا، و`python chapters/ch21/resume.py --resume F` يكمل من ملف حفظ في عملية جديدة، و`python chapters/ch21/solutions.py` (نحو دقيقتين)، والدفتر `chapters/ch21/ch21_lab.ipynb`. وملفات `data/checkpoints` تُولَّد ولا تُحفظ في المستودع.

وللفصل الثاني والعشرين: `python chapters/ch22/monitor.py` يدرّب ثلاثة تدريبات (سليم، ويحفظ، وينفجر) ويكتب سجلاتها في `data/logs`، و`python chapters/ch22/solutions.py` (نحو أربع دقائق)، والدفتر `chapters/ch22/ch22_lab.ipynb`.

وللفصل الثالث والعشرين: `python chapters/ch23/corpus.py` ينزّل نحو 60 ميغابايت من نصوص الويب (FineWeb2-HQ وFineWeb-Edu، بترخيص ODC-By) وينظفها ويتعلم المُجزِّئ ويكتب التوكنات في `data/web_tokens` (دقيقتان إلى خمس)، و`python chapters/ch23/pretrain.py` يدرّب من الصفر ويحفظ في `data/pretrain` (دقيقتان إلى ست)، ومعه `--resume` إن انقطع. و`python chapters/ch23/solutions.py` (نحو ثلاثة أضعاف التدريب)، والدفتر `chapters/ch23/ch23_lab.ipynb`. والنصوص والتوكنات ونقاط الحفظ تُولَّد ولا تُحفظ في المستودع؛ مصدرها وترخيصها في `data/web/README.md`.

وللفصل الرابع والعشرين: `python chapters/ch24/instructions.py` يكتب بيانات التعليمات في `data/instructions` (بطاقتها في `data/instructions/README.md`)، و`python chapters/ch24/solutions.py`، والدفتر `chapters/ch24/ch24_lab.ipynb`. ويحتاج النموذج الأساسي والمُجزِّئ من الفصل الثالث والعشرين.

وللفصل الخامس والعشرين: `python chapters/ch25/sft.py` يضبط النموذج الأساسي على بيانات التعليمات ويحفظ أفضل أوزان في `data/sft/best.pt` (أقل من دقيقة)، و`python chapters/ch25/solutions.py` (بضع دقائق)، والدفتر `chapters/ch25/ch25_lab.ipynb`.

وللفصل السادس والعشرين: `python chapters/ch26/dpo.py` يبني أزواج التفضيل من أخطاء النموذج المضبوط ويدرّب DPO مع خسارة الضبط، ويحفظ في `data/dpo` (نحو دقيقة)، و`python chapters/ch26/solutions.py` (نحو عشر دقائق)، والدفتر `chapters/ch26/ch26_lab.ipynb`.

وللفصل السابع والعشرين: `python chapters/ch27/reward.py` يقيس بالمتحقق إشارة التعلم للنموذج المضبوط، بثماني عيّنات لكل سؤال، على أسئلة التدريب والتحقق (نحو دقيقة)، و`python chapters/ch27/solutions.py` (نحو دقيقة)، والدفتر `chapters/ch27/ch27_lab.ipynb`.

وللفصل الثامن والعشرين: `python chapters/ch28/grpo.py` يدرّب النموذج المضبوط بـGRPO ومكافأة المتحقق، ثلاثمئة خطوة، ويحفظ في `data/grpo` (نحو أربع دقائق)، و`python chapters/ch28/solutions.py` (نحو عشر دقائق)، والدفتر `chapters/ch28/ch28_lab.ipynb`.

وللفصل التاسع والعشرين: `python chapters/ch29/evaluate.py` يقيس النماذج كلها بطريقة واحدة على التحقق، ويدرّب الضبط بأربع بذور أخرى في `data/sft_seeds`، ويقارن كل نموذج بالضبط سؤالًا بسؤال (نحو خمس دقائق أول مرة)، و`python chapters/ch29/solutions.py` (نحو عشر دقائق)، والدفتر `chapters/ch29/ch29_lab.ipynb`.

وللفصل الثلاثين: `python chapters/ch30/decode.py` يولّد بالنموذج الأساسي من بدايات نصوص الويب بكل طريقة اختيار، ويقيس التكرار والاحتمال، ومعهما التكملة البشرية (أقل من دقيقة)، و`python chapters/ch30/solutions.py` (بضع دقائق)، والدفتر `chapters/ch30/ch30_lab.ipynb`.

وللفصل الحادي والثلاثين: `python chapters/ch31/cache.py` يقيس زمن التوليد بذاكرة المفاتيح والقيم ودونها، بالنموذج الأساسي وبنموذج أكبر بأوزان عشوائية (أقل من دقيقة)، و`python chapters/ch31/solutions.py` (أقل من دقيقة)، والدفتر `chapters/ch31/ch31_lab.ipynb`.

وللفصل الثاني والثلاثين: `python chapters/ch32/quant.py` يكمّم النموذج المضبوط بسبع طرق، ويطبع الحجم والإجابات الصحيحة على التحقق والكسب والخسارة (أقل من دقيقة)، و`python chapters/ch32/solutions.py` (نحو دقيقة)، والدفتر `chapters/ch32/ch32_lab.ipynb`.

وللفصل الثالث والثلاثين: `python chapters/ch33/spec.py` يولّد بفك الترميز التخميني بجدول ثنائي، ويطبع كم ناتجًا طابق النموذج وحده، والتوكنات لكل تمرير، والسرعة (أقل من دقيقة)، و`python chapters/ch33/solutions.py` (نحو ثلاث دقائق)، والدفتر `chapters/ch33/ch33_lab.ipynb`.

وللفصل الرابع والثلاثين: `python chapters/ch34/harness.py` يبني مجموعة الاختبار الجديدة ويجمّدها ويطبع بصمتها، والقياس كله في الفصل نفسه، و`python chapters/ch34/solutions.py` (أقل من دقيقة)، والدفتر `chapters/ch34/ch34_lab.ipynb`.

وللفصل الخامس والثلاثين: `python chapters/ch35/tools.py` يضبط النموذج على طلب الأداة إن لم يجد أوزانه (أقل من دقيقة)، ثم يقيس حلقة الوكيل على المجموعة المجمّدة، و`python chapters/ch35/solutions.py` (نحو دقيقة)، والدفتر `chapters/ch35/ch35_lab.ipynb`.

وللفصل السادس والثلاثين: `python chapters/ch36/serve.py` يخدم 65 طلبًا بثلاث جدولات، ويطبع التوكنات في الثانية وعدد الخطوات لكل منها (أقل من دقيقة)، و`python chapters/ch36/solutions.py` (أقل من دقيقة)، والدفتر `chapters/ch36/ch36_lab.ipynb`.

وللفصل السابع والثلاثين: `python chapters/ch37/pipeline.py` يشغّل السلسلة كلها في `data/pipeline/run`، من نصوص الويب إلى المحرك (نحو عشر دقائق أول مرة، وثانية بعدها)، و`python chapters/ch37/solutions.py` (نحو دقيقتين بعد السلسلة)، والدفتر `chapters/ch37/ch37_lab.ipynb`.

وللفصل الثامن والثلاثين: `python chapters/ch38/final.py` يضيف مرحلتين إلى السلسلة، الاستطلاع والتدريب الكامل لنموذج بـ1.25 مليون مَعلَمة (نحو عشر دقائق على حاسوب لا يفعل غيره، بعد السلسلة)، و`python chapters/ch38/solutions.py` (نحو ربع ساعة، لأن التمرين الثامن يدرّب نموذجًا ثالثًا)، والدفتر `chapters/ch38/ch38_lab.ipynb`.

وللفصل التاسع والثلاثين: `python chapters/ch39/align.py` يضبط النموذجين بثلاث بذور لكل منهما، ويقيس الستة على المجموعة المجمّدة (نحو خمس دقائق بعد سلسلة الفصل 38)، و`python chapters/ch39/solutions.py` (نحو أربع دقائق)، والدفتر `chapters/ch39/ch39_lab.ipynb`.

وللفصل الأربعين: `python chapters/ch40/release.py` يضيف مرحلة الإطلاق إلى السلسلة، ويكتب في `data/pipeline/run/release` النموذج ومُجزِّئه وإعداده وبطاقته وبصماتها، ثم يحمّله بعد أن يتحقق منها ويسأله (ثوانٍ بعد سلسلة الفصل 39). واسأله سؤالك: `python chapters/ch40/release.py "أعد كتابة هذه الكلمة: قمر"`. و`python chapters/ch40/solutions.py` (نحو دقيقة)، والدفتر `chapters/ch40/ch40_lab.ipynb`.

وللفصل الحادي والأربعين: `python chapters/ch41/scaling.py` يدرّب شبكة قوانين التوسع، ويجمّد التنبؤ، ثم يختبره، ثم يدرّب نموذجين بحساب الفصل 38 (نحو أربعين دقيقة على حاسوب لا يفعل غيره، ويكمل من حيث وقف إن قطعته)، و`python chapters/ch41/solutions.py` (نحو ساعة، أكثرها التمرين السابع).

وللفصل الثاني والأربعين: `python chapters/ch42/distributed.py` يشغّل عمليات تتبادل الأعداد بمكتبة gloo: الجمع الحلقي، والبيانات المتوازية، وتقسيم حالة المحسِّن، والمقارنة بـDistributedDataParallel، وتقسيم الطبقة (دقائق قليلة)، و`python chapters/ch42/solutions.py` (دقائق قليلة).

وللملحق ب: `python chapters/appb/open_model.py` ينزّل أوزان Qwen3-0.6B مرة واحدة إلى `data/qwen3-0.6b` (نحو 1.5 غيغابايت، برخصة Apache 2.0)، ويحمّلها في نموذج الفصل السادس عشر، ويسأله. والأوزان ليست من هذا الكتاب، ولا تُرفع إلى هذا المستودع.

## التمارين

لكل فصل من 1 إلى 42، وللملحق ب، ملف `chapters/chNN/EXERCISES_AR.md`: ثمانية تمارين على ثلاثة مستويات، للفهم وللتطبيق وللتحدي، وإجاباتها كاملة في آخره. والحلول البرمجية لتمارين التطبيق والتحدي في `chapters/chNN/solutions.py`. والأرقام في الإجابات مقيسة على جهازين، وقد تختلف قليلًا على جهازك.

## المشروع المتراكم

شُغّلت شيفرة `project/` واختُبرت على Linux مع Python 3.12 وPyTorch 2.5.1. أما مختبر الفصل الأول فاختُبر أيضًا على Windows مع Python 3.13. ولم يُختبر المشروع الكامل بعد على Windows أو على بطاقة رسومات.

```bash
cd project
PYTHONPATH=src python -m unittest discover -s tests
```

على Windows PowerShell:

```powershell
cd project
$env:PYTHONPATH = "src"
python -m unittest discover -s tests -p "test_tokenizer.py"
```

**قيود معروفة**

- نموذج الفصل 38 تعليمي صغير (918,656 مَعلَمة)، ولا يجيب إجابات صحيحة. لا تستعمله مساعدًا.
- نقاط الحفظ الكاملة (مثل وزن Base) لا تُحمَّل إلا في بيئة مطابقة لبيئة التدريب. سيُعالج هذا مع الفصل 21.
- نص الكتاب غير موجود هنا، ولذلك يفشل هنا اختبار الجرد `test_parent_inventory_is_pinned` والأمر `audit_ch40.py --verify-final-manifest`. هذا متوقع.

</div>
