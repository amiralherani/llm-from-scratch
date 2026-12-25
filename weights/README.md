<div dir="rtl">

# الأوزان المدرّبة: للمساعدة فقط

هذه أوزان النماذج التي درّبناها في الكتاب، على الخادم السحابي الذي قيست عليه أرقامه. هي للمساعدة فقط: لمن يريد أن يكمل فصلًا دون أن ينتظر تدريب ما قبله، أو أن يقارن نتيجته بنتيجتنا. والأصل أن تدرّبها أنت، كما يشرح الكتاب، فالتدريب نفسه هو الدرس.

| الملف | من الفصل | ما هو |
|---|---|---|
| `data/web_tokens/merges.json` | 23 | قواعد الدمج للمُجزِّئ ذي الـ2048 توكنًا، الذي تُقرأ به الأوزان كلها |
| `data/pretrain/best.pt` | 23 | النموذج الأساسي بعد التدريب المسبق |
| `data/sft/best.pt` | 25 | النموذج بعد الضبط بالتعليمات |
| `data/dpo/dpo_sft/best.pt` | 26 | DPO مع خسارة الضبط |
| `data/grpo/last.pt` | 28 | النموذج بعد GRPO |
| `data/tools/best.pt` | 35 | النموذج الذي تعلّم استدعاء الأدوات |
| `data/pipeline/run/big/best.pt` | 38 | النموذج الأكبر، 1,250,432 مَعلَمة، بعد التدريب المسبق الختامي |
| `data/pipeline/run/release/` | 40 | الإطلاق كاملًا: الأوزان، والمُجزِّئ، والإعداد، وبطاقة النموذج، والبصمات |

## الاستعمال

انسخ مجلد `weights/data` إلى `lab/data`، فيجد كل فصل الملف الذي ينتظره في مكانه:

```bash
cp -r weights/data/. lab/data/
```

وتحقق من أن الملفات وصلت كما هي:

```bash
cd weights && sha256sum -c SHA256SUMS.txt
```

وأوزانك أنت، إن درّبتها على جهازك، لن تطابق هذه بايتًا ببايت: ترتيب العمليات العشرية يختلف بين المعالجات، كما يشرح الكتاب. لكن أرقامها ستكون قريبة من أرقامه.

## البيانات

دُرّبت هذه النماذج على عينات من FineWeb وFineWeb-2، ورخصتهما ODC-By 1.0. ولا نرفع النصوص نفسها: ينزّلها الفصل الثالث والعشرون.

</div>

## English

Trained weights from the book, produced on the cloud machine on which the book's numbers were measured. **They are provided only as a convenience**: to continue a chapter without waiting for the training before it, or to compare your results with ours. Training them yourself, as the book explains, is the lesson.

Copy them into the lab with `cp -r weights/data/. lab/data/`, and verify with `sha256sum -c SHA256SUMS.txt` from this folder. Your own weights will not match these byte for byte (floating-point order differs across processors), but their numbers should be close. The models were trained on samples of FineWeb and FineWeb-2 (ODC-By 1.0); the texts themselves are downloaded by chapter 23 and are not stored here.
