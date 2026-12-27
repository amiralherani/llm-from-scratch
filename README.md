<p align="center"><a href="https://amiralherani.github.io/llm-from-scratch/">الموقع</a> · <a href="https://amiralherani.github.io/llm-from-scratch/en/">Website (EN)</a> · <a href="lab/README.md">المختبر</a> · <a href="#english">English</a></p>

<p align="center"><img src="docs/assets/cover_front.jpg" width="300" alt="غلاف الكتاب"></p>

<div dir="rtl">

# صناعة النماذج اللغوية الكبيرة من الصفر — المختبر المرافق

**من أول توكن إلى نموذج ذكاء اصطناعي يحادثك.** تأليف د. عامر الهريني، الطبعة الثانية، دار الجندي للنشر والتوزيع — القدس، 2026.

كتاب جامعي يبني نموذجًا لغويًا كبيرًا كاملًا بالعربية والإنجليزية، من أول بايت حتى نموذج مضبوط يُطلق ببطاقته. يكتب القارئ كل قطعة بيده: المُجزِّئ، والانتباه، والمحوّل الحديث (RMSNorm وRoPE وGQA وSwiGLU)، والتدريب المسبق على نصوص الويب، والضبط بالتعليمات، وDPO وGRPO، والتقييم الإحصائي، ومحرك التوليد بذاكرة المفاتيح والقيم والتكميم والفك التخميني، واستدعاء الأدوات. وكل رقم في الكتاب مقيس فعلًا، على جهازين. وفي الكتاب رمز QR يقود إلى هذا المستودع.

| الفصول | المرحلة | ما تخرج به |
|---|---|---|
| 1 إلى 11 | من النص إلى أول محوّل | نموذج صغير كامل تدرّبه وتقيسه |
| 12 إلى 17 | النموذج الحديث | القطع التي تُبنى بها النماذج الكبيرة اليوم |
| 18 إلى 23 | التدريب المسبق | نموذج تعلّم من نصوص الويب بالعربية والإنجليزية |
| 24 إلى 29 | ما بعد التدريب | نموذج يجيب، وطريقة لقياس هل تحسّن |
| 30 إلى 36 | التوليد والتشغيل | محرك يولّد بسرعة ويخدم طلبات كثيرة |
| 37 إلى 40 | السلسلة الكاملة | نموذج نهائي مُطلق، يُعاد صنعه بأمر واحد |
| 41 إلى 42 | نحو الحجم الحقيقي | قوانين توسع تقيسها بنفسك، وتدريب موزّع تبنيه بيدك |
| الملحق ب | شيفرتك على نموذج مفتوح | أوزان Qwen3-0.6B في معمارية الكتاب نفسها، تُنزّل من صفحتها الرسمية ولا تُرفع هنا |

## ما في المستودع

| المسار | ما فيه |
|---|---|
| `lab/chapters/chNN/` | ملفات كل فصل ودفتره، وتمارينه الثمانية وإجاباتها (`EXERCISES_AR.md`، وبالإنجليزية `EXERCISES_EN.md`)، وحلولها البرمجية (`solutions.py`) |
| `lab/project/` | المشروع المتراكم: الحزمة `arabic_llm` التي تكبر فصلًا بعد فصل، واختباراتها وإعداداتها |
| `lab/lab_check.py` | يفحص أن بيئتك جاهزة، وأن أمثلة كل فصل تعطي ما في الكتاب |
| `weights/` | أوزان النماذج المدرّبة في الكتاب، للمساعدة فقط: لمن يريد أن يكمل فصلًا دون أن ينتظر تدريب ما قبله |
| `docs/` | موقع الكتاب على GitHub Pages، بالعربية والإنجليزية |

## التشغيل

```bash
git clone https://github.com/amiralherani/llm-from-scratch.git
cd llm-from-scratch/lab
python lab_check.py
```

الفصل الأول لا يحتاج إلا إلى Python 3.10 أو أحدث. ومن الفصل الثالث يحتاج إلى PyTorch، ويكفيه المعالج المركزي. وتفاصيل كل فصل في [`lab/README.md`](lab/README.md).

البيانات لا تُرفع إلى المستودع: ينزّلها القارئ ويصنعها بتشغيل الفصول، كما يشرح الكتاب. وأوزان النماذج المدرّبة في [`weights/`](weights/README.md)، للمساعدة فقط. والفصل 37 يجمعها كلها في سلسلة واحدة تعيد صنع النموذج النهائي من نصوص الويب الخام.

## توثيق الكتاب في البحوث

الهريني، عامر. (2026). *صناعة النماذج اللغوية الكبيرة من الصفر: من أول توكن إلى نموذج ذكاء اصطناعي يحادثك* (ط2). القدس: دار الجندي للنشر والتوزيع.

</div>

<a id="english"></a>

## English

**LLM from Scratch: Building a Large Language Model, Byte by Byte** — Dr. Amir Al-Herani, second edition, Dar Al-Jundi for Publishing and Distribution, Jerusalem, 2026. The book is written in Arabic.

A university textbook that builds a complete Arabic–English large language model from the first byte to a tuned model released with its own model card. The reader writes every piece by hand: the tokenizer, attention, the modern transformer (RMSNorm, RoPE, GQA, SwiGLU), pretraining on web text, instruction tuning, DPO and GRPO, statistical evaluation, and a generation engine with a key-value cache, quantization and speculative decoding, plus tool calling. Every number in the book was measured, on two machines. A QR code in the book leads to this repository.

- `lab/chapters/chNN/` — each chapter's code and notebook, its eight exercises with answers (`EXERCISES_EN.md` in English, `EXERCISES_AR.md` in Arabic), and programmatic solutions (`solutions.py`).
- `lab/project/` — the cumulative `arabic_llm` package, its tests and configs.
- `lab/lab_check.py` — checks your environment and that each chapter reproduces the book.
- `weights/` — the book's trained weights, provided only as a convenience.
- `docs/` — the book website (GitHub Pages), in Arabic and English.

Run `python lab_check.py` from `lab/`. Chapter 1 needs only Python 3.10+; from chapter 3 on, PyTorch (CPU is enough). Datasets are not stored here; readers download and build them by running the chapters. Trained weights are in [`weights/`](weights/README.md), as a convenience only.

**Citation.** Al-Herani, A. (2026). *LLM from Scratch: Building a Large Language Model, Byte by Byte* [in Arabic] (2nd ed.). Jerusalem: Dar Al-Jundi for Publishing and Distribution.

## الرخصة / License

شيفرة المختبر وأوزانه برخصة MIT: انظر [`LICENSE`](LICENSE). أما نص الكتاب فحقوقه محفوظة لدار الجندي للنشر والتوزيع.

The lab's code and weights are released under the MIT License; see [`LICENSE`](LICENSE). The text of the book is © 2026 Dar Al-Jundi for Publishing and Distribution, all rights reserved.
