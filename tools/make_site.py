"""Builds the book website in docs/: docs/index.html (Arabic) and docs/en/index.html (English).

    python tools/make_site.py
"""
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = "https://github.com/amiralherani/llm-from-scratch"
MATH = "https://amiralherani.github.io/math-ai-labs/"

AR_TITLES = """كيف يقرأ الحاسوب النص؟|بيانات نثق بها|من المعرّفات إلى المتجهات|خريطة النموذج قبل بنائه|أول نموذج لغوي|التطبيع|الانتباه|الانتباه السببي متعدد الرؤوس|التغذية الأمامية|أول محوّل لغوي كامل|التدريب الحقيقي|RMSNorm، والتطبيع قبل الجمع أم بعده|ترميز المواضع بالدوران (RoPE)|الانتباه بالاستعلامات المجمّعة (GQA)|التغذية الأمامية ذات البوابة (SwiGLU)|النموذج الحديث كاملًا|الانتباه السريع|محرك بيانات التدريب|عملية التعلّم|الدقة المختلطة وتراكم التدرّجات|حفظ التدريب واستئنافه|مراقبة التدريب|التدريب المسبق الكامل من الصفر|صيغة المحادثة وبيانات التعليمات|الضبط بالتعليمات|المواءمة بالتفضيلات (DPO)|المكافآت القابلة للتحقق|GRPO|تقييم ما بعد التدريب|محرك التوليد|ذاكرة المفاتيح والقيم|التكميم|فك الترميز التخميني|منظومة التقييم|استدعاء الأدوات|محرك التشغيل|السلسلة الكاملة|التدريب المسبق الختامي|الضبط والتقييم المقارن|ولادة النموذج النهائي|قوانين التوسع على جهازك|التدريب الموزّع بأيدينا""".split("|")
EN_TITLES = """How Does a Computer Read Text?|Data We Can Trust|From IDs to Vectors|A Map of the Model Before We Build It|A First Language Model|Normalization|Attention|Causal Multi-Head Attention|The Feed-Forward Network|A First Complete Transformer|Real Training|RMSNorm, and Normalizing Before or After the Sum|Rotary Position Embedding (RoPE)|Grouped-Query Attention (GQA)|The Gated Feed-Forward Network (SwiGLU)|The Complete Modern Model|Fast Attention|The Training Data Engine|The Learning Process|Mixed Precision and Gradient Accumulation|Saving and Resuming Training|Monitoring Training|Full Pretraining from Scratch|The Chat Format and Instruction Data|Instruction Tuning|Preference Alignment (DPO)|Verifiable Rewards|GRPO|Post-Training Evaluation|The Generation Engine|The Key-Value Cache|Quantization|Speculative Decoding|The Evaluation Suite|Tool Calling|The Serving Engine|The Full Pipeline|The Final Pretraining|Comparative Tuning and Evaluation|The Birth of the Final Model|Scaling Laws on Your Machine|Distributed Training by Hand""".split("|")
assert len(AR_TITLES) == len(EN_TITLES) == 42

STAGES = [(1, 11), (12, 17), (18, 23), (24, 29), (30, 36), (37, 40), (41, 42)]

T = {
"ar": dict(
    lang="ar", dir="rtl", other="en/", other_label="English",
    page_title="صناعة النماذج اللغوية الكبيرة من الصفر — د. عامر الهريني",
    author="د. عامر الهريني",
    nav=[("#book", "الكتاب"), ("#chapters", "الفصول"), ("#lab", "المختبر"), ("#author", "المؤلف"), ("#cite", "التوثيق")],
    eyebrow="الطبعة الثانية · دار الجندي للنشر والتوزيع",
    title="صناعة النماذج اللغوية الكبيرة<br>من الصفر",
    latin="LLM from Scratch: Building a Large Language Model, Byte by Byte",
    sub="من أول توكن إلى نموذج ذكاء اصطناعي يحادثك",
    lede="كتاب جامعي يبني نموذجًا لغويًا كبيرًا كاملًا بالعربية والإنجليزية، من أول بايت حتى نموذج مضبوط يُطلق ببطاقته. كل قطعة يكتبها القارئ بيده: المُجزِّئ، والانتباه، والمحوّل الحديث، والتدريب المسبق على نصوص الويب، والضبط بالتعليمات، والمواءمة بالتفضيلات، والتقييم الإحصائي، ومحرك التوليد. وكل رقم في الكتاب مقيس فعلًا، على جهازين.",
    btn_repo="المستودع على GitHub", btn_lab="ابدأ المختبر",
    stats=[("42", "فصلًا"), ("774", "صفحة"), ("79", "شكلًا"), ("344", "تمرينًا بإجاباته"), ("85", "مرجعًا"), ("1.25", "مليون مَعلَمة في النموذج النهائي")],
    why_h="ما الذي يميّز الكتاب",
    why=[("يُبنى ولا يُوصف", "لا مكتبة جاهزة تخفي القطعة التي ندرسها. نكتب كل جزء من النموذج، ثم نقارنه بنسخة PyTorch، ولا ننتقل حتى يتطابقا."),
         ("كل رقم مقيس على جهازين", "شُغّلت أمثلة الكتاب كلها على خادم سحابي وعلى حاسوب Windows عادي. وحين يختلف الجهازان، نقول لماذا، ونتعلم من الفرق."),
         ("مصطلح بلغتين", "لكل فصل مربع بمصطلحاته بالعربية والإنجليزية، كما سيسمعها الطالب في المحاضرات ويقرؤها في الأبحاث، ومسرد كامل بالاتجاهين."),
         ("صراحة في النتائج", "نكتب خطة القياس قبل التجربة، ونفصل التحسن الحقيقي عن أثر البذرة باختبارات إحصائية ومجالات ثقة، ونذكر ما لم ينجح."),
         ("سلسلة تعاد بأمر واحد", "الفصول الأخيرة تجمع كل ما سبق في سلسلة واحدة تبصم مدخلاتها، فتعيد صنع النموذج النهائي من نصوص الويب الخام، وتطلقه ببطاقة وبصمات."),
         ("مختبر لكل فصل", "شيفرة كل مثال، ودفتر لكل فصل، و344 تمرينًا على ثلاثة مستويات، بإجاباتها وحلولها البرمجية، في هذا المستودع.")],
    ch_h="الفصول الاثنان والأربعون", ch_word="الفصل",
    stage_names=["من النص إلى أول محوّل", "النموذج الحديث", "التدريب المسبق", "ما بعد التدريب", "التوليد والتشغيل", "السلسلة الكاملة", "نحو الحجم الحقيقي"],
    stage_out=["نموذج صغير كامل تدرّبه وتقيسه", "القطع التي تُبنى بها النماذج الكبيرة اليوم", "نموذج تعلّم من نصوص الويب بالعربية والإنجليزية", "نموذج يجيب، وطريقة لقياس هل تحسّن", "محرك يولّد بسرعة ويخدم طلبات كثيرة", "نموذج نهائي مُطلق، يُعاد صنعه بأمر واحد", "قوانين توسع تقيسها بنفسك، وتدريب موزّع تبنيه بيدك"],
    extra="ويتلو الفصل الثاني والأربعين قسمان: «ما لم نبنه، ومن أين تبدأ»، و«حدود النماذج، واستعمالها بمسؤولية». ثم ملحقان: عناصر Python، و«شيفرتك على نموذج مفتوح حقيقي» بأوزان Qwen3-0.6B. ثم مسرد للمصطلحات، و85 مرجعًا.",
    paths_h="ثلاث طرق لقراءة الكتاب",
    paths=[("المسار الكامل", "الفصول من 1 إلى 42 بالترتيب، وتمارين كل فصل بعده."),
           ("مسار المقرر الجامعي", "فصل دراسي من نحو أربعة عشر أسبوعًا: الفصول 1 إلى 11، و16، و19 إلى 25، و30، و34، و38 إلى 40 في القاعة، والباقي قراءة ذاتية."),
           ("المسار السريع", "لمن يعرف Python وأساسيات الشبكات العصبية: الفصول 1، و4، و10، و11، و16، و23، و24، و25، و30، ثم 37 إلى 40.")],
    fig_h="من أشكال الكتاب",
    figs=[("fig-1-2", "الشكل 1.2: الحرف، ونقطة ترميزه، وبايتاته في UTF-8. من هنا يبدأ الكتاب."),
          ("fig-7-1", "الشكل 7.1: الانتباه بأعداد صغيرة تُحسب باليد: درجات، ثم أوزان، ثم متوسط موزون."),
          ("fig-38-1", "الشكل 38.1: خسارة التحقق للنموذج الأساسي والنموذج الأكبر في التدريب المسبق الختامي."),
          ("fig-40-1", "الشكل 40.1: نسب النموذج النهائي: كل مرحلة تُعاد إن تغيّر شيء مما قبلها، وتُتخطى إن لم يتغير.")],
    lab_h="المختبر المرافق",
    lab_p="في هذا المستودع كل الشيفرة التي يبنيها الكتاب. وفي الكتاب رمز QR يقود إليه.",
    lab_rows=[("lab/chapters/", "ملفات كل فصل ودفتره، وتمارينه وإجاباتها (EXERCISES_AR.md، وبالإنجليزية EXERCISES_EN.md)، وحلولها البرمجية (solutions.py)."),
              ("lab/project/", "المشروع المتراكم: الحزمة arabic_llm التي تكبر فصلًا بعد فصل، واختباراتها وإعداداتها."),
              ("lab/lab_check.py", "يفحص أن بيئتك جاهزة، وأن أمثلة الفصل تعطي ما في الكتاب."),
              ("weights/", "أوزان النماذج المدرّبة في الكتاب، للمساعدة فقط: لمن يريد أن يكمل فصلًا دون أن ينتظر تدريب ما قبله."),
              ("docs/", "هذا الموقع.")],
    lab_note="البيانات لا تُرفع إلى المستودع: ينزّلها القارئ ويصنعها بتشغيل الفصول. والشيفرة والأوزان برخصة MIT.",
    run_h="التشغيل",
    run_p="الفصل الأول لا يحتاج إلا إلى Python 3.10 أو أحدث. ومن الفصل الثالث يحتاج إلى PyTorch، ويكفيه المعالج المركزي.",
    qr_cap="هذا الرمز مطبوع في الكتاب، ويقود إلى المستودع.",
    author_h="المؤلف",
    author_p="د. عامر الهريني، مؤلف سلسلة «رياضيات الذكاء الاصطناعي والنماذج الحديثة» في خمسة أجزاء، الصادرة عن دار الجندي للنشر والتوزيع في القدس سنة 2026. وهذا الكتاب رفيقها العملي: ما تبنيه السلسلة رياضيًا، يبنيه هذا الكتاب شيفرةً تعمل ونموذجًا يُدرَّب ويُقاس.",
    author_link="موقع سلسلة الرياضيات",
    cite_h="توثيق الكتاب في البحوث",
    cite="الهريني، عامر. (2026). <i>صناعة النماذج اللغوية الكبيرة من الصفر: من أول توكن إلى نموذج ذكاء اصطناعي يحادثك</i> (ط2). القدس: دار الجندي للنشر والتوزيع.",
    rights="شيفرة المختبر وأوزانه برخصة MIT. ونص الكتاب © 2026 دار الجندي للنشر والتوزيع — القدس، فلسطين، جميع الحقوق محفوظة للناشر.",
    alt_front="الغلاف الأمامي", alt_back="الغلاف الخلفي", img_suffix="ar", prefix="",
),
"en": dict(
    lang="en", dir="ltr", other="../", other_label="العربية",
    page_title="LLM from Scratch — Dr. Amir Al-Herani",
    author="Dr. Amir Al-Herani",
    nav=[("#book", "The book"), ("#chapters", "Chapters"), ("#lab", "Lab"), ("#author", "Author"), ("#cite", "Citation")],
    eyebrow="Second edition · Dar Al-Jundi for Publishing and Distribution",
    title="from Scratch",
    latin="صناعة النماذج اللغوية الكبيرة من الصفر",
    sub="Building a Large Language Model, Byte by Byte",
    lede="A university textbook, written in Arabic, that builds a complete Arabic–English large language model from the first byte to a tuned model released with its own card. The reader writes every piece by hand: the tokenizer, attention, the modern transformer, pretraining on web text, instruction tuning, preference alignment, statistical evaluation, and the generation engine. Every number in the book was actually measured, on two machines.",
    btn_repo="Repository on GitHub", btn_lab="Start the lab",
    stats=[("42", "chapters"), ("774", "pages"), ("79", "figures"), ("344", "exercises with answers"), ("85", "references"), ("1.25M", "parameters in the final model")],
    why_h="What sets the book apart",
    why=[("Built, not described", "No ready-made library hides the part under study. We write each component, compare it with PyTorch's, and move on only when they agree."),
         ("Every number measured on two machines", "All examples were run on a cloud server and on an ordinary Windows PC. When the machines disagree, the book says why and learns from the difference."),
         ("Terms in two languages", "Each chapter opens with its terms in Arabic and English, as students will hear them in lectures and read them in papers, and the book ends with a two-way glossary."),
         ("Honest results", "Measurement plans are written before experiments; real gains are separated from seed noise with significance tests and confidence intervals; what did not work is reported."),
         ("One command rebuilds everything", "The last chapters assemble a fingerprinted pipeline that rebuilds the final model from raw web text and releases it with a model card and checksums."),
         ("A lab for every chapter", "Code for every example, a notebook per chapter, and 344 exercises on three levels with answers and programmatic solutions, all in this repository.")],
    ch_h="The forty-two chapters", ch_word="Chapter",
    stage_names=["From text to a first transformer", "The modern model", "Pretraining", "Post-training", "Generation and serving", "The full pipeline", "Toward real scale"],
    stage_out=["A small, complete model you train and measure", "The components today's large models are built from", "A model that learned from Arabic and English web text", "A model that answers, and a way to tell whether it improved", "An engine that generates fast and serves many requests", "A released final model, rebuilt by one command", "Scaling laws you measure yourself, and distributed training you build by hand"],
    extra="Chapter 42 is followed by two short sections, \u201cWhat we did not build, and where to start\u201d and \u201cThe limits of models, and using them responsibly\u201d, then two appendices: Python, and \u201cYour code on a real open model\u201d with the weights of Qwen3-0.6B. Then a glossary, and 85 references.",
    paths_h="Three ways to read the book",
    paths=[("The full path", "Chapters 1 to 42 in order, with each chapter's exercises after it."),
           ("The university course", "A semester of about fourteen weeks: chapters 1\u201311, 16, 19\u201325, 30, 34 and 38\u201340 in class, the rest as self-study."),
           ("The fast path", "For readers who know Python and neural-network basics: chapters 1, 4, 10, 11, 16, 23, 24, 25, 30, then 37\u201340.")],
    fig_h="Figures from the book",
    figs=[("fig-1-2", "Figure 1.2: a character, its code point, and its UTF-8 bytes. This is where the book begins."),
          ("fig-7-1", "Figure 7.1: attention with numbers small enough to compute by hand: scores, then weights, then a weighted average."),
          ("fig-38-1", "Figure 38.1: validation loss of the base and the larger model in the final pretraining."),
          ("fig-40-1", "Figure 40.1: the final model's lineage: each stage reruns if anything before it changed, and is skipped otherwise.")],
    lab_h="The companion lab",
    lab_p="This repository holds all the code the book builds. A QR code in the book leads here.",
    lab_rows=[("lab/chapters/", "Each chapter's files and notebook, its exercises and answers (EXERCISES_EN.md, and the Arabic EXERCISES_AR.md), and programmatic solutions (solutions.py)."),
              ("lab/project/", "The cumulative project: the arabic_llm package that grows chapter by chapter, with its tests and configs."),
              ("lab/lab_check.py", "Checks that your environment is ready and that each chapter's examples reproduce the book."),
              ("weights/", "The book's trained weights, provided only as a convenience, to continue a chapter without waiting for the training before it."),
              ("docs/", "This website.")],
    lab_note="Datasets are not stored in the repository; readers download and build them by running the chapters. Code and weights are released under the MIT License.",
    run_h="Running it",
    run_p="Chapter 1 needs only Python 3.10 or newer. From chapter 3 on, PyTorch is needed; a CPU is enough.",
    qr_cap="This code is printed in the book and leads to the repository.",
    author_h="The author",
    author_p="Dr. Amir Al-Herani is the author of the five-part series \u201cMathematics of Artificial Intelligence and Modern Models\u201d, published by Dar Al-Jundi for Publishing and Distribution in Jerusalem in 2026. This book is its practical companion: what the series builds mathematically, this book builds as working code and as a model that is trained and measured.",
    author_link="The mathematics series website",
    cite_h="Citing the book",
    cite="Al-Herani, A. (2026). <i>LLM from Scratch: Building a Large Language Model, Byte by Byte</i> [in Arabic: <span lang=ar dir=rtl>صناعة النماذج اللغوية الكبيرة من الصفر</span>] (2nd ed.). Jerusalem: Dar Al-Jundi for Publishing and Distribution.",
    rights="The lab's code and weights are released under the MIT License. The text of the book is \u00a9 2026 Dar Al-Jundi for Publishing and Distribution \u2014 Jerusalem, Palestine, all rights reserved.",
    alt_front="Front cover", alt_back="Back cover", img_suffix="en", prefix="../",
),
}

CSS = """
:root{--ink:#1f2d55;--amber:#d98a26;--paper:#f6f4ef;--card:#fff;--muted:#5a6680;--line:#dfe3ea;--wash:#eef1f6}
*{box-sizing:border-box}html{scroll-behavior:smooth}
body{margin:0;background:var(--paper);color:#1d2733;font:400 17px/1.85 "IBM Plex Sans Arabic","IBM Plex Sans",system-ui,sans-serif}
[lang=ar] body,body[dir=rtl]{font-family:"Noto Naskh Arabic","IBM Plex Sans Arabic",serif;font-size:18px}
h1,h2,h3,.nav,.btn,.stat b,.eyebrow,th,.chip{font-family:"IBM Plex Sans Arabic","IBM Plex Sans",system-ui,sans-serif}
a{color:var(--ink)}
.wrap{max-width:1120px;margin:0 auto;padding:0 28px}
header.top{position:sticky;top:0;z-index:5;background:rgba(246,244,239,.93);backdrop-filter:blur(6px);border-bottom:1px solid var(--line)}
header.top .wrap{display:flex;align-items:center;justify-content:space-between;height:60px}
.brand{font:700 16px "IBM Plex Sans Arabic",sans-serif;color:var(--ink);text-decoration:none}
.brand span{font:500 15px "Cormorant Garamond",serif;color:var(--amber);letter-spacing:1px;margin-inline-start:8px}
.nav a{margin-inline-start:22px;text-decoration:none;font-size:15px;color:var(--muted)}.nav a:hover{color:var(--ink)}
.nav a.lang{color:var(--amber);font-weight:600}
.hero{padding:64px 0 48px}.hero .wrap{display:grid;grid-template-columns:1.25fr .75fr;gap:56px;align-items:center}
.eyebrow{color:var(--amber);font-weight:600;font-size:15px;letter-spacing:.3px}
.llm{font:700 92px/1 "IBM Plex Sans",sans-serif;color:var(--amber);letter-spacing:4px;margin:14px 0 6px}
.hero h1{font-size:40px;line-height:1.35;color:var(--ink);margin:6px 0 10px}
.latin{font:500 21px "Cormorant Garamond",serif;color:var(--muted)}
[dir=ltr] .latin{font-family:"Noto Naskh Arabic",serif;font-size:19px}
.sub{font-weight:600;color:var(--ink);font-size:19px;margin:14px 0 6px}
.lede{color:#36414f;margin:12px 0 26px}
.btn{display:inline-block;padding:11px 22px;border-radius:8px;background:var(--ink);color:#fff;text-decoration:none;font-weight:600;font-size:15px;margin-inline-end:10px}
.btn.alt{background:transparent;color:var(--ink);border:1.5px solid var(--ink)}
.covers{position:relative;height:470px}
.covers img{position:absolute;width:300px;border-radius:4px;box-shadow:0 18px 40px rgba(31,45,85,.22)}
.covers .f{inset-inline-start:0;top:0;z-index:2}.covers .b{inset-inline-start:110px;top:44px;opacity:.95}
.stats{background:var(--ink);color:#fff}.stats .wrap{display:grid;grid-template-columns:repeat(6,1fr);gap:12px;padding-top:26px;padding-bottom:26px}
.stat b{display:block;font-size:30px;color:var(--amber);line-height:1.2}.stat span{font-size:14px;opacity:.88;line-height:1.5;display:block}
section{padding:64px 0}section.alt{background:var(--card);border-top:1px solid var(--line);border-bottom:1px solid var(--line)}
h2{font-size:29px;color:var(--ink);margin:0 0 26px;position:relative;padding-bottom:12px}
h2:after{content:"";position:absolute;inset-inline-start:0;bottom:0;width:56px;height:3px;background:var(--amber)}
.grid3{display:grid;grid-template-columns:repeat(3,1fr);gap:20px}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:22px 24px}
section.alt .card{background:var(--paper)}
.card h3{margin:0 0 8px;font-size:18px;color:var(--ink)}.card p{margin:0;font-size:16px;color:#3b4652}
.stage{border:1px solid var(--line);border-radius:10px;background:var(--card);margin:0 0 12px;overflow:hidden}
.stage summary{cursor:pointer;list-style:none;display:grid;grid-template-columns:120px 1fr 1.3fr;gap:16px;padding:16px 22px;align-items:baseline}
.stage summary::-webkit-details-marker{display:none}
.stage .rng{font:600 15px "IBM Plex Sans Arabic","IBM Plex Sans",sans-serif;color:var(--amber)}.stage .nm{font:700 18px "IBM Plex Sans Arabic",sans-serif;color:var(--ink)}
.stage .out{color:var(--muted);font-size:16px}
.stage ol{margin:0;padding:6px 22px 18px;list-style:none;columns:2;column-gap:36px;border-top:1px solid var(--line)}
.stage li{padding:6px 0;break-inside:avoid;font-size:16px}.stage li i{font:400 13.5px "IBM Plex Sans Arabic","IBM Plex Sans",sans-serif;color:var(--muted);font-style:normal;margin-inline-end:10px}
.note{color:var(--muted);font-size:16px;margin-top:16px}
.figs{display:grid;grid-template-columns:1fr 1fr;gap:24px}
figure{margin:0;background:var(--card);border:1px solid var(--line);border-radius:10px;padding:18px}
figure img{width:100%;display:block}figcaption{font-size:14.5px;color:var(--muted);margin-top:10px;line-height:1.7}
table{width:100%;border-collapse:collapse;font-size:16px}td{padding:11px 10px;border-bottom:1px solid var(--line);vertical-align:top}
td code{font:500 14px "IBM Plex Mono",monospace;color:var(--ink);white-space:nowrap;direction:ltr;unicode-bidi:isolate}
pre{direction:ltr;text-align:left;background:#16203d;color:#e8ecf5;border-radius:10px;padding:18px 22px;font:400 14.5px/1.75 "IBM Plex Mono",monospace;overflow:auto}
.labgrid{display:grid;grid-template-columns:1.6fr .7fr;gap:40px;align-items:start}.labgrid>*,.hero .wrap>*{min-width:0}
.qr{text-align:center}.qr img{width:190px;background:#fff;padding:12px;border-radius:10px;border:1px solid var(--line)}.qr p{font-size:14px;color:var(--muted)}
.qr a{font:500 12px "IBM Plex Mono",monospace;direction:ltr;unicode-bidi:isolate}
.author p{max-width:820px}
.cite{background:var(--card);border-inline-start:3px solid var(--amber);padding:16px 22px;border-radius:4px}
footer{padding:30px 0 40px;color:var(--muted);font-size:14px;border-top:1px solid var(--line)}
@media(max-width:900px){body{overflow-x:hidden}.hero{padding-top:36px}.hero .wrap,.labgrid{grid-template-columns:1fr}.covers{height:auto;text-align:center}.covers .b{display:none}.covers .f{position:static;width:72%}.wrap{padding:0 20px}pre{font-size:12.5px}td code{white-space:normal;word-break:break-all}.stats .wrap{grid-template-columns:repeat(3,1fr)}.grid3{grid-template-columns:1fr}.figs{grid-template-columns:1fr}.stage summary{grid-template-columns:1fr}.stage ol{columns:1}.nav a:not(.lang){display:none}.llm{font-size:70px}.hero h1{font-size:32px}}
"""


def page(L):
    t = T[L]
    p = t["prefix"]
    titles = AR_TITLES if L == "ar" else EN_TITLES
    nav = "".join(f'<a href="{h}">{escape(n)}</a>' for h, n in t["nav"])
    stats = "".join(f'<div class="stat"><b>{a}</b><span>{escape(b)}</span></div>' for a, b in t["stats"])
    why = "".join(f'<div class="card"><h3>{escape(a)}</h3><p>{escape(b)}</p></div>' for a, b in t["why"])
    stages = ""
    for k, (a, b) in enumerate(STAGES):
        items = "".join(f'<li><i>{t["ch_word"]} {n}</i>{escape(titles[n - 1])}</li>' for n in range(a, b + 1))
        rng = f"{a}\u2013{b}" if L == "en" else f"{a} إلى {b}"
        stages += (f'<details class="stage"{" open" if k == 0 else ""}><summary><span class="rng">{rng}</span>'
                   f'<span class="nm">{escape(t["stage_names"][k])}</span><span class="out">{escape(t["stage_out"][k])}</span></summary>'
                   f'<ol>{items}</ol></details>')
    paths = "".join(f'<div class="card"><h3>{escape(a)}</h3><p>{escape(b)}</p></div>' for a, b in t["paths"])
    figs = "".join(f'<figure><img src="{p}assets/{f}-{t["img_suffix"]}.jpg" alt="{escape(c)}" loading="lazy"><figcaption>{escape(c)}</figcaption></figure>' for f, c in t["figs"])
    rows = "".join(f'<tr><td><code>{a}</code></td><td>{escape(b)}</td></tr>' for a, b in t["lab_rows"])
    head_title = (f'<div class="llm">LLM</div><h1>{t["title"]}</h1><div class="latin">{escape(t["latin"])}</div>'
                  if L == "ar" else
                  f'<div class="llm">LLM</div><h1>{t["title"]}</h1><div class="latin" lang="ar" dir="rtl">{escape(t["latin"])}</div>')
    return f"""<!DOCTYPE html>
<html lang="{t['lang']}" dir="{t['dir']}">
<head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{escape(t['page_title'])}</title>
<meta name="description" content="{escape(t['lede'][:180])}">
<meta property="og:title" content="{escape(t['page_title'])}"><meta property="og:image" content="{p}assets/cover_front.jpg">
<link rel="alternate" hreflang="{'en' if L == 'ar' else 'ar'}" href="{t['other']}">
<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Cormorant+Garamond:wght@500&family=IBM+Plex+Mono:wght@400;500;600&family=IBM+Plex+Sans+Arabic:wght@400;600;700&family=IBM+Plex+Sans:wght@400;600;700&family=Noto+Naskh+Arabic:wght@400;600&display=swap" rel="stylesheet">
<style>{CSS}</style>
</head>
<body dir="{t['dir']}">
<header class="top"><div class="wrap"><a class="brand" href="#">{escape(t['author'])}<span>LLM from Scratch</span></a>
<nav class="nav">{nav}<a class="lang" href="{t['other']}">{t['other_label']}</a></nav></div></header>

<div class="hero" id="book"><div class="wrap">
<div><div class="eyebrow">{escape(t['eyebrow'])}</div>{head_title}
<div class="sub">{escape(t['sub'])}</div>
<p class="lede">{escape(t['lede'])}</p>
<a class="btn" href="{REPO}">{escape(t['btn_repo'])}</a><a class="btn alt" href="#lab">{escape(t['btn_lab'])}</a></div>
<div class="covers"><img class="b" src="{p}assets/cover_back.jpg" alt="{escape(t['alt_back'])}"><img class="f" src="{p}assets/cover_front.jpg" alt="{escape(t['alt_front'])}"></div>
</div></div>

<div class="stats"><div class="wrap">{stats}</div></div>

<section><div class="wrap"><h2>{escape(t['why_h'])}</h2><div class="grid3">{why}</div></div></section>

<section class="alt" id="chapters"><div class="wrap"><h2>{escape(t['ch_h'])}</h2>{stages}<p class="note">{escape(t['extra'])}</p></div></section>

<section><div class="wrap"><h2>{escape(t['paths_h'])}</h2><div class="grid3">{paths}</div></div></section>

<section class="alt"><div class="wrap"><h2>{escape(t['fig_h'])}</h2><div class="figs">{figs}</div></div></section>

<section id="lab"><div class="wrap"><h2>{escape(t['lab_h'])}</h2>
<div class="labgrid"><div><p>{escape(t['lab_p'])}</p><table>{rows}</table><p class="note">{escape(t['lab_note'])}</p>
<h3>{escape(t['run_h'])}</h3><p>{escape(t['run_p'])}</p>
<pre>git clone {REPO}.git
cd llm-from-scratch/lab
python lab_check.py
python chapters/ch01/real_text.py</pre></div>
<div class="qr"><img src="{p}assets/qr.svg" alt="QR"><p>{escape(t['qr_cap'])}</p><a href="{REPO}">github.com/amiralherani/<br>llm-from-scratch</a></div></div>
</div></section>

<section class="alt" id="author"><div class="wrap author"><h2>{escape(t['author_h'])}</h2><p>{escape(t['author_p'])}</p><p><a href="{MATH}">{escape(t['author_link'])}</a></p></div></section>

<section id="cite"><div class="wrap"><h2>{escape(t['cite_h'])}</h2><p class="cite">{t['cite']}</p></div></section>

<footer><div class="wrap">{escape(t['rights'])}</div></footer>
</body></html>
"""


if __name__ == "__main__":
    (ROOT / "docs/index.html").write_text(page("ar"), encoding="utf-8")
    (ROOT / "docs/en/index.html").write_text(page("en"), encoding="utf-8")
    (ROOT / "docs/.nojekyll").write_text("", encoding="utf-8")
    print("docs/index.html docs/en/index.html")
