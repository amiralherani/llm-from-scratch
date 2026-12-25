# عقد CH30 — محرك الاستدلال

- Tiny Frozen (147,776 معاملًا، V=768، سياق 128) ووزن GRPO الموروث عبر CH29؛ اختيار زمني لا دليل جودة. لا وزن جديد أو تدريب، CPU FP32 في التجربة.
- SamplingConfig: τ منتهية ≥0؛ k إما None أو صحيح 1..V−2؛ 0<p≤1؛ bool وNaN/Inf مرفوضة. logits خام منتهية [V] وحساب FP64. PAD/BOS محظوران وEOS قانوني.
- Greedy: أصغر ID عند التعادل دون استهلاك RNG؛ المرشحات متجاهلة بعد التحقق. غير ذلك ترتيب top-k مستقر ثم softmax حراري ثم nucleus تشمل رمز العبور وإعادة التطبيع. p=1 بلا قص.
- generate_ids وgenerate_chat: موجه صحيح، BOS أول فقط، PAD ممنوع؛ توقف EOS جديدة لا تاريخية. أولوية EOS > context > budget، صفر ميزانية بلا forward. استعادة eval flags وRNG محلي؛ لا cache أو طلبات متزامنة.
- forward_calls=L، forward_token_positions=L*P+L*(L−1)/2، ليست زمنًا أو FLOPs أو ذاكرة.
- configs/inference/ch30.json مثبت SHA e2a7148c15285c46a9b1c5a85d1fc441cb0e05dece2b4c40d53b37b89ab7a129؛ 8 val × (1 greedy + 5*4 samples)=168. لا train/test scoring أو tuning/انتقاء. test CH29 مستهلك.
- 168/168 EOS، 0 صحيحة، 167 عددية خاطئة و1 malformed. 354 forward، 17,899 موضع دخل. 40/40 حقول CH29 التاريخية، 3/3 آثار حرفية. لا تغيير CH25 أو الأوزان. الهدف هندسة inference لا اختيار حرارة بناء على val.
