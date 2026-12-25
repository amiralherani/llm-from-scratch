# عقد محرك CH36 — Serving v1 (تعليمي محلي)
**المضيف:** CLI أو HTTP 127.0.0.1 فقط. لا TLS/auth/multi-tenant sandbox أو نشر عام.

## الطلب
```json
{"version":1,"request_id":"demo-1","prompt":"What is 8 + 9?","max_new_tokens":12}
```
- كائن JSON مسطح واحد؛ UTF-8 صارم قبل وبعد escape، لا مفاتيح مكررة/زائدة، لا float/NaN/Infinity/bool كعدد.
- body ≤8192 بايت، prompt غير فارغ بعد strip للاختبار فقط (لا نحذف المسافات فعليًا) ≤4096 بايت UTF-8، نسمح newline وCR وTAB، نرفض Cc الأخرى.
- request_id ASCII يبدأ بحرف أو رقم ثم حروف/أرقام و._-؛ 1..64 حرفًا. ليس هوية أو مفتاح idempotency.
- max_new_tokens صحيح 1..64؛ version=1 صحيح بالضبط.
- القالب CH24 user فقط: BOS + رأس user + محتوى BPE مستقل + EOS + رأس assistant مفتوح. ميزانية P+N≤128، وإلا رفض، لا قص. نص يشبه رأس الدور داخل المحتوى ليس تغييرًا للسلطة.
- greedy temperature=0، seed ثابت وغير متاح في الطلب؛ لا state بين الطلبات، لا أدوات أو أوامر أو checkpoint من العميل.

## الرد
النجاح: version/request_id/status=ok/result/timing/worker_pid. result يتضمن النص وutf8_valid وstop_reason وgenerated_ids وعداداتها وعدادات prefill/decode/forward وpeak_cache_bytes، أزمنة tokenization/prefill/decode، بصمتي model/checkpoint. لا يرد prompt أو prompt_ids أو مسار وزن؛ قد يكرر النموذج أجزاء النص في توليده (لا ضمان عدم echo). رفض: version/request_id/status=error/error={code,message}/timing/worker_pid. قبل ID صالح يكون null. الرد محدود 65536 بايت؛ error.message ثابت. worker_pid تشخيص محلي لا تعريف هوية المستخدم.
- queue_s انتظار المجدول فقط، startup_s بدء spawn وتحميل lineage/handshake، generation_s ترميز/forward/guard/IPC وتنظيف timeout. reuse يجعل startup=0. قبل القبول null، بعض أخطاء supervisor تعيد الصفر للمراحل التي لم تبدأ. tokenization_s وprefill_s/decode_s للمرحلة المعينة؛ prefill/decode حول cache.forward. لا TTFT للعميل.
- 200 success؛ 422 context_limit؛ 429 queue_full؛ 504 generation_timeout؛ 503 startup/close أو connections full؛ 500 worker_failed/response_limit؛ رفض parser/HTTP 400/403/404/405/408/411/413/415/417/431 وفق السبب. healthz = liveness فقط، لا readiness.

## HTTP
socketserver + HTTP/1.0 و1.1 subset، اتصال واحد لطلب واحد. POST /v1/generate وGET /healthz؛ Host في 1.1 مطابق loopback:port. لا Origin أو ضغط أو Transfer-Encoding أو Expect/keepalive/CORS/streaming. Content-Length إلزامي للـPOST وContent-Type application/json [charset=utf-8]. حد 8192 بايت للرأس، 32 header، سقف 8 handler افتراضي (1..32)، backlog 8 يخضع لـOS. مهلة مطلقة للرأس والجسم 3s، الكتابة 1s. ليس تطبيق HTTP عامًا أو خادم إنتاج.

## العامل
ServingSupervisor مصنع موثوق؛ spawn عملية واحدة + خيط dispatch، FIFO max_pending=4 (1..64) بالإضافة إلى واحد active. لا deadline مستقل لعمر الطابور أو end-to-end، لكن admission محدود. مهلة بدء 45s وتوليد 5s افتراض CLI والإعداد المجمد، constructor 15s/2s. generation deadline بعد الجاهزية. IPC عبر Pipe JSON bytes ≤65536 وخيط I/O لضبط الانتظار حتى لو تسلم جزءًا من الرسالة. terminate ثم join وتصعيد kill عند الحاجة؛ لا إعادة استخدام القناة. يستعاد العامل عند الطلب التالي. ليست hard real-time؛ process.start نفسه لا يمكن قطعه فوريًا، وقد يزيد زمن OS والتنظيف. close يرفض pending/new ويسمح للactive بإكمال أو بلوغ المهلة ثم يجمع. لا retry تلقائي، ولا ملفات أو شبكة أو tool calls من العميل. العملية بنفس صلاحية المستخدم لا OS security sandbox. اختبار Linux CPU فقط؛ لا اختبار Windows/GPU هنا.
