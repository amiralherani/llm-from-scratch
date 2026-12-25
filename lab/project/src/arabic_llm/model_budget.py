"""ميزانية تحليلية لمعمارية CH04؛ لا تنشئ نموذجًا ولا تقيس أداء التشغيل.

كل عدد للمعاملات يشير إلى عناصر فريدة قابلة للتعلم. أوزان RoPE غير
موجودة ضمن هذه المعمارية، ولا تحسب مصفوفات الجيب/جيب التمام إن خُزنت.
"""

from math import prod

from .model_config import ModelConfig


def _positive_int(value: int, name: str) -> int:
    # bool فرع من int في Python، لكنه ليس بُعدًا صالحًا.
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _check_config(config: ModelConfig) -> None:
    if not isinstance(config, ModelConfig):
        raise TypeError("config must be a ModelConfig")


def _check_batch_sequence(
    config: ModelConfig, batch_size: int, sequence_length: int
) -> None:
    _check_config(config)
    _positive_int(batch_size, "batch_size")
    _positive_int(sequence_length, "sequence_length")
    if sequence_length > config.context_length:
        raise ValueError("sequence_length exceeds the configured context_length")


def parameter_counts(config: ModelConfig) -> dict[str, int]:
    """تفصيل أعداد المعاملات القابلة للتعلم، دون تكرار الوزن المربوط."""
    _check_config(config)
    d = config.d_model
    kv = config.n_kv_heads * config.head_dim
    f = config.ffn_hidden_dim

    # Q:[d,d]; K,V:[kv,d]; O:[d,d] (الأوزان بترتيب خرج، دخل).
    q = d * d
    k = d * kv
    v = d * kv
    o = d * d
    attention = q + k + v + o

    # SwiGLU: إسقاطان من d إلى f، وإسقاط عائد من f إلى d.
    gate, up, down = d * f, d * f, f * d
    ffn = gate + up + down
    norm1, norm2 = d, d
    norm = norm1 + norm2
    block = attention + ffn + norm
    all_blocks = config.n_layers * block

    embedding = config.vocab_size * d
    # حتى عند الربط، يبقى إسقاط LM head موجودًا حسابيًا، دون وزن جديد.
    lm_head = 0 if config.tie_embeddings else embedding
    final_norm = d
    rope = 0

    return {
        "embedding": embedding,
        "lm_head": lm_head,
        "q_per_layer": q,
        "k_per_layer": k,
        "v_per_layer": v,
        "o_per_layer": o,
        "attention_per_layer": attention,
        "gate_per_layer": gate,
        "up_per_layer": up,
        "down_per_layer": down,
        "ffn_per_layer": ffn,
        "rmsnorm_1_per_layer": norm1,
        "rmsnorm_2_per_layer": norm2,
        "rmsnorm_per_layer": norm,
        "block_per_layer": block,
        "all_blocks": all_blocks,
        "final_rmsnorm": final_norm,
        "rope_trainable": rope,
        "total": embedding + lm_head + all_blocks + final_norm + rope,
    }


def fp32_static_bytes(config: ModelConfig) -> dict[str, int]:
    """أربع مصفوفات FP32 كثيفة: الوزن، التدرج، وعزما AdamW.

    لا يشمل ذاكرة التفعيلات أو المخازن المؤقتة أو مؤشر خطوات المحسّن
    أو PyTorch/CUDA أو نسخ أوزان الدقة المختلطة؛ ليس تقديرًا لذروة الذاكرة.
    """
    bytes_per_array = 4 * parameter_counts(config)["total"]
    return {
        "weights": bytes_per_array,
        "gradients": bytes_per_array,
        "adam_first_moment": bytes_per_array,
        "adam_second_moment": bytes_per_array,
        "adam_moments": 2 * bytes_per_array,
        "weights_gradients_moments": 4 * bytes_per_array,
    }


def _tensor(shape: list[int], bytes_per_element: int) -> dict:
    elements = prod(shape)
    return {
        "shape": shape,
        "elements": elements,
        "bytes_per_element": bytes_per_element,
        "bytes": elements * bytes_per_element,
    }


def tensor_memory_budget(
    config: ModelConfig,
    *,
    batch_size: int,
    sequence_length: int,
    activation_bytes_per_element: int = 2,
    cache_bytes_per_element: int = 2,
) -> dict:
    """أحجام خام لموترات منفردة، لا تُجمع بوصفها ذروة ذاكرة.

    موترات التفعيلات تمثل طبقة واحدة ما لم يُذكر غير ذلك؛ موتر cache
    يجمع طبقات النموذج كلها. expanded_key/value_reference اختياريان
    ويمثلان مرجع GQA يكرر KV، لا يلزمان التنفيذ المحسّن.
    استخدام بايتين افتراضيًا لا يعني أن كل موتر سيعمل فعليًا بنوع FP16:
    قد تستعمل بعض عمليات التدريب دقة FP32.
    """
    _check_batch_sequence(config, batch_size, sequence_length)
    ab = _positive_int(activation_bytes_per_element, "activation_bytes_per_element")
    cb = _positive_int(cache_bytes_per_element, "cache_bytes_per_element")
    b, t = batch_size, sequence_length
    d, hq, hkv, dh, f, l, v = (
        config.d_model,
        config.n_q_heads,
        config.n_kv_heads,
        config.head_dim,
        config.ffn_hidden_dim,
        config.n_layers,
        config.vocab_size,
    )
    # cache: [عدد الطبقات, K أو V, الدفعة, الرؤوس, التوكنات, بعد الرأس].
    tensors = {
        "embedding_output": _tensor([b, t, d], ab),
        "query": _tensor([b, hq, t, dh], ab),
        "key": _tensor([b, hkv, t, dh], ab),
        "value": _tensor([b, hkv, t, dh], ab),
        "expanded_key_reference": _tensor([b, hq, t, dh], ab),
        "expanded_value_reference": _tensor([b, hq, t, dh], ab),
        "attention_scores_dense": _tensor([b, hq, t, t], ab),
        "attention_output": _tensor([b, t, d], ab),
        "ffn_gate": _tensor([b, t, f], ab),
        "ffn_up": _tensor([b, t, f], ab),
        "ffn_product": _tensor([b, t, f], ab),
        "logits": _tensor([b, t, v], ab),
        "kv_cache_gqa": _tensor([l, 2, b, hkv, t, dh], cb),
        "kv_cache_mha": _tensor([l, 2, b, hq, t, dh], cb),
    }
    return {
        "batch_size": b,
        "sequence_length": t,
        "activation_bytes_per_element": ab,
        "cache_bytes_per_element": cb,
        "tensors": tensors,
    }


def forward_matmul_flops(
    config: ModelConfig,
    *,
    batch_size: int,
    sequence_length: int,
    attention_mode: str = "dense",
) -> dict[str, int | str]:
    """تقدير FLOPs للضربات المصفوفية في مرور أمامي كامل بطول T.

    قاعدة العد الاصطلاحية 2 FLOP لكل multiply-add. dense يحسب المربع
    T^2 كاملًا حتى لو حُجبت أزواج المستقبل؛ triangular يحسب عدد أزواج
    السببية المثالي T(T+1)/2 ولا يدّعي أن نواة عملية تتخطاها بدقة.
    لا يشمل RMSNorm وRoPE وsoftmax والتنشيط والقناع أو تضمين الإدخال
    (اختيار صفوف) أو backward أو نقل بيانات؛ ليس قياس سرعة.
    """
    _check_batch_sequence(config, batch_size, sequence_length)
    b, t = batch_size, sequence_length
    if attention_mode == "dense":
        pairs = t * t
    elif attention_mode == "triangular":
        pairs = t * (t + 1) // 2
    else:
        raise ValueError("attention_mode must be 'dense' or 'triangular'")

    p = parameter_counts(config)
    qkv = 2 * b * t * (
        p["q_per_layer"] + p["k_per_layer"] + p["v_per_layer"]
    )
    qk = 2 * b * config.n_q_heads * config.head_dim * pairs
    av = qk
    out = 2 * b * t * p["o_per_layer"]
    ffn = 2 * b * t * p["ffn_per_layer"]
    block = qkv + qk + av + out + ffn
    all_blocks = config.n_layers * block
    head = 2 * b * t * config.d_model * config.vocab_size
    return {
        "attention_mode": attention_mode,
        "attention_pairs_per_sequence": pairs,
        "qkv_projection_per_layer": qkv,
        "attention_qk_per_layer": qk,
        "attention_av_per_layer": av,
        "attention_out_projection_per_layer": out,
        "ffn_per_layer": ffn,
        "block_per_layer": block,
        "all_blocks": all_blocks,
        "lm_head_projection": head,
        "total": all_blocks + head,
    }


def token_budget_heuristic(
    config: ModelConfig, *, tokens_per_parameter: int = 20
) -> int:
    """عدد توكنات افتراضي من نسبة يختارها القارئ، لا حدًا كافيًا للتعلم.

    القيمة 20 مثال تقريبي شائع من سياق التحجيم، لا وصفة لتعليم العربية
    أو لنموذج CH04 الصغير. لا تقيس الجودة أو زمن التدريب أو تكلفة GPU.
    """
    ratio = _positive_int(tokens_per_parameter, "tokens_per_parameter")
    return parameter_counts(config)["total"] * ratio
