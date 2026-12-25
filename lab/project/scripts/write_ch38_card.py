"""Create the Arabic CH38 model card from audited measurements."""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(path.read_bytes())


def write_card(bundle, audit_path, oracle_path, output):
    tr = read(bundle/"training_report.json")
    au = read(audit_path)
    ve = read(oracle_path)
    if not all(r["status"] == "PASS" for r in (tr, au, ve)):
        raise ValueError("verified reports required")
    if not (tr["final_model_sha256"] == au["model_sha256"] == ve["model_sha256"] and
            tr["checkpoint_sha256"] == au["checkpoint_sha256"] == ve["checkpoint_sha256"]):
        raise ValueError("inconsistent release identities")
    c = tr["model"]
    first, last = tr["observations"][0], tr["observations"][-1]
    best = min(tr["observations"], key=lambda row:row["val"]["mean_nll"])
    lines = [
        "# بطاقة النموذج التعليمي CH38 — العربية والإنجليزية", "",
        "**نطاق الإصدار:** تدريب مسبق عملي من الصفر، CPU/FP32؛ ليس مساعد محادثة ولا نموذج إنتاج. "
        "المعمارية المرجعية للكتاب ذات 15,735,168 معلمة ونافذة 1024 تبقى هدفًا تصميميًا لم يُدرَّب هنا.", "",
        "## المعمارية الفعلية والهوية", "",
        f"- المعلمات: {tr['parameters']:,}؛ القاموس {c['vocab_size']:,}؛ السياق المعماري {c['context_length']}.",
        f"- طبقات {c['n_layers']}؛ العرض {c['d_model']}؛ رؤوس Q/KV: {c['n_q_heads']}/{c['n_kv_heads']}؛ "
        f"بعد الرأس {c['head_dim']}؛ FFN = {c['ffn_hidden_dim']}.",
        "- Decoder-only, RMSNorm, RoPE, GQA, SwiGLU، وربط وزن التضمين والرأس. التهيئة عشوائية؛ "
        "بذرة 3801 وبصمتها أُعيدت من الصفر في المدقق، ولا وزن خارجي أو تاريخي.",
        f"- نقطة الحفظ CH21: {tr['checkpoint_bytes']:,} بايت، تشمل الأوزان والعزوم والعدادات والجدول وحالة RNG.",
        f"- SHA-256 checkpoint: `{tr['checkpoint_sha256']}`.",
        f"- SHA-256 tensors: `{tr['final_model_sha256']}`.", "",
        "## البيانات وميزانية التدريب", "",
        f"- {au['documents']} نصًا أصليًا تعليميًا موزعة على {au['groups']} مجموعة ثنائية اللغة: "
        + " / ".join(f"{s}: {n}" for s,n in au["split_documents"].items()) + ".",
        "- تعلّم BPE من train فقط؛ لا مصادر أو أوزان خارجية. فُصلت العائلات قبل fit. "
        "القسم test الخام ظاهر في البيانات؛ لم يُرمّز ولم يُسجّل عليه تقييم، وليس اختبارًا أعمى.",
        f"- مواضع أهداف train في الحقبة الواحدة: {tr['train_targets_per_epoch']:,}؛ الأهداف المشاهدة بالتكرار: "
        f"{tr['trained_targets']:,} في {len(tr['windows_per_epoch'])} حقب و{tr['successful_updates']} تحديثًا.",
        f"- أهداف المرور الكامل على validation: {tr['val_targets_per_pass']:,}. "
        "اختيار النقطة الطرفية ثابت قبل التدريب؛ لا اختيار بحسب validation.", "",
        "## المقاييس الفعلية", "",
        "| المقياس | قبل التدريب | بعد التدريب |", "|---|---:|---:|",
        f"| Train NLL | {first['train']['mean_nll']:.6f} | {last['train']['mean_nll']:.6f} |",
        f"| Validation NLL | {first['val']['mean_nll']:.6f} | {last['val']['mean_nll']:.6f} |",
        f"| Validation PPL | {first['val']['perplexity']:.6f} | {last['val']['perplexity']:.6f} |", "",
        f"- أفضل validation NLL مسجل: {best['val']['mean_nll']:.6f} في الحقبة {best['epoch']}، "
        f"مقابل {last['val']['mean_nll']:.6f} طرفيًا. هذا وصف لاحق لا اختيار للأوزان؛ "
        "تباعد خسارتي التدريب والتحقق يلفت النظر إلى خطر الإفراط في ملاءمة العينة.",
        f"- تدقيق مستقل لـ {au['train_only_bpe_merges_verified']} قاعدة دمج و{au['tensor_members_verified']} عضو موتر.",
        f"- {ve['greedy_decisions']} قرار greedy مطابق بين full-prefix وKV؛ "
        f"{ve['full_prefix_positions']} مقابل {ve['cached_positions']} موضعًا مدخلًا إلى forward. "
        "هذه عدادات إدخال، وليست نسب تسريع أو FLOPs.",
        f"- أعلى حجم KV مخزّن في التجربة: {ve['max_stored_kv_bytes']:,} بايت؛ لا يشمل الأوزان والذاكرة المؤقتة.",
        f"- UTF-8 صالح في {ve['valid_utf8_cases']} / {ve['cached_matches_full_cases']} حالات التوليد؛ "
        "لا ندّعي إتقان اللغة.", "", "## أمثلة التوليد (معروضة دون تصحيح)", "",
    ]
    for rec in ve["records"]:
        req = rec["request"]
        if req["request_id"] not in ("demo-ar", "demo-en", "demo-bilingual"):
            continue
        cache = rec["cached"]
        lines.extend((f"- **{req['request_id']}** — الموجّه: {json.dumps(req['prompt'],ensure_ascii=False)}",
                      f"  - الإكمال الحرفي: {json.dumps(cache['text'],ensure_ascii=False)}",
                      f"  - UTF-8 صالح: {cache['utf8_valid']}؛ سبب التوقف: {cache['stop_reason']}."))
    lines.extend(("", "## القيود والاستخدام", "",
        "- عينة صغيرة مولَّدة تعليمياً ومتكررة عبر الحقب؛ انخفاض الخسارة لا يثبت جودة المعنى أو التعميم أو سلامة الحقائق.",
        "- سياق 256 مدعوم معماريًا واختبر حدّ الاستدلال؛ لا يُدّعى إتقان علاقات بطول السياق الكامل أو دعم سياق 1024.",
        "- اختبار CPU/Linux فقط؛ لا اعتماد GPU/Windows أو قياس خدمة إنتاج أو تعدد مستخدمين.",
        "- لا SFT/DPO/RLVR لهذا الوزن بعد، ولا استخدام للقرارات الحساسة، ولا ضمان لصحة الإجابات أو عدم التحيز.",
        "- استخدامه: تعليم وفهم دورة حياة LLM، وتجربة الإكمال وقراءة نقاط الحفظ ومراجعة المقاييس. "
        "المواءمة والتقييم المستقل مرحلة CH39.", ""))
    with output.open("x", encoding="utf8") as f:
        f.write("\n".join(lines))
    print("CH38 model card written")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bundle", type=Path, default=ROOT/"artifacts/ch38")
    p.add_argument("--audit", type=Path, default=ROOT/"artifacts/ch38_audit.json")
    p.add_argument("--oracle", type=Path, default=ROOT/"artifacts/ch38_full_prefix_oracle.json")
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    write_card(a.bundle, a.audit, a.oracle, a.output)
