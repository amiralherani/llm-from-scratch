"""الإطلاق من الفصل الأربعين، كما كُتب في المتن.

    python release.py                 # من مجلد lab/chapters/ch40
    python release.py "سؤالك هنا"     # ثم اسأل النموذج المُطلق

مرحلة أخيرة في السلسلة: تجمع النموذج الذي قررته خطة الفصل 39 ومُجزِّئه
وإعداده وبطاقته في مجلد واحد، ببصمة لكل ملف. ثم نحمّله ونتحقق قبل أن
نشغّله.
"""
import json
import shutil
import sys
from pathlib import Path

import torch

CH = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(CH / "ch39")]
import align as A  # noqa: E402

PL, F, P, H, E = A.PL, A.F, A.P, A.H, A.E
C, K, D, S = H.C, H.K, H.D, H.S
FILES = ["model.pt", "merges.json", "config.json", "card.json",
         "MODEL_CARD.md"]
SUMS = "SHA256SUMS"
TASKS = {"add": "الجمع", "copy": "النسخ", "max": "الأكبر",
         "next": "العدد التالي", "translate": "الترجمة"}


def card(root, size, seed):
    """البطاقة من الملفات، لا من الذاكرة: كل رقم فيها مقيس."""
    res = A.results(root)
    name, other = f"{size}{seed}", f"small{seed}"
    a, b = res[other]["heldout"], res[name]["heldout"]
    gain, loss = E.paired(a, b)
    tasks = {}
    for x in b.values():
        tasks[x["task"]] = tasks.get(x["task"], 0) + x["greedy"]
    val = F.read_log(root / "big/log.csv")[-1]
    return {
        "name": f"llm-from-scratch-{name}",
        "params": sum(w.numel() for w in A.load(size, seed, root)
                      .parameters()),
        "heldout": {"correct": A.correct(res[name]), "n": len(b),
                    "by_task": dict(sorted(tasks.items())),
                    "seeds": {n: A.correct(e) for n, e in res.items()
                              if n.startswith(size)}},
        "versus_small": {"gain": gain, "loss": loss,
                         "p": round(E.sign_p(gain, loss), 4),
                         "interval": list(E.boot_groups(a, b))},
        "old_test": A.correct(res[name], "old_test"),
        "web_bits_after_sft": res[name]["bits"],
        "val_loss_before_sft": {"ar": val[1], "en": val[2]},
        "lineage": {n: PL.sha(root / n) for n in
                    ("tokens/train.bin", "big/best.pt",
                     "instructions/train.jsonl",
                     f"sft39/{name}/best.pt")},
    }


def model_card(c):
    """بطاقة النموذج للقارئ، من أرقام card.json وحدها."""
    h, vs = c["heldout"], c["versus_small"]
    tasks = "، ".join(f"{TASKS[k]} {v}"
                      for k, v in h["by_task"].items())
    seeds = "، ".join(str(v) for v in h["seeds"].values())
    low, high = vs["interval"]
    return "\n".join([
        f"# {c['name']}",
        "",
        "## ما هو",
        f"نموذج لغوي صغير بـ{c['params']:,} مَعلَمة،",
        "بالعربية والإنجليزية، تدرّب من الصفر في كتاب",
        "«صناعة النماذج اللغوية الكبيرة من الصفر».",
        "",
        "## لما صُنع",
        "للتعلم وحده: لنرى كل خطوة من البايت إلى الإجابة.",
        "لا للاستعمال.",
        "",
        "## ما يعرفه",
        f"- المجموعة المجمّدة: {h['correct']} صحيحًا من {h['n']}.",
        f"- بالمهمة، من 24 لكل منها: {tasks}.",
        f"- بالبذور الثلاث للوصفة نفسها: {seeds}.",
        f"- مقابل الأساسي بالبذرة نفسها: كسب {vs['gain']}، وخسر "
        f"{vs['loss']}، والقيمة الاحتمالية {vs['p']}، والمجال "
        f"{low} إلى {high}.",
        "",
        "## ما لا يعرفه",
        "- الجمع والترجمة: قريب من الصفر. فلا تثق بعدد ولا بمعنى منه.",
        "- النص الحر: كلمات صحيحة أكثرها، بلا معنى يجمعها.",
        "- أي شيء خارج أسئلة الفصل 24 القصيرة.",
        "",
        "## البيانات",
        "نصوص ويب عربية وإنجليزية من الفصل 23،",
        "وأسئلة مصنوعة من الفصل 24.",
        "وبصمات كل ملف في card.json.",
        "",
    ])


def run_release(root, params):
    size, seed = params["size"], params["seed"]
    out = root / "release"
    out.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(A.path_of(size, seed, root), out / "model.pt")
    shutil.copyfile(PL.LAB / "data/web_tokens/merges.json",
                    out / "merges.json")
    cfg = A.load(size, seed, root).cfg
    files = {"config.json": cfg, "card.json": card(root, size, seed)}
    files["MODEL_CARD.md"] = model_card(files["card.json"])
    for name, value in files.items():
        if name.endswith(".md"):
            (out / name).write_text(value, encoding="utf-8",
                                    newline="\n")
            continue
        text = json.dumps(value, ensure_ascii=False, indent=1,
                          sort_keys=True)
        (out / name).write_text(text, encoding="utf-8", newline="\n")
    lines = [f"{PL.sha(out / n)}  {n}" for n in FILES]
    (out / SUMS).write_text("\n".join(lines) + "\n", encoding="utf-8",
                            newline="\n")


STAGES = [
    {"name": "release", "entry": "ch40/release.py", "run": run_release,
     "params": {"size": "big", "seed": 2026},
     "inputs": ["sft39/big2026/best.pt", "evaluate39.json",
                "big/log.csv", "tokens/train.bin", "big/best.pt",
                "instructions/train.jsonl",
                "data/web_tokens/merges.json"],
     "outputs": [f"release/{n}" for n in FILES + [SUMS]]},
]
ALL = A.ALL + STAGES
RELEASE = PL.ROOT / "run/release"


def verify(folder=RELEASE):
    """يقارن بصمة كل ملف بما كُتب في SHA256SUMS، ويعيد ما اختلف."""
    bad = []
    for line in (folder / SUMS).read_text("utf-8").splitlines():
        digest, name = line.split("  ")
        path = folder / name
        if not path.exists() or PL.sha(path) != digest:
            bad.append(name)
    return bad


def load_release(folder=RELEASE):
    """لا نحمّل نموذجًا تغيّر ملف من ملفاته بعد الإطلاق."""
    bad = verify(folder)
    if bad:
        raise ValueError(f"بصمات لا تطابق: {bad}")
    merges = json.loads((folder / "merges.json").read_text("utf-8"))
    if [tuple(m) for m in merges] != S.MERGES:
        raise ValueError("مُجزِّئ الإطلاق غير مُجزِّئ المحادثة")
    cfg = json.loads((folder / "config.json").read_text("utf-8"))
    model = P.use_doc(P.build(cfg))
    model.load_state_dict(torch.load(folder / "model.pt",
                                     weights_only=True))
    return model.eval()


def ask(model, question, n_new=24):
    """سؤال واحد، وردّ واحد بأعلى توكن."""
    record = {"messages": [{"role": "user", "content": question},
                           {"role": "assistant", "content": ""}]}
    out, why = K.generate_cached(model, D.ask(record), n_new,
                                 temperature=0)
    return D.as_reply(out, why)[0]


if __name__ == "__main__":
    PL.run(PL.ROOT / "run", ALL)
    model = load_release()
    for q in sys.argv[1:] or ["ما الأكبر من العددين 7 و3؟"]:
        print(q, "->", ask(model, q))
