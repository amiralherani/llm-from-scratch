"""الضبط والتقييم المقارن من الفصل التاسع والثلاثين، كما كُتب في المتن.

    python align.py       # من مجلد lab/chapters/ch39

نضبط النموذجين، الأساسي والجديد، بالوصفة نفسها وثلاث بذور، ثم نقيس
الستة على المجموعة المجمّدة. مرحلتان جديدتان في سلسلة الفصل 37.
"""
import json
import sys
from pathlib import Path

import torch

CH = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(CH / "ch38")]
import final as F  # noqa: E402

PL, P, Cp, H = F.PL, F.P, F.Cp, F.H
S, I, C, E = H.S, H.I, H.C, H.E
SIZES = ("small", "big")
SEEDS = (2026, 2027, 2028)


def base_of(size, root):
    """النموذج قبل الضبط: الأساسي من الفصل 23، أو الجديد من الفصل 38."""
    if size == "small":
        return P.load_model(root / "pretrain/best.pt")
    return F.load_big(root)


def path_of(size, seed, root):
    return root / "sft39" / f"{size}{seed}" / "best.pt"


def run_sft(root, params):
    """الوصفة نفسها لكل حجم ولكل بذرة: الفصل 25 كما هو."""
    data = {k: S.encode_all(I.read(k, root / "instructions"))
            for k in ("train", "val")}
    for size in SIZES:
        for seed in params["seeds"]:
            model = C.add_tokens(base_of(size, root), 3)
            S.finetune(model, data["train"], data["val"], seed=seed,
                       out=path_of(size, seed, root).parent)


def load(size, seed, root=PL.ROOT / "run"):
    model = C.add_tokens(base_of(size, root), 3)
    model.load_state_dict(torch.load(path_of(size, seed, root),
                                     weights_only=True))
    return model.eval()


def slim(rows):
    """ما نحفظه من كل سؤال: الدرجة والحالة والنص والمجموعة."""
    keep = ("greedy", "state", "text", "group", "task", "lang")
    return {k: {f: x[f] for f in keep} for k, x in rows.items()}


def run_evaluate(root, params):
    """الستة على المجموعتين، والبتات لكل بايت على الاختبار."""
    sets = {"heldout": H.load_heldout(),
            "old_test": I.read("test", root / "instructions")}
    table = P.build_table(P.load_merges())
    out = {}
    for size in SIZES:
        for seed in params["seeds"]:
            model = load(size, seed, root)
            entry = {k: slim(H.run(model, v)) for k, v in sets.items()}
            entry["bits"] = {
                lang: H.text_bits(model, Cp.read(f"{lang}_test"),
                                  table)[1] for lang in P.LANGS}
            out[f"{size}{seed}"] = entry
    text = json.dumps(out, ensure_ascii=False, indent=1, sort_keys=True)
    (root / "evaluate39.json").write_text(text, encoding="utf-8",
                                          newline="\n")


FILES = [f"sft39/{s}{n}/best.pt" for s in SIZES for n in SEEDS]
STAGES = [
    {"name": "sft39", "entry": "ch39/align.py", "run": run_sft,
     "params": {"seeds": list(SEEDS)},
     "inputs": ["pretrain/best.pt", "big/best.pt",
                "instructions/train.jsonl", "instructions/val.jsonl",
                "data/web_tokens/merges.json"],
     "outputs": FILES},
    {"name": "evaluate39", "entry": "ch39/align.py",
     "run": run_evaluate, "params": {"seeds": list(SEEDS)},
     "inputs": FILES + ["instructions/test.jsonl",
                        "data/heldout34/heldout.jsonl",
                        "data/web_tokens/merges.json",
                        "data/web_tokens/ar_test.bin",
                        "data/web_tokens/en_test.bin"],
     "outputs": ["evaluate39.json"]},
]
ALL = PL.STAGES + F.STAGES + STAGES


def results(root=PL.ROOT / "run"):
    return json.loads((root / "evaluate39.json").read_text("utf-8"))


def correct(entry, split="heldout"):
    return sum(x["greedy"] for x in entry[split].values())


if __name__ == "__main__":
    PL.run(PL.ROOT / "run", ALL)
    res = results()
    for name, entry in res.items():
        print(name, correct(entry), correct(entry, "old_test"))
