"""أعِد CH27 في عملية مستقلة ومجلد مؤقت؛ طابق المخرجات الثلاثة بايتاً ببايت."""
from hashlib import sha256
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
FILES = ("ch27_report.json", "ch27_rollouts.jsonl", "ch27_summary.csv")


def main():
    with TemporaryDirectory() as temp:
        p = Path(temp)
        subprocess.run([sys.executable, str(ROOT / "scripts/run_ch27.py"), "--output-dir", str(p)], check=True)
        for f in FILES:
            a, b = (ROOT / "artifacts" / f).read_bytes(), (p / f).read_bytes()
            if a != b:
                raise RuntimeError(f"CH27 replay mismatch: {f}")
            print(f"PASS byte-identical {f}: {sha256(a).hexdigest()}")


if __name__ == "__main__":
    main()
