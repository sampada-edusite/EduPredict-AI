"""Generate the clearly labelled SYNTHETIC development dataset.

Output: data/synthetic/synthetic_dev_students.csv  (every row: data_source = SYNTHETIC, IDs SYN-xxxx)
These are NOT real students.  Use with:  params.yaml -> data.source: synthetic
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ml.synthetic import generate  # noqa: E402

if __name__ == "__main__":
    out = ROOT / "data" / "synthetic" / "synthetic_dev_students.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df = generate()
    df.to_csv(out, index=False)
    print(f"Wrote {len(df)} SYNTHETIC rows to {out}")
