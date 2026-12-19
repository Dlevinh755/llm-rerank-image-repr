"""Exit 0 if epoch K of a convergence run raised validation NDCG@10 over epoch K-1 by MORE than --min-gain, else 1
(2 = the numbers are missing). Both epochs come from the same run's epochs.json (expected metrics, ties.py).
Usage: python scripts/check_val_gain.py outputs/beauty/<run> --epoch 2 [--min-gain 0.005]"""
import argparse, json, sys
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("run"); ap.add_argument("--epoch", type=int, required=True); ap.add_argument("--min-gain", type=float, default=0.005)
a = ap.parse_args()
try:
    v = {e["epoch"]: e["val"]["NDCG@10"] for e in json.loads((Path(a.run) / "epochs.json").read_text())["epochs"]}
    gain = v[a.epoch] - v[a.epoch - 1]
except (OSError, KeyError, ValueError) as e:
    print(f"no decision: {e!r}"); sys.exit(2)
print(f"val NDCG@10 epoch {a.epoch - 1} {v[a.epoch - 1]:.4f} -> epoch {a.epoch} {v[a.epoch]:.4f}: gain {gain:+.4f}, needs > {a.min_gain}")
sys.exit(0 if gain > a.min_gain else 1)
