"""MRR / Recall@5 / NDCG@5: appendix tables and the recomputation script, on small synthetic runs (CPU)."""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from llm_rerank.ties import load_tie_run

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import aggregate
import aggregate_baselines
import aggregate_variants
import extra_metrics


def write_run(d, seed, n=30):
    from llm_rerank.score import rank_of_target
    rng = np.random.default_rng(seed)
    d.mkdir(parents=True)
    with open(d / "rankings.jsonl", "w") as f:
        for u in range(n):
            s, p = rng.integers(0, 12, 50).astype(float), int(rng.integers(0, 50))          # many ties
            f.write(json.dumps({"user_id": u, "candidates": list(range(1, 51)), "scores": s.tolist(), "target": p + 1,
                                "target_pos": p, "rank": rank_of_target(s, p)}) + "\n")


@pytest.fixture
def outputs(tmp_path):
    o = tmp_path / "outputs"
    for i, n in enumerate(["0.6B_text_s42_random49_rerun", "0.6B_caption_s42_random49_rerun", "0.6B_text_s42_random49",
                           "0.6B_text_s42_random49_x", "4B_text_s42_random49", "4B_caption_s42_random49", "base-lrurec_s42_random49",
                           "0.6B_text_s42_random49_rerun_smoke", "0.6B_text_s42_random49_rerun_partial_17"]):
        write_run(o / "beauty" / n, i)
    return o


def cells(tex, name):
    row = next(l for l in tex.splitlines() if l.startswith(name + " & "))
    return [float(c.split()[0]) for c in row.rstrip(" \\").split(" & ")[1:]]


def want(d):
    pu = load_tie_run(d)["pu"]["expected"]
    return [round(float(pu[c].mean()), 4) for c in ("Recall@10", "NDCG@10", "MRR", "Recall@5", "NDCG@5")]


def test_aggregators_write_the_appendix_table(outputs, monkeypatch):
    o, t = str(outputs), outputs / "tables"
    monkeypatch.setattr(sys, "argv", ["x", "--outputs", o, "--tag", "rerun"]); aggregate.main()
    tex = (t / "extra_beauty_random49.tex").read_text()
    assert cells(tex, "Qwen3-0.6B CAP") == want(outputs / "beauty/0.6B_caption_s42_random49_rerun")
    assert "MRR" not in (t / "main_beauty_random49.tex").read_text()                        # the main table keeps its columns
    monkeypatch.setattr(sys, "argv", ["x", "--outputs", o, "--baselines", "lrurec"]); aggregate_baselines.main()
    tex = (t / "extra_baselines_beauty_random49.tex").read_text()
    assert cells(tex, "LRURec") == want(outputs / "beauty/base-lrurec_s42_random49") and "Qwen3-4B Text" in tex
    monkeypatch.setattr(sys, "argv", ["x", "--outputs", o, "--mode", "text", "--tags", "x"]); aggregate_variants.main()
    tex = (t / "extra_variants_beauty_0.6B_text.tex").read_text()
    assert cells(tex, "x") == want(outputs / "beauty/0.6B_text_s42_random49_x") and cells(tex, "main")


def test_recomputation_covers_every_run_but_smoke_and_partial(outputs, tmp_path, monkeypatch):
    before = {f: f.read_bytes() for f in outputs.rglob("*") if f.is_file()}
    monkeypatch.setattr(sys, "argv", ["x", "--outputs", str(outputs), "--results", str(tmp_path / "r")]); extra_metrics.main()
    rows = list(csv.DictReader(open(tmp_path / "r/metrics.csv")))
    assert len(rows) == 7 and not [r for r in rows if "smoke" in r["run"] or "partial" in r["run"]]
    for r in rows:
        got = [float(r[c]) for c in ("Recall@10", "NDCG@10", "MRR", "Recall@5", "NDCG@5")]
        assert got == pytest.approx(want(outputs / "beauty" / r["run"]), abs=6e-5)
        assert float(r["MRR_lo"]) <= float(r["MRR"]) <= float(r["MRR_hi"])
    assert (tmp_path / "r/extra_beauty_random49.tex").exists() and before == {f: f.read_bytes() for f in before}
