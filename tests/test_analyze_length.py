import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def mod():
    spec = importlib.util.spec_from_file_location("analyze_length", ROOT / "scripts" / "analyze_length.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


def write_run(root, size, mode, ranks, tokens, users):
    d = root / "beauty" / f"{size}_{mode}_s42_random49"
    d.mkdir(parents=True)
    with open(d / "rankings.jsonl", "w") as f:
        for u, r, t in zip(users, ranks, tokens):
            f.write(json.dumps({"user_id": int(u), "rank": int(r), "prompt_tokens": int(t)}) + "\n")


def fake_outputs(tmp_path, n=90, same=False, sizes=("0.6B", "1.7B", "4B")):
    rng = np.random.default_rng(0)
    users = np.arange(1, n + 1)
    base = {"text": 3000, "caption": 3600, "viu": 4400}
    jitter = rng.integers(0, 600, n)
    ranks = {m: rng.integers(0, 50, n) for m in base}
    for s in sizes:
        for m in base:
            write_run(tmp_path, s, m, ranks["text"] if same else ranks[m], base[m] + jitter, users)
    return users


def test_tertiles_equal_and_ordered():
    m = mod()
    tok = np.array([5, 1, 9, 3, 3, 7, 2, 8, 6])
    g = m.tertiles(tok, list(range(9)))
    assert np.bincount(g).tolist() == [3, 3, 3]
    assert tok[g == 0].max() <= tok[g == 1].min() and tok[g == 1].max() <= tok[g == 2].min()
    assert np.bincount(m.tertiles(np.ones(10, int), list(range(10)))).tolist() == [4, 3, 3]   # ties: still balanced


def test_zero_gain_when_ranks_identical(tmp_path):
    m = mod()
    fake_outputs(tmp_path, same=True)
    runs = {(s, md): m.load_run(tmp_path, "beauty", s, md, 42, "random49", False)
            for s in ("0.6B", "1.7B", "4B") for md in m.MODES}
    res = m.analyze(runs, ["0.6B", "1.7B", "4B"], n_boot_ci=50, n_boot_pair=50)
    gains = [r for r in res["rows"] if r["section"] in ("gain", "interaction")]
    assert gains and all(r["value"] == 0 and r["ci_lo"] == 0 and r["ci_hi"] == 0 for r in gains)
    assert all(r["p_wilcoxon"] == 1.0 for r in gains if r["section"] == "gain")
    assert {r["n_users"] for r in res["rows"] if r["section"] == "metric"} == {30}


def test_tokens_must_match_across_sizes(tmp_path):
    m = mod()
    fake_outputs(tmp_path)
    runs = {(s, md): m.load_run(tmp_path, "beauty", s, md, 42, "random49", False)
            for s in ("0.6B", "1.7B", "4B") for md in m.MODES}
    runs[("4B", "viu")]["tokens"] = runs[("4B", "viu")]["tokens"] + 1
    with pytest.raises(RuntimeError, match="differ"):
        m.analyze(runs, ["0.6B", "1.7B", "4B"], n_boot_ci=10, n_boot_pair=10)


def test_missing_run_is_a_clear_error(tmp_path):
    fake_outputs(tmp_path, sizes=("0.6B", "1.7B"))                       # no 4B runs
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "analyze_length.py"), "--outputs", str(tmp_path),
                        "--dataset", "beauty", "--no-recompute"], capture_output=True, text=True)
    assert r.returncode != 0 and "missing E1 run" in r.stderr and "4B_text" in r.stderr


def test_full_script_writes_tables(tmp_path):
    fake_outputs(tmp_path)
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "analyze_length.py"), "--outputs", str(tmp_path),
                        "--dataset", "beauty"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    tex = (tmp_path / "tables" / "length_beauty_random49.tex").read_text()
    assert "NOT an intervention" in tex and "long$-$short" in tex
    assert (tmp_path / "tables" / "length_beauty_random49.csv").exists()
