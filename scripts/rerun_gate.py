"""Gates and bookkeeping of the rerun queues (scripts/session_rerun_*.sh). CPU only.
  status  <running|failed> [--note ..]   machine D: state of the 0.6B ceiling gate before / without a decision (pushed to HF)
  gate06  <run>      D: val peak at or before the ceiling AND training loss decreasing -> "valid" | "invalid" (pushed to HF)
  read06             A: read D's gate file from HF. rc 0 = valid, 1 = invalid or failed, 2 = not decided yet
  ceiling17 <run>    C: prints 4 if the best epoch is 3 and val NDCG@10 rose by MORE than 0.005 from epoch 2, else 3
  smoke   <run>      D: every file the protocol must produce is there and consistent, and the run is on HF (sha256)
  summary <run>      one line: selected epoch, ceiling, validation curve, test
  collect <machine>  small result files of outputs/ -> results/rerun/<machine>/ (committed by the queue)"""
import argparse, json, math, shutil, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GATE = "outputs/rerun_gates/D_0.6B_ceiling.json"
GATE17 = "outputs/rerun_gates/C_1.7B_ceiling.json"
MIN_GAIN = 0.005
KEEP = ("config.yaml", "epochs.json", "val_curve.csv", "metrics.json", "metrics_ties.json", "efficiency.json", "env.json",
        "adapter_source.json", "metrics_by_prompt.json", "train_log.json", "args.json")


def epochs_of(run):
    return json.loads((Path(run) / "epochs.json").read_text())


def decide06(d: dict) -> dict:
    """The peak condition holds for every finished run (the best epoch cannot be after the ceiling), so in practice the
    loss decides; at_ceiling is recorded because it means the peak may lie beyond the ceiling."""
    ep = d["epochs"]
    loss = [e["train_loss_mean"] for e in ep]
    finite = all(math.isfinite(x) for x in loss + [e["val"]["NDCG@10"] for e in ep])
    ok = finite and len(ep) == d["ceiling"] and 1 <= d["best_epoch"] <= d["ceiling"] and loss[-1] < loss[0]
    return {"status": "valid" if ok else "invalid", "best_epoch": d["best_epoch"], "ceiling": d["ceiling"],
            "at_ceiling": d["best_epoch"] == d["ceiling"], "train_loss_mean": loss,
            "val_NDCG@10": [e["val"]["NDCG@10"] for e in ep]}


def decide17(d: dict) -> dict:
    v = {e["epoch"]: e["val"]["NDCG@10"] for e in d["epochs"]}
    gain = v[3] - v[2]
    up = d["best_epoch"] == 3 and gain > MIN_GAIN
    return {"ceiling": 4 if up else 3, "best_epoch": d["best_epoch"], "gain_2_to_3": gain, "min_gain": MIN_GAIN,
            "val_NDCG@10": [v[k] for k in sorted(v)]}


def smoke_problems(run, n_users=200, n_epochs=2):
    run, bad = Path(run), []
    need = ["config.yaml", "epochs.json", "val_curve.csv", "rankings.jsonl", "metrics.json", "metrics_ties.json",
            "efficiency.json", "train_steps.csv", "adapter/adapter_model.safetensors"]
    need += [f"epochs/epoch{k}/{f}" for k in range(1, n_epochs + 1) for f in ("adapter/adapter_model.safetensors", "val_rankings.jsonl")]
    bad += [f"missing {f}" for f in need if not (run / f).exists()]
    if bad:
        return bad
    d, ties = epochs_of(run), json.loads((run / "metrics_ties.json").read_text())
    if [e["epoch"] for e in d["epochs"]] != list(range(1, n_epochs + 1)):
        bad.append("not every epoch was validated")
    vals = [e["val"]["NDCG@10"] for e in d["epochs"]]
    if d["best_epoch"] != vals.index(max(vals)) + 1:
        bad.append("selected epoch is not the earliest best one")
    tested = [p.parent.name for p in run.glob("epochs/*/test_rankings.jsonl")]
    if tested != [f"epoch{d['best_epoch']}"]:
        bad.append(f"test must be scored once, with the selected epoch; found {tested}")
    if ties.get("n_users") != n_users or not 0 <= ties["NDCG@10"] <= 1 or ties["epoch"] != d["best_epoch"]:
        bad.append("metrics_ties.json does not describe the selected epoch on the smoke users")
    return bad


def summary(run) -> str:
    run = Path(run)
    t = json.loads((run / "metrics_ties.json").read_text()) if (run / "metrics_ties.json").exists() else \
        json.loads((run / "metrics.json").read_text())
    test = f"test NDCG@10 {t['NDCG@10']:.4f} R@10 {t['Recall@10']:.4f}"
    if not (run / "epochs.json").exists():
        return f"{run.name}: {test}"
    d = epochs_of(run)
    curve = " / ".join(f"{e['val']['NDCG@10']:.4f}" for e in d["epochs"])
    return (f"{run.name}: selected epoch {d['best_epoch']} of {d['ceiling']}, val NDCG@10 {curve}, {test}"
            + ("  ** SELECTED EPOCH = CEILING **" if d["at_ceiling"] else ""))


def collect(machine, root=ROOT):
    dst = Path(root) / "results" / "rerun" / machine
    n = 0
    for m in sorted((Path(root) / "outputs").glob("*/*rerun*/metrics.json")):
        run = m.parent
        if "_partial_" in run.name:
            continue
        out = dst / run.parent.name / run.name
        out.mkdir(parents=True, exist_ok=True)
        for f in KEEP:
            if (run / f).exists():
                shutil.copyfile(run / f, out / f)
        n += 1
    dst.mkdir(parents=True, exist_ok=True)
    for f in [Path(root) / f"outputs/logs_rerun/{machine}_progress.log", *(Path(root) / "outputs/rerun_gates").glob(f"{machine}_*.json")]:
        if f.exists():
            shutil.copyfile(f, dst / f.name)
    return n


def write_gate(path, rec, push=True):
    rec = {**rec, "utc": time.strftime("%FT%TZ", time.gmtime())}
    f = ROOT / path
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(rec, indent=1))
    return hf("push", "--path", path) if push else 0


def hf(*args):
    return subprocess.run([sys.executable, "scripts/hf_sync.py", *args], cwd=ROOT, stdout=sys.stderr).returncode


def read06(download=None) -> int:
    import os
    if download is None:
        from huggingface_hub import hf_hub_download as download
    try:
        rec = json.loads(Path(download(os.environ["HF_SYNC_REPO"], GATE, repo_type="dataset")).read_text())
    except Exception as e:                       # not pushed yet, or network trouble: ask again later
        print(f"no gate file yet ({type(e).__name__})"); return 2
    print(json.dumps(rec))
    return {"valid": 0, "invalid": 1, "failed": 1}.get(rec.get("status"), 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["status", "gate06", "read06", "ceiling17", "smoke", "summary", "collect"])
    ap.add_argument("arg", nargs="?")
    ap.add_argument("--note", default="")
    a = ap.parse_args()
    if a.cmd == "status":
        return write_gate(GATE, {"status": a.arg, "note": a.note})
    if a.cmd == "read06":
        return read06()
    if a.cmd == "gate06":
        rec = decide06(epochs_of(a.arg))
        print(json.dumps(rec))
        if write_gate(GATE, rec):
            print("gate file NOT on HF", file=sys.stderr); return 90
        return 0 if rec["status"] == "valid" else 1
    if a.cmd == "ceiling17":
        rec = decide17(epochs_of(a.arg))
        write_gate(GATE17, rec)
        print(json.dumps(rec), file=sys.stderr)
        print(rec["ceiling"]); return 0
    if a.cmd == "smoke":
        bad = smoke_problems(a.arg)
        if not bad and hf("verify-remote", "--path", a.arg):
            bad.append("run directory is not complete on HF")
        print("SMOKE", "FAIL: " + "; ".join(bad) if bad else "PASS"); return 1 if bad else 0
    if a.cmd == "summary":
        print(summary(a.arg)); return 0
    print(f"{collect(a.arg)} runs copied to results/rerun/{a.arg}"); return 0


if __name__ == "__main__":
    sys.exit(main())
