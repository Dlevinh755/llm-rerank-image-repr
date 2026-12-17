"""Long-term storage of experiments on ONE public Hugging Face dataset repo (decided by the user 2026-12-18).
The repo mirrors this project's layout (paths in the repo = paths here), so `pull` restores a fresh server.

  python scripts/hf_sync.py push --stage features --dataset beauty     # after captions / VIU / CLIP
  python scripts/hf_sync.py push --path outputs/beauty/0.6B_text_s42_random49   # one run (queue --backup-cmd)
  python scripts/hf_sync.py push --stage all                           # end of a GPU session
  python scripts/hf_sync.py pull --stage all                           # new server: restore + verify sha256
  python scripts/hf_sync.py status                                     # what is local vs listed in remote manifests

Stages: processed (items/splits/stats), candidates (incl. lrurec_model.pt), features, images, raw, outputs, all.
Every push also uploads manifests/<name>.json (sha256 + size of each file pushed); pull verifies against them.
Repo: --repo or $HF_SYNC_REPO (default Dlevinh755/llm-rerank-image-repr-artifacts), type "dataset", created PUBLIC
on the first push. Login first with `huggingface-cli login` (token never passed on the command line).
NOTE: the repo is public and the user chose to include Amazon images/raw data/item text; that is their decision
(see README "Long-term storage"). Model weights from the Hub (Qwen3, Qwen3-VL, BLIP2) are NOT uploaded: their
revisions are recorded in env.json / features/env_*.json and re-downloaded."""
import argparse, fnmatch, hashlib, json, os, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REPO = "Dlevinh755/llm-rerank-image-repr-artifacts"
EXCLUDE = ["**/__pycache__/**", "**/*.pyc", "**/*.tmp", "**/.cache/**", "**/.ipynb_checkpoints/**"]
LARGE = {"images", "raw"}                       # many files / big: resumable upload_large_folder


def stage_patterns(stage, dataset):
    d = f"data/processed/{dataset}"
    table = {
        "processed": [f"{d}/items.json", f"{d}/splits.json", f"{d}/stats.json"],
        "candidates": [f"{d}/candidates/**"],
        "features": [f"{d}/features/**"],
        "images": [f"{d}/images/**"],
        "raw": [f"data/raw/{dataset}/**"],
        "outputs": ["outputs/**"],
    }
    if stage == "all":
        return [p for k in ("processed", "candidates", "features", "images", "raw", "outputs") for p in table[k]]
    return table[stage]


def _match(rel, patterns):
    return any(fnmatch.fnmatch(rel, p) or (p.endswith("/**") and rel.startswith(p[:-2])) for p in patterns)


def local_files(patterns):
    """Project-relative posix paths of existing files matching the patterns (excludes caches)."""
    out = []
    for p in patterns:
        base = p.split("*")[0].rstrip("/")
        b = ROOT / base
        cands = [b] if b.is_file() else (b.rglob("*") if b.is_dir() else [])
        for f in cands:
            if f.is_file():
                rel = f.relative_to(ROOT).as_posix()
                if _match(rel, [p]) and not _match(rel, EXCLUDE) and not rel.startswith("manifests/"):
                    out.append(rel)
    return sorted(set(out))


def sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def build_manifest(files):
    return {"created": time.strftime("%Y-%m-%d %H:%M:%S"),
            "files": {r: {"sha256": sha256(ROOT / r), "bytes": (ROOT / r).stat().st_size} for r in files}}


def manifest_name(stage, dataset, path):
    if path:
        return "path__" + path.strip("/").replace("/", "__")
    return f"{stage}" if stage in ("outputs", "all") else f"{stage}__{dataset}"


def verify(manifest, root=ROOT):
    """-> (ok, missing, bad) relative paths."""
    missing, bad = [], []
    for rel, m in manifest["files"].items():
        f = root / rel
        if not f.exists():
            missing.append(rel)
        elif f.stat().st_size != m["bytes"] or sha256(f) != m["sha256"]:
            bad.append(rel)
    return (not missing and not bad), missing, bad


def _api():
    try:
        from huggingface_hub import HfApi
    except ImportError:
        sys.exit("pip install huggingface_hub (and run `huggingface-cli login`)")
    return HfApi()


def _retry(fn, what, tries=3):
    for k in range(tries):
        try:
            return fn()
        except Exception as e:                     # network hiccup / concurrent commit
            if k == tries - 1:
                raise
            print(f"{what} failed ({e!r}); retry {k + 2}/{tries} in {10 * (k + 1)} s", flush=True)
            time.sleep(10 * (k + 1))


def push(a):
    if a.path:
        rel = Path(a.path).resolve().relative_to(ROOT).as_posix()
        patterns = [rel if (ROOT / rel).is_file() else rel + "/**"]
    else:
        patterns = stage_patterns(a.stage, a.dataset)
    files = local_files(patterns)
    if not files:
        print("nothing to push for", patterns); return 0
    name = manifest_name(a.stage, a.dataset, a.path)
    man = build_manifest(files)
    size = sum(v["bytes"] for v in man["files"].values()) / 1024 ** 2
    print(f"{len(files)} files, {size:.1f} MB -> {a.repo} (manifest {name})")
    if a.dry_run:
        for f in files[:20]:
            print("  ", f)
        print("   ..." if len(files) > 20 else "", "(dry run: nothing uploaded)")
        return 0
    mdir = ROOT / "manifests"; mdir.mkdir(exist_ok=True)
    (mdir / f"{name}.json").write_text(json.dumps(man, indent=1))
    api = _api()
    _retry(lambda: api.create_repo(a.repo, repo_type="dataset", private=False, exist_ok=True), "create_repo")
    large = (a.stage in LARGE) and not a.path
    if large:
        # glob patterns, not the file list (thousands of images x thousands of patterns is slow); resumable
        _retry(lambda: api.upload_large_folder(repo_id=a.repo, repo_type="dataset", folder_path=str(ROOT),
                                               allow_patterns=patterns, ignore_patterns=EXCLUDE), "upload_large_folder")
    else:
        _retry(lambda: api.upload_folder(repo_id=a.repo, repo_type="dataset", folder_path=str(ROOT),
                                         allow_patterns=files, ignore_patterns=EXCLUDE,
                                         commit_message=f"push {name} ({len(files)} files)"), "upload_folder")
    _retry(lambda: api.upload_file(path_or_fileobj=str(mdir / f"{name}.json"), path_in_repo=f"manifests/{name}.json",
                                   repo_id=a.repo, repo_type="dataset", commit_message=f"manifest {name}"), "manifest")
    print("pushed", name)
    return 0


def pull(a):
    from huggingface_hub import snapshot_download
    patterns = stage_patterns(a.stage, a.dataset) if not a.path else [a.path.strip("/") + "/**"]
    _retry(lambda: snapshot_download(a.repo, repo_type="dataset", local_dir=str(ROOT),
                                     allow_patterns=patterns + ["manifests/*"]), "snapshot_download")
    return check(patterns)


def check(patterns=None):
    """Verify every local file listed in the manifests (optionally restricted to patterns)."""
    bad_any = False
    for mf in sorted((ROOT / "manifests").glob("*.json")):
        man = json.loads(mf.read_text())
        if patterns:
            man = {**man, "files": {k: v for k, v in man["files"].items() if _match(k, patterns)}}
        if not man["files"]:
            continue
        ok, missing, bad = verify(man)
        print(f"[{'OK' if ok else 'PROBLEM'}] {mf.stem}: {len(man['files'])} files, {len(missing)} missing, {len(bad)} corrupted")
        for r in (missing + bad)[:10]:
            print("    ", r)
        bad_any |= not ok
    return 1 if bad_any else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["push", "pull", "status"])
    ap.add_argument("--stage", default="all", choices=["processed", "candidates", "features", "images", "raw", "outputs", "all"])
    ap.add_argument("--dataset", default="beauty")
    ap.add_argument("--path", default=None, help="push/pull one file or folder (project-relative), e.g. a run dir")
    ap.add_argument("--repo", default=os.environ.get("HF_SYNC_REPO", DEFAULT_REPO))
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    if a.action == "push":
        sys.exit(push(a))
    if a.action == "pull":
        sys.exit(pull(a))
    sys.exit(check())


if __name__ == "__main__":
    main()
