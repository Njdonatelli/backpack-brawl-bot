"""Bidirectional Google Drive sync bridge for running BBB Offline Tuning on Google Colab.

Packages a compact tar.gz bundle (code + JSON data + substantial completed runs, excluding
heavy vision/reward archives) and syncs it via `rclone` to `gdrive:BBB_Colab_Tuning/input/`.
When Google Colab finishes tuning, `pull` downloads `output/`, verifies JSON integrity and
the strict non-regression win-rate gate, and atomically promotes updated artifacts locally.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path
from typing import Any

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from auto_improve import (
    _save_last_fingerprint,
    compute_runs_fingerprint,
    list_completed_runs,
    should_promote_strategy,
)

REPO_ROOT = SCRIPTS_DIR.parent
DEFAULT_REMOTE = "gdrive:BBB_Colab_Tuning"
BUNDLE_NAME = "bbb_tuning_bundle.tar.gz"
BUNDLE_MANIFEST = "bundle_manifest.json"
RESULT_MANIFEST = "result_manifest.json"
MIN_RUN_BYTES = 1500
SYNC_SCRIPTS = (
    "auto_improve.py",
    "mine_live_runs.py",
    "run_offline_sweep.py",
    "ingest_wikigg_items.py",
    "audit_wiki_rarity_pages.py",
)
PROMOTABLE_DATA_FILES = (
    "mined_ghosts.json",
    "live_calibration_feedback.json",
)


def _atomic_write_text(dest: Path, text: str) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f".{dest.name}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, dest)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _find_rclone() -> str:
    found = shutil.which("rclone")
    if found:
        return found
    winget_root = Path.home() / "AppData" / "Local" / "Microsoft" / "WinGet" / "Packages"
    if winget_root.is_dir():
        for exe in sorted(winget_root.glob("Rclone.Rclone_*/*/rclone.exe"), reverse=True):
            if exe.is_file():
                return str(exe)
    raise FileNotFoundError("rclone executable not found on PATH or WinGet packages")


def _run_rclone(args: list[str], *, timeout_s: int = 180) -> subprocess.CompletedProcess[str]:
    rclone_exe = _find_rclone()
    return subprocess.run(
        [rclone_exe, *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout_s,
        check=False,
    )


def build_tuning_bundle(
    repo_root: Path,
    bundle_path: Path,
    *,
    hero: str = "ronan",
    rank: str = "gold",
    min_age_s: float = 15.0,
    min_bytes: int = MIN_RUN_BYTES,
) -> dict[str, Any]:
    """Create a compact tar.gz containing everything Colab needs to run auto_improve.py."""
    runs_dir = repo_root / "runs"
    data_dir = repo_root / "data"
    strat_path = data_dir / "optimized_strategies.json"
    fp = compute_runs_fingerprint(
        runs_dir,
        min_age_s=min_age_s,
        min_bytes=min_bytes,
        strat_path=strat_path,
    )

    bundle_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_bundle = bundle_path.with_name(f".{bundle_path.name}.tmp")
    included_runs = 0
    included_files = 0

    with tarfile.open(tmp_bundle, "w:gz", compresslevel=6) as tf:
        pyproject = repo_root / "pyproject.toml"
        if pyproject.is_file():
            tf.add(pyproject, arcname="pyproject.toml")
            included_files += 1

        src_dir = repo_root / "src"
        if src_dir.is_dir():
            for p in sorted(src_dir.rglob("*.py")):
                if "__pycache__" in p.parts:
                    continue
                tf.add(p, arcname=p.relative_to(repo_root).as_posix())
                included_files += 1

        scripts_dir = repo_root / "scripts"
        for name in SYNC_SCRIPTS:
            p = scripts_dir / name
            if p.is_file():
                tf.add(p, arcname=f"scripts/{name}")
                included_files += 1

        # Include only top-level JSON data files (skips 156 MB training_rewards/ and dinov2 *.npz).
        if data_dir.is_dir():
            for p in sorted(data_dir.glob("*.json")):
                if p.is_file():
                    tf.add(p, arcname=f"data/{p.name}")
                    included_files += 1

        for p in list_completed_runs(runs_dir, min_age_s=min_age_s):
            if p.stat().st_size < min_bytes:
                continue
            tf.add(p, arcname=f"runs/{p.name}")
            included_runs += 1
            included_files += 1

    os.replace(tmp_bundle, bundle_path)
    return {
        "fingerprint": fp,
        "hero": hero,
        "rank": rank,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "bundle_file": bundle_path.name,
        "bundle_bytes": bundle_path.stat().st_size,
        "bundle_sha256": _sha256_file(bundle_path),
        "included_runs": included_runs,
        "included_files": included_files,
    }


def _load_json_if_valid(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def push_to_drive(
    repo_root: Path = REPO_ROOT,
    *,
    remote: str = DEFAULT_REMOTE,
    hero: str = "ronan",
    rank: str = "gold",
    force: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Package and push a fresh tuning bundle to Google Drive when substantial runs changed."""
    sync_dir = repo_root / "runs" / "colab_sync"
    sync_dir.mkdir(parents=True, exist_ok=True)
    state_path = sync_dir / "last_pushed_manifest.json"
    runs_dir = repo_root / "runs"
    strat_path = repo_root / "data" / "optimized_strategies.json"
    fp = compute_runs_fingerprint(runs_dir, min_bytes=MIN_RUN_BYTES, strat_path=strat_path)

    prev = _load_json_if_valid(state_path)
    if (
        not force
        and prev is not None
        and prev.get("fingerprint") == fp
        and prev.get("hero") == hero
        and prev.get("rank") == rank
    ):
        return {"action": "push", "skipped": True, "reason": "fingerprint_unchanged", "fingerprint": fp}

    bundle_path = sync_dir / BUNDLE_NAME
    manifest_path = sync_dir / BUNDLE_MANIFEST
    manifest = build_tuning_bundle(repo_root, bundle_path, hero=hero, rank=rank)
    _atomic_write_text(manifest_path, json.dumps(manifest, indent=2) + "\n")

    if dry_run:
        return {"action": "push", "dry_run": True, "manifest": manifest}

    remote_input = f"{remote.rstrip('/')}/input"
    for local_file in (bundle_path, manifest_path):
        res = _run_rclone(["copyto", str(local_file), f"{remote_input}/{local_file.name}"])
        if res.returncode != 0:
            raise RuntimeError(f"rclone upload failed for {local_file.name}: {res.stderr.strip()}")

    _atomic_write_text(state_path, json.dumps(manifest, indent=2) + "\n")
    return {"action": "push", "skipped": False, "remote": remote_input, "manifest": manifest}


def apply_downloaded_results(
    repo_root: Path,
    staging_dir: Path,
    *,
    hero: str = "ronan",
    rank: str = "gold",
) -> dict[str, Any]:
    """Validate and atomically promote Colab outputs from staging_dir into repo_root."""
    manifest = _load_json_if_valid(staging_dir / RESULT_MANIFEST)
    if manifest is None:
        raise ValueError(f"Invalid or missing {RESULT_MANIFEST} in {staging_dir}")

    data_dir = repo_root / "data"
    runs_dir = repo_root / "runs"
    updated: list[str] = []

    for fname in PROMOTABLE_DATA_FILES:
        src = staging_dir / fname
        if src.is_file():
            # Validate JSON before overwriting local data.
            json.loads(src.read_text(encoding="utf-8"))
            _atomic_write_text(data_dir / fname, src.read_text(encoding="utf-8"))
            updated.append(f"data/{fname}")

    cand_strat = staging_dir / "optimized_strategies.json"
    strat_gate: dict[str, Any] = {"promoted": False, "prev_win_rate": None, "cand_win_rate": None}
    if cand_strat.is_file():
        json.loads(cand_strat.read_text(encoding="utf-8"))
        cur_strat = data_dir / "optimized_strategies.json"
        promote, prev_wr, cand_wr = should_promote_strategy(
            cur_strat, cand_strat, hero=hero, rank=rank
        )
        strat_gate = {"promoted": promote, "prev_win_rate": prev_wr, "cand_win_rate": cand_wr}
        if promote:
            _atomic_write_text(cur_strat, cand_strat.read_text(encoding="utf-8"))
            updated.append("data/optimized_strategies.json")

    digest_src = staging_dir / "latest_digest.json"
    if digest_src.is_file():
        json.loads(digest_src.read_text(encoding="utf-8"))
        _atomic_write_text(runs_dir / "latest_digest.json", digest_src.read_text(encoding="utf-8"))
        updated.append("runs/latest_digest.json")

    audit_src = staging_dir / "latest_architecture_audit.md"
    if audit_src.is_file():
        _atomic_write_text(
            runs_dir / "audits" / "latest_architecture_audit.md",
            audit_src.read_text(encoding="utf-8"),
        )
        updated.append("runs/audits/latest_architecture_audit.md")

    fp = str(manifest.get("fingerprint") or "")
    if fp:
        _save_last_fingerprint(
            runs_dir / "auto_improve" / "last_fingerprint.json",
            fingerprint=fp,
            hero=str(manifest.get("hero") or hero),
            rank=str(manifest.get("rank") or rank),
        )

    return {
        "updated_files": updated,
        "strategy_gate": strat_gate,
        "manifest": manifest,
    }


def pull_from_drive(
    repo_root: Path = REPO_ROOT,
    *,
    remote: str = DEFAULT_REMOTE,
    hero: str = "ronan",
    rank: str = "gold",
    force: bool = False,
) -> dict[str, Any]:
    """Download completed Colab tuning artifacts from Google Drive and apply if newer."""
    sync_dir = repo_root / "runs" / "colab_sync"
    sync_dir.mkdir(parents=True, exist_ok=True)
    pulled_state_path = sync_dir / "last_pulled_result.json"
    remote_output = f"{remote.rstrip('/')}/output"

    with tempfile.TemporaryDirectory(prefix="bbb_colab_pull_") as tmp_str:
        staging = Path(tmp_str)
        manifest_dst = staging / RESULT_MANIFEST
        res = _run_rclone(["copyto", f"{remote_output}/{RESULT_MANIFEST}", str(manifest_dst)])
        if res.returncode != 0 or not manifest_dst.is_file():
            return {"action": "pull", "skipped": True, "reason": "no_remote_result_yet"}

        remote_manifest = _load_json_if_valid(manifest_dst)
        if remote_manifest is None:
            return {"action": "pull", "skipped": True, "reason": "invalid_remote_manifest"}

        prev_pulled = _load_json_if_valid(pulled_state_path)
        remote_id = (remote_manifest.get("completed_at"), remote_manifest.get("fingerprint"))
        prev_id = (
            (prev_pulled.get("completed_at"), prev_pulled.get("fingerprint"))
            if prev_pulled
            else None
        )
        if not force and prev_id == remote_id:
            return {
                "action": "pull",
                "skipped": True,
                "reason": "already_pulled",
                "completed_at": remote_manifest.get("completed_at"),
            }

        dl = _run_rclone(["copy", remote_output, str(staging)])
        if dl.returncode != 0:
            raise RuntimeError(f"rclone download failed: {dl.stderr.strip()}")

        applied = apply_downloaded_results(repo_root, staging, hero=hero, rank=rank)
        _atomic_write_text(pulled_state_path, json.dumps(remote_manifest, indent=2) + "\n")
        return {"action": "pull", "skipped": False, **applied}


def main() -> int:
    parser = argparse.ArgumentParser(description="Sync BBB offline tuning bundles/results with Google Drive for Colab.")
    parser.add_argument("command", choices=("push", "pull", "sync"))
    parser.add_argument("--remote", default=DEFAULT_REMOTE)
    parser.add_argument("--hero", default="ronan")
    parser.add_argument("--rank", default="gold")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    out: dict[str, Any] = {}
    if args.command in ("pull", "sync"):
        out["pull"] = pull_from_drive(
            REPO_ROOT, remote=args.remote, hero=args.hero, rank=args.rank, force=args.force
        )
    if args.command in ("push", "sync"):
        out["push"] = push_to_drive(
            REPO_ROOT,
            remote=args.remote,
            hero=args.hero,
            rank=args.rank,
            force=args.force,
            dry_run=args.dry_run,
        )
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
