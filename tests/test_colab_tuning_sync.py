"""Unit tests for scripts/colab_tuning_sync.py and scripts/BBB_Offline_Tuning.ipynb."""

from __future__ import annotations

import json
import os
import sys
import tarfile
import time
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import colab_tuning_sync as sync_mod


def _write_strategy(path: Path, hero: str, rank: str, win_rate: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "strategies": {
            hero: {
                rank: {
                    "best_metrics": {"match_win_rate": win_rate},
                    "best_config": {"hero": hero},
                }
            }
        }
    }
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_build_tuning_bundle_excludes_heavy_assets_and_small_stubs(tmp_path: Path) -> None:
    (tmp_path / "pyproject.toml").write_text("[project]\nname='bbb'\n", encoding="utf-8")
    (tmp_path / "src" / "backpack_brawl_bot").mkdir(parents=True)
    (tmp_path / "src" / "backpack_brawl_bot" / "__init__.py").write_text('__version__="0.9.45"\n', encoding="utf-8")
    (tmp_path / "scripts").mkdir()
    (tmp_path / "scripts" / "auto_improve.py").write_text("# ok\n", encoding="utf-8")

    data_dir = tmp_path / "data"
    data_dir.mkdir()
    _write_strategy(data_dir / "optimized_strategies.json", "ronan", "gold", 0.70)
    (data_dir / "dinov2_sprite_index_v2.npz").write_bytes(b"0" * 5000)
    (data_dir / "training_rewards").mkdir()
    (data_dir / "training_rewards" / "frame.png").write_bytes(b"1" * 5000)

    runs_dir = tmp_path / "runs"
    runs_dir.mkdir()
    stub = runs_dir / "run_stub.jsonl"
    stub.write_text('{"turn": 1}\n', encoding="utf-8")
    good = runs_dir / "run_good.jsonl"
    good.write_text('{"turn": 1, "pad": "' + ("x" * 2000) + '"}\n', encoding="utf-8")
    old_ts = time.time() - 120.0
    os.utime(stub, (old_ts, old_ts))
    os.utime(good, (old_ts, old_ts))

    bundle_path = tmp_path / "out" / "bbb_tuning_bundle.tar.gz"
    manifest = sync_mod.build_tuning_bundle(tmp_path, bundle_path, hero="ronan", rank="gold")

    assert manifest["included_runs"] == 1
    assert len(manifest["bundle_sha256"]) == 64
    with tarfile.open(bundle_path, "r:gz") as tf:
        names = set(tf.getnames())
    assert "pyproject.toml" in names
    assert "src/backpack_brawl_bot/__init__.py" in names
    assert "scripts/auto_improve.py" in names
    assert "data/optimized_strategies.json" in names
    assert "runs/run_good.jsonl" in names
    assert "runs/run_stub.jsonl" not in names
    assert "data/dinov2_sprite_index_v2.npz" not in names
    assert not any("training_rewards" in n for n in names)


def test_apply_downloaded_results_enforces_non_regression_gate(tmp_path: Path) -> None:
    _write_strategy(tmp_path / "data" / "optimized_strategies.json", "ronan", "gold", 0.80)

    staging_bad = tmp_path / "staging_bad"
    staging_bad.mkdir()
    _write_strategy(staging_bad / "optimized_strategies.json", "ronan", "gold", 0.65)
    (staging_bad / "mined_ghosts.json").write_text('{"runs": 10}\n', encoding="utf-8")
    (staging_bad / "result_manifest.json").write_text(
        json.dumps({"fingerprint": "fp1", "hero": "ronan", "rank": "gold", "completed_at": "2026-12-04T23:00:00Z"}),
        encoding="utf-8",
    )

    res_bad = sync_mod.apply_downloaded_results(tmp_path, staging_bad, hero="ronan", rank="gold")
    assert res_bad["strategy_gate"]["promoted"] is False
    assert "data/optimized_strategies.json" not in res_bad["updated_files"]
    assert "data/mined_ghosts.json" in res_bad["updated_files"]
    # Local strategy stays at 0.80
    cur_data = json.loads((tmp_path / "data" / "optimized_strategies.json").read_text(encoding="utf-8"))
    assert cur_data["strategies"]["ronan"]["gold"]["best_metrics"]["match_win_rate"] == 0.80

    # Improved win rate promotes atomically
    staging_good = tmp_path / "staging_good"
    staging_good.mkdir()
    _write_strategy(staging_good / "optimized_strategies.json", "ronan", "gold", 0.85)
    (staging_good / "result_manifest.json").write_text(
        json.dumps({"fingerprint": "fp2", "hero": "ronan", "rank": "gold", "completed_at": "2026-12-04T23:10:00Z"}),
        encoding="utf-8",
    )
    res_good = sync_mod.apply_downloaded_results(tmp_path, staging_good, hero="ronan", rank="gold")
    assert res_good["strategy_gate"]["promoted"] is True
    assert "data/optimized_strategies.json" in res_good["updated_files"]
    cur_data2 = json.loads((tmp_path / "data" / "optimized_strategies.json").read_text(encoding="utf-8"))
    assert cur_data2["strategies"]["ronan"]["gold"]["best_metrics"]["match_win_rate"] == 0.85


def test_colab_notebook_is_valid_nbformat_v4() -> None:
    nb_path = SCRIPTS_DIR / "BBB_Offline_Tuning.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert len(nb["cells"]) >= 5
    code_blob = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
    assert "auto_improve.py" in code_blob
    assert "result_manifest.json" in code_blob
    assert "bundle_sha256" in code_blob
