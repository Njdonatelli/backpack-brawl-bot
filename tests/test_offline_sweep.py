"""Unit tests for the multi-core offline strategy sweep harness."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.run_offline_sweep import (
    build_candidate_configs,
    compute_pareto_front,
    run_offline_sweep,
)


def test_build_candidate_configs_unique() -> None:
    cands = build_candidate_configs("ronan", "heroic")
    assert len(cands) >= 10
    assert cands[0][0] == "baseline"
    sigs = {cfg.model_dump_json(exclude={"name"}) for _, cfg in cands}
    assert len(sigs) == len(cands)


def test_compute_pareto_front_filters_dominated() -> None:
    items = [
        {
            "label": "dominated",
            "metrics": {
                "perfect_run_rate": 0.1,
                "match_win_rate": 0.4,
                "r1_r5_win_rate": 0.5,
                "avg_trophies": 6.0,
            },
        },
        {
            "label": "winner",
            "metrics": {
                "perfect_run_rate": 0.2,
                "match_win_rate": 0.6,
                "r1_r5_win_rate": 0.7,
                "avg_trophies": 9.0,
            },
        },
        {
            "label": "tradeoff",
            "metrics": {
                "perfect_run_rate": 0.3,
                "match_win_rate": 0.5,
                "r1_r5_win_rate": 0.6,
                "avg_trophies": 8.0,
            },
        },
    ]
    front = compute_pareto_front(items)
    labels = {x["label"] for x in front}
    assert labels == {"winner", "tradeoff"}


def test_run_offline_sweep_multiprocess_determinism(tmp_path: Path) -> None:
    out_path = tmp_path / "optimized_strategies.json"
    res1 = run_offline_sweep(
        heroes=("ronan",),
        ranks=("silver",),
        n_matches=2,
        base_seed=42,
        workers=2,
        output_path=out_path,
    )
    assert out_path.exists()
    loaded = json.loads(out_path.read_text(encoding="utf-8"))
    assert loaded["metadata"]["base_seed"] == 42
    assert loaded["metadata"]["n_matches"] == 2
    assert "ronan" in loaded["strategies"]
    assert "silver" in loaded["strategies"]["ronan"]
    entry = loaded["strategies"]["ronan"]["silver"]
    assert "baseline_metrics" in entry
    assert "best_config" in entry
    assert "deltas" in entry
    assert len(entry["pareto_front"]) >= 1

    res2 = run_offline_sweep(
        heroes=("ronan",),
        ranks=("silver",),
        n_matches=2,
        base_seed=42,
        workers=1,
        output_path=None,
    )
    assert (
        res1["strategies"]["ronan"]["silver"]["best_metrics"]
        == res2["strategies"]["ronan"]["silver"]["best_metrics"]
    )
