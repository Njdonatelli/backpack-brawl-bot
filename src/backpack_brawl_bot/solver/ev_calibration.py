"""Per-hero ghost calibration helper for ``board_ev.EvWeights``.

Reads ``data/mined_ghosts.json`` (or an explicit custom ghost dataset) without ever
mutating ``data/`` files, compares late-round/high-trophy ghost boards against
early-round and matched-size random baseline boards, and emits an ``EvCalibrationReport``
with empirically calibrated star/mechanic weights.
"""

from __future__ import annotations

import json
import random
import re
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from backpack_brawl_bot.models.catalog import Catalog
from backpack_brawl_bot.models.catalog_builder import slugify_name
from backpack_brawl_bot.sim.ghosts import (
    generate_ghost_board,
    load_calibrated_profiles,
)
from backpack_brawl_bot.solver.board_ev import BoardEval, EvWeights, evaluate_board
from backpack_brawl_bot.solver.synergy import load_wiki_synergy_index

_DEFAULT_GHOSTS_PATH = Path("data/mined_ghosts.json")
DEFAULT_EV_WEIGHTS_PATH = Path("data/ev_weights_calibrated.json")
SEASON_8_MIN_RUN_DATE: str = "2026-12-19"
SEASON_8_MIN_RUN_PREFIX: str = "run_20261219_"
MIN_VALID_ROUND: int = 1
MAX_VALID_ROUND: int = 25
_RUN_DATE_RE = re.compile(r"^run_(\d{8})_")
_HIGH_TROPHY_RANKS: frozenset[str] = frozenset({"diamond", "heroic", "legendary"})
_LOW_TROPHY_RANKS: frozenset[str] = frozenset({"bronze", "silver"})


def _normalize_min_run_date(min_run_date: str | None) -> str | None:
    if not min_run_date:
        return None
    cleaned = min_run_date.strip().lower()
    if not cleaned or cleaned in ("all", "none"):
        return None
    digits = re.sub(r"[^0-9]", "", cleaned)
    return digits[:8] if len(digits) >= 8 else None


def _run_meets_min_date(path: Path, min_date_digits: str | None) -> bool:
    if min_date_digits is None:
        return True
    m = _RUN_DATE_RE.match(path.name)
    if not m:
        return False
    return m.group(1) >= min_date_digits


@dataclass(frozen=True)
class _GhostSample:
    item_ids: tuple[str, ...]
    round_num: int
    unlocked_cells: int
    stamina_regen: float


@dataclass(frozen=True)
class EvCalibrationReport:
    """Empirical calibration summary comparing late/high-trophy vs early/random boards."""

    hero: str
    ghosts_path: str
    recommended_weights: EvWeights
    late_sample_count: int
    early_sample_count: int
    late_mean_ev: float
    early_mean_ev: float
    ev_separation: float
    late_star_mean: float
    early_star_mean: float
    late_mechanic_mean: float
    early_mechanic_mean: float
    star_lift_ratio: float
    mechanic_lift_ratio: float
    mechanic_weights: dict[str, float]
    calibrated_synergy_bias: float
    mined_runs_count: int
    notes: tuple[str, ...]


def _resolve_ghosts_path(ghosts_path: Path | str) -> Path:
    path = Path(ghosts_path)
    if path.is_file():
        return path
    repo_root = Path(__file__).resolve().parents[3]
    candidate = repo_root / path
    if candidate.is_file():
        return candidate
    return path


def _clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _sample_random_board(
    pool_ids: list[str],
    catalog: Catalog,
    target_cells: int,
    rng: random.Random,
) -> tuple[str, ...]:
    """Sample an un-synergized uniform random board up to ``target_cells``."""
    if not pool_ids:
        return ()
    picked: list[str] = []
    used_cells = 0
    for _ in range(max(4, target_cells)):
        if used_cells >= target_cells:
            break
        iid = rng.choice(pool_ids)
        idef = catalog.items.get(iid)
        cells = max(1, len(idef.cells)) if (idef is not None and idef.cells) else 1
        if used_cells + cells > target_cells and picked:
            continue
        picked.append(iid)
        used_cells += cells
    return tuple(picked)


def _extract_explicit_cohorts(
    payload: dict[str, Any],
    hero_lower: str,
) -> tuple[list[_GhostSample], list[_GhostSample]]:
    """Parse explicit ghost board records if present in a custom JSON payload."""
    records = payload.get("ghosts") or payload.get("boards")
    if not isinstance(records, list):
        return [], []

    def _parse(rows: list[Any], filter_hero: bool) -> tuple[list[_GhostSample], list[_GhostSample]]:
        late: list[_GhostSample] = []
        early: list[_GhostSample] = []
        for row in rows:
            if not isinstance(row, dict):
                continue
            raw_items = row.get("item_ids") or row.get("items") or ()
            item_ids = tuple(str(x) for x in raw_items if str(x).strip())
            if not item_ids:
                continue
            row_hero = str(row.get("hero") or row.get("hero_name") or "").strip().lower()
            if filter_hero and row_hero and row_hero != hero_lower:
                continue
            raw_round = int(row.get("round_num", row.get("round", 1)))
            if not (MIN_VALID_ROUND <= raw_round <= MAX_VALID_ROUND):
                continue
            round_num = raw_round
            rank = str(row.get("rank") or "").strip().lower()
            trophies = int(row.get("trophies", 0))
            unlocked = int(row.get("unlocked_cells", max(14, min(50, 14 + round_num * 2))))
            regen = float(row.get("stamina_regen", 1.15))
            sample = _GhostSample(
                item_ids=item_ids,
                round_num=round_num,
                unlocked_cells=unlocked,
                stamina_regen=regen,
            )
            if round_num >= 8 or rank in _HIGH_TROPHY_RANKS or trophies >= 300:
                late.append(sample)
            elif round_num <= 4 or rank in _LOW_TROPHY_RANKS or trophies < 150:
                early.append(sample)
        return late, early

    late, early = _parse(records, filter_hero=True)
    if not late and not early:
        late, early = _parse(records, filter_hero=False)
    return late, early


def _extract_curve_unlocked(payload: dict[str, Any], round_num: int, fallback: int) -> int:
    curves = payload.get("opponent_curves", {}).get("by_round", {})
    if isinstance(curves, dict):
        entry = curves.get(str(round_num))
        if isinstance(entry, dict) and int(entry.get("samples", 0)) >= 5:
            val = float(entry.get("avg_unlocked_cells", fallback))
            if 8.0 <= val <= 54.0:
                return round(val)
    return fallback


def _mechanic_frequencies(samples: list[_GhostSample]) -> dict[str, float]:
    if not samples:
        return {}
    synergy_index = load_wiki_synergy_index()
    counts: Counter[str] = Counter()
    for sample in samples:
        seen_on_board: set[str] = set()
        for iid in sample.item_ids:
            prof = synergy_index.get(iid.lower())
            if prof is not None:
                seen_on_board.update(prof.mechanics_produced)
                seen_on_board.update(prof.mechanics_consumed)
        for mech in seen_on_board:
            counts[mech] += 1
    total = float(len(samples))
    return {mech: cnt / total for mech, cnt in counts.items()}


def extract_combat_cohorts_from_runs(
    runs_dir: Path,
    catalog: Catalog,
    *,
    hero: str = "enoch",
    max_files: int = 80,
    min_run_date: str | None = None,
) -> tuple[list[_GhostSample], list[_GhostSample]]:
    """Extract empirical WIN (positive) and LOSS (negative) board cohorts from ``runs/*.jsonl``.

    Reconstructs per-round acquired item boards from ``live_start`` + ``random_hero_detected`` +
    ``SHOP`` ``bought_names`` / ``board_items`` paired with ``battle_log_assessment`` outcomes.
    Clamps/filters rounds to ``1..25`` and supports Season 8 ``min_run_date`` filtering.
    """
    if not runs_dir.is_dir():
        return [], []
    hero_lower = hero.strip().lower() or "enoch"
    if hero_lower == "random":
        return [], []
    min_date_digits = _normalize_min_run_date(min_run_date)
    win_samples: list[_GhostSample] = []
    loss_samples: list[_GhostSample] = []

    run_files = sorted(
        (p for p in runs_dir.glob("run_*.jsonl") if _run_meets_min_date(p, min_date_digits)),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )[:max_files]

    for run_path in run_files:
        try:
            lines = run_path.read_text(encoding="utf-8", errors="ignore").splitlines()
        except OSError:
            continue
        run_hero = ""
        acquired: list[str] = []
        last_unlocked = 16
        last_round = 1
        for raw_line in lines:
            if not raw_line.strip():
                continue
            try:
                rec = json.loads(raw_line)
            except ValueError:
                continue
            if not isinstance(rec, dict):
                continue
            ev_name = str(rec.get("event") or "")
            if ev_name == "live_start":
                run_hero = str(rec.get("hero") or "").strip().lower()
                acquired = []
                last_unlocked = 16
                last_round = 1
                continue
            if ev_name == "random_hero_detected":
                rolled = str(rec.get("rolled_hero") or "").strip().lower()
                if rolled and rolled != "random":
                    run_hero = rolled
                continue
            if run_hero and run_hero != hero_lower:
                continue
            if rec.get("screen") == "SHOP":
                if rec.get("round_num") is not None:
                    raw_r = int(rec["round_num"])
                    if MIN_VALID_ROUND <= raw_r <= MAX_VALID_ROUND:
                        last_round = raw_r
                if rec.get("unlocked_cells") is not None:
                    last_unlocked = max(12, min(54, int(rec["unlocked_cells"])))
                raw_board = rec.get("board_items")
                if isinstance(raw_board, list) and raw_board:
                    resolved_board = [
                        slugify_name(str(x))
                        for x in raw_board
                        if slugify_name(str(x)) in catalog.items
                    ]
                    if resolved_board:
                        acquired = resolved_board
                else:
                    for name in rec.get("bought_names") or ():
                        slug = slugify_name(str(name))
                        if slug in catalog.items:
                            acquired.append(slug)
            elif ev_name == "battle_log_assessment":
                outcome = str(rec.get("outcome") or "").strip().upper()
                if outcome not in ("WIN", "LOSS") or not acquired:
                    continue
                raw_r = int(rec.get("round_num") or last_round)
                if not (MIN_VALID_ROUND <= raw_r <= MAX_VALID_ROUND):
                    continue
                sample = _GhostSample(
                    item_ids=tuple(acquired),
                    round_num=raw_r,
                    unlocked_cells=last_unlocked,
                    stamina_regen=1.15 if hero_lower == "enoch" else 1.05,
                )
                if outcome == "WIN":
                    win_samples.append(sample)
                else:
                    loss_samples.append(sample)
            elif ev_name == "match_summary":
                acquired = []
                last_unlocked = 16
                last_round = 1
    return win_samples, loss_samples


def calibrate_ev_weights_from_ghosts(
    catalog: Catalog,
    ghosts_path: Path = _DEFAULT_GHOSTS_PATH,
    *,
    hero: str = "enoch",
    samples_per_cohort: int = 12,
    seed: int = 42,
    runs_dir: Path | None = None,
    min_run_date: str | None = None,
) -> EvCalibrationReport:
    """Calibrate ``EvWeights`` for ``hero`` from empirical runs or mined ghost profiles.

    Prefers real ``runs/*.jsonl`` WIN vs LOSS combat cohorts when ``runs_dir`` supplies at least
    two samples per cohort, then explicit ghost boards in ``ghosts_path``, and falls back to
    calibrated rank profiles when neither is available. Pure and read-only.
    """
    resolved = _resolve_ghosts_path(ghosts_path)
    hero_lower = hero.strip().lower() or "enoch"
    hero_title = hero_lower.capitalize()
    rng = random.Random(seed)

    payload: dict[str, Any] = {}
    notes: list[str] = []
    if resolved.is_file():
        try:
            raw = json.loads(resolved.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                payload = raw
        except (OSError, ValueError):
            notes.append(f"failed_to_parse:{resolved.name}")
    else:
        notes.append(f"missing_ghosts_file:{resolved}")

    summary = payload.get("summary", {}) if isinstance(payload.get("summary"), dict) else {}
    mined_runs_count = int(summary.get("completed_runs_mined", 0))

    calibrated_profiles = load_calibrated_profiles(resolved if resolved.is_file() else None)
    heroic_prof = calibrated_profiles.get("heroic")
    legendary_prof = calibrated_profiles.get("legendary")
    synergy_biases = [
        p.synergy_bias for p in (heroic_prof, legendary_prof) if p is not None
    ]
    calibrated_synergy_bias = round(_mean(synergy_biases) if synergy_biases else 0.78, 4)

    late_samples: list[_GhostSample] = []
    early_samples: list[_GhostSample] = []
    if runs_dir is not None:
        win_c, loss_c = extract_combat_cohorts_from_runs(
            runs_dir,
            catalog,
            hero=hero_lower,
            min_run_date=min_run_date,
        )
        if len(win_c) >= 2 and len(loss_c) >= 2:
            # Verify positive EV separation before adopting empirical WIN vs LOSS cohorts;
            # round-confounded cohorts (late losses larger than early wins) invert EV weights.
            probe_w = EvWeights()
            win_ev = _mean(
                [
                    evaluate_board(
                        s.item_ids,
                        catalog,
                        hero=hero_lower,
                        round_num=s.round_num,
                        unlocked_cells=s.unlocked_cells,
                        hero_stamina_regen=s.stamina_regen,
                        weights=probe_w,
                    ).total_ev
                    for s in win_c
                ]
            )
            loss_ev = _mean(
                [
                    evaluate_board(
                        s.item_ids,
                        catalog,
                        hero=hero_lower,
                        round_num=s.round_num,
                        unlocked_cells=s.unlocked_cells,
                        hero_stamina_regen=s.stamina_regen,
                        weights=probe_w,
                    ).total_ev
                    for s in loss_c
                ]
            )
            if win_ev - loss_ev >= 0.0:
                late_samples, early_samples = win_c, loss_c
                notes.append(f"empirical_runs_jsonl(wins={len(win_c)},losses={len(loss_c)})")
            else:
                notes.append(
                    f"rejected_negative_ev_separation_empirical(sep={win_ev - loss_ev:.2f})"
                )
    if not late_samples or not early_samples:
        late_samples, early_samples = _extract_explicit_cohorts(payload, hero_lower)

    # Hero-scoped non-bag item pool for matched-size random baselines.
    hero_catalog = catalog.for_hero(hero_lower)
    pool_ids = sorted(
        iid
        for iid, idef in hero_catalog.items.items()
        if not idef.is_bag and idef.cells
    )

    if not late_samples or not early_samples:
        late_rounds = (10, 12, 14)
        late_ranks = ("heroic", "legendary")
        early_rounds = (1, 2, 3)
        n_samples = max(4, int(samples_per_cohort))

        if not late_samples:
            for idx in range(n_samples):
                r_num = late_rounds[idx % len(late_rounds)]
                rank = late_ranks[idx % len(late_ranks)]
                gb = generate_ghost_board(
                    round_num=r_num,
                    rank=rank,
                    catalog=hero_catalog,
                    seed=seed + idx * 17,
                    hero_name=hero_title,
                )
                unlocked = _extract_curve_unlocked(payload, r_num, gb.unlocked_cells)
                late_samples.append(
                    _GhostSample(
                        item_ids=tuple(p.item_id for p in gb.grid.placed_items),
                        round_num=r_num,
                        unlocked_cells=max(unlocked, gb.unlocked_cells),
                        stamina_regen=gb.stamina_regen,
                    )
                )

        if not early_samples:
            # Blend early-round Bronze ghosts + matched-size un-synergized random boards.
            early_ghost_n = max(2, n_samples // 2)
            for idx in range(early_ghost_n):
                r_num = early_rounds[idx % len(early_rounds)]
                gb = generate_ghost_board(
                    round_num=r_num,
                    rank="bronze",
                    catalog=hero_catalog,
                    seed=seed + 1000 + idx * 19,
                    hero_name=hero_title,
                )
                unlocked = _extract_curve_unlocked(payload, r_num, gb.unlocked_cells)
                early_samples.append(
                    _GhostSample(
                        item_ids=tuple(p.item_id for p in gb.grid.placed_items),
                        round_num=r_num,
                        unlocked_cells=max(unlocked, gb.unlocked_cells),
                        stamina_regen=gb.stamina_regen,
                    )
                )

            random_n = max(2, n_samples - early_ghost_n)
            for idx in range(random_n):
                ref = late_samples[idx % len(late_samples)]
                target_cells = max(8, int(ref.unlocked_cells * 0.55))
                rand_items = _sample_random_board(pool_ids, hero_catalog, target_cells, rng)
                early_samples.append(
                    _GhostSample(
                        item_ids=rand_items,
                        round_num=3,
                        unlocked_cells=ref.unlocked_cells,
                        stamina_regen=ref.stamina_regen,
                    )
                )

        notes.append(
            f"synthesized_from_calibrated_profiles(hero={hero_lower},bias={calibrated_synergy_bias:.2f})"
        )
    else:
        notes.append(
            f"loaded_explicit_ghost_cohorts(late={len(late_samples)},early={len(early_samples)})"
        )

    # Evaluate baseline components across both cohorts.
    baseline_weights = EvWeights()
    late_evals: list[BoardEval] = [
        evaluate_board(
            s.item_ids,
            catalog,
            hero=hero_lower,
            round_num=s.round_num,
            unlocked_cells=s.unlocked_cells,
            hero_stamina_regen=s.stamina_regen,
            weights=baseline_weights,
        )
        for s in late_samples
    ]
    early_evals: list[BoardEval] = [
        evaluate_board(
            s.item_ids,
            catalog,
            hero=hero_lower,
            round_num=s.round_num,
            unlocked_cells=s.unlocked_cells,
            hero_stamina_regen=s.stamina_regen,
            weights=baseline_weights,
        )
        for s in early_samples
    ]

    # Measure empirical star and mechanic lift normalized by base power (size-adjusted)
    # alongside raw cohort means.
    late_star_mean = _mean([e.star_potential_ev for e in late_evals])
    early_star_mean = _mean([e.star_potential_ev for e in early_evals])
    late_mech_mean = _mean([e.mechanic_synergy_ev for e in late_evals])
    early_mech_mean = _mean([e.mechanic_synergy_ev for e in early_evals])

    late_star_density = _mean(
        [e.star_potential_ev / max(1.0, e.base_power_ev) for e in late_evals]
    )
    early_star_density = _mean(
        [e.star_potential_ev / max(1.0, e.base_power_ev) for e in early_evals]
    )
    late_mech_density = _mean(
        [e.mechanic_synergy_ev / max(1.0, e.base_power_ev) for e in late_evals]
    )
    early_mech_density = _mean(
        [e.mechanic_synergy_ev / max(1.0, e.base_power_ev) for e in early_evals]
    )

    star_lift_ratio = round((late_star_density + 0.15) / (early_star_density + 0.15), 4)
    mech_lift_ratio = round((late_mech_density + 0.15) / (early_mech_density + 0.15), 4)

    # Blend empirical density lift with calibrated_profiles.synergy_bias (0.62..0.92).
    bias_scale = 0.85 + 0.35 * calibrated_synergy_bias
    rec_star_weight = round(_clamp(0.55 * star_lift_ratio + 0.45 * bias_scale, 0.75, 1.50), 3)
    rec_mech_weight = round(_clamp(0.55 * mech_lift_ratio + 0.45 * bias_scale, 0.75, 1.50), 3)

    # Hero Bag weight scales gently with high-rank fill discipline.
    fill_ratios = [
        p.fill_ratio for p in (heroic_prof, legendary_prof) if p is not None
    ]
    avg_fill = _mean(fill_ratios) if fill_ratios else 0.78
    rec_hb_weight = round(_clamp(0.85 + 0.30 * avg_fill, 0.85, 1.25), 3)

    recommended = EvWeights(
        base_power_weight=1.0,
        star_weight=rec_star_weight,
        hero_bag_weight=rec_hb_weight,
        mechanic_weight=rec_mech_weight,
        stamina_penalty_weight=1.0,
        star_realization_factor=round(_clamp(0.55 + 0.20 * calibrated_synergy_bias, 0.55, 0.80), 3),
    )

    # Re-score with recommended calibrated weights to report final EV separation.
    cal_late_ev = [
        evaluate_board(
            s.item_ids,
            catalog,
            hero=hero_lower,
            round_num=s.round_num,
            unlocked_cells=s.unlocked_cells,
            hero_stamina_regen=s.stamina_regen,
            weights=recommended,
        ).total_ev
        for s in late_samples
    ]
    cal_early_ev = [
        evaluate_board(
            s.item_ids,
            catalog,
            hero=hero_lower,
            round_num=s.round_num,
            unlocked_cells=s.unlocked_cells,
            hero_stamina_regen=s.stamina_regen,
            weights=recommended,
        ).total_ev
        for s in early_samples
    ]

    # Empirical per-mechanic enrichment scores (late frequency vs early/random frequency).
    late_freq = _mechanic_frequencies(late_samples)
    early_freq = _mechanic_frequencies(early_samples)
    all_mechs = sorted(set(late_freq) | set(early_freq))
    raw_mech_scores: list[tuple[str, float]] = []
    for mech in all_mechs:
        lf = late_freq.get(mech, 0.0)
        ef = early_freq.get(mech, 0.0)
        # Laplace-smoothed lift weighted by late prevalence.
        lift = ((lf + 0.08) / (ef + 0.08)) * (0.5 + lf)
        raw_mech_scores.append((mech, round(_clamp(lift, 0.25, 3.0), 3)))
    raw_mech_scores.sort(key=lambda kv: (-kv[1], kv[0]))
    mechanic_weights = dict(raw_mech_scores)

    late_mean_ev = round(_mean(cal_late_ev), 4)
    early_mean_ev = round(_mean(cal_early_ev), 4)

    return EvCalibrationReport(
        hero=hero_lower,
        ghosts_path=str(resolved),
        recommended_weights=recommended,
        late_sample_count=len(late_samples),
        early_sample_count=len(early_samples),
        late_mean_ev=late_mean_ev,
        early_mean_ev=early_mean_ev,
        ev_separation=round(late_mean_ev - early_mean_ev, 4),
        late_star_mean=round(late_star_mean, 4),
        early_star_mean=round(early_star_mean, 4),
        late_mechanic_mean=round(late_mech_mean, 4),
        early_mechanic_mean=round(early_mech_mean, 4),
        star_lift_ratio=star_lift_ratio,
        mechanic_lift_ratio=mech_lift_ratio,
        mechanic_weights=mechanic_weights,
        calibrated_synergy_bias=calibrated_synergy_bias,
        mined_runs_count=mined_runs_count,
        notes=tuple(notes),
    )


def save_calibrated_ev_weights(
    reports: dict[str, EvCalibrationReport],
    output_path: Path = DEFAULT_EV_WEIGHTS_PATH,
    *,
    min_run_date: str | None = SEASON_8_MIN_RUN_DATE,
) -> Path:
    """Atomically merge per-hero ``EvCalibrationReport`` weights into ``output_path``.

    Rejects any cohort with negative ``ev_separation < 0`` (and strips stale inverted or
    ``random`` entries already on disk) so inverted weights never pollute ``board_ev``.
    """
    existing: dict[str, Any] = {}
    if output_path.is_file():
        try:
            loaded = json.loads(output_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                existing = loaded
        except (OSError, json.JSONDecodeError):
            existing = {}
    raw_by_hero = existing.get("by_hero") if isinstance(existing.get("by_hero"), dict) else {}
    by_hero: dict[str, Any] = {
        k: v
        for k, v in raw_by_hero.items()
        if isinstance(k, str)
        and k.strip().lower() not in ("", "random")
        and isinstance(v, dict)
        and float(v.get("ev_separation", 0.0)) >= 0.0
    }
    for hero_key, rep in reports.items():
        key = hero_key.strip().lower()
        if not key or key == "random":
            continue
        if rep.ev_separation < 0.0:
            by_hero.pop(key, None)
            continue
        by_hero[key] = {
            "weights": asdict(rep.recommended_weights),
            "late_sample_count": rep.late_sample_count,
            "early_sample_count": rep.early_sample_count,
            "ev_separation": rep.ev_separation,
            "star_lift_ratio": rep.star_lift_ratio,
            "mechanic_lift_ratio": rep.mechanic_lift_ratio,
            "calibrated_synergy_bias": rep.calibrated_synergy_bias,
            "notes": list(rep.notes),
        }
    min_date_digits = _normalize_min_run_date(min_run_date)
    payload = {
        "generated_at": datetime.now(UTC).isoformat(),
        "season": "8.1.1" if (min_date_digits and min_date_digits >= "20261219") else None,
        "min_run_date": min_run_date,
        "by_hero": dict(sorted(by_hero.items())),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp_path.replace(output_path)
    return output_path
