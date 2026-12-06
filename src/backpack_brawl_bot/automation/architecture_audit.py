"""Periodic code-architecture and data-integrity audit for Backpack Brawl Bot.

Designed for dual-model periodic review cycles (every `X` completed runs/matches):
- Automated deterministic audit checks synthetic seed leakage, shape/star coverage,
  tooltip cache corruption, round-normalized calibration integrity, and hero policy contradictions.
- Emits structured JSON + Markdown reports explicitly tagged for:
    * Code review & diagnosis: Gemini 4 Carbon (Medium)
    * Fix implementation:      Gemini 4 Neon (High)
"""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from backpack_brawl_bot import __version__
from backpack_brawl_bot.models.catalog_builder import (
    _OCR_JUNK_UNLOCKED_SLUGS,
    load_full_catalog,
    slugify_name,
)
from backpack_brawl_bot.solver.hero_policy import (
    DEFAULT_POLICY,
    ENOCH_POLICY,
    RONAN_POLICY,
    validate_hero_policy,
)
from backpack_brawl_bot.vision.tooltip import (
    _BAD_NAME_EXACT,
    _BAD_NAME_SUBSTRINGS,
    _canonical_category_for_item,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
_STAR_TEXT_RE = re.compile(r"\bstar(?:s|red)?\b|★|diamond|adjacent", re.IGNORECASE)
_SYNTHETIC_SEED_RECIPE_IDS: frozenset[str] = frozenset(
    {"honed_sword", "honed_dagger", "spiced_apple", "flame_axe", "arcane_wand"}
)


@dataclass
class ArchitectureAuditReport:
    """Structured snapshot of catalog accuracy, cache hygiene, calibration health, and policy unity."""

    generated_at: str
    bot_version: str
    review_model: str = "Gemini 4 Carbon (Medium)"
    implementation_model: str = "Gemini 4 Neon (High)"
    total_items: int = 0
    total_2ing_recipes: int = 0
    total_multi_recipes: int = 0
    synthetic_seed_leaks: list[str] = field(default_factory=list)
    ocr_junk_catalog_ids: list[str] = field(default_factory=list)
    verified_shape_count: int = 0
    missing_shape_count: int = 0
    missing_shapes_by_hero: dict[str, int] = field(default_factory=dict)
    clobbered_wiki_shapes: list[str] = field(default_factory=list)
    missing_star_mentions: list[str] = field(default_factory=list)
    tooltip_cache_total: int = 0
    tooltip_cache_corrupt_count: int = 0
    tooltip_cache_corrupt_samples: list[str] = field(default_factory=list)
    calibration_round_normalized: bool = True
    calibration_min_bot_version: str | None = None
    calibration_deltas_count: int = 0
    policy_contradictions: list[str] = field(default_factory=list)
    blocking_issues: list[str] = field(default_factory=list)
    advisory_items: list[str] = field(default_factory=list)

    @property
    def healthy(self) -> bool:
        return not self.blocking_issues

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["healthy"] = self.healthy
        return payload

    def to_markdown(self) -> str:
        status = "PASS" if self.healthy else f"FAIL ({len(self.blocking_issues)} blocking)"
        lines = [
            f"# Periodic Architecture & Data Audit (`v{self.bot_version}`)",
            "",
            f"**→ Status:** **{status}** · Generated `{self.generated_at}`",
            f"**→ Model Routing:** Review = **{self.review_model}** · Implementation = **{self.implementation_model}**",
            "",
            "## Summary Metrics",
            "",
            f"- **Catalog:** `{self.total_items}` items · `{self.total_2ing_recipes}` 2-ing recipes · `{self.total_multi_recipes}` 3+-ing recipes",
            f"- **Verified Shapes:** `{self.verified_shape_count}/{self.total_items}` (`{self.missing_shape_count}` missing: `{self.missing_shapes_by_hero}`)",
            f"- **Tooltip Cache:** `{self.tooltip_cache_total}` entries · `{self.tooltip_cache_corrupt_count}` corrupt",
            f"- **Live Calibration:** `round_normalized={self.calibration_round_normalized}` · `min_bot_version={self.calibration_min_bot_version}` · `{self.calibration_deltas_count}` active deltas",
            f"- **Policy Contradictions:** `{len(self.policy_contradictions)}`",
            "",
        ]
        if self.blocking_issues:
            lines.append("## Blocking Issues (Action Required)")
            lines.append("")
            for idx, issue in enumerate(self.blocking_issues, 1):
                lines.append(f"- **{idx} →** {issue}")
            lines.append("")
        if self.advisory_items:
            lines.append("## Advisories")
            lines.append("")
            for idx, adv in enumerate(self.advisory_items, 1):
                lines.append(f"- **{idx} →** {adv}")
            lines.append("")
        return "\n".join(lines)


def run_architecture_and_data_audit(repo_root: Path = REPO_ROOT) -> ArchitectureAuditReport:
    """Execute deterministic architecture, dataset accuracy, cache, and policy integrity checks."""
    data_dir = repo_root / "data"
    cat = load_full_catalog()

    wiki_items = (
        json.loads((data_dir / "wikigg_items.json").read_text(encoding="utf-8")).get("items", {})
        if (data_dir / "wikigg_items.json").is_file()
        else {}
    )
    enrich_items = (
        json.loads((data_dir / "wiki_catalog_enrichment.json").read_text(encoding="utf-8")).get(
            "items", {}
        )
        if (data_dir / "wiki_catalog_enrichment.json").is_file()
        else {}
    )
    ingame_items = (
        json.loads((data_dir / "ingame_catalog_shapes.json").read_text(encoding="utf-8")).get(
            "items", {}
        )
        if (data_dir / "ingame_catalog_shapes.json").is_file()
        else {}
    )
    official_items = (
        json.loads((data_dir / "official_encyclopedia.json").read_text(encoding="utf-8")).get(
            "items", {}
        )
        if (data_dir / "official_encyclopedia.json").is_file()
        else {}
    )

    synthetic_leaks = sorted(r for r in _SYNTHETIC_SEED_RECIPE_IDS if r in cat.recipes)
    ocr_junk_ids = sorted(i for i in cat.items if i in _OCR_JUNK_UNLOCKED_SLUGS)

    verified_shapes = 0
    missing_by_hero: Counter[str] = Counter()
    clobbered_wiki_shapes: list[str] = []
    missing_star_mentions: list[str] = []

    for item_id, item in sorted(cat.items.items()):
        w = wiki_items.get(item_id) or {}
        e = enrich_items.get(item_id) or enrich_items.get(slugify_name(item.name)) or {}
        ig = ingame_items.get(item_id) or {}
        off = official_items.get(item_id) or {}
        if w.get("cells") or e.get("cells") or ig.get("cells") or off.get("cells"):
            verified_shapes += 1
        else:
            missing_by_hero[item.hero] += 1
        if w.get("cells") and not ig.get("cells"):
            wiki_cells = {(int(r), int(c)) for r, c in w["cells"]}
            cat_cells = {(c.row, c.col) for c in item.cells}
            if wiki_cells != cat_cells:
                clobbered_wiki_shapes.append(item_id)

        ab_txt = " ".join(
            f"{a.get('trigger', '')} {' '.join(a.get('effects', []))}"
            for a in w.get("abilities", [])
        )
        if ab_txt and _STAR_TEXT_RE.search(ab_txt) and not item.stars:
            missing_star_mentions.append(item_id)

    tc_path = data_dir / "tooltip_cache.json"
    tc_total = 0
    tc_corrupt: list[str] = []
    if tc_path.is_file():
        try:
            tc_raw = json.loads(tc_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            tc_raw = {}
        if isinstance(tc_raw, dict):
            tc_total = len(tc_raw)
            for h_key, entry in tc_raw.items():
                if not isinstance(entry, dict):
                    tc_corrupt.append(f"{h_key}: non-dict")
                    continue
                name = str(entry.get("name") or "").strip()
                low = name.lower()
                if (
                    len(name) < 3
                    or any(ord(c) > 127 for c in name)
                    or low in _BAD_NAME_EXACT
                    or any(sub in low for sub in _BAD_NAME_SUBSTRINGS)
                ):
                    tc_corrupt.append(f"{h_key}: junk name '{name}'")
                    continue
                stam = float(entry.get("stamina_cost", 0.0))
                if stam > 4.0:
                    tc_corrupt.append(f"{h_key}: extreme stamina {stam} on '{name}'")
                    continue
                slug = slugify_name(name)
                item_def = cat.items.get(slug)
                if item_def is None:
                    tc_corrupt.append(f"{h_key}: uncataloged '{name}'")
                    continue
                expected_cat = _canonical_category_for_item(item_def)
                if str(entry.get("category", "")) != expected_cat:
                    tc_corrupt.append(
                        f"{h_key}: category '{entry.get('category')}' != '{expected_cat}' for '{name}'"
                    )

    lcf_path = data_dir / "live_calibration_feedback.json"
    cal_round_norm = True
    cal_min_ver: str | None = None
    cal_deltas_cnt = 0
    if lcf_path.is_file():
        try:
            lcf = json.loads(lcf_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            lcf = {}
        if isinstance(lcf, dict) and lcf:
            cal_round_norm = bool(lcf.get("round_normalized", False))
            cal_min_ver = lcf.get("min_bot_version")
            deltas = lcf.get("item_score_deltas") or {}
            cal_deltas_cnt = len(deltas) if isinstance(deltas, dict) else 0

    policy_issues: list[str] = []
    for pol in (RONAN_POLICY, ENOCH_POLICY, DEFAULT_POLICY):
        policy_issues.extend(validate_hero_policy(pol))

    blocking: list[str] = []
    advisory: list[str] = []
    if synthetic_leaks:
        blocking.append(f"Synthetic starter recipes leaked into full catalog: {synthetic_leaks}")
    if ocr_junk_ids:
        blocking.append(f"OCR-junk IDs present in full catalog: {ocr_junk_ids[:10]}")
    if clobbered_wiki_shapes:
        blocking.append(
            f"{len(clobbered_wiki_shapes)} verified wiki shapes clobbered by overrides: "
            f"{clobbered_wiki_shapes[:10]}"
        )
    if tc_corrupt:
        blocking.append(f"tooltip_cache.json has {len(tc_corrupt)} corrupt/mismatched entries")
    if not cal_round_norm and cal_deltas_cnt > 0:
        blocking.append(
            f"live_calibration_feedback.json has {cal_deltas_cnt} un-normalized (Simpson's paradox) deltas"
        )
    if policy_issues:
        blocking.append(f"Hero policy contradictions: {policy_issues[:5]}")
    if missing_star_mentions:
        blocking.append(f"Items mentioning star/adjacent with 0 stars: {missing_star_mentions[:10]}")

    missing_total = len(cat.items) - verified_shapes
    if missing_total > 0:
        advisory.append(
            f"{missing_total} catalog items still need in-game shape scraping "
            f"({dict(missing_by_hero.most_common())}); run `python scripts/scrape_ingame_catalog.py` "
            "once live `bbb.exe` is idle."
        )

    return ArchitectureAuditReport(
        generated_at=datetime.now(UTC).isoformat(),
        bot_version=__version__,
        total_items=len(cat.items),
        total_2ing_recipes=len(cat.recipes),
        total_multi_recipes=len(cat.multi_recipes),
        synthetic_seed_leaks=synthetic_leaks,
        ocr_junk_catalog_ids=ocr_junk_ids,
        verified_shape_count=verified_shapes,
        missing_shape_count=missing_total,
        missing_shapes_by_hero=dict(missing_by_hero.most_common()),
        clobbered_wiki_shapes=clobbered_wiki_shapes,
        missing_star_mentions=missing_star_mentions,
        tooltip_cache_total=tc_total,
        tooltip_cache_corrupt_count=len(tc_corrupt),
        tooltip_cache_corrupt_samples=tc_corrupt[:15],
        calibration_round_normalized=cal_round_norm,
        calibration_min_bot_version=cal_min_ver,
        calibration_deltas_count=cal_deltas_cnt,
        policy_contradictions=policy_issues,
        blocking_issues=blocking,
        advisory_items=advisory,
    )


def save_architecture_audit(
    report: ArchitectureAuditReport,
    audits_dir: Path | None = None,
) -> tuple[Path, Path]:
    """Persist audit report as timestamped JSON + `latest_architecture_audit.md`."""
    out_dir = audits_dir or (REPO_ROOT / "runs" / "audits")
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
    json_path = out_dir / f"architecture_audit_{stamp}.json"
    md_path = out_dir / "latest_architecture_audit.md"
    json_path.write_text(json.dumps(report.to_dict(), indent=2) + "\n", encoding="utf-8")
    md_path.write_text(report.to_markdown(), encoding="utf-8")
    return json_path, md_path
