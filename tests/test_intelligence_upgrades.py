"""Unit tests covering Intelligence Upgrades 1-5 (knowledge wiring, board vision, synergy, tools, telemetry)."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from backpack_brawl_bot.automation.actions import (
    BackpackShopTurnAction,
    _safe_live_cpsat_slice,
    is_crafting_hammer_ready,
)
from backpack_brawl_bot.automation.board_geometry import (
    _banish_drop_xy,
    _drag_offset_y,
    _item_row_span,
)
from backpack_brawl_bot.automation.controller import DryRunController
from backpack_brawl_bot.models import (
    Coord,
    MoveOp,
    ShopOffer,
    load_full_catalog,
)
from backpack_brawl_bot.models.guide_rules import (
    is_season_2_present,
    load_optimized_strategy,
    lookup_absorb_effect,
    lookup_item_buffs_debuffs,
)
from backpack_brawl_bot.sim.engine import StrategyConfig, VirtualMatchEngine
from backpack_brawl_bot.sim.telemetry import calibrate_from_live_runs
from backpack_brawl_bot.solver.ronan_strategy import score_ronan_offer
from backpack_brawl_bot.solver.synergy import (
    detect_build_arc,
    evaluate_stamina_curve,
    score_arc_and_wiki_synergy,
    score_craft_path,
)
from backpack_brawl_bot.vision import BoardRecognizer, TemplateLibrary, load_calibration
from backpack_brawl_bot.vision.board_matcher import BoardItemRecognizer
from backpack_brawl_bot.vision.ocr import OcrBox
from backpack_brawl_bot.vision.shop_matcher import ShopMatcher
from backpack_brawl_bot.vision.tooltip import ItemTooltip


def test_improvement_1_wiki_knowledge_and_optimized_strategy_loaders(tmp_path: Path) -> None:
    """Wiki Buffs/Debuffs, Absorb Effects, Season 2, optimized_strategies, and filtered ShopMatcher work."""
    buffs, _debuffs = lookup_item_buffs_debuffs("whetstone")
    assert "empower" in buffs

    apple_eff = lookup_absorb_effect("Apple")
    assert apple_eff is not None
    assert apple_eff["stamina_gain"] == 0.5

    assert is_season_2_present("Axe-shaped Present") is True
    assert is_season_2_present("Wooden Sword") is False

    opt = load_optimized_strategy("ronan", "silver")
    assert opt is not None
    assert opt["target_bag_cells"] >= 30

    # Catalog-filtered ShopMatcher ignores non-allowed PNGs.
    img = np.full((64, 64, 4), 180, dtype=np.uint8)
    cv2.imwrite(str(tmp_path / "wooden_sword.png"), img)
    cv2.imwrite(str(tmp_path / "not_an_item.png"), img)
    sm = ShopMatcher(template_dir=tmp_path, allowed_ids={"wooden_sword"})
    assert sm.template_count == 1


def test_improvement_2_board_matcher_self_learning_and_safe_cpsat_slice(tmp_path: Path) -> None:
    """BoardItemRecognizer learns a live crop and matches it back; CP-SAT slice never strands items."""
    cat = load_full_catalog()
    cal = load_calibration()
    bm = BoardItemRecognizer(
        catalog=cat,
        template_dirs=(),
        live_save_dir=tmp_path,
        confidence_threshold=0.60,
    )
    assert bm.sprite_count == 0

    # Render a distinct multi-color 1x2 item ("wooden_sword") onto board cells (2,4)-(3,4).
    frame = np.full((2400, 1080, 3), 24, dtype=np.uint8)
    x1, y1, _, _ = cal.cell_rect(2, 4)
    x2, y2, cw, ch = cal.cell_rect(3, 4)
    cv2.rectangle(frame, (x1 + 12, y1 + 12), (x2 + cw - 12, y2 + ch - 12), (40, 190, 230), -1)
    cv2.circle(frame, (x1 + cw // 2, y1 + ch // 2), 24, (220, 60, 40), -1)
    cv2.line(frame, (x1 + 20, y1 + 20), (x2 + cw - 20, y2 + ch - 20), (40, 240, 80), 6)

    cells = {Coord(row=2, col=4), Coord(row=3, col=4)}
    learned = bm.learn_from_board_crop("wooden_sword", frame, cells, cal, rotation=0, persist=True)
    assert learned is True
    assert (tmp_path / "wooden_sword.png").is_file()

    mask = [[False] * 9 for _ in range(6)]
    for c in cells:
        mask[c.row][c.col] = True
    hits = bm.recognize_board_items(frame, cal, mask, cells, allowed_ids={"wooden_sword"})
    assert len(hits) == 1
    assert hits[0].item_id == "wooden_sword"
    assert hits[0].origin == Coord(row=2, col=4)
    assert hits[0].rotation == 0

    # Safe live CP-SAT slice keeps paired storage swaps and drops unpaired move_to_storage.
    paired_plan = [
        MoveOp(kind="move_to_storage", item_id="a", src_cell=Coord(row=2, col=4), slot_index=0),
        MoveOp(
            kind="move_on_board",
            item_id="b",
            src_cell=Coord(row=2, col=5),
            dst_cell=Coord(row=2, col=4),
        ),
        MoveOp(kind="move_from_storage", item_id="a", dst_cell=Coord(row=2, col=5), slot_index=0),
        MoveOp(
            kind="move_to_storage", item_id="stranded", src_cell=Coord(row=1, col=1), slot_index=0
        ),
    ]
    sliced = _safe_live_cpsat_slice(paired_plan, max_ops=4)
    assert [op.kind for op in sliced] == [
        "move_to_storage",
        "move_on_board",
        "move_from_storage",
    ]

    # Live physics-tray mode disables storage swaps entirely to prevent stranding carry gear.
    live_direct_only = _safe_live_cpsat_slice(
        paired_plan, max_ops=4, allow_storage_swaps=False
    )
    assert [op.kind for op in live_direct_only] == ["move_on_board"]


def test_improvement_3_build_arc_stamina_curve_and_391_recipe_craft_path() -> None:
    """Build-arc detection, dynamic stamina curve, and 1-step/2-step craft paths score cleanly."""
    cat = load_full_catalog()
    arc = detect_build_arc(
        ["wooden_buckler", "cactus", "spiked_shield", "armor_kit"],
        catalog=cat,
        round_num=5,
    )
    assert arc.arc == "thorns_fortress"

    # Season 2 present is penalized; stamina supply boosted when board demand is high.
    pres_delta, _ = score_arc_and_wiki_synergy("axe_shaped_present", "Axe-shaped Present", arc)
    assert pres_delta < 0

    heavy_arc = detect_build_arc(
        ["wooden_sword", "fanged_axe", "tournament_lance", "jagged_blade"],
        catalog=cat,
        hero_stamina_regen=1.05,
        round_num=7,
    )
    stam_pen, _ = evaluate_stamina_curve(
        offer_stamina_cost=1.5,
        offer_cooldown=1.8,
        offer_label="Heavy Axe",
        arc_summary=heavy_arc,
        max_stamina_ratio=1.20,
        overdraft_penalty=8.0,
        weapons_count=3,
    )
    assert stam_pen < 0

    cpath = score_craft_path("whetstone", {"iron_sword"}, cat, hero="ronan")
    assert cpath.score_delta >= 14.0
    assert "iron_sword" in cpath.partner_ids

    # Full context score_ronan_offer boosts whetstone when iron_sword is on board (Fine Sword craft).
    whet_tip = ItemTooltip(
        name="Whetstone",
        category="accessory",
        rarity="common",
        is_bag=False,
        stamina_cost=0.0,
        has_craft=False,
    )
    sc_no_ctx, _ = score_ronan_offer(
        whet_tip, "whetstone", cost=3, on_sale=False, round_num=5,
        unlocked_cells=28, weapons_count=2, empty_cells=6,
    )
    sc_with_ctx, rsn = score_ronan_offer(
        whet_tip, "whetstone", cost=3, on_sale=False, round_num=5,
        unlocked_cells=28, weapons_count=2, empty_cells=6,
        board_item_ids=["iron_sword", "wooden_buckler", "cactus"],
        catalog=cat,
    )
    assert sc_with_ctx > sc_no_ctx + 10.0
    assert "craft_1step" in rsn


def test_improvement_4_hammer_banish_lock_and_4way_rotation() -> None:
    """Crafting Hammer detection, Banish, Lock/Reserve, and 4-way rotation placement all work."""
    cat = load_full_catalog()
    cal = load_calibration()

    # Hammer lit vs grey unlit detection
    grey_frame = np.full((2400, 1080, 3), 85, dtype=np.uint8)
    assert is_crafting_hammer_ready(grey_frame, cal) is False

    lit_frame = grey_frame.copy()
    roi = cal.buttons["crafting_hammer"]
    # Warm gold-orange in BGR (B=20, G=165, R=245 -> HSV hue ~19, high sat/val)
    lit_frame[roi.y : roi.y + roi.height, roi.x : roi.x + roi.width] = (20, 165, 245)
    assert is_crafting_hammer_ready(lit_frame, cal) is True

    class _LockOcr:
        def detect_boxes(
            self, image: np.ndarray, offset_xy: tuple[int, int] = (0, 0)
        ) -> list[OcrBox]:
            del image, offset_xy
            return [OcrBox(text="Reserve", score=0.98, x=400, y=900, w=140, h=60)]

        def __call__(self, crop: np.ndarray) -> str:
            del crop
            return ""

    ctrl = DryRunController(frames=[lit_frame])
    rec = BoardRecognizer(cal=cal, templates=TemplateLibrary(), catalog=cat, ocr_fn=_LockOcr())
    action = BackpackShopTurnAction(
        recognizer=rec, catalog=cat, calibration=cal, controller=ctrl, settle_delay_s=0.0
    )

    # 1. Banish junk
    ops: list[dict[str, object]] = []
    junk_offer = ShopOffer(slot_index=0, item_id="brown_rat", cost=3, drag_xy=(220, 480))
    ok_b, cost_b = action._try_banish_junk(junk_offer, cal, gold=10, executed_ops=ops)
    assert ok_b is True and cost_b == 1
    assert any(o["kind"] == "banish" for o in ops)

    # 2. Lock / Reserve high-value unaffordable item
    hi_offer = ShopOffer(slot_index=1, item_id="knight_s_aegis", cost=9, drag_xy=(720, 480))
    ok_l = action._try_lock_offer(hi_offer, "Knight's Aegis", cal, ops)
    assert ok_l is True
    assert any(o["kind"] == "lock_offer" for o in ops)

    # 3. Crafting Hammer tap
    ok_h, cost_h = action._try_use_crafting_hammer(
        lit_frame, cal, gold=8, round_num=7, lives=3, has_planned_craft=True, executed_ops=ops
    )
    assert ok_h is True and cost_h == 5
    assert any(o["kind"] == "crafting_hammer" for o in ops)

    # 4. 4-way rotation finds horizontal 90deg fit for vertical 1x2 wooden_sword on horizontal 1x2 empty cells
    mask = [[False] * 9 for _ in range(6)]
    mask[2][4] = True
    mask[2][5] = True
    empty = [Coord(row=2, col=4), Coord(row=2, col=5)]
    sword_def = cat.get_item("wooden_sword")
    targets = action._find_fitting_targets_for_item(cal, mask, empty, sword_def)
    assert len(targets) >= 1
    assert targets[0][1] in (90, 270)


def test_improvement_5_live_telemetry_calibration_and_sim_noise(tmp_path: Path) -> None:
    """calibrate_from_live_runs computes bounce rate + item deltas; sim accepts live_placement_failure_rate."""
    log_file = tmp_path / "run_20261201_000001_000001.jsonl"
    records = [
        {"event": "live_start", "hero": "ronan"},
        {"screen": "SHOP", "occupied_cells": 10, "unlocked_cells": 22, "buys": 1, "gold": 1, "bought_names": ["Fanged Axe"]},
        {"screen": "UNKNOWN", "ocr_texts": ["Victory!"]},
        {"screen": "SHOP", "occupied_cells": 6, "unlocked_cells": 22, "buys": 1, "gold": 1, "bought_names": ["Fanged Axe"]},
        {"screen": "UNKNOWN", "ocr_texts": ["Victory!"]},
        {"screen": "SHOP", "occupied_cells": 12, "unlocked_cells": 26, "buys": 1, "gold": 1, "bought_names": ["Fanged Axe"]},
        {"screen": "UNKNOWN", "ocr_texts": ["Victory!"]},
        {"screen": "SHOP", "occupied_cells": 14, "unlocked_cells": 26, "buys": 1, "gold": 1, "bought_names": ["Fanged Axe"]},
        {"screen": "UNKNOWN", "ocr_texts": ["Victory!"]},
        {"event": "match_summary", "outcome": "WIN"},
        {"screen": "SHOP", "occupied_cells": 8, "unlocked_cells": 22, "buys": 0, "gold": 10, "bought_names": ["Broom"]},
        {"screen": "UNKNOWN", "ocr_texts": ["Defeat!"]},
        {"screen": "SHOP", "occupied_cells": 8, "unlocked_cells": 22, "buys": 1, "gold": 2, "bought_names": ["Broom"]},
        {"screen": "UNKNOWN", "ocr_texts": ["Defeat!"]},
        {"screen": "SHOP", "occupied_cells": 8, "unlocked_cells": 22, "buys": 1, "gold": 2, "bought_names": ["Broom"]},
        {"screen": "UNKNOWN", "ocr_texts": ["Defeat!"]},
        {"screen": "SHOP", "occupied_cells": 8, "unlocked_cells": 22, "buys": 1, "gold": 2, "bought_names": ["Broom"]},
        {"screen": "UNKNOWN", "ocr_texts": ["Defeat!"]},
    ]
    log_file.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")

    out_json = tmp_path / "live_calibration_feedback.json"
    fb = calibrate_from_live_runs(
        runs_dir=tmp_path,
        output_path=out_json,
        hero="ronan",
        min_item_samples=4,
        include_active=True,
    )
    assert out_json.is_file()
    assert fb["battles_observed"] == 8
    assert fb["live_round_win_rate"] == 0.5
    assert fb["live_placement_failure_rate"] > 0.0
    assert fb["item_score_deltas"]["fanged_axe"] > 0.0
    assert fb["item_score_deltas"]["broom"] < 0.0

    # VirtualMatchEngine runs cleanly with calibrated live_placement_failure_rate.
    eng = VirtualMatchEngine()
    cfg = StrategyConfig(name="noisy_check", use_cpsat=False, live_placement_failure_rate=0.15)
    rep = eng.run_batch(hero="ronan", n_matches=3, rank="silver", base_seed=7, strategy=cfg)
    assert rep.n_matches == 3
    assert 0.0 <= rep.avg_trophies <= 15.0


def test_strategic_rarity_pool_banishing_skips_commons_and_prioritizes_high_rarity() -> None:
    """Strategic banishing saves stones for Mythic > Legendary > Epic > Rare and scales max cost by tier."""
    from backpack_brawl_bot.automation.shop_ops import (
        banish_max_cost_for_rarity,
        banish_rarity_rank,
    )

    assert banish_rarity_rank("mythic") > banish_rarity_rank("legendary")
    assert banish_rarity_rank("legendary") > banish_rarity_rank("epic")
    assert banish_rarity_rank("epic") > banish_rarity_rank("rare")
    assert banish_rarity_rank("common") == 0
    assert banish_max_cost_for_rarity("common") == 0
    assert banish_max_cost_for_rarity("rare") == 2
    assert banish_max_cost_for_rarity("epic") == 3
    assert banish_max_cost_for_rarity("legendary") == 5
    assert banish_max_cost_for_rarity("mythic") == 5

    cat = load_full_catalog()
    cal = load_calibration()
    ctrl = DryRunController(frames=[np.zeros((2400, 1080, 3), dtype=np.uint8)])
    rec = BoardRecognizer(cal=cal, templates=TemplateLibrary(), catalog=cat)
    action = BackpackShopTurnAction(
        recognizer=rec, catalog=cat, calibration=cal, controller=ctrl, settle_delay_s=0.0
    )

    ops: list[dict[str, object]] = []
    common_offer = ShopOffer(slot_index=0, item_id="rock", cost=2, drag_xy=(220, 480))
    rare_offer = ShopOffer(slot_index=1, item_id="fly_agaric", cost=6, drag_xy=(380, 480))
    epic_offer = ShopOffer(slot_index=2, item_id="death_essence", cost=9, drag_xy=(540, 480))
    mythic_offer = ShopOffer(slot_index=3, item_id="mars_flytrap", cost=15, drag_xy=(700, 480))

    # 1. Common is skipped when rarity is supplied (preserves 1g stone for Rare+ pools).
    ok, cost = action._try_banish_junk(
        common_offer, cal, gold=20, executed_ops=ops, rarity="common", item_name="Rock"
    )
    assert ok is False and cost == 0 and action._banish_uses == 0

    # 2. Unaffordable 15g Mythic while holding 8g CAN be banished for 1g (8 >= 1 + 3).
    ok, cost = action._try_banish_junk(
        mythic_offer, cal, gold=8, executed_ops=ops, rarity="mythic", item_name="Mars Flytrap"
    )
    assert ok is True and cost == 1
    assert ops[-1]["rarity"] == "mythic"
    assert ops[-1]["name"] == "Mars Flytrap"

    # 3. 2nd banish (2g) works on Rare; 3rd banish (3g) skips Rare (>2g) but accepts Epic (<=3g).
    ok, cost = action._try_banish_junk(
        rare_offer, cal, gold=25, executed_ops=ops, rarity="rare", item_name="Fly Agaric"
    )
    assert ok is True and cost == 2
    ok, cost = action._try_banish_junk(
        rare_offer, cal, gold=25, executed_ops=ops, rarity="rare", item_name="Fly Agaric"
    )
    assert ok is False and cost == 0
    ok, cost = action._try_banish_junk(
        epic_offer, cal, gold=25, executed_ops=ops, rarity="epic", item_name="Death Essence"
    )
    assert ok is True and cost == 3

    # 4. 4th banish (4g) skips Epic (>3g) but accepts Legendary/Mythic (<=5g).
    ok, cost = action._try_banish_junk(
        epic_offer, cal, gold=25, executed_ops=ops, rarity="epic", item_name="Death Essence"
    )
    assert ok is False and cost == 0
    ok, cost = action._try_banish_junk(
        mythic_offer, cal, gold=25, executed_ops=ops, rarity="mythic", item_name="Mars Flytrap"
    )
    assert ok is True and cost == 4


def test_banish_drag_applies_drag_offset_by_item_row_span() -> None:
    """Banishing drags compensate for in-game 'Enable drag offset' using item row span."""
    cat = load_full_catalog()
    cal = load_calibration()
    fh = cal.resolution.height
    ctrl = DryRunController(frames=[np.zeros((fh, cal.resolution.width, 3), dtype=np.uint8)])
    rec = BoardRecognizer(cal=cal, templates=TemplateLibrary(), catalog=cat)
    action = BackpackShopTurnAction(
        recognizer=rec, catalog=cat, calibration=cal, controller=ctrl, settle_delay_s=0.0
    )

    one_row_id = next(iid for iid, idef in cat.items.items() if _item_row_span(idef, 0) == 1)
    # Must differ from the 2-row unknown fallback so tooltip-name lookup is provably exercised.
    three_row_id = next(iid for iid, idef in cat.items.items() if _item_row_span(idef, 0) == 3)
    three_row_name = cat.items[three_row_id].name

    ops: list[dict[str, object]] = []
    ok1, _ = action._try_banish_junk(
        ShopOffer(slot_index=0, item_id=one_row_id, cost=4, drag_xy=(300, 700)),
        cal,
        gold=30,
        executed_ops=ops,
        rarity="rare",
        item_name=cat.items[one_row_id].name,
    )
    assert ok1 is True

    ok2, _ = action._try_banish_junk(
        ShopOffer(slot_index=1, item_id="unknown", cost=4, drag_xy=(540, 700)),
        cal,
        gold=30,
        executed_ops=ops,
        rarity="epic",
        item_name=three_row_name,
    )
    assert ok2 is True

    ok3, _ = action._try_banish_junk(
        ShopOffer(slot_index=2, item_id="not_in_catalog_xyz", cost=9, drag_xy=(700, 700)),
        cal,
        gold=30,
        executed_ops=ops,
        rarity="legendary",
        item_name="Mystery Relic",
    )
    assert ok3 is True

    drags = [g for g in ctrl.gesture_log if g["op"] == "drag"]
    assert len(drags) == 3
    assert (drags[0]["x2"], drags[0]["y2"]) == _banish_drop_xy(cal, 1)
    assert (drags[1]["x2"], drags[1]["y2"]) == _banish_drop_xy(cal, 3)
    assert (drags[2]["x2"], drags[2]["y2"]) == _banish_drop_xy(cal, 2)
    # Guard against regression back to un-offset 0.66*H vortex center.
    assert drags[1]["y2"] > drags[2]["y2"] > drags[0]["y2"] > int(fh * 0.66)
    assert drags[2]["y2"] == int(fh * 0.66) + _drag_offset_y(cal, 2)


def test_pm041_ronan_stamina_starvation_rejects_extra_heavy_epic_weapon() -> None:
    """PM-041: Under active stamina_starvation, Ronan with carry weapons rejects heavy epic weapons."""
    from backpack_brawl_bot.models import load_catalog
    from backpack_brawl_bot.solver.hero_strategy import score_hero_offer
    from backpack_brawl_bot.vision.tooltip import ItemTooltip

    cat = load_catalog()
    axe_tip = ItemTooltip(
        name="Woodsman's Axe",
        rarity="epic",
        category="weapon",
        stamina_cost=1.6,
        is_bag=False,
        has_craft=False,
    )
    score, reason = score_hero_offer(
        "ronan",
        axe_tip,
        "woodsman_s_axe",
        cost=8,
        on_sale=False,
        round_num=13,
        unlocked_cells=46,
        weapons_count=3,
        empty_cells=3,
        board_item_ids=["bloodletter", "soulstealer", "hooked_blade", "banana"],
        catalog=cat,
        max_stamina_ratio=0.95,
        stamina_overdraft_penalty=24.0,
        gold=18,
    )
    assert score < 0.0, f"Expected negative score under stamina starvation, got {score} ({reason})"


def test_pm043_ronan_common_fanged_axe_does_not_suppress_endgame_carry_upgrade() -> None:
    """PM-043: Holding common Fanged Axe at R8+ must NOT count as endgame carry or block Bloodletter."""
    from backpack_brawl_bot.models import load_catalog
    from backpack_brawl_bot.solver.hero_strategy import score_hero_offer
    from backpack_brawl_bot.vision.tooltip import ItemTooltip

    cat = load_catalog()
    bl_tip = ItemTooltip(
        name="Bloodletter",
        rarity="legendary",
        category="weapon",
        stamina_cost=1.0,
        is_bag=False,
        has_craft=False,
    )
    score, reason = score_hero_offer(
        "ronan",
        bl_tip,
        "bloodletter",
        cost=10,
        on_sale=False,
        round_num=9,
        unlocked_cells=40,
        weapons_count=2,
        empty_cells=4,
        board_item_ids=["fanged_axe", "fanged_axe", "banana", "spiked_shield"],
        catalog=cat,
        gold=18,
    )
    assert "upgrade_to_carry_weapon" in reason or "upgrade_endgame_carry" in reason
    assert score >= 40.0, f"Expected strong upgrade score for Bloodletter over Fanged Axe, got {score} ({reason})"
