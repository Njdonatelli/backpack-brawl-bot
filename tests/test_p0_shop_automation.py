"""Regression tests for Phase 1-3 shop automation hardening.

Covers:
1. `upgrade_swap.py`: fail-closed visual verification, unconditional last-weapon protection
   (except verified R14+ 0-weapon endgame engines for epic+ offers), and hero policy
   `is_protected_board` / `is_tier_s` protection.
2. `actions.py`: `data/optimized_strategies.json` live quarantine by default (explicit opt-in via
   `BBB_USE_OPTIMIZED_STRATEGIES=1`).
3. `shop_ops.py`: Dorf raw-mineral purge dead-code fix (raw ores/coal/rock purgeable when crowded
   or mid/late-game while forged/smelted gear and gems stay protected).
4. `actions.py`: safe CP-SAT repacking for `2 < len(unknown_occ) <= 4` strictly when all moved
   items are DINOv2-confirmed and all src/dst cells are unlocked and disjoint from `unknown_occ`.
5. `bag_ops.py`: safe visually verified 1-item in-place star rotation on live runs (<= 2/turn,
   DINOv2-confirmed, unlocked, disjoint from `unknown_occ`, `>= +2` star gain, post-gesture check).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pytest

from backpack_brawl_bot.automation import bag_ops as bag_ops_mod
from backpack_brawl_bot.automation import shop_ops as shop_ops_mod
from backpack_brawl_bot.automation.actions import (
    BackpackShopTurnAction,
    _cpsat_moves_safe_with_unknown_occ,
    _load_live_optimized_strategy,
)
from backpack_brawl_bot.automation.bag_ops import (
    BagOpsMixin,
    _select_safe_live_in_place_star_rotations,
)
from backpack_brawl_bot.automation.controller import DryRunController
from backpack_brawl_bot.automation.shop_ops import ShopOpsMixin
from backpack_brawl_bot.automation.upgrade_swap import (
    _is_victim_visually_confirmed,
    _protected_instances,
)
from backpack_brawl_bot.models import (
    Coord,
    GameState,
    GridState,
    MoveOp,
    PlacedItem,
    PlacementSolution,
    ScreenState,
    load_full_catalog,
)
from backpack_brawl_bot.models.catalog import Catalog
from backpack_brawl_bot.solver.hero_policy import get_hero_policy
from backpack_brawl_bot.state import PersistentBoardTracker, TrackedItem
from backpack_brawl_bot.vision import BoardRecognizer, load_calibration


@pytest.fixture(scope="module")
def catalog() -> Catalog:
    return load_full_catalog()


# ---------------------------------------------------------------------------
# 1. upgrade_swap.py: last weapon, hero policy cores, fail-closed visual sync
# ---------------------------------------------------------------------------


def test_last_weapon_protected_unless_verified_r14_endgame_engine_and_high_tier_offer(
    catalog: Catalog,
) -> None:
    """Last weapon stays protected at R12/R13, on common boards, and against common/rare offers."""
    common_board = [
        TrackedItem(instance_id="w1", item_id="wooden_sword", origin=Coord(row=0, col=0), acquired_round=1, source="starter"),
        *[
            TrackedItem(instance_id=f"p{i}", item_id="potato", origin=Coord(row=1 + i // 4, col=i % 4), acquired_round=3, source="shop")
            for i in range(8)
        ],
    ]
    # R12 & R13 with 8 common potatoes must NOT unlock the last weapon.
    assert "w1" in _protected_instances(common_board, catalog, round_num=12)
    assert "w1" in _protected_instances(common_board, catalog, round_num=13)
    # Even at R14, common potatoes are NOT a verified 0-weapon endgame engine.
    assert "w1" in _protected_instances(common_board, catalog, round_num=14, offer_id="cursed_clover")

    # Build a verified 0-weapon endgame engine: 4 high-tier (epic+) non-weapon items.
    high_tier_non_weapons = [
        iid
        for iid, idef in catalog.items.items()
        if not idef.is_bag
        and "weapon" not in idef.tags
        and idef.rarity.lower() in {"epic", "legendary", "mythic"}
    ][:4]
    assert len(high_tier_non_weapons) == 4
    epic_offer = high_tier_non_weapons[0]
    engine_board = [
        TrackedItem(instance_id="w1", item_id="wooden_sword", origin=Coord(row=0, col=0), acquired_round=1, source="starter"),
        *[
            TrackedItem(instance_id=f"e{i}", item_id=iid, origin=Coord(row=1, col=i), acquired_round=6, source="shop")
            for i, iid in enumerate(high_tier_non_weapons)
        ],
    ]
    # Before R14: still protected.
    assert "w1" in _protected_instances(engine_board, catalog, round_num=13, offer_id=epic_offer)
    # At R14+ against a low-value common/rare offer: still protected!
    assert "w1" in _protected_instances(engine_board, catalog, round_num=14, offer_id="carp")
    assert "w1" in _protected_instances(engine_board, catalog, round_num=14, offer_id="apple")
    # At R14+ with >=4 high-tier non-weapon engine items and an epic+ offer: unlocked.
    assert "w1" not in _protected_instances(engine_board, catalog, round_num=14, offer_id=epic_offer)


def test_hero_policy_protected_and_tier_s_cores_never_swap_sold(catalog: Catalog) -> None:
    """Core hero engines (Bag of Flour, Chef's Hat, Starbloom, Cursed Clover, Soulharvester) are protected."""
    pepper_placed = [
        TrackedItem(instance_id="flour", item_id="bag_of_flour", origin=Coord(row=0, col=0), acquired_round=1, source="shop"),
        TrackedItem(instance_id="hat", item_id="chef_s_hat", origin=Coord(row=0, col=1), acquired_round=2, source="shop"),
        TrackedItem(instance_id="clover", item_id="cursed_clover", origin=Coord(row=0, col=3), acquired_round=3, source="shop"),
        TrackedItem(instance_id="w1", item_id="wooden_sword", origin=Coord(row=1, col=0), acquired_round=1, source="shop"),
        TrackedItem(instance_id="rat", item_id="brown_rat", origin=Coord(row=1, col=2), acquired_round=1, source="shop"),
    ]
    prot_pepper = _protected_instances(pepper_placed, catalog, round_num=6, hero="pepper")
    assert {"flour", "hat", "clover"} <= prot_pepper
    assert "rat" not in prot_pepper

    chana_placed = [
        TrackedItem(instance_id="sb", item_id="starbloom", origin=Coord(row=0, col=0), acquired_round=1, source="shop"),
        TrackedItem(instance_id="w1", item_id="wooden_sword", origin=Coord(row=1, col=0), acquired_round=1, source="shop"),
        TrackedItem(instance_id="rat", item_id="brown_rat", origin=Coord(row=1, col=2), acquired_round=1, source="shop"),
    ]
    prot_chana = _protected_instances(chana_placed, catalog, round_num=6, hero="chana")
    assert "sb" in prot_chana
    assert "rat" not in prot_chana

    enoch_placed = [
        TrackedItem(instance_id="sh", item_id="soulharvester", origin=Coord(row=0, col=0), acquired_round=5, source="shop"),
        TrackedItem(instance_id="w2", item_id="wooden_sword", origin=Coord(row=2, col=0), acquired_round=1, source="shop"),
    ]
    prot_enoch = _protected_instances(enoch_placed, catalog, round_num=8, hero="enoch")
    assert "sh" in prot_enoch


def test_visual_confirmation_fails_closed_when_sync_missing_or_mismatched(catalog: Catalog) -> None:
    """`_is_victim_visually_confirmed` rejects absent visual sync, mismatched origins, and overlaps."""
    victim = TrackedItem(
        instance_id="succ#1",
        item_id="succulent",
        origin=Coord(row=2, col=4),
        acquired_round=3,
        source="shop",
    )
    cells = victim.occupied_cells(catalog)
    state = GameState(
        screen=ScreenState.SHOP,
        grid=GridState(
            rows=6,
            cols=9,
            unlocked_mask=[[True] * 9 for _ in range(6)],
            placed_items=[victim.to_placed_item()],
        ),
    )

    class _Owner:
        pass

    # No visual sync at all -> fail closed.
    owner_empty = _Owner()
    assert not _is_victim_visually_confirmed(
        owner_empty, victim=victim, victim_cells=cells, current_state=state, catalog=catalog, round_num=8
    )

    # Visual sync confirms a different item at (2,4) -> fail closed.
    owner_mismatch = _Owner()
    owner_mismatch._last_visual_placed = [  # type: ignore[attr-defined]
        PlacedItem(instance_id="dino_0", item_id="soulharvester", origin=Coord(row=2, col=4), rotation=0)
    ]
    assert not _is_victim_visually_confirmed(
        owner_mismatch, victim=victim, victim_cells=cells, current_state=state, catalog=catalog, round_num=8
    )

    # Visual sync positively confirms Succulent at (2,4) -> confirmed!
    owner_ok = _Owner()
    owner_ok._last_visual_sync = {  # type: ignore[attr-defined]
        "board_placements": [{"item_id": "succulent", "origin": [2, 4], "rotation": 0}]
    }
    assert _is_victim_visually_confirmed(
        owner_ok, victim=victim, victim_cells=cells, current_state=state, catalog=catalog, round_num=8
    )


# ---------------------------------------------------------------------------
# 2. actions.py: optimized_strategies.json live quarantine
# ---------------------------------------------------------------------------


def test_optimized_strategies_quarantined_by_default_and_opt_in_via_env(
    catalog: Catalog, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Live actions ignore stale `optimized_strategies.json` unless `BBB_USE_OPTIMIZED_STRATEGIES=1`."""
    monkeypatch.delenv("BBB_USE_OPTIMIZED_STRATEGIES", raising=False)
    cal = load_calibration()
    act = BackpackShopTurnAction(
        recognizer=BoardRecognizer(cal, templates={}),
        catalog=catalog,
        calibration=cal,
        controller=DryRunController(),
        hero="ronan",
        rank="silver",
    )
    assert act._opt_strategy == {}
    act.set_hero("dorf")
    assert act._opt_strategy == {}
    assert _load_live_optimized_strategy("ronan", "silver") == {}

    monkeypatch.setenv("BBB_USE_OPTIMIZED_STRATEGIES", "1")
    opt = _load_live_optimized_strategy("ronan", "silver")
    assert isinstance(opt, dict) and bool(opt)
    act_opt = BackpackShopTurnAction(
        recognizer=BoardRecognizer(cal, templates={}),
        catalog=catalog,
        calibration=cal,
        controller=DryRunController(),
        hero="ronan",
        rank="silver",
    )
    assert bool(act_opt._opt_strategy)


# ---------------------------------------------------------------------------
# 3. shop_ops.py: Dorf raw mineral purge dead-code fix
# ---------------------------------------------------------------------------


@dataclass
class _FakeBox:
    text: str


class _FakeOcr:
    def __init__(self, lines_by_call: list[list[str]]) -> None:
        self._lines = list(lines_by_call)
        self._idx = 0

    def detect_boxes(self, _img: Any) -> list[_FakeBox]:
        if self._idx < len(self._lines):
            lines = self._lines[self._idx]
            self._idx += 1
            return [_FakeBox(text=t) for t in lines]
        return []


def _run_dorf_sell_carve(
    catalog: Catalog,
    monkeypatch: pytest.MonkeyPatch,
    *,
    placed: list[TrackedItem],
    tooltip_lines: list[str],
    round_num: int,
    empty_cells: list[Coord],
) -> tuple[bool, list[dict[str, Any]], list[tuple[int, int, int, int]]]:
    cal = load_calibration().scale_to(1600, 720)
    tracker = PersistentBoardTracker(hero="dorf", rows=6, cols=9, gold=10, round_num=round_num)
    tracker.unlocked_mask = [[True] * 9 for _ in range(6)]
    tracker.placed_items = list(placed)
    occ = {c for ti in placed for c in ti.occupied_cells(catalog)}

    class _Ctrl:
        def __init__(self) -> None:
            self.drags: list[tuple[int, int, int, int]] = []
            self.clicks: list[tuple[int, int]] = []

        def click(self, x: int, y: int) -> bool:
            self.clicks.append((x, y))
            return True

        def drag(self, x1: int, y1: int, x2: int, y2: int, duration_ms: int = 0) -> bool:
            del duration_ms
            self.drags.append((x1, y1, x2, y2))
            return True

        def screencap(self) -> np.ndarray:
            return np.zeros((1600, 720, 3), dtype=np.uint8)

    class _Rec:
        def __init__(self) -> None:
            self.ocr_fn = _FakeOcr([tooltip_lines])
            self._calls = 0

        def detect_occupied_cells(self, _f: object, _m: object) -> set[Coord]:
            self._calls += 1
            # Simulate 1 cell clearing after drag.
            return set(list(occ)[1:]) if len(occ) > 0 else set()

    class _Host(ShopOpsMixin):
        def __init__(self) -> None:
            self._tracker = tracker
            self._catalog = catalog
            self._hero = "dorf"
            self._hero_policy = get_hero_policy("dorf")
            self._settle_delay_s = 0.5
            self._controller = _Ctrl()
            self._recognizer = _Rec()
            self._screencap_s = 0.1
            self._last_visual_placed = [ti.to_placed_item() for ti in placed]
            self._last_visual_sync: dict[str, Any] = {
                "board_placements": [
                    {
                        "item_id": ti.item_id,
                        "origin": [ti.origin.row, ti.origin.col],
                        "rotation": int(ti.rotation),
                    }
                    for ti in placed
                ]
            }

        def _sleep(self, _s: float) -> None:
            return None

    frame = np.zeros((1600, 720, 3), dtype=np.uint8)
    monkeypatch.setattr(
        shop_ops_mod,
        "capture_tooltip_frame",
        lambda _ctrl, _base, **_kw: (frame, True),
    )

    host = _Host()
    ops: list[dict[str, Any]] = []
    sold, _f = host._sell_untracked_weak_board_cell(
        frame,
        cal,
        occ,
        round_num=round_num,
        offer_rarity="epic",
        offer_category="weapon",
        executed_ops=ops,
        reason_label="buy_upgrade",
        empty_cells=empty_cells,
        max_inspect=4,
    )
    if sold:
        assert len(host._last_visual_placed) == len(placed) - 1
        assert len(host._last_visual_sync["board_placements"]) == len(placed) - 1
    else:
        assert len(host._last_visual_placed) == len(placed)
        assert len(host._last_visual_sync["board_placements"]) == len(placed)
    return sold, ops, host._controller.drags


@pytest.mark.parametrize(
    ("item_id", "display_name", "rarity"),
    [
        ("iron_ore", "Iron Ore", "Common"),
        ("lumps_of_coal", "Lumps of Coal", "Common"),
        ("adamantite_ore", "Adamantite Ore", "Epic"),
        ("gold_ore", "Gold Ore", "Epic"),
        ("lava_rock", "Lava Rock", "Epic"),
        ("rock", "Rock", "Common"),
    ],
)
def test_dorf_raw_minerals_purgeable_when_crowded_or_mid_late_game(
    catalog: Catalog,
    monkeypatch: pytest.MonkeyPatch,
    item_id: str,
    display_name: str,
    rarity: str,
) -> None:
    """Dead-code fix: Dorf raw minerals (even if Tier-S/epic) purge when crowded/surplus."""
    placed = [
        TrackedItem(instance_id="m1", item_id=item_id, origin=Coord(row=0, col=0), acquired_round=2, display_name=display_name),
        TrackedItem(instance_id="m2", item_id=item_id, origin=Coord(row=0, col=2), acquired_round=3, display_name=display_name),
        TrackedItem(instance_id="m3", item_id="rock", origin=Coord(row=0, col=4), acquired_round=4, display_name="Rock"),
    ]
    sold, ops, drags = _run_dorf_sell_carve(
        catalog,
        monkeypatch,
        placed=placed,
        tooltip_lines=[display_name, rarity, "Mineral"],
        round_num=7,
        empty_cells=[],
    )
    assert sold, f"Expected Dorf surplus raw mineral {item_id} to be sold at R7 full board"
    assert len(drags) == 1
    assert any(op.get("kind") == "sell_visual_weak" for op in ops)


@pytest.mark.parametrize(
    ("item_id", "display_name", "rarity", "category"),
    [
        ("iron_bar", "Iron Bar", "Common", "Accessory"),
        ("adamantite_bar", "Adamantite Bar", "Epic", "Accessory"),
        ("gold_bar", "Gold Bar", "Legendary", "Accessory"),
        ("steel_pickaxe", "Steel Pickaxe", "Epic", "Melee Weapon"),
        ("iron_forge_hammer", "Iron Forge Hammer", "Rare", "Melee Weapon"),
        ("diamond", "Diamond", "Epic", "Gem"),
    ],
)
def test_dorf_forged_and_smelted_gear_stays_protected(
    catalog: Catalog,
    monkeypatch: pytest.MonkeyPatch,
    item_id: str,
    display_name: str,
    rarity: str,
    category: str,
) -> None:
    """Forged upgrades, smelted bars, pickaxes, hammers, and gems must NEVER be mineral-purged."""
    placed = [
        TrackedItem(instance_id="f1", item_id=item_id, origin=Coord(row=0, col=0), acquired_round=3, display_name=display_name),
        TrackedItem(instance_id="f2", item_id=item_id, origin=Coord(row=2, col=0), acquired_round=4, display_name=display_name),
    ]
    sold, _ops, drags = _run_dorf_sell_carve(
        catalog,
        monkeypatch,
        placed=placed,
        tooltip_lines=[display_name, rarity, category],
        round_num=10,
        empty_cells=[],
    )
    assert not sold, f"Forged/smelted Dorf gear {item_id} must stay protected"
    assert drags == []


# ---------------------------------------------------------------------------
# 4. actions.py: safe CP-SAT repacking for 2 < unknown_occ <= 4
# ---------------------------------------------------------------------------


def test_cpsat_unknown_occ_guard_allows_confirmed_disjoint_and_rejects_unsafe(
    catalog: Catalog,
) -> None:
    """`2 < unknown_occ <= 4` allows ONLY DINOv2-confirmed on-board moves disjoint from unknown_occ."""
    mask = [[True] * 9 for _ in range(6)]
    mask[0][8] = False  # locked cell
    unknown_occ = {Coord(row=5, col=0), Coord(row=5, col=1), Coord(row=5, col=2)}
    src = Coord(row=2, col=2)
    dst = Coord(row=2, col=3)
    move_ok = MoveOp(kind="move_on_board", item_id="whetstone", src_cell=src, dst_cell=dst, rotation_steps=1)
    vis = [PlacedItem(instance_id="dino_w_0", item_id="whetstone", origin=src, rotation=0)]
    src_rot_map = {("whetstone", src): 0}

    # All conditions met -> allowed.
    assert _cpsat_moves_safe_with_unknown_occ(
        [move_ok],
        src_rot_by_cell=src_rot_map,
        visual_placed=vis,
        unknown_occ=unknown_occ,
        catalog=catalog,
        unlocked_mask=mask,
    )

    # Unconfirmed item (not in visual_placed) -> fail closed.
    assert not _cpsat_moves_safe_with_unknown_occ(
        [move_ok],
        src_rot_by_cell=src_rot_map,
        visual_placed=[],
        unknown_occ=unknown_occ,
        catalog=catalog,
        unlocked_mask=mask,
    )

    # Destination overlaps unknown_occ -> fail closed.
    move_hits_unknown = MoveOp(
        kind="move_on_board", item_id="whetstone", src_cell=src, dst_cell=Coord(row=5, col=1), rotation_steps=0
    )
    assert not _cpsat_moves_safe_with_unknown_occ(
        [move_hits_unknown],
        src_rot_by_cell=src_rot_map,
        visual_placed=vis,
        unknown_occ=unknown_occ,
        catalog=catalog,
        unlocked_mask=mask,
    )

    # Destination hits locked cell -> fail closed.
    move_hits_locked = MoveOp(
        kind="move_on_board", item_id="whetstone", src_cell=src, dst_cell=Coord(row=0, col=8), rotation_steps=0
    )
    assert not _cpsat_moves_safe_with_unknown_occ(
        [move_hits_locked],
        src_rot_by_cell=src_rot_map,
        visual_placed=vis,
        unknown_occ=unknown_occ,
        catalog=catalog,
        unlocked_mask=mask,
    )

    # Storage move -> fail closed.
    move_storage = MoveOp(kind="move_from_storage", item_id="whetstone", slot_index=0, dst_cell=dst)
    assert not _cpsat_moves_safe_with_unknown_occ(
        [move_storage],
        src_rot_by_cell=src_rot_map,
        visual_placed=vis,
        unknown_occ=unknown_occ,
        catalog=catalog,
        unlocked_mask=mask,
    )


def test_execute_turn_applies_cpsat_with_3_unknown_occ_when_confirmed_and_disjoint(
    catalog: Catalog, monkeypatch: pytest.MonkeyPatch
) -> None:
    """End-to-end live turn applies CP-SAT at unknown_occ=3 when moved item is DINOv2-confirmed & disjoint."""
    cal = load_calibration()
    mask = [[True] * 9 for _ in range(6)]
    w_src = Coord(row=2, col=2)
    w_dst = Coord(row=2, col=3)
    unknown_cells = {Coord(row=5, col=0), Coord(row=5, col=1), Coord(row=5, col=2)}

    class _FakeSolver:
        def solve(self, grid: GridState, _cat: Catalog, **_kw: Any) -> PlacementSolution:
            new_p = [
                p.model_copy(update={"origin": w_dst}) if p.item_id == "whetstone" else p
                for p in grid.placed_items
            ]
            return PlacementSolution(
                status="OPTIMAL",
                placements=new_p,
                unplaced_instance_ids=[],
                objective_value=50.0,
                active_star_hits=4,
                craft_pairs=[],
                solve_ms=5.0,
            )

    class _FakeRec:
        def __init__(self) -> None:
            self.moved = False

        def classify_screen(self, _f: Any) -> tuple[ScreenState, float]:
            return ScreenState.SHOP, 1.0

        def parse_hud(self, _f: Any, **_kw: Any) -> dict[str, Any]:
            return {"round": 6, "gold": 0, "lives": 5, "trophies": 3}

        def parse_grid(self, _f: Any, **_kw: Any) -> GridState:
            return GridState(rows=6, cols=9, unlocked_mask=mask)

        def parse_shop(self, _f: Any) -> list[Any]:
            return []

        def detect_live_shop_offers(self, _f: Any) -> list[Any]:
            return []

        def detect_unlocked_mask(self, _f: Any) -> list[list[bool]]:
            return mask

        def detect_occupied_cells(self, _f: Any, _m: Any) -> set[Coord]:
            cur_w = w_dst if self.moved else w_src
            return {
                cur_w,
                Coord(row=0, col=3),
                Coord(row=1, col=3),
                Coord(row=3, col=3),
                Coord(row=4, col=3),
            } | unknown_cells

    class _FakeCtrl(DryRunController):
        def __init__(self, rec: _FakeRec) -> None:
            super().__init__()
            self._rec = rec
            self.moved_calls = 0

        def drag(self, x1: int, y1: int, x2: int, y2: int, duration_ms: int = 300) -> bool:
            self._rec.moved = True
            self.moved_calls += 1
            return super().drag(x1, y1, x2, y2, duration_ms=duration_ms)

        def screencap(self) -> np.ndarray:
            return np.zeros((1600, 720, 3), dtype=np.uint8)

    class _FakeDino:
        def __init__(self, vis_placed: list[PlacedItem]) -> None:
            self._vis_placed = vis_placed

        def recognize_board_and_storage(
            self, _f: Any, _cal: Any, _mask: Any, _obb: Any, **_kw: Any
        ) -> tuple[list[PlacedItem], list[str], dict[str, Any]]:
            return (
                list(self._vis_placed),
                [],
                {
                    "elapsed_ms": 1.0,
                    "provider": "TEST",
                    "board_count": len(self._vis_placed),
                    "storage_count": 0,
                    "scanned_storage": True,
                },
            )

    def _run_case(*, confirm_whetstone: bool) -> tuple[int, PersistentBoardTracker]:
        rec = _FakeRec()
        ctrl = _FakeCtrl(rec)
        tracker = PersistentBoardTracker(hero="ronan", rows=6, cols=9, gold=0, round_num=6)
        tracker.unlocked_mask = [list(r) for r in mask]
        tracker.placed_items = [
            TrackedItem(instance_id="whet#1", item_id="whetstone", origin=w_src, rotation=0),
            TrackedItem(instance_id="d1", item_id="dagger", origin=Coord(row=0, col=3), rotation=0),
            TrackedItem(instance_id="d2", item_id="dagger", origin=Coord(row=3, col=3), rotation=0),
        ]

        act = BackpackShopTurnAction(
            recognizer=rec,  # type: ignore[arg-type]
            catalog=catalog,
            calibration=cal,
            controller=ctrl,
            solver=_FakeSolver(),  # type: ignore[arg-type]
            settle_delay_s=0.1,
            hero="ronan",
            tracker=tracker,
        )
        vis_items = (
            [ti.to_placed_item() for ti in tracker.placed_items]
            if confirm_whetstone
            else [ti.to_placed_item() for ti in tracker.placed_items if ti.item_id != "whetstone"]
        )
        act._dinov2_matcher = _FakeDino(vis_items)  # type: ignore[assignment]
        act._obb_detector = object()  # type: ignore[assignment]
        monkeypatch.setattr("backpack_brawl_bot.automation.actions.time.sleep", lambda _s: None)
        monkeypatch.setattr("backpack_brawl_bot.automation.actions._find_storage_item_blobs", lambda _f, _c: [])
        monkeypatch.setattr(bag_ops_mod, "_find_storage_item_blobs", lambda _f, _c: [])
        monkeypatch.setattr(act, "_handle_preturn_relic_or_boon", lambda f, s, _c, w, _ops, _rec: (f, s, w))
        monkeypatch.setattr(act, "_dismiss_dimmed_modal_if_open", lambda f, _ops: f)
        monkeypatch.setattr(act, "_close_storage_drawer_if_open", lambda f, _c, _ops: f)
        monkeypatch.setattr(act, "_try_use_crafting_hammer", lambda *a, **kw: (False, 0))
        monkeypatch.setattr(act, "_finalize_prefight_and_fight", lambda f, s, _c, _dy, _ops: (f, s, 0))

        init_state = tracker.to_game_state(screen=ScreenState.SHOP, shop_offers=[])
        frame = np.zeros((1600, 720, 3), dtype=np.uint8)
        act.execute_turn(init_state, frame_shape=(1600, 720), initial_frame=frame)
        return ctrl.moved_calls, tracker

    moved_ok, tracker_ok = _run_case(confirm_whetstone=True)
    assert moved_ok >= 1
    assert any(ti.item_id == "whetstone" and ti.origin == w_dst for ti in tracker_ok.placed_items)

    moved_unconf, tracker_unconf = _run_case(confirm_whetstone=False)
    assert moved_unconf == 0
    assert any(ti.item_id == "whetstone" and ti.origin == w_src for ti in tracker_unconf.placed_items)


def test_reconcile_tracker_clears_stale_visual_cache_when_dinov2_skipped(catalog: Catalog) -> None:
    """When live DINOv2 is skipped (e.g. frame=None or _obb_detector=None), stale visual cache is cleared."""
    cal = load_calibration()
    mask = [[True] * 9 for _ in range(6)]
    tracker = PersistentBoardTracker(hero="ronan", rows=6, cols=9, gold=10, round_num=4)
    tracker.unlocked_mask = [list(r) for r in mask]
    tracker.placed_items = [
        TrackedItem(instance_id="w1", item_id="whetstone", origin=Coord(row=2, col=2), rotation=0)
    ]
    act = BackpackShopTurnAction(
        recognizer=BoardRecognizer(cal, templates={}),
        catalog=catalog,
        calibration=cal,
        controller=DryRunController(),
        settle_delay_s=0.1,
        hero="ronan",
        tracker=tracker,
    )
    act._dinov2_matcher = object()  # type: ignore[assignment]
    act._obb_detector = None
    act._last_visual_sync = {"board_count": 1, "board_placements": [{"item_id": "whetstone", "origin": [2, 2], "rotation": 0}]}
    act._last_visual_placed = [PlacedItem(instance_id="dino_0", item_id="whetstone", origin=Coord(row=2, col=2), rotation=0)]

    obs_state = tracker.to_game_state(screen=ScreenState.SHOP, shop_offers=[])
    act._reconcile_tracker_state(obs_state, frame=None)
    assert act._last_visual_sync == {}
    assert act._last_visual_placed == []


# ---------------------------------------------------------------------------
# 5. bag_ops.py: safe visually verified 1-item in-place star rotation
# ---------------------------------------------------------------------------


def test_select_safe_live_in_place_star_rotations_enforces_all_guards(catalog: Catalog) -> None:
    """Selects DINOv2-confirmed in-place rotations with >= +2 star gain; rejects unsafe cases."""
    mask = [[True] * 9 for _ in range(6)]
    # Whetstone @(2,3) rot=0 points left/right (0 hits); rotating to rot=90 hits daggers at (0..1,3) & (3..4,3) -> +2 stars!
    whet = PlacedItem(instance_id="whet#1", item_id="whetstone", origin=Coord(row=2, col=3), rotation=0)
    d_up = PlacedItem(instance_id="dag#1", item_id="dagger", origin=Coord(row=0, col=3), rotation=0)
    d_dn = PlacedItem(instance_id="dag#2", item_id="dagger", origin=Coord(row=3, col=3), rotation=0)
    grid = GridState(rows=6, cols=9, unlocked_mask=mask, placed_items=[whet, d_up, d_dn])
    occ = {
        Coord(row=2, col=3),
        Coord(row=0, col=3),
        Coord(row=1, col=3),
        Coord(row=3, col=3),
        Coord(row=4, col=3),
    }

    # 1) Positively confirmed -> selected with +2 star gain, strictly in place.
    moves, u_occ = _select_safe_live_in_place_star_rotations(
        grid,
        catalog,
        live_occ=occ,
        visual_items=[("whetstone", Coord(row=2, col=3), 0)],
    )
    assert u_occ == set()
    assert len(moves) == 1
    assert moves[0].item_id == "whetstone"
    assert moves[0].src_origin == moves[0].dst_origin == Coord(row=2, col=3)
    assert moves[0].dst_rotation in (90, 270)
    assert moves[0].star_gain >= 2

    # 2) Not DINOv2-confirmed -> fail closed (empty).
    moves_unconf, _ = _select_safe_live_in_place_star_rotations(
        grid, catalog, live_occ=occ, visual_items=[]
    )
    assert moves_unconf == []

    # 3) Only +1 star gain (remove bottom dagger) -> rejected (< +2 stars).
    grid_one = GridState(rows=6, cols=9, unlocked_mask=mask, placed_items=[whet, d_up])
    moves_low, _ = _select_safe_live_in_place_star_rotations(
        grid_one,
        catalog,
        live_occ={Coord(row=2, col=3), Coord(row=0, col=3), Coord(row=1, col=3)},
        visual_items=[("whetstone", Coord(row=2, col=3), 0)],
    )
    assert moves_low == []

    # 4) Asymmetric 1x2 item rotating into unknown_occ or locked cell -> rejected.
    bar = PlacedItem(instance_id="bar#1", item_id="adamantite_bar", origin=Coord(row=2, col=2), rotation=0)
    # Adamantite Bar rot=0 occupies (2,2),(2,3) with stars left/right; rot=90 occupies (2,2),(3,2) with stars up/down!
    a_up = PlacedItem(instance_id="arm#1", item_id="leather_armor", origin=Coord(row=0, col=2), rotation=0)
    a_dn = PlacedItem(instance_id="arm#2", item_id="leather_armor", origin=Coord(row=4, col=2), rotation=0)
    grid_bar = GridState(rows=6, cols=9, unlocked_mask=mask, placed_items=[bar, a_up, a_dn])
    occ_bar = {
        *bar.occupied_cells(catalog.get_item("adamantite_bar")),
        *a_up.occupied_cells(catalog.get_item("leather_armor")),
        *a_dn.occupied_cells(catalog.get_item("leather_armor")),
    }
    # Place an unknown occupied cell at (3,2) where the rotated bar would land -> rejected!
    moves_blk, u_blk = _select_safe_live_in_place_star_rotations(
        grid_bar,
        catalog,
        live_occ=occ_bar | {Coord(row=3, col=2)},
        visual_items=[("adamantite_bar", Coord(row=2, col=2), 0)],
    )
    assert Coord(row=3, col=2) in u_blk
    assert moves_blk == []

    # Lock cell (3,2) -> rejected!
    mask_locked = [list(r) for r in mask]
    mask_locked[3][2] = False
    grid_bar_locked = GridState(rows=6, cols=9, unlocked_mask=mask_locked, placed_items=[bar, a_up, a_dn])
    moves_lck, _ = _select_safe_live_in_place_star_rotations(
        grid_bar_locked,
        catalog,
        live_occ=occ_bar,
        visual_items=[("adamantite_bar", Coord(row=2, col=2), 0)],
    )
    assert moves_lck == []


def test_confirm_and_optimize_board_config_live_rotation_and_post_gesture_abort(
    catalog: Catalog, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Live `_confirm_and_optimize_board_config` executes verified in-place rotation and aborts on failed post-check."""
    cal = load_calibration().scale_to(1600, 720)
    mask = [[True] * 9 for _ in range(6)]
    monkeypatch.setattr(bag_ops_mod, "_find_storage_item_blobs", lambda _f, _c: [])
    monkeypatch.setattr(bag_ops_mod.time, "sleep", lambda _s: None)

    def _make_host(post_occ_ok: bool) -> tuple[Any, PersistentBoardTracker, GameState, list[MoveOp]]:
        tracker = PersistentBoardTracker(hero="ronan", rows=6, cols=9, gold=5, round_num=6)
        tracker.unlocked_mask = [list(r) for r in mask]
        tracker.placed_items = [
            TrackedItem(instance_id="whet#1", item_id="whetstone", origin=Coord(row=2, col=3), rotation=0),
            TrackedItem(instance_id="dag#1", item_id="dagger", origin=Coord(row=0, col=3), rotation=0),
            TrackedItem(instance_id="dag#2", item_id="dagger", origin=Coord(row=3, col=3), rotation=0),
        ]
        base_occ = {
            Coord(row=2, col=3),
            Coord(row=0, col=3),
            Coord(row=1, col=3),
            Coord(row=3, col=3),
            Coord(row=4, col=3),
        }
        executed_mv: list[MoveOp] = []

        class _Ctrl:
            def screencap(self) -> np.ndarray:
                return np.zeros((1600, 720, 3), dtype=np.uint8)

        class _Rec:
            def __init__(self) -> None:
                self.did_move = False

            def detect_occupied_cells(self, _f: object, _m: object) -> set[Coord]:
                if self.did_move and not post_occ_ok:
                    # Simulate item dropped/disappeared after bad gesture.
                    return {Coord(row=1, col=3), Coord(row=3, col=3)}
                return set(base_occ)

            def detect_unlocked_mask(self, _f: object) -> list[list[bool]]:
                return mask

        rec = _Rec()

        class _Host(BagOpsMixin):
            def __init__(self) -> None:
                self._tracker = tracker
                self._catalog = catalog
                self._settle_delay_s = 0.5
                self._controller = _Ctrl()
                self._recognizer = rec
                self._last_visual_placed = [ti.to_placed_item() for ti in tracker.placed_items]
                self.thoughts: list[str] = []

            def _think(self, _tag: str, msg: str, **_kw: object) -> None:
                self.thoughts.append(msg)

            def _execute_move_op(self, op: MoveOp, _cal: Any = None, src_rotation: int = 0) -> None:
                del src_rotation
                executed_mv.append(op)
                rec.did_move = True

        host = _Host()
        state = tracker.to_game_state(screen=ScreenState.SHOP, shop_offers=[])
        return host, tracker, state, executed_mv

    frame = np.zeros((1600, 720, 3), dtype=np.uint8)

    # Case 1: Post-gesture verification succeeds -> rotation applied & tracker updated.
    host_ok, tr_ok, st_ok, mvs_ok = _make_host(post_occ_ok=True)
    ops_ok: list[dict[str, Any]] = []
    _, _, report_ok = host_ok._confirm_and_optimize_board_config(frame, st_ok, cal, 0, ops_ok)
    assert len(mvs_ok) == 1
    assert mvs_ok[0].src_cell == mvs_ok[0].dst_cell == Coord(row=2, col=3)
    assert report_ok["star_optimizations_applied"] == 1
    assert ops_ok[-1]["ok"] is True and ops_ok[-1]["in_place"] is True
    assert next(ti for ti in tr_ok.placed_items if ti.item_id == "whetstone").rotation in (90, 270)

    # Case 2: Post-gesture verification fails -> aborted & tracker NOT mutated.
    host_bad, tr_bad, st_bad, mvs_bad = _make_host(post_occ_ok=False)
    ops_bad: list[dict[str, Any]] = []
    _, _, report_bad = host_bad._confirm_and_optimize_board_config(frame, st_bad, cal, 0, ops_bad)
    assert len(mvs_bad) == 1
    assert report_bad["star_optimizations_applied"] == 0
    assert ops_bad[-1]["ok"] is False
    assert next(ti for ti in tr_bad.placed_items if ti.item_id == "whetstone").rotation == 0


def test_chana_starbloom_storage_surplus_cap_keeps_3_and_sells_4_plus(catalog: Catalog) -> None:
    """Chana Starbloom Storage evaluation keeps <=3 copies and sells surplus >=4 copies."""
    from backpack_brawl_bot.automation.storage_ops import evaluate_storage_item_for_hero

    starbloom = catalog.get_item("starbloom")
    mask = [[True] * 9 for _ in range(6)]
    policy = get_hero_policy("chana")

    # 3 total (2 on board + 1 in Storage) -> keep.
    tr_keep = PersistentBoardTracker(hero="chana", unlocked_mask=mask, gold=10, round_num=8)
    tr_keep.placed_items = [
        TrackedItem(instance_id="sb1", item_id="starbloom", origin=Coord(row=0, col=0)),
        TrackedItem(instance_id="sb2", item_id="starbloom", origin=Coord(row=0, col=1)),
    ]
    tr_keep.storage_items = ["starbloom"]
    st_keep = tr_keep.to_game_state(screen=ScreenState.SHOP)
    ev_keep = evaluate_storage_item_for_hero(
        starbloom,
        hero="chana",
        policy=policy,
        current_state=st_keep,
        tracker=tr_keep,
        catalog=catalog,
    )
    assert ev_keep.should_sell is False

    # 4 total (1 on board + 3 in Storage) -> surplus -> sell!
    tr_sell = PersistentBoardTracker(hero="chana", unlocked_mask=mask, gold=10, round_num=8)
    tr_sell.placed_items = [
        TrackedItem(instance_id="sb1", item_id="starbloom", origin=Coord(row=0, col=0)),
    ]
    tr_sell.storage_items = ["starbloom", "starbloom", "starbloom"]
    st_sell = tr_sell.to_game_state(screen=ScreenState.SHOP)
    ev_sell = evaluate_storage_item_for_hero(
        starbloom,
        hero="chana",
        policy=policy,
        current_state=st_sell,
        tracker=tr_sell,
        catalog=catalog,
    )
    assert ev_sell.should_sell is True
    assert ev_sell.is_protected is False
    assert ev_sell.sell_reason.startswith("surplus_cap(")
