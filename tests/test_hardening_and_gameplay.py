"""Unit tests for adversarial-review hardening fixes and human-gameplay upgrades."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import threading
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from backpack_brawl_bot.api.live_feed import (
    _validate_device_serial,
    create_live_feed_server,
)
from backpack_brawl_bot.automation.actions import BackpackShopTurnAction
from backpack_brawl_bot.automation.board_geometry import (
    _assess_drop_knockout,
    _cell_center,
    _safe_revert_pickup_xy,
)
from backpack_brawl_bot.automation.controller import DryRunController, MaaAdbController
from backpack_brawl_bot.automation.device_supervisor import DeviceSupervisor, RecoveryResult
from backpack_brawl_bot.automation.runner import BotRunner, _handle_unknown_screen
from backpack_brawl_bot.automation.thought_feed import ThoughtFeed
from backpack_brawl_bot.models import (
    Coord,
    GameState,
    GridState,
    ScreenState,
    ShopOffer,
    load_catalog,
)
from backpack_brawl_bot.state import PersistentBoardTracker
from backpack_brawl_bot.vision import BoardRecognizer, TemplateLibrary, load_calibration
from backpack_brawl_bot.vision.battle_log import (
    capture_and_assess_battle_log,
    parse_fight_items_boxes,
)
from backpack_brawl_bot.vision.ocr import OcrBox


def _load_ingest_module() -> Any:
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "ingest_official_encyclopedia.py"
    spec = importlib.util.spec_from_file_location("ingest_official_encyclopedia", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# 1. live_feed.py security, headers, stream cap, and serial validation (C1/W3/N1)
# ---------------------------------------------------------------------------


def test_live_feed_auth_headers_filename_sanitization_and_origin_guard(tmp_path: Path) -> None:
    feed_path = tmp_path / "live_thoughts.jsonl"
    ThoughtFeed(path=feed_path, hero="ronan", bot_version="0.9.47").emit("BUY", "Bought Banana")
    fb_path = tmp_path / "feedback.jsonl"

    server = create_live_feed_server(
        host="127.0.0.1",
        port=0,
        runs_dir=tmp_path,
        feedback_path=fb_path,
        auth_token="secret-tok-123",
        screen_provider=lambda: b"\xff\xd8\xff\xe0" + b"\x00" * 32 + b"\xff\xd9",
        max_stream_clients=1,
    )
    port = int(server.server_address[1])
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        # Unauthenticated API request must fail with 401.
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/api/thoughts", timeout=3)
        assert exc_info.value.code == 401

        # Authenticated request succeeds, sets security headers, and hides full directory path.
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/thoughts",
            headers={"Authorization": "Bearer secret-tok-123"},
        )
        with urllib.request.urlopen(req, timeout=3) as resp:
            assert resp.status == 200
            assert resp.headers.get("X-Content-Type-Options") == "nosniff"
            assert resp.headers.get("X-Frame-Options") == "SAMEORIGIN"
            payload = json.loads(resp.read().decode("utf-8"))
            assert payload["source"] == "live_thoughts.jsonl"
            assert str(tmp_path) not in str(payload["source"])

        # Cross-origin POST /api/feedback is blocked with 403 even with valid token.
        bad_post = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/feedback",
            data=json.dumps({"kind": "avoid", "text": "Rock"}).encode("utf-8"),
            method="POST",
            headers={
                "Content-Type": "application/json",
                "Authorization": "Bearer secret-tok-123",
                "Origin": "https://evil.example",
            },
        )
        with pytest.raises(urllib.error.HTTPError) as exc_post:
            urllib.request.urlopen(bad_post, timeout=3)
        assert exc_post.value.code == 403

        # Stream client cap (max_stream_clients=1) rejects a 2nd concurrent viewer with 503.
        s1_req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/stream.mjpeg?fps=30&token=secret-tok-123"
        )
        with urllib.request.urlopen(s1_req, timeout=3) as s1:
            assert s1.status == 200
            s1.read(32)
            s2_req = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/stream.mjpeg?fps=30&token=secret-tok-123"
            )
            with pytest.raises(urllib.error.HTTPError) as exc_s2:
                urllib.request.urlopen(s2_req, timeout=3)
            assert exc_s2.value.code == 503
    finally:
        server.shutdown()
        server.server_close()


def test_validate_device_serial_rejects_shell_metacharacters() -> None:
    assert _validate_device_serial("emulator-5554") == "emulator-5554"
    assert _validate_device_serial("192.168.1.10:5555") == "192.168.1.10:5555"
    for bad in ("emulator-5554; id", "foo\nbar", "", "bad serial"):
        with pytest.raises(ValueError):
            _validate_device_serial(bad)


# ---------------------------------------------------------------------------
# 2. controller.py guaranteed touch-up cleanup in finally (W1/W3)
# ---------------------------------------------------------------------------


def test_controller_drag_and_rotate_always_releases_contacts_on_exception(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("backpack_brawl_bot.automation.controller.time.sleep", lambda _s: None)

    class _Job:
        def __init__(self, ok: bool = True) -> None:
            self.succeeded = ok

        def wait(self) -> _Job:
            return self

    class _BoomRawCtrl:
        def __init__(self, fail_on: str) -> None:
            self.fail_on = fail_on
            self.events: list[tuple[str, int]] = []

        def post_touch_down(self, x: int, y: int, contact: int = 0) -> _Job:
            del x, y
            self.events.append(("down", contact))
            if self.fail_on == "rot_down" and contact == 1:
                raise RuntimeError("rotate tap crashed")
            return _Job(True)

        def post_touch_move(self, x: int, y: int, contact: int = 0) -> _Job:
            del x, y
            self.events.append(("move", contact))
            if self.fail_on == "move":
                raise RuntimeError("move crashed")
            return _Job(True)

        def post_touch_up(self, contact: int = 0) -> _Job:
            self.events.append(("up", contact))
            return _Job(True)

    c1 = MaaAdbController(address="emulator-5554")
    raw1 = _BoomRawCtrl("move")
    c1._controller = raw1  # type: ignore[assignment]
    with pytest.raises(RuntimeError, match="move crashed"):
        c1.drag(10, 10, 100, 100)
    assert ("up", 0) in raw1.events

    c2 = MaaAdbController(address="emulator-5554")
    raw2 = _BoomRawCtrl("rot_down")
    c2._controller = raw2  # type: ignore[assignment]
    with pytest.raises(RuntimeError, match="rotate tap crashed"):
        c2.drag_and_rotate(10, 10, 100, 100, rotation_steps=1)
    assert ("up", 0) in raw2.events


# ---------------------------------------------------------------------------
# 3. device_supervisor.py fail-closed timeout & parameter validation (W2/W3)
# ---------------------------------------------------------------------------


def test_device_supervisor_fails_closed_on_adb_timeout_and_validates_inputs() -> None:
    def _timeout_cmd(cmd: list[str]) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(
            args=cmd,
            returncode=1,
            stdout="",
            stderr="Command timed out after 30.0 seconds",
        )

    sup = DeviceSupervisor(run_cmd=_timeout_cmd)
    status = sup.check_guest_health("emulator-5554")
    assert status.healthy is False
    assert status.reason == "adb_probe_timeout"

    with pytest.raises(ValueError):
        DeviceSupervisor(adb_task_name="Bad; Stop-Process")
    with pytest.raises(ValueError):
        sup.check_guest_health("emulator-5554 && whoami")


# ---------------------------------------------------------------------------
# 4. Unified knock-out assessment & safe revert pickup (C2)
# ---------------------------------------------------------------------------


def test_unified_knockout_assessment_and_safe_revert_pickup() -> None:
    cal = load_calibration().scale_to(1600, 720)
    before = {Coord(row=2, col=2), Coord(row=2, col=3), Coord(row=3, col=2)}

    # 1-cell distant shimmer while net occupancy grew by +2 -> NOT a knock-out!
    after_shimmer = {
        Coord(row=2, col=2),
        Coord(row=2, col=3),
        Coord(row=1, col=4),
        Coord(row=1, col=5),
        Coord(row=1, col=6),
    }
    ko, new_c, disp_c = _assess_drop_knockout(before, after_shimmer, is_live=True)
    assert ko is False
    assert len(new_c) == 3
    assert disp_c == {Coord(row=3, col=2)}

    # 2-cell displacement -> knock-out!
    after_ko = {Coord(row=2, col=2), Coord(row=0, col=0)}
    ko2, new_c2, _ = _assess_drop_knockout(before, after_ko, is_live=True)
    assert ko2 is True
    # Safe revert picks the actual newly occupied cell (0,0), NOT blind fallback!
    picked = _safe_revert_pickup_xy(cal, new_c2, (500, 900), allow_blind_fallback=False)
    assert picked == _cell_center(cal, Coord(row=0, col=0))

    # Empty new_cells on live run returns None (never blindly drag an innocent neighbor!).
    assert _safe_revert_pickup_xy(cal, set(), (500, 900), allow_blind_fallback=False) is None
    assert _safe_revert_pickup_xy(cal, set(), (500, 900), allow_blind_fallback=True) == (500, 900)


# ---------------------------------------------------------------------------
# 5. runner.py 2-frame implicit_match_reset, rolling ANR storm & Next Opponent guard (C3/W2)
# ---------------------------------------------------------------------------


def test_next_opponent_modal_clicks_fight_and_never_clicks_gem_reroll() -> None:
    frame = np.zeros((1600, 720, 3), dtype=np.uint8)
    ctrl = DryRunController(frames=[frame], resolution=(720, 1600))
    cal = load_calibration()
    catalog = load_catalog()

    class _NextOppOcr:
        def __call__(self, img: np.ndarray) -> str:
            del img
            return ""

        def detect_boxes(self, img: np.ndarray) -> list[OcrBox]:
            del img
            return [
                OcrBox(text="Next Opponent", score=0.98, x=200, y=380, w=320, h=40),
                OcrBox(text="Reroll 1", score=0.97, x=260, y=780, w=200, h=60),
                OcrBox(text="Fight!", score=0.99, x=260, y=1340, w=200, h=70),
            ]

    rec = BoardRecognizer(cal=cal, templates=TemplateLibrary(), catalog=catalog, ocr_fn=_NextOppOcr())
    act, is_end, _texts = _handle_unknown_screen(frame, rec, ctrl, idle_polls=1)
    assert act == "ocr_tap:Fight!"
    assert is_end is False
    clicks = [g for g in ctrl.gesture_log if g["op"] == "click"]
    assert len(clicks) == 1
    assert clicks[0]["y"] > 1200


def test_runner_implicit_match_reset_requires_two_frames_and_ignores_transient_occlusion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("backpack_brawl_bot.automation.runner.time.sleep", lambda _s: None)
    cal = load_calibration()
    catalog = load_catalog()
    shop_frame = np.full((1600, 720, 3), 50, dtype=np.uint8)
    battle_frame = np.full((1600, 720, 3), 100, dtype=np.uint8)

    def _mask_n(n_cells: int) -> list[list[bool]]:
        m = [[False] * 9 for _ in range(6)]
        cnt = 0
        for r in range(6):
            for c in range(9):
                if cnt < n_cells:
                    m[r][c] = True
                    cnt += 1
        return m

    # Frame sequence: SHOP(2x for settle) -> BATTLE -> ...
    # Turn 1..3: 32 cells; Turn 4 drops transiently to 14 then confirms at 32 -> NO reset!
    # Turn 5 drops to 14 AND confirms at 14 with 0 trophies -> CONFIRMED reset!
    frames_seq = [
        shop_frame, shop_frame, battle_frame,  # T1
        shop_frame, shop_frame, battle_frame,  # T2
        shop_frame, shop_frame, battle_frame,  # T3
        shop_frame, shop_frame, shop_frame, battle_frame,  # T4 (+confirm frame)
        shop_frame, shop_frame, shop_frame,  # T5 (+confirm frame)
    ]
    masks_plan = [
        _mask_n(32),  # T1 parse_grid
        _mask_n(32),  # T2 parse_grid
        _mask_n(32),  # T3 parse_grid
        _mask_n(14),  # T4 suspect drop
        _mask_n(32),  # T4 confirmation frame recovers -> NOT a reset!
        _mask_n(32),  # T4 re-parse after adopting recovered confirm_frame
        _mask_n(14),  # T5 suspect drop
        _mask_n(14),  # T5 confirmation frame stays 14 -> CONFIRMED reset!
        _mask_n(14),  # T5 re-parse after confirm
    ]

    class _ResetRec(BoardRecognizer):
        def __init__(self) -> None:
            super().__init__(cal=cal, templates=TemplateLibrary(), catalog=catalog, ocr_fn=lambda _i: "0")
            self.idx = 0

        def classify_screen(self, image: np.ndarray) -> tuple[ScreenState, float]:
            return (
                (ScreenState.BATTLE, 0.99)
                if float(image.mean()) > 75.0
                else (ScreenState.SHOP, 0.99)
            )

        def detect_unlocked_mask(self, image: np.ndarray) -> list[list[bool]]:
            del image
            m = masks_plan[min(self.idx, len(masks_plan) - 1)]
            self.idx += 1
            return [list(r) for r in m]

        def parse_grid(self, image: np.ndarray) -> GridState:
            return GridState(rows=6, cols=9, unlocked_mask=self.detect_unlocked_mask(image))

        def parse_shop(self, image: np.ndarray) -> list[Any]:
            del image
            return [
                ShopOffer(slot_index=0, item_id="banana", cost=3),
                ShopOffer(slot_index=1, item_id="cactus", cost=3),
            ]

        def parse_hud(self, image: np.ndarray) -> dict[str, Any]:
            del image
            return {"gold": 5, "round": 1, "lives": 5, "trophies": 0}

    class _StubShopAction:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            del args, kwargs
            self.last_prefight_frame = None

        def set_tracker(self, tracker: Any) -> None:
            del tracker

        def execute_turn(self, state: GameState, **kwargs: Any) -> dict[str, Any]:
            del kwargs
            return {
                "unlocked_cells": sum(sum(r) for r in state.grid.unlocked_mask),
                "occupied_cells": 6,
                "gold": 5,
                "ops_count": 0,
            }

    monkeypatch.setattr("backpack_brawl_bot.automation.runner.BackpackShopTurnAction", _StubShopAction)

    ctrl = DryRunController(frames=frames_seq, resolution=(720, 1600))
    runner = BotRunner(catalog=catalog, calibration=cal, recognizer=_ResetRec(), runs_dir=tmp_path)
    report = runner.run_live(
        hero="ronan",
        max_matches=1,
        max_turns=8,
        controller=ctrl,
        poll_delay_s=0.01,
        collect_rewards=False,
    )
    events = [json.loads(ln) for ln in report.log_path.read_text(encoding="utf-8").splitlines()]
    resets = [e for e in events if e.get("event") == "implicit_match_reset"]
    assert len(resets) == 1
    assert resets[0]["match_turns"] == 4  # T4 transient occlusion was rejected; reset fired on T5!
    assert report.matches_completed == 1


def test_runner_anr_storm_survives_single_flash_and_escalates_to_cold_reboot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("backpack_brawl_bot.automation.runner.time.sleep", lambda _s: None)
    cal = load_calibration()
    catalog = load_catalog()
    anr_frame = np.full((1600, 720, 3), 240, dtype=np.uint8)
    dark_frame = np.zeros((1600, 720, 3), dtype=np.uint8)

    class _AnrOcr:
        def __call__(self, img: np.ndarray) -> str:
            del img
            return ""

        def detect_boxes(self, img: np.ndarray) -> list[OcrBox]:
            if float(img.mean()) > 200.0:
                return [
                    OcrBox(text="Backpack Brawl isn't responding", score=0.99, x=120, y=720, w=480, h=40),
                    OcrBox(text="Wait", score=0.99, x=260, y=860, w=120, h=40),
                    OcrBox(text="Close app", score=0.99, x=260, y=800, w=160, h=40),
                ]
            return []

    class _AnrRec(BoardRecognizer):
        def classify_screen(self, image: np.ndarray) -> tuple[ScreenState, float]:
            # Only return BATTLE for dark_frame (the single flash); return UNKNOWN if anything else.
            return (ScreenState.BATTLE, 0.90) if float(image.mean()) < 5.0 else (ScreenState.UNKNOWN, 0.1)

    class _LiveLikeCtrl:
        def __init__(self, frames: list[np.ndarray]) -> None:
            self._frames = list(frames)
            self.stopped = 0
            self.started = 0

        def connect(self) -> bool:
            return True

        def screencap(self) -> np.ndarray:
            return self._frames.pop(0) if self._frames else dark_frame

        def click(self, x: int, y: int) -> bool:
            del x, y
            return True

        def drag(self, x1: int, y1: int, x2: int, y2: int, duration_ms: int = 300) -> bool:
            del x1, y1, x2, y2, duration_ms
            return True

        def drag_and_rotate(self, *args: Any, **kwargs: Any) -> bool:
            del args, kwargs
            return True

        def start_app(self, intent: str) -> bool:
            del intent
            self.started += 1
            return True

        def stop_app(self, package: str) -> bool:
            del package
            self.stopped += 1
            return True

    class _SpySupervisor:
        def __init__(self) -> None:
            self.forced_calls = 0

        def attempt_recovery(
            self,
            ctrl: Any,
            *,
            serial: str = "emulator-5554",
            poll_delay_s: float | None = None,
            force_emulator_restart: bool = False,
        ) -> RecoveryResult:
            del ctrl, serial, poll_delay_s
            if force_emulator_restart:
                self.forced_calls += 1
            return RecoveryResult(False, "budget_exhausted", "stopped for test", 2)

    # Pattern: ANR, ANR, single BATTLE flash (must NOT reset ANR streak!), ANR (#3 relaunch), ANR, ANR, ANR (#6 cold reboot!)
    frames = [anr_frame, anr_frame, dark_frame, anr_frame, anr_frame, anr_frame, anr_frame]
    ctrl = _LiveLikeCtrl(frames)
    sup = _SpySupervisor()
    rec = _AnrRec(cal=cal, templates=TemplateLibrary(), catalog=catalog, ocr_fn=_AnrOcr())
    runner = BotRunner(
        catalog=catalog, calibration=cal, recognizer=rec, runs_dir=tmp_path, device_supervisor=sup
    )
    report = runner.run_live(
        hero="ronan",
        max_matches=1,
        max_turns=5,
        max_idle_polls=20,
        controller=ctrl,  # type: ignore[arg-type]
        poll_delay_s=0.01,
        collect_rewards=False,
    )
    assert ctrl.stopped >= 1  # Stage 1 relaunch fired at ANR #3 despite single BATTLE flash!
    assert sup.forced_calls == 1  # Stage 2 forced cold restart fired at ANR #6!
    assert report.stop_reason == "anr_loop_unrecoverable"


# ---------------------------------------------------------------------------
# 6. ingest_official_encyclopedia.py scoped shape grid, HTTPS guard, atomic write (C4)
# ---------------------------------------------------------------------------


def test_official_encyclopedia_scopes_shape_grid_and_blocks_non_https(tmp_path: Path) -> None:
    mod = _load_ingest_module()
    html = """
    <html><body>
      <span>Item library</span><span>/</span><a>Ronan</a>
      <h1>Test Blade</h1>
      <p>Rare · Weapon · Melee 7 <img alt="Gold" /></p>
      <dl><dt>Damage</dt><dd>4-6</dd><dt>Stamina</dt><dd>1.2</dd></dl>
      <div class="shape-grid">
        <div class="cell item" style="grid-area: 1 / 1;"></div>
        <div class="cell item" style="grid-area: 2 / 1;"></div>
        <div class="cell star" style="grid-area: 1 / 2;"></div>
      </div>
      <div class="effect-text"><p>On hit:</p><ul><li>Inflict 1 Bleed</li></ul></div>
      <section class="related">
        <div class="shape-grid">
          <div class="cell item" style="grid-area: 1 / 1;"></div>
          <div class="cell item" style="grid-area: 1 / 2;"></div>
          <div class="cell item" style="grid-area: 2 / 2;"></div>
          <div class="cell item" style="grid-area: 3 / 3;"></div>
        </div>
      </section>
    </body></html>
    """
    rec = mod.parse_item_page("test-blade", html)
    assert rec["name"] == "Test Blade"
    assert rec["cells"] == [[0, 0], [1, 0]]  # Must NOT merge related 4-cell grid!
    assert rec["stars"] == [[0, 1]]
    assert rec["damage_min"] == 4.0 and rec["damage_max"] == 6.0

    with pytest.raises(ValueError):
        mod.fetch_html("file:///etc/passwd")
    with pytest.raises(ValueError):
        mod.fetch_html("http://example.com/items/foo/")

    out_path = tmp_path / "out.json"
    mod._write_json_atomic(out_path, {"ok": True})
    assert json.loads(out_path.read_text(encoding="utf-8")) == {"ok": True}
    assert not out_path.with_suffix(".json.tmp").exists()


# ---------------------------------------------------------------------------
# 7. shop_ops.py inspects all 4 Relic tooltips and drags the highest-scoring slot (Lesson #2)
# ---------------------------------------------------------------------------


def test_relic_modal_inspects_all_four_slots_and_drags_best_scoring_relic(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("backpack_brawl_bot.automation.shop_ops.time.sleep", lambda _s: None)
    cal = load_calibration()
    catalog = load_catalog()
    frame = np.zeros((1600, 720, 3), dtype=np.uint8)

    # Simulate OCR responses:
    # Call 0: top header ("Choose a Relic")
    # Calls 1..4: tooltips for the 4 slots (slot index 2 = x_frac 0.580 is best for Ronan: Thorns + Armor + Shield!)
    # Call 5: post-drag check (modal gone -> normal Shop!)
    ocr_plan = [
        [OcrBox(text="Choose a Relic", score=0.99, x=180, y=320, w=260, h=40)],
        [
            OcrBox(text="Bad Boulder", score=0.99, x=180, y=100, w=200, h=30),
            OcrBox(text="Spawn Rock Snowball", score=0.99, x=180, y=200, w=260, h=30),
        ],
        [
            OcrBox(text="Minor Trinket", score=0.99, x=180, y=100, w=200, h=30),
            OcrBox(text="Nothing much", score=0.99, x=180, y=200, w=260, h=30),
        ],
        [
            OcrBox(text="Iron Aegis Relic", score=0.99, x=180, y=100, w=220, h=30),
            OcrBox(text="Gain Armor Thorns Shield Block", score=0.99, x=180, y=200, w=320, h=30),
        ],
        [
            OcrBox(text="Snow Charm", score=0.99, x=180, y=100, w=200, h=30),
            OcrBox(text="Snowball", score=0.99, x=180, y=200, w=200, h=30),
        ],
        [OcrBox(text="Shop", score=0.99, x=300, y=120, w=100, h=30)],
    ]

    class _RelicOcr:
        def __init__(self) -> None:
            self.idx = 0

        def __call__(self, img: np.ndarray) -> str:
            del img
            return ""

        def detect_boxes(self, img: np.ndarray) -> list[OcrBox]:
            del img
            res = ocr_plan[min(self.idx, len(ocr_plan) - 1)]
            self.idx += 1
            return res

    rec = BoardRecognizer(cal=cal, templates=TemplateLibrary(), catalog=catalog, ocr_fn=_RelicOcr())
    ctrl = DryRunController(frames=[frame] * 12, resolution=(720, 1600))
    tracker = PersistentBoardTracker.for_hero("ronan", catalog, rows=6, cols=9, live_start=True)
    action = BackpackShopTurnAction(
        recognizer=rec,
        catalog=catalog,
        calibration=cal,
        controller=ctrl,
        settle_delay_s=0.01,
        hero="ronan",
        tracker=tracker,
    )
    action._sleep = lambda _s: None  # type: ignore[method-assign]

    mask = [[False] * 9 for _ in range(6)]
    for r in (2, 3):
        for c in (4, 5, 6):
            mask[r][c] = True
    state = GameState(
        screen=ScreenState.SHOP,
        round_num=5,
        gold=12,
        grid=GridState(rows=6, cols=9, unlocked_mask=mask),
    )
    ops: list[dict[str, Any]] = []
    action._handle_preturn_relic_or_boon(
        frame,
        state,
        cal.scale_to(1600, 720),
        weapons_bought=1,
        executed_ops=ops,
        recognize_fn=lambda _r, _f: state,
    )
    drags = [g for g in ctrl.gesture_log if g["op"] == "drag"]
    assert len(drags) == 1
    # Slot #3 (x_frac=0.580 -> x=417 on 720w, y=0.345 -> y=552 on 1600h) must be dragged!
    assert abs(drags[0]["x1"] - int(720 * 0.580)) <= 2
    assert abs(drags[0]["y1"] - int(1600 * 0.345)) <= 2
    assert ops[-1]["relic_name"] == "Iron Aegis Relic"
    assert "iron_aegis_relic" in tracker.relics


# ---------------------------------------------------------------------------
# 8. battle_log.py Fight Statistics ★ Items view parser & capture (Lesson #1)
# ---------------------------------------------------------------------------


def test_parse_fight_items_boxes_and_capture_items_view() -> None:
    boxes = [
        OcrBox(text="Hunting Knife", score=0.99, x=140, y=720, w=180, h=28),
        OcrBox(text="Damage", score=0.99, x=120, y=760, w=100, h=24),
        OcrBox(text="30", score=0.99, x=460, y=760, w=40, h=24),
        OcrBox(text="49%", score=0.99, x=620, y=760, w=50, h=24),
        OcrBox(text="Hits", score=0.99, x=120, y=800, w=70, h=24),
        OcrBox(text="6", score=0.99, x=460, y=800, w=25, h=24),
        OcrBox(text="Out of Stamina", score=0.99, x=140, y=840, w=160, h=24),
        OcrBox(text="3", score=0.99, x=460, y=840, w=25, h=24),
        OcrBox(text="Wooden Buckler", score=0.99, x=150, y=920, w=190, h=28),
        OcrBox(text="Blocked", score=0.99, x=120, y=960, w=100, h=24),
        OcrBox(text="11", score=0.99, x=460, y=960, w=35, h=24),
        OcrBox(text="Gain Armor", score=0.99, x=130, y=1000, w=130, h=24),
        OcrBox(text="10", score=0.99, x=460, y=1000, w=35, h=24),
        OcrBox(text="Dragonleaf", score=0.99, x=140, y=1080, w=140, h=28),
        OcrBox(text="Nothing to see here...", score=0.98, x=160, y=1120, w=220, h=24),
    ]
    parsed = parse_fight_items_boxes(boxes, frame_height=1600, frame_width=720)
    assert [it.name for it in parsed] == ["Hunting Knife", "Wooden Buckler", "Dragonleaf"]
    assert parsed[0].damage == 30 and parsed[0].hits == 6 and parsed[0].out_of_stamina == 3
    assert parsed[1].blocked == 11 and parsed[1].armor == 10
    assert parsed[2].inactive is True

    # Verify live capture_and_assess_battle_log switches Stats -> Items after reading both Stats tabs.
    cal = load_calibration()
    catalog = load_catalog()
    frame = np.zeros((1600, 720, 3), dtype=np.uint8)
    seq_boxes = [
        # 1. Player Stats screen
        [
            OcrBox(text="Fight statistics", score=0.99, x=260, y=70, w=200, h=35),
            OcrBox(text="Damage dealt: 97", score=0.99, x=140, y=320, w=200, h=28),
            OcrBox(text="Stats", score=0.99, x=150, y=590, w=90, h=28),
            OcrBox(text="14.0s", score=0.99, x=620, y=1480, w=70, h=24),
        ],
        # 2. Opponent Stats screen
        [
            OcrBox(text="Fight statistics", score=0.99, x=260, y=70, w=200, h=35),
            OcrBox(text="Damage dealt: 32", score=0.99, x=140, y=320, w=200, h=28),
            OcrBox(text="Stats", score=0.99, x=150, y=590, w=90, h=28),
            OcrBox(text="14.0s", score=0.99, x=620, y=1480, w=70, h=24),
        ],
        # 3. Dropdown menu open
        [
            OcrBox(text="Stats", score=0.99, x=150, y=660, w=90, h=28),
            OcrBox(text="Items", score=0.99, x=150, y=820, w=90, h=28),
        ],
        # 4. Opponent Items screen
        [
            OcrBox(text="Pliers", score=0.99, x=140, y=720, w=110, h=28),
            OcrBox(text="Damage", score=0.99, x=120, y=760, w=100, h=24),
            OcrBox(text="38", score=0.99, x=460, y=760, w=40, h=24),
        ],
        # 5. Player Items screen (after tapping left tab)
        boxes,
        # 6. Back button verification (no longer on Fight statistics)
        [OcrBox(text="Victory!", score=0.99, x=300, y=300, w=160, h=40)],
    ]

    class _StatsOcr:
        def __init__(self) -> None:
            self.idx = 0

        def __call__(self, img: np.ndarray) -> str:
            del img
            return ""

        def detect_boxes(self, img: np.ndarray) -> list[OcrBox]:
            del img
            res = seq_boxes[min(self.idx, len(seq_boxes) - 1)]
            self.idx += 1
            return res

    ctrl = DryRunController(frames=[frame] * 10, resolution=(720, 1600))
    rec = BoardRecognizer(cal=cal, templates=TemplateLibrary(), catalog=catalog, ocr_fn=_StatsOcr())
    assessment, _g = capture_and_assess_battle_log(
        ctrl,
        rec,
        frame,
        cal,
        outcome="WIN",
        capture_opponent=True,
        capture_items=True,
        settle_delay_s=0.01,
    )
    assert assessment is not None
    assert assessment.player.damage_dealt == 97
    assert assessment.opponent is not None and assessment.opponent.damage_dealt == 32
    assert [it.name for it in assessment.opponent.items] == ["Pliers"]
    assert assessment.opponent.items[0].damage == 38
    assert [it.name for it in assessment.player.items] == [
        "Hunting Knife",
        "Wooden Buckler",
        "Dragonleaf",
    ]
