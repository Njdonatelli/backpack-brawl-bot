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
from backpack_brawl_bot.solver.hero_policy import get_hero_policy, validate_hero_policy
from backpack_brawl_bot.solver.hero_strategy import HERO_PROFILES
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
    from backpack_brawl_bot.api.live_feed import _is_allowed_client_ip

    feed_path = tmp_path / "live_thoughts.jsonl"
    ThoughtFeed(path=feed_path, hero="ronan", bot_version="0.9.47").emit("BUY", "Bought Banana")

    for allowed in ("127.0.0.1", "::1", "192.168.1.90", "10.0.0.5", "172.16.4.2", "::ffff:192.168.1.50"):
        assert _is_allowed_client_ip(allowed), f"Expected allowed IP: {allowed}"
    for blocked in ("8.8.8.8", "203.0.113.10", "100.64.0.1", "100.100.10.2", ""):
        assert not _is_allowed_client_ip(blocked), f"Expected blocked IP: {blocked}"

    server = create_live_feed_server(
        host="127.0.0.1",
        port=0,
        runs_dir=tmp_path,
        screen_provider=lambda: b"\xff\xd8\xff\xe0" + b"\x00" * 32 + b"\xff\xd9",
        max_stream_clients=1,
        max_sse_clients=1,
    )
    port = int(server.server_address[1])
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        # Local token is scrapped: loopback GET succeeds with 200 and no auth header.
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/thoughts", timeout=3) as resp:
            assert resp.status == 200
            assert resp.headers.get("X-Content-Type-Options") == "nosniff"
            assert resp.headers.get("X-Frame-Options") == "SAMEORIGIN"
            payload = json.loads(resp.read().decode("utf-8"))
            assert payload["source"] == "live_thoughts.jsonl"
            assert str(tmp_path) not in str(payload["source"])

        # POST /api/feedback is disabled and returns 405.
        bad_post = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/feedback",
            data=json.dumps({"kind": "avoid", "text": "Rock"}).encode("utf-8"),
            method="POST",
            headers={"Content-Type": "application/json"},
        )
        with pytest.raises(urllib.error.HTTPError) as exc_post:
            urllib.request.urlopen(bad_post, timeout=3)
        assert exc_post.value.code == 405

        # Stream works without token, sets CORP/XFO headers, and caps max_stream_clients=1 with 503.
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/stream.mjpeg", timeout=3) as s1:
            assert s1.status == 200
            assert s1.headers.get("Cross-Origin-Resource-Policy") == "same-origin"
            assert s1.headers.get("X-Frame-Options") == "SAMEORIGIN"
            s1.read(32)
            with pytest.raises(urllib.error.HTTPError) as exc_s2:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/api/stream.mjpeg", timeout=3)
            assert exc_s2.value.code == 503

        # SSE client cap (max_sse_clients=1) rejects a 2nd concurrent viewer with 503.
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/events?tail=5", timeout=3) as sse1:
            assert sse1.status == 200
            sse1.readline()
            with pytest.raises(urllib.error.HTTPError) as exc_sse2:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/events?tail=5", timeout=3)
            assert exc_sse2.value.code == 503
    finally:
        server.shutdown()
        server.server_close()

    # Non-LAN/non-loopback client IP is rejected with 403 by do_GET.
    import io

    from backpack_brawl_bot.api import live_feed as lf

    srv2 = create_live_feed_server(host="127.0.0.1", port=0, runs_dir=tmp_path)
    try:
        orig_allowed = lf._is_allowed_client_ip
        lf._is_allowed_client_ip = lambda ip: ip == "127.0.0.1"
        try:
            handler = srv2.RequestHandlerClass.__new__(srv2.RequestHandlerClass)
            handler.client_address = ("203.0.113.10", 54321)
            handler.path = "/live"
            handler.command = "GET"
            handler.request_version = "HTTP/1.1"
            handler.headers = {}  # type: ignore[assignment]
            handler.rfile = io.BytesIO()
            handler.wfile = io.BytesIO()
            handler.server = srv2
            handler.requestline = "GET /live HTTP/1.1"
            handler.do_GET()
            raw = handler.wfile.getvalue()
            assert b"403 Forbidden" in raw
            assert b"lan_or_cloudflare_only" in raw
        finally:
            lf._is_allowed_client_ip = orig_allowed
    finally:
        srv2.server_close()


def test_validate_device_serial_rejects_shell_metacharacters() -> None:
    assert _validate_device_serial("emulator-5554") == "emulator-5554"
    assert _validate_device_serial("192.168.1.10:5555") == "192.168.1.10:5555"
    for bad in ("emulator-5554; id", "foo\nbar", "", "bad serial", "-H"):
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


def test_ki01_runner_stops_on_choose_progress_without_get_and_never_taps_upload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """KI-01: Choose Progress with only 'Upload to cloud' readable must stop the run with zero taps on Upload."""
    monkeypatch.setattr("backpack_brawl_bot.automation.runner.time.sleep", lambda _s: None)
    cal = load_calibration()
    catalog = load_catalog()
    frame = np.full((1600, 720, 3), 90, dtype=np.uint8)
    upload_box = OcrBox(text="Upload to Cloud", score=0.98, x=150, y=900, w=200, h=80)

    class _CloudOcr:
        def __call__(self, img: np.ndarray) -> str:
            del img
            return ""

        def detect_boxes(self, img: np.ndarray) -> list[OcrBox]:
            del img
            return [OcrBox(text="Choose Progress", score=0.99, x=200, y=300, w=320, h=50), upload_box]

    class _UnknownRec(BoardRecognizer):
        def classify_screen(self, image: np.ndarray) -> tuple[ScreenState, float]:
            del image
            return ScreenState.UNKNOWN, 0.1

    clicks: list[tuple[int, int]] = []

    class _Ctrl:
        def connect(self) -> bool:
            return True

        def screencap(self) -> np.ndarray:
            return frame

        def click(self, x: int, y: int) -> bool:
            clicks.append((x, y))
            return True

        def drag(self, *args: Any, **kwargs: Any) -> bool:
            del args, kwargs
            return True

        def drag_and_rotate(self, *args: Any, **kwargs: Any) -> bool:
            del args, kwargs
            return True

        def start_app(self, intent: str) -> bool:
            del intent
            return True

        def stop_app(self, package: str) -> bool:
            del package
            return True

    rec = _UnknownRec(cal=cal, templates=TemplateLibrary(), catalog=catalog, ocr_fn=_CloudOcr())
    runner = BotRunner(catalog=catalog, calibration=cal, recognizer=rec, runs_dir=tmp_path)
    report = runner.run_live(
        hero="ronan",
        max_matches=1,
        max_turns=5,
        max_idle_polls=20,
        controller=_Ctrl(),  # type: ignore[arg-type]
        poll_delay_s=0.01,
        collect_rewards=False,
    )
    assert report.stop_reason == "cloud_sync_needs_human"
    upload_x0, upload_x1 = upload_box.x, upload_box.x + upload_box.w
    upload_y0, upload_y1 = upload_box.y, upload_box.y + upload_box.h
    assert not any(upload_x0 <= x <= upload_x1 and upload_y0 <= y <= upload_y1 for x, y in clicks)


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
    # Slot #3 (PM-020 pixel-measured x_frac=0.588 -> x=423 on 720w, y=0.323 -> y=516 on 1600h) must be dragged!
    assert abs(drags[0]["x1"] - int(720 * 0.588)) <= 2
    assert abs(drags[0]["y1"] - int(1600 * 0.323)) <= 2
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


# ---------------------------------------------------------------------------
# 9. Calibrated Fight Stats Items anti-leak, expansion, all-19 hero policies & HERO_SELECT guard
# ---------------------------------------------------------------------------


def test_parse_fight_items_rejects_dropdown_and_stats_and_normalizes_typos() -> None:
    # 1. Open dropdown menu overlay must return [] (zero phantom 'Buffs'/'Debuffs'/'Healing Prevented').
    dropdown_open = [
        OcrBox(text="Stats", score=0.99, x=120, y=540, w=90, h=28),
        OcrBox(text="Buffs", score=0.99, x=120, y=680, w=90, h=28),
        OcrBox(text="Debuffs", score=0.99, x=120, y=750, w=110, h=28),
        OcrBox(text="★ Items", score=0.99, x=120, y=820, w=110, h=28),
        OcrBox(text="Healing Prevented", score=0.99, x=140, y=990, w=200, h=28),
        OcrBox(text="Hits", score=0.99, x=120, y=1050, w=70, h=24),
        OcrBox(text="34", score=0.99, x=480, y=1050, w=40, h=24),
    ]
    assert parse_fight_items_boxes(dropdown_open, frame_height=1600, frame_width=720) == []

    # 2. Pure Stats view (no dropdown box) must also return [].
    stats_only = [
        OcrBox(text="Type", score=0.99, x=50, y=620, w=60, h=24),
        OcrBox(text="Amount", score=0.99, x=450, y=620, w=90, h=24),
        OcrBox(text="Overheal", score=0.99, x=120, y=920, w=120, h=24),
        OcrBox(text="Healing Prevented", score=0.99, x=120, y=985, w=200, h=24),
        OcrBox(text="Attacks Dodged", score=0.99, x=120, y=1240, w=180, h=24),
    ]
    assert parse_fight_items_boxes(stats_only, frame_height=1600, frame_width=720) == []

    # 3. OCR typo 'Infliet Bleed' + bottom row at cy=0.913 + float metric '5.4'.
    items_real = [
        OcrBox(text="★ Items", score=0.99, x=70, y=590, w=100, h=28),
        OcrBox(text="Type", score=0.99, x=50, y=675, w=60, h=24),
        OcrBox(text="Amount", score=0.99, x=450, y=675, w=90, h=24),
        OcrBox(text="Training Blade", score=0.99, x=110, y=740, w=180, h=28),
        OcrBox(text="Remove Stamina", score=0.99, x=110, y=790, w=180, h=24),
        OcrBox(text="5.4", score=0.99, x=470, y=790, w=50, h=24),
        OcrBox(text="Infliet Bleed", score=0.99, x=110, y=840, w=160, h=24),
        OcrBox(text="2", score=0.99, x=470, y=840, w=30, h=24),
        OcrBox(text="Cactus", score=0.99, x=110, y=1400, w=100, h=28),
        OcrBox(text="Gain Thorns", score=0.99, x=110, y=1460, w=140, h=24),
        OcrBox(text="3", score=0.99, x=470, y=1460, w=30, h=24),
    ]
    parsed = parse_fight_items_boxes(items_real, frame_height=1600, frame_width=720)
    assert [it.name for it in parsed] == ["Training Blade", "Cactus"]
    assert parsed[0].debuffs == 2
    assert parsed[0].metrics["remove stamina"] == 5.4
    assert parsed[0].metrics["inflict bleed"] == 2.0
    assert parsed[1].buffs == 3
    assert parsed[1].metrics["gain thorns"] == 3.0


def test_capture_items_expands_collapsed_rows_and_blocks_cross_tab_leak() -> None:
    cal = load_calibration()
    catalog = load_catalog()
    # Real tab brightness frames: left bright = player active, right bright = opponent active.
    left_active = np.full((1600, 720, 3), 25, dtype=np.uint8)
    left_active[140:185, 30:330] = 80
    right_active = np.full((1600, 720, 3), 25, dtype=np.uint8)
    right_active[140:185, 390:690] = 80

    # Sequence of frames returned by screencap():
    # 1. Player Stats (left_active)
    # 2. Opp Stats (right_active)
    # 3. Dropdown open (right_active)
    # 4. Opp ★ Items COLLAPSED (right_active) -> triggers header ▼ expand tap!
    # 5. Opp ★ Items EXPANDED (right_active)
    # 6. Player tab switch attempt #1 STILL right_active (slow SwiftShader) -> MUST RETRY!
    # 7. Player tab switch attempt #2 left_active -> reads real Player ★ Items!
    # 8. Back verification frame
    frames = [
        left_active,
        right_active,
        right_active,
        right_active,
        right_active,
        right_active,
        left_active,
        left_active,
    ]
    seq_boxes = [
        [
            OcrBox(text="Fight statistics", score=0.99, x=260, y=70, w=200, h=35),
            OcrBox(text="Damage dealt: 120", score=0.99, x=140, y=320, w=200, h=28),
            OcrBox(text="Stats", score=0.99, x=120, y=545, w=90, h=28),
            OcrBox(text="18.0s", score=0.99, x=620, y=1530, w=70, h=24),
        ],
        [
            OcrBox(text="Fight statistics", score=0.99, x=260, y=70, w=200, h=35),
            OcrBox(text="Damage dealt: 80", score=0.99, x=140, y=320, w=200, h=28),
            OcrBox(text="Stats", score=0.99, x=120, y=545, w=90, h=28),
            OcrBox(text="18.0s", score=0.99, x=620, y=1530, w=70, h=24),
        ],
        [
            OcrBox(text="Stats", score=0.99, x=120, y=640, w=90, h=28),
            OcrBox(text="★ Items", score=0.99, x=120, y=800, w=110, h=28),
        ],
        # Collapsed Opponent ★ Items (no metric rows yet!)
        [
            OcrBox(text="★ Items", score=0.99, x=120, y=545, w=110, h=28),
            OcrBox(text="Type", score=0.99, x=55, y=625, w=60, h=24),
            OcrBox(text="Amount", score=0.99, x=455, y=625, w=90, h=24),
            OcrBox(text="Welding Torch", score=0.99, x=120, y=700, w=160, h=28),
        ],
        # Expanded Opponent ★ Items (after header chevron tap!)
        [
            OcrBox(text="★ Items", score=0.99, x=120, y=545, w=110, h=28),
            OcrBox(text="Type", score=0.99, x=55, y=625, w=60, h=24),
            OcrBox(text="Amount", score=0.99, x=455, y=625, w=90, h=24),
            OcrBox(text="Welding Torch", score=0.99, x=120, y=700, w=160, h=28),
            OcrBox(text="Damage", score=0.99, x=120, y=755, w=100, h=24),
            OcrBox(text="80", score=0.99, x=470, y=755, w=40, h=24),
        ],
        # Delayed Player tab click #1 (still showing opponent!)
        [
            OcrBox(text="★ Items", score=0.99, x=120, y=545, w=110, h=28),
            OcrBox(text="Welding Torch", score=0.99, x=120, y=700, w=160, h=28),
        ],
        # Confirmed Player tab click #2 (real player item!)
        [
            OcrBox(text="★ Items", score=0.99, x=120, y=545, w=110, h=28),
            OcrBox(text="Type", score=0.99, x=55, y=625, w=60, h=24),
            OcrBox(text="Amount", score=0.99, x=455, y=625, w=90, h=24),
            OcrBox(text="Frost Cleaver", score=0.99, x=120, y=700, w=160, h=28),
            OcrBox(text="Damage", score=0.99, x=120, y=755, w=100, h=24),
            OcrBox(text="120", score=0.99, x=470, y=755, w=45, h=24),
        ],
        [OcrBox(text="Victory!", score=0.99, x=300, y=300, w=160, h=40)],
    ]

    class _SeqOcr:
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

    ctrl = DryRunController(frames=frames, resolution=(720, 1600))
    rec = BoardRecognizer(cal=cal, templates=TemplateLibrary(), catalog=catalog, ocr_fn=_SeqOcr())
    assessment, _g = capture_and_assess_battle_log(
        ctrl,
        rec,
        left_active,
        cal,
        outcome="WIN",
        capture_opponent=True,
        capture_items=True,
        settle_delay_s=0.01,
    )
    assert assessment is not None
    assert assessment.opponent is not None
    assert [(it.name, it.damage) for it in assessment.opponent.items] == [("Welding Torch", 80)]
    assert [(it.name, it.damage) for it in assessment.player.items] == [("Frost Cleaver", 120)]


def test_all_19_heroes_have_contradiction_free_synthesized_policies() -> None:
    catalog = load_catalog()
    for hero_id in sorted(HERO_PROFILES):
        pol = get_hero_policy(hero_id)
        assert pol.hero == hero_id
        assert len(pol.tier_s) >= 15, f"{hero_id} should have rich tier_s"
        assert validate_hero_policy(pol, catalog) == []

    # Dorf keeps mining items safe; Pepper keeps wooden spoon safe.
    dorf_pol = get_hero_policy("dorf")
    assert not dorf_pol.is_junk_storage("rock")
    assert not dorf_pol.is_junk_storage("coal")
    pepper_pol = get_hero_policy("pepper")
    assert pepper_pol.is_tier_s("wooden spoon")
    assert not pepper_pol.is_junk_board("wooden spoon")


def test_parse_fight_items_fuzzy_typo_merged_percent_and_idempotent_buffs() -> None:
    boxes = [
        OcrBox(text="★ Items", score=0.99, x=70, y=590, w=100, h=28),
        OcrBox(text="Type", score=0.99, x=50, y=675, w=60, h=24),
        OcrBox(text="Amount", score=0.99, x=450, y=675, w=90, h=24),
        OcrBox(text="Excalibur", score=0.99, x=110, y=740, w=140, h=28),
        OcrBox(text="Darnage", score=0.99, x=110, y=790, w=110, h=24),
        OcrBox(text="1.2K 65%", score=0.99, x=470, y=790, w=90, h=24),
        OcrBox(text="Gain Thorns", score=0.99, x=110, y=840, w=130, h=24),
        OcrBox(text="5", score=0.99, x=470, y=840, w=30, h=24),
        # Duplicate OCR box for same metric row must not double-count buffs!
        OcrBox(text="Gain Thorns", score=0.98, x=112, y=842, w=130, h=24),
        OcrBox(text="5", score=0.98, x=472, y=842, w=30, h=24),
    ]
    parsed = parse_fight_items_boxes(boxes, frame_height=1600, frame_width=720)
    assert len(parsed) == 1
    assert parsed[0].name == "Excalibur"
    assert parsed[0].damage == 1200
    assert parsed[0].buffs == 5


def test_hero_select_aborts_on_locked_hero_unlock_button_and_confirm_cap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("backpack_brawl_bot.automation.runner.time.sleep", lambda _s: None)
    cal = load_calibration()
    catalog = load_catalog()
    frame = np.zeros((1600, 720, 3), dtype=np.uint8)

    class _HeroSelectRec(BoardRecognizer):
        def classify_screen(self, image: np.ndarray) -> tuple[ScreenState, float]:
            del image
            return ScreenState.HERO_SELECT, 0.98

    # Case 1 (C2): Locked hero shows name in top banner but bottom button says "Unlock 900".
    class _LockedOcr:
        def __call__(self, img: np.ndarray) -> str:
            del img
            return ""

        def detect_boxes(self, img: np.ndarray) -> list[OcrBox]:
            del img
            return [
                OcrBox(text="Celeste", score=0.99, x=300, y=120, w=120, h=36),
                OcrBox(text="Unlock", score=0.99, x=280, y=1480, w=120, h=40),
                OcrBox(text="900", score=0.99, x=410, y=1480, w=60, h=40),
            ]

    ctrl1 = DryRunController(frames=[frame] * 5, resolution=(720, 1600))
    rec1 = _HeroSelectRec(cal=cal, templates=TemplateLibrary(), catalog=catalog, ocr_fn=_LockedOcr())
    runner1 = BotRunner(catalog=catalog, calibration=cal, recognizer=rec1, runs_dir=tmp_path)
    res1 = runner1.run_live(
        controller=ctrl1, max_matches=1, max_turns=5, poll_delay_s=0.01, hero="celeste", collect_rewards=False
    )
    assert res1.stop_reason == "hero_locked_or_not_play:celeste"
    # Zero clicks on hero_play center zone (200 <= x <= 520, y > 1400); only bottom-left Back (x < 120) allowed!
    assert not [
        g for g in ctrl1.gesture_log if g["op"] == "click" and 200 <= g["x"] <= 520 and g["y"] > 1400
    ]

    # Case 2 (W1): Banner never switches to requested hero -> aborts after 3 attempts, never clicks Play!
    class _StuckBannerOcr:
        def __call__(self, img: np.ndarray) -> str:
            del img
            return ""

        def detect_boxes(self, img: np.ndarray) -> list[OcrBox]:
            del img
            return [
                OcrBox(text="Ronan", score=0.99, x=300, y=120, w=120, h=36),
                OcrBox(text="Skara", score=0.99, x=400, y=700, w=100, h=36),
                OcrBox(text="Play", score=0.99, x=310, y=1480, w=100, h=40),
            ]

    ctrl2 = DryRunController(frames=[frame] * 12, resolution=(720, 1600))
    rec2 = _HeroSelectRec(cal=cal, templates=TemplateLibrary(), catalog=catalog, ocr_fn=_StuckBannerOcr())
    runner2 = BotRunner(catalog=catalog, calibration=cal, recognizer=rec2, runs_dir=tmp_path)
    res2 = runner2.run_live(
        controller=ctrl2, max_matches=1, max_turns=5, poll_delay_s=0.01, hero="skara", collect_rewards=False
    )
    assert res2.stop_reason == "hero_select_unconfirmed:skara"
    assert not [g for g in ctrl2.gesture_log if g["op"] == "click" and g["y"] > 1400]


def test_battle_log_already_on_items_zero_gestures_still_captures_player_items() -> None:
    """C1 regression: even when opponent ★ Items takes 0 gestures (already expanded), player tab must be visited."""
    cal = load_calibration()
    catalog = load_catalog()
    left_active = np.full((1600, 720, 3), 25, dtype=np.uint8)
    left_active[140:185, 30:330] = 80
    right_active = np.full((1600, 720, 3), 25, dtype=np.uint8)
    right_active[140:185, 390:690] = 80

    # 1: Player Stats, 2: Opp already on ★ Items (expanded, 0 gestures!), 3: Player tab ★ Items, 4: Back
    frames = [left_active, right_active, left_active, left_active]
    seq_boxes = [
        [
            OcrBox(text="Fight statistics", score=0.99, x=260, y=70, w=200, h=35),
            OcrBox(text="Damage dealt: 90", score=0.99, x=140, y=320, w=200, h=28),
            OcrBox(text="Stats", score=0.99, x=120, y=545, w=90, h=28),
            OcrBox(text="15.0s", score=0.99, x=620, y=1530, w=70, h=24),
        ],
        [
            OcrBox(text="Fight statistics", score=0.99, x=260, y=70, w=200, h=35),
            OcrBox(text="Damage dealt: 40", score=0.99, x=140, y=320, w=200, h=28),
            OcrBox(text="★ Items", score=0.99, x=120, y=545, w=110, h=28),
            OcrBox(text="Type", score=0.99, x=55, y=625, w=60, h=24),
            OcrBox(text="Amount", score=0.99, x=455, y=625, w=90, h=24),
            OcrBox(text="Cinderstaff", score=0.99, x=120, y=700, w=160, h=28),
            OcrBox(text="Damage", score=0.99, x=120, y=755, w=100, h=24),
            OcrBox(text="40", score=0.99, x=470, y=755, w=40, h=24),
        ],
        [
            OcrBox(text="★ Items", score=0.99, x=120, y=545, w=110, h=28),
            OcrBox(text="Type", score=0.99, x=55, y=625, w=60, h=24),
            OcrBox(text="Amount", score=0.99, x=455, y=625, w=90, h=24),
            OcrBox(text="Frost Cleaver", score=0.99, x=120, y=700, w=160, h=28),
            OcrBox(text="Damage", score=0.99, x=120, y=755, w=100, h=24),
            OcrBox(text="90", score=0.99, x=470, y=755, w=40, h=24),
        ],
        [OcrBox(text="Victory!", score=0.99, x=300, y=300, w=160, h=40)],
    ]

    class _SeqOcr:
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

    ctrl = DryRunController(frames=frames, resolution=(720, 1600))
    rec = BoardRecognizer(cal=cal, templates=TemplateLibrary(), catalog=catalog, ocr_fn=_SeqOcr())
    assessment, _g = capture_and_assess_battle_log(
        ctrl, rec, left_active, cal, outcome="WIN", capture_opponent=True, capture_items=True, settle_delay_s=0.01
    )
    assert assessment is not None
    assert assessment.opponent is not None
    assert [(it.name, it.damage) for it in assessment.opponent.items] == [("Cinderstaff", 40)]
    assert [(it.name, it.damage) for it in assessment.player.items] == [("Frost Cleaver", 90)]


def test_free_rotation_hero_popup_aborts_as_unowned_trial_never_plays_or_buys(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("backpack_brawl_bot.automation.runner.time.sleep", lambda _s: None)
    cal = load_calibration()
    catalog = load_catalog()
    frame = np.zeros((1600, 720, 3), dtype=np.uint8)

    class _PopupOnceRec(BoardRecognizer):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            self.calls = 0

        def classify_screen(self, image: np.ndarray) -> tuple[ScreenState, float]:
            del image
            self.calls += 1
            return (ScreenState.POPUP, 0.90) if self.calls == 1 else (ScreenState.HOME, 0.95)

    class _RotationPopupOcr:
        def __call__(self, img: np.ndarray) -> str:
            del img
            return ""

        def detect_boxes(self, img: np.ndarray) -> list[OcrBox]:
            del img
            return [
                OcrBox(text="Tink", score=0.99, x=300, y=540, w=120, h=36),
                OcrBox(text="Buy hero", score=0.99, x=140, y=960, w=160, h=48),
                OcrBox(text="Play", score=0.99, x=410, y=960, w=140, h=48),
            ]

    ctrl = DryRunController(frames=[frame] * 4, resolution=(720, 1600))
    rec = _PopupOnceRec(cal=cal, templates=TemplateLibrary(), catalog=catalog, ocr_fn=_RotationPopupOcr())
    runner = BotRunner(catalog=catalog, calibration=cal, recognizer=rec, runs_dir=tmp_path)
    res = runner.run_live(
        controller=ctrl,
        max_matches=1,
        max_turns=1,
        max_idle_polls=1,
        poll_delay_s=0.01,
        hero="tink",
        collect_rewards=False,
    )
    assert res.stop_reason == "hero_unowned_trial:tink"
    clicks = [g for g in ctrl.gesture_log if g["op"] == "click"]
    # Must NEVER click Buy hero (220, 984) or Play (480, 984); only backdrop/Back clicks allowed!
    assert not [c for c in clicks if 120 <= c["x"] <= 600 and 850 <= c["y"] <= 1150]


def test_unowned_hero_below_not_owned_divider_skips_cleanly_without_clicking_tile_or_play(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("backpack_brawl_bot.automation.runner.time.sleep", lambda _s: None)
    cal = load_calibration()
    catalog = load_catalog()
    frame = np.zeros((1600, 720, 3), dtype=np.uint8)

    class _HeroSelectRec(BoardRecognizer):
        def classify_screen(self, image: np.ndarray) -> tuple[ScreenState, float]:
            del image
            return ScreenState.HERO_SELECT, 0.98

    class _NotOwnedOcr:
        def __call__(self, img: np.ndarray) -> str:
            del img
            return ""

        def detect_boxes(self, img: np.ndarray) -> list[OcrBox]:
            del img
            return [
                OcrBox(text="Ronan", score=0.99, x=300, y=120, w=120, h=36),
                OcrBox(text="Not owned", score=0.99, x=280, y=1160, w=160, h=32),
                OcrBox(text="Celeste", score=0.99, x=80, y=1320, w=110, h=32),
                OcrBox(text="Play", score=0.99, x=310, y=1480, w=100, h=40),
            ]

    # 1. Visible below 'Not owned' divider (Celeste) -> immediate graceful skip!
    ctrl1 = DryRunController(frames=[frame] * 4, resolution=(720, 1600))
    rec1 = _HeroSelectRec(cal=cal, templates=TemplateLibrary(), catalog=catalog, ocr_fn=_NotOwnedOcr())
    res1 = BotRunner(catalog=catalog, calibration=cal, recognizer=rec1, runs_dir=tmp_path).run_live(
        controller=ctrl1, max_matches=1, max_turns=5, poll_delay_s=0.0, hero="celeste", collect_rewards=False
    )
    assert res1.stop_reason == "hero_unowned:celeste"
    assert [g for g in ctrl1.gesture_log if g["op"] == "click"] == []

    # 2. Off-screen below 'Not owned' divider (Kragg: not in owned grid, no calibrated slot) -> skip!
    ctrl2 = DryRunController(frames=[frame] * 4, resolution=(720, 1600))
    res2 = BotRunner(catalog=catalog, calibration=cal, recognizer=rec1, runs_dir=tmp_path).run_live(
        controller=ctrl2, max_matches=1, max_turns=5, poll_delay_s=0.0, hero="kragg", collect_rewards=False
    )
    assert res2.stop_reason == "hero_unowned:kragg"
    assert [g for g in ctrl2.gesture_log if g["op"] == "click"] == []


def test_pm032_optional_bottom_sheet_dismisses_while_forced_update_taps_update() -> None:
    """Opus R6 C1: optional Play Flexible Update bottom sheet dismisses once; forced update taps Update."""
    from backpack_brawl_bot.automation.runner import _handle_unknown_screen

    frame = np.zeros((2400, 1080, 3), dtype=np.uint8)

    class _BoxesOcr:
        def __init__(self, boxes: list[OcrBox]) -> None:
            self._boxes = boxes
            self.ocr_fn = self

        def __call__(self, img: np.ndarray) -> str:
            del img
            return ""

        def detect_boxes(self, img: np.ndarray) -> list[OcrBox]:
            del img
            return self._boxes

    # 1. Optional Play Flexible Update bottom sheet AFTER 5 boot loading polls -> dismiss via scrim/close tap!
    opt_boxes = [
        OcrBox(text="Google Play", score=0.99, x=80, y=1380, w=240, h=48),
        OcrBox(text="Update available", score=0.99, x=80, y=1480, w=320, h=48),
        OcrBox(text="Backpack Brawl", score=0.99, x=80, y=1580, w=300, h=44),
        OcrBox(text="Update", score=0.99, x=300, y=2120, w=480, h=80),
    ]
    ctrl1 = DryRunController(frames=[frame], resolution=(1080, 2400))
    act1, _, _ = _handle_unknown_screen(
        frame, _BoxesOcr(opt_boxes), ctrl1, idle_polls=6, optional_update_dismiss_attempts=0
    )
    assert act1 == "dismiss_optional_update"

    # 2. If 2 dismiss attempts failed to clear it, fall through to Update (zero infinite loop!).
    ctrl2 = DryRunController(frames=[frame], resolution=(1080, 2400))
    act2, _, _ = _handle_unknown_screen(
        frame, _BoxesOcr(opt_boxes), ctrl2, idle_polls=8, optional_update_dismiss_attempts=2
    )
    assert act2 == "ocr_tap:Update"

    # 3. Full-screen Play Core IMMEDIATE forced update (top-half text + "To use this app") -> Update immediately!
    forced_boxes = [
        OcrBox(text="Google Play", score=0.99, x=80, y=220, w=240, h=48),
        OcrBox(text="Update available", score=0.99, x=80, y=340, w=320, h=48),
        OcrBox(text="Backpack Brawl", score=0.99, x=80, y=460, w=300, h=44),
        OcrBox(text="To use this app, download the latest version", score=0.99, x=80, y=560, w=720, h=44),
        OcrBox(text="Update", score=0.99, x=300, y=2120, w=480, h=80),
    ]
    ctrl3 = DryRunController(frames=[frame], resolution=(1080, 2400))
    act3, _, _ = _handle_unknown_screen(frame, _BoxesOcr(forced_boxes), ctrl3, idle_polls=0)
    assert act3 == "ocr_tap:Update"


def test_pm034_popup_optional_update_taps_not_now_never_update(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """PM-034: In-game 'New update! [Not now] [Update]' POPUP taps Not now, never Update."""
    monkeypatch.setattr("backpack_brawl_bot.automation.runner.time.sleep", lambda _s: None)
    cal = load_calibration()
    catalog = load_catalog()
    frame = np.zeros((1600, 720, 3), dtype=np.uint8)

    class _PopupOnceRec(BoardRecognizer):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            self.calls = 0

        def classify_screen(self, image: np.ndarray) -> tuple[ScreenState, float]:
            del image
            self.calls += 1
            return (ScreenState.POPUP, 0.85) if self.calls == 1 else (ScreenState.HOME, 0.95)

    class _OptUpdatePopupOcr:
        def __call__(self, img: np.ndarray) -> str:
            del img
            return ""

        def detect_boxes(self, img: np.ndarray) -> list[OcrBox]:
            del img
            return [
                OcrBox(text="New update!", score=0.99, x=220, y=540, w=260, h=40),
                OcrBox(text="8.0.2 is available!", score=0.99, x=180, y=620, w=340, h=40),
                OcrBox(text="Not now", score=0.99, x=130, y=900, w=180, h=60),
                OcrBox(text="Update", score=0.99, x=420, y=900, w=180, h=60),
            ]

    ctrl = DryRunController(frames=[frame] * 3, resolution=(720, 1600))
    rec = _PopupOnceRec(cal=cal, templates=TemplateLibrary(), catalog=catalog, ocr_fn=_OptUpdatePopupOcr())
    BotRunner(catalog=catalog, calibration=cal, recognizer=rec, runs_dir=tmp_path).run_live(
        controller=ctrl, max_matches=1, max_turns=1, max_idle_polls=1, poll_delay_s=0.01, collect_rewards=False
    )
    clicks = [g for g in ctrl.gesture_log if g["op"] == "click"]
    assert clicks, "Expected Not now click on optional update POPUP"
    assert clicks[0]["x"] == 220 and clicks[0]["y"] == 930


def test_pm035_stuck_loading_uses_wall_clock_and_protects_downloading() -> None:
    """PM-035: Wall-clock >=210s recovers GAIN12 'Stuck loading?' without aborting '% Downloading...'."""
    from backpack_brawl_bot.automation.runner import _handle_unknown_screen

    frame = np.zeros((2400, 1080, 3), dtype=np.uint8)

    class _BoxesOcr:
        def __init__(self, boxes: list[OcrBox]) -> None:
            self._boxes = boxes
            self.ocr_fn = self

        def __call__(self, img: np.ndarray) -> str:
            del img
            return ""

        def detect_boxes(self, img: np.ndarray) -> list[OcrBox]:
            del img
            return self._boxes

    stuck_boxes = [
        OcrBox(text="Loading..", score=0.99, x=420, y=1800, w=240, h=48),
        OcrBox(text="Stuck loading?", score=0.99, x=400, y=2100, w=280, h=44),
    ]
    # Under 240s (normal SwiftShader cold boot takes ~201-220s) -> keep waiting cleanly!
    ctrl1 = DryRunController(frames=[frame], resolution=(1080, 2400))
    act1, _, _ = _handle_unknown_screen(
        frame, _BoxesOcr(stuck_boxes), ctrl1, idle_polls=5, loading_elapsed_s=220.0
    )
    assert act1 == "loading_wait"

    # At >= 240s wall-clock (PM-058, even with idle_polls=6) -> force-relaunch!
    ctrl2 = DryRunController(frames=[frame], resolution=(1080, 2400))
    act2, _, _ = _handle_unknown_screen(
        frame, _BoxesOcr(stuck_boxes), ctrl2, idle_polls=6, loading_elapsed_s=245.0
    )
    assert act2 == "relaunch_app"

    # Active Downloading... must NEVER be aborted even at >= 400s!
    dl_boxes = [
        OcrBox(text="45% Downloading...", score=0.99, x=320, y=1800, w=400, h=48),
        OcrBox(text="Stuck loading?", score=0.99, x=400, y=2100, w=280, h=44),
    ]
    ctrl3 = DryRunController(frames=[frame], resolution=(1080, 2400))
    act3, _, _ = _handle_unknown_screen(
        frame, _BoxesOcr(dl_boxes), ctrl3, idle_polls=12, loading_elapsed_s=420.0
    )
    assert act3 == "loading_wait"


def test_pm055_boon_modal_reclicks_choose_once_when_still_visible() -> None:
    """PM-055: When first Boon Choose tap is dropped, re-click verified Choose button once cleanly."""
    from unittest.mock import MagicMock

    from backpack_brawl_bot.automation.actions import BackpackShopTurnAction
    from backpack_brawl_bot.models import load_catalog
    from backpack_brawl_bot.models.schemas import GameState, GridState, ScreenState

    cal = load_calibration()
    cat = load_catalog()
    fh, fw = cal.resolution.height, cal.resolution.width
    boon_frame = np.zeros((fh, fw, 3), dtype=np.uint8)
    shop_frame = np.full((fh, fw, 3), 25, dtype=np.uint8)

    boon_boxes = [
        OcrBox(text="Choose a Boon", score=0.99, x=240, y=180, w=240, h=40),
        OcrBox(text="Poison Thorns", score=0.98, x=100, y=420, w=160, h=36),
        OcrBox(text="Choose", score=0.99, x=120, y=620, w=120, h=44),
        OcrBox(text="Regeneration", score=0.98, x=440, y=420, w=160, h=36),
        OcrBox(text="Choose", score=0.99, x=460, y=620, w=120, h=44),
    ]
    call_n = {"ocr": 0}

    class _BoonOcr:
        def detect_boxes(self, img: np.ndarray) -> list[OcrBox]:
            del img
            call_n["ocr"] += 1
            # First detect (modal detection) + second detect (post-click still stuck) -> Boon still open.
            return boon_boxes if call_n["ocr"] <= 2 else []

    ctrl = MagicMock()
    ctrl.screencap.side_effect = [boon_frame, shop_frame, shop_frame]
    rec = MagicMock()
    rec.ocr_fn = _BoonOcr()

    act = BackpackShopTurnAction(
        controller=ctrl,
        recognizer=rec,
        catalog=cat,
        calibration=cal,
        hero="mycella",
        settle_delay_s=0.01,
    )
    act._sleep = lambda _s: None  # type: ignore[method-assign]
    init_state = GameState(
        screen=ScreenState.SHOP,
        hero="mycella",
        round_num=11,
        gold=82,
        lives=3,
        grid=GridState(rows=6, cols=9, unlocked_mask=[[True] * 9 for _ in range(6)], placed_items=[]),
        shop_offers=[],
    )
    ops: list[dict] = []
    act._handle_preturn_relic_or_boon(
        boon_frame,
        init_state,
        cal,
        0,
        ops,
        lambda _r, _f: init_state,
    )
    assert [op["kind"] for op in ops] == ["choose_boon", "choose_boon_retry"]
    assert ctrl.click.call_count == 2


def test_pm057_mid_shop_android_anr_dismisses_wait_before_dimmed_modal_check(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """PM-057: _dismiss_dimmed_modal_if_open must detect Android ANR white card and tap 'Wait' immediately."""
    from unittest.mock import MagicMock

    from backpack_brawl_bot.automation.actions import BackpackShopTurnAction
    from backpack_brawl_bot.models import load_catalog

    monkeypatch.setattr("backpack_brawl_bot.automation.storage_ops.time.sleep", lambda _s: None)
    cal = load_calibration()
    fh, fw = cal.resolution.height, cal.resolution.width
    anr_frame = np.full((fh, fw, 3), 240, dtype=np.uint8)  # Bright Material white ANR card across center band
    clean_frame = np.full((fh, fw, 3), 130, dtype=np.uint8)  # Normal shop brightness (not dimmed)

    class _AnrOcr:
        def detect_boxes(self, img: np.ndarray) -> list[OcrBox]:
            del img
            return [
                OcrBox(text="Backpack Brawl isn't responding", score=0.99, x=140, y=1040, w=760, h=48),
                OcrBox(text="Close app", score=0.99, x=180, y=1180, w=240, h=48),
                OcrBox(text="Wait", score=0.99, x=220, y=1304, w=200, h=48),
            ]

    ctrl = MagicMock()
    ctrl.screencap.return_value = clean_frame
    rec = MagicMock()
    rec.ocr_fn = _AnrOcr()
    act = BackpackShopTurnAction(
        controller=ctrl,
        recognizer=rec,
        catalog=load_catalog(),
        calibration=cal,
        hero="mycella",
        settle_delay_s=0.01,
    )
    ops: list[dict] = []
    out = act._dismiss_dimmed_modal_if_open(anr_frame, ops)
    assert out is clean_frame
    assert ops == [{"kind": "dismiss_android_anr", "button": "wait"}]
    ctrl.click.assert_called_once_with(320, 1328)

    # Opus R9 C1: If OCR drops 'Wait' on an ANR dialog, must return None (NEVER tap 'Close app'!).
    from backpack_brawl_bot.automation.storage_vision import detect_android_anr_dismiss_point

    class _MissingWaitAnrOcr:
        def detect_boxes(self, img: np.ndarray) -> list[OcrBox]:
            del img
            return [
                OcrBox(text="Backpack Brawl isn't responding", score=0.99, x=140, y=1040, w=760, h=48),
                OcrBox(text="Close app", score=0.99, x=180, y=1180, w=240, h=48),
            ]

    assert detect_android_anr_dismiss_point(anr_frame, _MissingWaitAnrOcr()) is None


def test_pm068_dynamic_unique_modal_sprite_centers() -> None:
    """PM-068: _detect_reward_modal_slots_x locates shifted narrow Unique sprites on matte brown card & falls back on blank frames."""
    from backpack_brawl_bot.automation.shop_ops import _detect_reward_modal_slots_x

    fh, fw = 2400, 1080
    # Blank black frame -> returns () (falls back cleanly to static coordinates).
    assert _detect_reward_modal_slots_x(np.zeros((fh, fw, 3), dtype=np.uint8), is_unique_modal=True) == ()

    # Matte dark-brown card (BGR ~48, 52, 65) with 3 shifted sprites at x=0.33, 0.56, 0.72.
    card = np.full((fh, fw, 3), (48, 52, 65), dtype=np.uint8)
    for cx_f, half_w in ((0.335, 95), (0.560, 40), (0.725, 55)):
        cx = int(fw * cx_f)
        card[int(fh * 0.29) : int(fh * 0.36), cx - half_w : cx + half_w] = (90, 175, 220)
    xs = _detect_reward_modal_slots_x(card, is_unique_modal=True)
    assert len(xs) == 3
    assert abs(xs[0] - 0.335) < 0.015
    assert abs(xs[1] - 0.560) < 0.015
    assert abs(xs[2] - 0.725) < 0.015


def test_unique_modal_not_falsely_confirmed_by_fight_button_and_falls_back_to_storage() -> None:
    """When Fight! is visible alongside 'Choose a Unique', board rejection must retry into Storage."""
    from backpack_brawl_bot.automation.actions import BackpackShopTurnAction
    from backpack_brawl_bot.models import load_catalog

    cal = load_calibration()
    frame = np.full((1600, 720, 3), 25, dtype=np.uint8)
    # Call 0: initial top header -> "Fight! Choose a Unique"
    # Call 1: post-board-drag check -> still "Fight! Choose a Unique" (board rejected 1x4 Unique!)
    # Call 2: post-Storage-drag check -> "Fight! Shop" (modal closed cleanly!)
    ocr_plan = [
        [
            OcrBox(text="Fight!", score=0.99, x=520, y=40, w=120, h=40),
            OcrBox(text="Choose a Unique", score=0.99, x=180, y=320, w=280, h=40),
        ],
        [
            OcrBox(text="Fight!", score=0.99, x=520, y=40, w=120, h=40),
            OcrBox(text="Choose a Unique", score=0.99, x=180, y=320, w=280, h=40),
        ],
        [
            OcrBox(text="Fight!", score=0.99, x=520, y=40, w=120, h=40),
            OcrBox(text="Shop", score=0.99, x=300, y=120, w=100, h=30),
        ],
    ]
    call_idx = {"i": 0}

    class _SeqOcr:
        def __call__(self, _crop: np.ndarray) -> str:
            return ""

        def detect_boxes(self, _img: np.ndarray) -> list[OcrBox]:
            idx = min(call_idx["i"], len(ocr_plan) - 1)
            call_idx["i"] += 1
            return ocr_plan[idx]

    rec = BoardRecognizer(cal=cal, templates=TemplateLibrary(), ocr_fn=_SeqOcr())
    ctrl = DryRunController(frames=[frame] * 6, resolution=(720, 1600))
    mask = [[True] * 9 for _ in range(6)]
    state = GameState(
        screen=ScreenState.SHOP,
        gold=16,
        round_num=9,
        lives=4,
        trophies=5,
        grid=GridState(rows=6, cols=9, unlocked_mask=mask),
        shop_offers=[],
    )
    act = BackpackShopTurnAction(
        recognizer=rec,
        catalog=load_catalog(),
        calibration=cal,
        controller=ctrl,
        hero="chana",
        settle_delay_s=0.0,
    )
    ops: list[dict[str, Any]] = []
    act._handle_preturn_relic_or_boon(
        frame, state, cal.scale_to(1600, 720), 0, ops, lambda _r, _f: state
    )
    drags = [g for g in ctrl.gesture_log if g.get("op") == "drag"]
    assert len(drags) == 2, f"Expected board drag + Storage fallback drag, got {drags}"
    # Second drag must target the Storage tray (bottom strip, y >= 85% of frame height).
    assert drags[1]["y2"] >= int(1600 * 0.85)
