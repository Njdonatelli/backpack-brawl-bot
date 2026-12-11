"""Tests for MaaFramework automation, DryRunController, BotRunner, and CLI."""

from __future__ import annotations

import json
from pathlib import Path

from maa.resource import Resource
from typer.testing import CliRunner

from backpack_brawl_bot.automation.actions import (
    BackpackMenuAction,
    BackpackShopTurnAction,
    BackpackStateRecognition,
)
from backpack_brawl_bot.automation.controller import DryRunController
from backpack_brawl_bot.automation.runner import BotRunner
from backpack_brawl_bot.cli import app
from backpack_brawl_bot.models import load_catalog
from backpack_brawl_bot.vision import (
    BoardRecognizer,
    TemplateLibrary,
    load_calibration,
    load_templates,
)


def test_maa_resource_loads_ranked_loop_and_registers_custom_handlers() -> None:
    resource = Resource()
    job = resource.post_bundle(Path("assets/maa_resource")).wait()
    assert job.succeeded

    catalog = load_catalog()
    calibration = load_calibration(Path("config/calibration_1080x2400.yaml"))
    templates = load_templates(Path("assets/templates"))
    recognizer = BoardRecognizer(cal=calibration, templates=templates)
    ctrl = DryRunController()

    reco = BackpackStateRecognition(recognizer=recognizer)
    shop_action = BackpackShopTurnAction(
        recognizer=recognizer,
        catalog=catalog,
        calibration=calibration,
        controller=ctrl,
    )
    menu_action = BackpackMenuAction(calibration=calibration, controller=ctrl)

    assert resource.register_custom_recognition("BackpackStateRecognition", reco)
    assert resource.register_custom_action("BackpackShopTurnAction", shop_action)
    assert resource.register_custom_action("BackpackMenuAction", menu_action)


def test_dry_run_controller_records_drag_and_rotate() -> None:
    ctrl = DryRunController()
    assert ctrl.connect()
    assert ctrl.drag_and_rotate(100, 200, 300, 400, rotation_steps=3, tap_x=850, tap_y=1250)
    assert len(ctrl.gesture_log) == 2
    entry = ctrl.gesture_log[1]
    assert entry["op"] == "drag_and_rotate"
    assert entry["rotation_steps"] == 3
    assert entry["tap_x"] == 850


def test_bot_runner_dry_run_writes_jsonl(tmp_path: Path) -> None:
    catalog = load_catalog()
    calibration = load_calibration(Path("config/calibration_1080x2400.yaml"))
    templates = load_templates(Path("assets/templates"))
    recognizer = BoardRecognizer(cal=calibration, templates=templates)
    runner = BotRunner(
        catalog=catalog,
        calibration=calibration,
        recognizer=recognizer,
        runs_dir=tmp_path,
    )
    report = runner.run_dry(max_matches=1, max_turns=2)
    assert report.mode == "dry_run"
    assert report.turns_executed == 2
    assert report.log_path.exists()
    lines = report.log_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2
    parsed = json.loads(lines[0])
    assert parsed["mode"] == "dry_run"


def test_cli_commands_via_runner(tmp_path: Path) -> None:
    cli_runner = CliRunner()

    res_demo = cli_runner.invoke(app, ["solve-demo", "--time-limit", "1.0"])
    assert res_demo.exit_code == 0
    assert "Status:" in res_demo.stdout
    assert "Star hits:" in res_demo.stdout

    cal_out = tmp_path / "cal.png"
    res_cal = cli_runner.invoke(app, ["calibrate", "--out", str(cal_out)])
    assert res_cal.exit_code == 0
    assert cal_out.exists()

    res_run = cli_runner.invoke(app, ["run", "--dry-run", "--max-turns", "1"])
    assert res_run.exit_code == 0
    assert "Run complete (dry_run):" in res_run.stdout

    res_doc = cli_runner.invoke(app, ["doctor"])
    assert res_doc.exit_code == 0
    assert "Python:" in res_doc.stdout
    assert "AVD list:" in res_doc.stdout


def test_iterative_shop_loop_buys_into_storage_and_solves() -> None:
    from backpack_brawl_bot.models import (
        Coord,
        GameState,
        GridState,
        PlacedItem,
        ScreenState,
        ShopOffer,
    )

    cal = load_calibration()
    catalog = load_catalog()
    ctrl = DryRunController()
    recognizer = BoardRecognizer(cal=cal, templates=TemplateLibrary())
    action = BackpackShopTurnAction(
        recognizer=recognizer,
        catalog=catalog,
        calibration=cal,
        controller=ctrl,
        max_shop_steps=2,
        settle_delay_s=0.0,
    )
    state = GameState(
        screen=ScreenState.SHOP,
        round_num=1,
        gold=5,
        lives=5,
        trophies=0,
        grid=GridState(
            rows=5,
            cols=7,
            unlocked_mask=[[True] * 7 for _ in range(5)],
            placed_items=[
                PlacedItem(
                    instance_id="s1",
                    item_id="wooden_sword",
                    origin=Coord(row=0, col=0),
                    rotation=0,
                )
            ],
            storage_items=[],
        ),
        shop_offers=[
            ShopOffer(slot_index=0, item_id="whetstone", cost=3, confidence=0.95),
        ],
    )
    summary = action.execute_turn(state)
    assert summary["buys"] >= 1
    assert summary["ops_count"] >= 2
    assert any(g["op"] == "drag" for g in ctrl.gesture_log)
    assert any(g["op"] == "click" for g in ctrl.gesture_log)


def test_unknown_screen_ocr_recovery_and_match_completion(tmp_path: Path) -> None:
    import numpy as np

    from backpack_brawl_bot.automation.runner import _handle_unknown_screen
    from backpack_brawl_bot.vision.ocr import OcrBox

    cal = load_calibration()
    ctrl = DryRunController()
    frame = np.zeros((1600, 720, 3), dtype=np.uint8)

    class _MockOcr:
        def detect_boxes(
            self, image: np.ndarray, offset_xy: tuple[int, int] = (0, 0)
        ) -> list[OcrBox]:
            del image, offset_xy
            return [
                OcrBox(text="Victory!", score=0.99, x=200, y=200, w=200, h=60),
                OcrBox(text="Claim", score=0.98, x=260, y=1300, w=200, h=80),
            ]

        def __call__(self, crop: np.ndarray) -> str:
            del crop
            return ""

    rec = BoardRecognizer(cal=cal, templates=TemplateLibrary(), ocr_fn=_MockOcr())
    act, is_end, texts = _handle_unknown_screen(frame, rec, ctrl, idle_polls=1)
    assert act == "ocr_tap:Claim"
    assert is_end is True
    assert texts == ["Victory!", "Claim"]
    assert ctrl.gesture_log[-1] == {"op": "click", "x": 360, "y": 1340}

    class _CloudOcr(_MockOcr):
        def detect_boxes(
            self, image: np.ndarray, offset_xy: tuple[int, int] = (0, 0)
        ) -> list[OcrBox]:
            del image, offset_xy
            return [
                OcrBox(text="Choose Progress", score=0.99, x=200, y=200, w=200, h=60),
                OcrBox(text="Get from Cloud", score=0.98, x=150, y=1000, w=200, h=80),
            ]

    rec_cloud = BoardRecognizer(cal=cal, templates=TemplateLibrary(), ocr_fn=_CloudOcr())
    act_c, is_end_c, texts_c = _handle_unknown_screen(frame, rec_cloud, ctrl, idle_polls=1)
    assert act_c == "cloud_sync:Get from Cloud"
    assert is_end_c is False
    assert "Get from Cloud" in texts_c

    class _UploadFirstOcr(_MockOcr):
        def detect_boxes(
            self, image: np.ndarray, offset_xy: tuple[int, int] = (0, 0)
        ) -> list[OcrBox]:
            del image, offset_xy
            return [
                OcrBox(text="Choose Progress", score=0.99, x=200, y=200, w=200, h=60),
                OcrBox(text="Upload to Cloud", score=0.98, x=150, y=900, w=200, h=80),
                OcrBox(text="Get from Cloud", score=0.98, x=150, y=1000, w=200, h=80),
            ]

    rec_up = BoardRecognizer(cal=cal, templates=TemplateLibrary(), ocr_fn=_UploadFirstOcr())
    act_u, _, _ = _handle_unknown_screen(frame, rec_up, ctrl, idle_polls=1)
    assert act_u == "cloud_sync:Get from Cloud"
    assert ctrl.gesture_log[-1]["y"] == 1040

    class _UploadOnlyOcr(_MockOcr):
        def detect_boxes(
            self, image: np.ndarray, offset_xy: tuple[int, int] = (0, 0)
        ) -> list[OcrBox]:
            del image, offset_xy
            return [
                OcrBox(text="Choose Progress", score=0.99, x=200, y=200, w=200, h=60),
                OcrBox(text="Upload to Cloud", score=0.98, x=150, y=900, w=200, h=80),
            ]

    clicks_before = len(ctrl.gesture_log)
    rec_only = BoardRecognizer(cal=cal, templates=TemplateLibrary(), ocr_fn=_UploadOnlyOcr())
    act_o, _, _ = _handle_unknown_screen(frame, rec_only, ctrl, idle_polls=1)
    assert act_o == "cloud_sync_blocked_needs_human"
    assert len(ctrl.gesture_log) == clicks_before

    class _LoadOcr(_MockOcr):
        def detect_boxes(
            self, image: np.ndarray, offset_xy: tuple[int, int] = (0, 0)
        ) -> list[OcrBox]:
            del image, offset_xy
            return [OcrBox(text="Loading...", score=0.99, x=200, y=800, w=200, h=60)]

    rec_load = BoardRecognizer(cal=cal, templates=TemplateLibrary(), ocr_fn=_LoadOcr())
    act_l, is_end_l, _ = _handle_unknown_screen(frame, rec_load, ctrl, idle_polls=1)
    assert act_l == "loading_wait"
    assert is_end_l is False


def test_footprint_center_and_popup_priority() -> None:
    import numpy as np

    from backpack_brawl_bot.automation.actions import _footprint_center
    from backpack_brawl_bot.models import Coord, ScreenState, load_catalog

    cal = load_calibration()
    cat = load_catalog()
    # wooden_sword is 1x2 vertical at rotation=0 -> midpoint between (2,4) and (3,4)
    sword = cat.get_item("wooden_sword")
    cx, cy = _footprint_center(cal, Coord(row=2, col=4), sword, rotation=0)
    assert (cx, cy) == (540, 1620)

    # classify_screen prioritizes POPUP over SHOP when both match above threshold
    img = np.zeros((240, 180, 3), dtype=np.uint8)
    img[20:60, 20:80] = (0, 200, 100)
    img[100:140, 40:120] = (200, 120, 40)
    tmpls = TemplateLibrary(
        screens={
            "shop": img[20:60, 20:80].copy(),
            "popup": img[100:140, 40:120].copy(),
        }
    )
    rec = BoardRecognizer(cal=cal, templates=tmpls)
    screen, score = rec.classify_screen(img)
    assert screen == ScreenState.POPUP
    assert score >= 0.99


def test_save_preview_enforces_150kb_and_runner_loads_hero_def(tmp_path: Path) -> None:
    import numpy as np

    from backpack_brawl_bot.automation.runner import _save_preview

    rng = np.random.default_rng(42)
    noisy = rng.integers(0, 256, size=(2400, 1080, 3), dtype=np.uint8)
    out = _save_preview(noisy, tmp_path / "noisy_preview.jpg")
    assert out.exists()
    assert out.stat().st_size < 150_000

    cal = load_calibration()
    catalog = load_catalog()
    recognizer = BoardRecognizer(cal=cal, templates=TemplateLibrary())
    runner = BotRunner(
        catalog=catalog,
        calibration=cal,
        recognizer=recognizer,
        runs_dir=tmp_path,
        heroes={},
    )
    enoch_def = runner._get_hero_def("enoch")
    assert enoch_def is not None
    assert enoch_def.id == "enoch"


def test_unknown_screen_exits_chests_subscreen() -> None:
    import numpy as np

    from backpack_brawl_bot.automation.runner import _handle_unknown_screen
    from backpack_brawl_bot.vision.ocr import OcrBox

    class _FakeOcr:
        def detect_boxes(self, _frame: np.ndarray) -> list[OcrBox]:
            return [
                OcrBox(text="Chests", score=0.99, x=440, y=220, w=200, h=80),
                OcrBox(text="Bonus Chest", score=0.99, x=100, y=470, w=240, h=60),
                OcrBox(text="67/100", score=0.99, x=280, y=530, w=140, h=60),
                OcrBox(text="Claim!", score=0.99, x=740, y=520, w=180, h=80),
                OcrBox(text="Bronze Victory Chest", score=0.99, x=220, y=750, w=480, h=80),
            ]

    cal = load_calibration()
    rec = BoardRecognizer(cal=cal, templates=TemplateLibrary(), ocr_fn=_FakeOcr())  # type: ignore[arg-type]
    ctrl = DryRunController()
    frame = np.zeros((2400, 1080, 3), dtype=np.uint8)

    act, is_end, _texts = _handle_unknown_screen(frame, rec, ctrl, idle_polls=1, hero="ronan")
    assert act == "subscreen_back"
    assert is_end is False
    assert ctrl.gesture_log[-1]["op"] == "click"
    assert ctrl.gesture_log[-1]["x"] < 150
    assert ctrl.gesture_log[-1]["y"] > 2200


def test_maa_adb_controller_prefers_path_adb_and_forbids_shell_input(monkeypatch) -> None:
    from maa.define import MaaAdbInputMethodEnum

    import backpack_brawl_bot.automation.controller as ctrl_mod

    captured: dict[str, object] = {}

    class _FakeJob:
        succeeded = True

        def wait(self) -> _FakeJob:
            return self

    class _FakeAdbController:
        def __init__(self, **kwargs: object) -> None:
            captured.update(kwargs)

        def post_connection(self) -> _FakeJob:
            return _FakeJob()

    def _fail_find() -> list[object]:
        raise AssertionError("Toolkit.find_adb_devices should not run when PATH adb + address exist")

    cleaned: list[tuple[Path, str]] = []
    monkeypatch.setattr(ctrl_mod.shutil, "which", lambda _name: "C:/fake/bin/adb.exe")
    monkeypatch.setattr(ctrl_mod.Toolkit, "find_adb_devices", _fail_find)
    monkeypatch.setattr(ctrl_mod, "AdbController", _FakeAdbController)
    monkeypatch.setattr(
        ctrl_mod.MaaAdbController,
        "_cleanup_stale_maa_tmp",
        staticmethod(lambda adb_p, addr: cleaned.append((adb_p, addr))),
    )

    ctrl = ctrl_mod.MaaAdbController(address="emulator-5554")
    assert ctrl.connect() is True
    assert captured["adb_path"] == Path("C:/fake/bin/adb.exe")
    assert captured["address"] == "emulator-5554"
    input_methods = int(captured["input_methods"])  # type: ignore[arg-type]
    assert input_methods & int(MaaAdbInputMethodEnum.Maatouch)
    assert not (input_methods & int(MaaAdbInputMethodEnum.AdbShell))
    assert cleaned == [(Path("C:/fake/bin/adb.exe"), "emulator-5554")]


def test_detect_android_anr_dismiss_point_prefers_wait_and_skips_dark_frames() -> None:
    """ANR detector skips normal dark gameplay frames without calling OCR and taps 'Wait' on ANR."""
    from types import SimpleNamespace

    import numpy as np

    from backpack_brawl_bot.automation.runner import _detect_android_anr_dismiss_point

    called = {"ocr": 0}

    class _FakeOcr:
        def detect_boxes(self, _frame: np.ndarray) -> list[SimpleNamespace]:
            called["ocr"] += 1
            return [
                SimpleNamespace(text="Process system isn't responding", cx=467.0, cy=1073.0),
                SimpleNamespace(text="Close app", cx=372.0, cy=1204.0),
                SimpleNamespace(text="Wait", cx=322.0, cy=1327.0),
            ]

    dark_frame = np.full((2400, 1080, 3), 25, dtype=np.uint8)
    assert _detect_android_anr_dismiss_point(dark_frame, _FakeOcr()) is None
    assert called["ocr"] == 0

    anr_frame = dark_frame.copy()
    anr_frame[950:1450, 80:1000] = 240
    hit = _detect_android_anr_dismiss_point(anr_frame, _FakeOcr())
    assert hit == (322, 1327, "wait")
    assert called["ocr"] == 1


def test_handle_unknown_screen_escapes_quests_weekly_rewards_subscreen() -> None:
    """Stranded Quests / Weekly rewards sub-screen triggers subscreen_back instead of tap_neutral_top."""
    from types import SimpleNamespace

    import numpy as np

    from backpack_brawl_bot.automation.runner import _handle_unknown_screen

    class _FakeOcr:
        def detect_boxes(self, _frame: np.ndarray) -> list[SimpleNamespace]:
            return [
                SimpleNamespace(text="Quests", cx=360.0, cy=180.0),
                SimpleNamespace(text="Weekly rewards", cx=360.0, cy=250.0),
                SimpleNamespace(text="2d 2h", cx=500.0, cy=250.0),
            ]

    clicks: list[tuple[int, int]] = []

    class _FakeCtrl:
        def click(self, x: int, y: int) -> None:
            clicks.append((x, y))

    rec = SimpleNamespace(ocr_fn=_FakeOcr())
    frame = np.zeros((1600, 720, 3), dtype=np.uint8)
    act0, is_end0, _ = _handle_unknown_screen(frame, rec, _FakeCtrl(), idle_polls=1)  # type: ignore[arg-type]
    act1, is_end1, _ = _handle_unknown_screen(frame, rec, _FakeCtrl(), idle_polls=3)  # type: ignore[arg-type]
    act2, is_end2, _ = _handle_unknown_screen(frame, rec, _FakeCtrl(), idle_polls=4)  # type: ignore[arg-type]
    assert (act0, act1, act2) == ("subscreen_back", "subscreen_back", "subscreen_back")
    assert not any((is_end0, is_end1, is_end2))
    assert len(set(clicks)) == 3


def test_sell_untracked_weak_board_cell_respects_deadline_ts() -> None:
    """Pre-shop board tooltip sweep stops immediately when deadline_ts has already elapsed."""
    import time
    from types import SimpleNamespace

    import numpy as np

    from backpack_brawl_bot.automation.actions import BackpackShopTurnAction
    from backpack_brawl_bot.models import Coord, load_catalog
    from backpack_brawl_bot.vision import load_calibration

    cal = load_calibration().scale_to(1600, 720)
    cat = load_catalog(include_unlocked=True)
    clicks: list[tuple[int, int]] = []

    class _FakeCtrl:
        def click(self, x: int, y: int) -> None:
            clicks.append((x, y))

        def screencap(self) -> np.ndarray:
            return np.zeros((1600, 720, 3), dtype=np.uint8)

    rec = SimpleNamespace(ocr_fn=SimpleNamespace(detect_boxes=lambda _img: []))
    act = BackpackShopTurnAction(
        controller=_FakeCtrl(),  # type: ignore[arg-type]
        recognizer=rec,  # type: ignore[arg-type]
        catalog=cat,
        calibration=cal,
        hero="enoch",
        settle_delay_s=0.01,
    )
    frame = np.zeros((1600, 720, 3), dtype=np.uint8)
    sold, _ = act._sell_untracked_weak_board_cell(
        frame,
        cal,
        {Coord(row=2, col=4), Coord(row=2, col=5)},
        round_num=7,
        offer_rarity="epic",
        executed_ops=[],
        reason_label="late_rich_board_purge",
        deadline_ts=time.monotonic() - 1.0,
    )
    assert sold is False
    assert clicks == []


def test_maa_adb_controller_drag_uses_smoothstep_and_generous_timings(
    monkeypatch: object,
) -> None:
    """drag() enforces SwiftShader-safe pickup/slide/settle floors and S-curve easing."""
    from types import SimpleNamespace

    from backpack_brawl_bot.automation import controller as ctrl_mod

    events: list[tuple[str, object]] = []
    sleeps: list[float] = []

    class _Job:
        def __init__(self, succeeded: bool = True) -> None:
            self.succeeded = succeeded

        def wait(self) -> _Job:
            return self

    class _FakeRaw:
        def post_touch_down(self, x: int, y: int, contact: int = 0) -> _Job:
            events.append(("down", (x, y, contact)))
            return _Job(True)

        def post_touch_move(self, x: int, y: int, contact: int = 0) -> _Job:
            events.append(("move", (x, y, contact)))
            return _Job(True)

        def post_touch_up(self, contact: int = 0) -> _Job:
            events.append(("up", contact))
            return _Job(True)

    monkeypatch.setattr(ctrl_mod.time, "sleep", lambda s: sleeps.append(float(s)))  # type: ignore[attr-defined]
    ctrl = ctrl_mod.MaaAdbController(address="emulator-5554")
    ctrl._controller = _FakeRaw()  # type: ignore[assignment]

    assert ctrl.drag(100, 1400, 500, 400, duration_ms=260) is True

    moves = [payload for kind, payload in events if kind == "move"]
    assert len(moves) == ctrl_mod.DRAG_MOVE_STEPS
    assert events[0] == ("down", (100, 1400, 0))
    assert moves[-1] == (500, 400, 0)
    assert events[-1] == ("up", 0)

    # S-curve check: first and last steps are smaller than the middle cruise step.
    ys = [1400] + [int(m[1]) for m in moves]  # type: ignore[index]
    deltas = [abs(ys[i] - ys[i - 1]) for i in range(1, len(ys))]
    mid_delta = deltas[len(deltas) // 2]
    assert deltas[0] < mid_delta
    assert deltas[-1] < mid_delta

    # Timing floors: pickup, 12 move steps summing >=560ms, pre-release, post-release.
    assert sleeps[0] == ctrl_mod.DRAG_PICKUP_HOLD_S
    slide_sleeps = sleeps[1 : 1 + ctrl_mod.DRAG_MOVE_STEPS]
    assert sum(slide_sleeps) >= ctrl_mod.DRAG_MIN_SLIDE_MS / 1000.0 - 1e-6
    assert sleeps[1 + ctrl_mod.DRAG_MOVE_STEPS] == ctrl_mod.DRAG_PRE_RELEASE_HOLD_S
    assert sleeps[-1] == ctrl_mod.DRAG_POST_RELEASE_HOLD_S
    assert SimpleNamespace(total=sum(sleeps)).total >= 1.25


def test_maa_adb_controller_drag_and_rotate_timings_and_taps(
    monkeypatch: object,
) -> None:
    """drag_and_rotate() applies smoothstep slide, pre-rotate settle, and generous contact=1 taps."""
    from backpack_brawl_bot.automation import controller as ctrl_mod

    events: list[tuple[str, object]] = []
    sleeps: list[float] = []

    class _Job:
        def __init__(self, succeeded: bool = True) -> None:
            self.succeeded = succeeded

        def wait(self) -> _Job:
            return self

    class _FakeRaw:
        def post_touch_down(self, x: int, y: int, contact: int = 0) -> _Job:
            events.append(("down", (x, y, contact)))
            return _Job(True)

        def post_touch_move(self, x: int, y: int, contact: int = 0) -> _Job:
            events.append(("move", (x, y, contact)))
            return _Job(True)

        def post_touch_up(self, contact: int = 0) -> _Job:
            events.append(("up", contact))
            return _Job(True)

    monkeypatch.setattr(ctrl_mod.time, "sleep", lambda s: sleeps.append(float(s)))  # type: ignore[attr-defined]
    ctrl = ctrl_mod.MaaAdbController(address="emulator-5554")
    ctrl._controller = _FakeRaw()  # type: ignore[assignment]

    assert (
        ctrl.drag_and_rotate(
            200,
            1500,
            600,
            500,
            rotation_steps=2,
            tap_x=820,
            tap_y=1210,
            duration_ms=280,
        )
        is True
    )

    rot_downs = [p for k, p in events if k == "down" and p[2] == 1]  # type: ignore[index]
    rot_ups = [p for k, p in events if k == "up" and p == 1]
    assert rot_downs == [(820, 1210, 1), (820, 1210, 1)]
    assert len(rot_ups) == 2
    assert events[-1] == ("up", 0)

    assert sleeps[0] == ctrl_mod.DRAG_PICKUP_HOLD_S
    idx = 1 + ctrl_mod.DRAG_MOVE_STEPS
    assert sleeps[idx] == ctrl_mod.DRAG_PRE_ROTATE_HOLD_S
    assert sleeps[idx + 1 : idx + 5] == [
        ctrl_mod.DRAG_ROTATE_TAP_HOLD_S,
        ctrl_mod.DRAG_ROTATE_TAP_GAP_S,
        ctrl_mod.DRAG_ROTATE_TAP_HOLD_S,
        ctrl_mod.DRAG_ROTATE_TAP_GAP_S,
    ]
    assert sleeps[idx + 5] == ctrl_mod.DRAG_ROTATE_PRE_RELEASE_HOLD_S
    assert sleeps[idx + 6] == ctrl_mod.DRAG_POST_RELEASE_HOLD_S
