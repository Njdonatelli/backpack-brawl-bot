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
