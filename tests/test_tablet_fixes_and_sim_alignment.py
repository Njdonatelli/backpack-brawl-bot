"""Targeted regression tests for Tab S8+ runtime fixes, Ronan stamina_starved, and Sim/Live scorer alignment."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

import pytest

from backpack_brawl_bot.automation import controller as ctrl_mod
from backpack_brawl_bot.automation.actions import BackpackShopTurnAction
from backpack_brawl_bot.automation.device_supervisor import DEFAULT_APP_INTENT, DeviceSupervisor
from backpack_brawl_bot.models import ShopOffer, load_full_catalog, load_heroes
from backpack_brawl_bot.sim.engine import StrategyConfig, VirtualMatchEngine
from backpack_brawl_bot.solver.hero_strategy import score_hero_offer
from backpack_brawl_bot.state import PersistentBoardTracker
from backpack_brawl_bot.vision.tooltip import ItemTooltip


def test_ronan_optimized_stamina_params_do_not_permanently_trigger_stamina_starved() -> None:
    """Ronan's optimized_strategies.json params (1.20 / 14.0) must NOT lock weapon_cap=2 when demand is normal."""
    cat = load_full_catalog()
    bl_tip = ItemTooltip(
        name="Bloodletter",
        category="weapon",
        rarity="legendary",
        is_bag=False,
        stamina_cost=1.0,
        has_craft=False,
    )
    sc_normal, rsn_normal = score_hero_offer(
        "ronan",
        bl_tip,
        "bloodletter",
        cost=10,
        on_sale=False,
        round_num=9,
        unlocked_cells=38,
        weapons_count=2,
        empty_cells=6,
        board_item_ids=["wooden_sword", "iron_sword", "banana"],
        catalog=cat,
        stamina_demand_per_sec=0.8,
        stamina_regen=1.05,
        max_stamina_ratio=1.20,
        stamina_overdraft_penalty=14.0,
        gold=18,
    )
    assert sc_normal > 0.0, f"Expected positive Bloodletter score under normal demand, got {sc_normal} ({rsn_normal})"

    # Actual board stamina overdraft MUST still trigger stamina_starved and penalize/cap weapons.
    sc_starved, rsn_starved = score_hero_offer(
        "ronan",
        bl_tip,
        "bloodletter",
        cost=10,
        on_sale=False,
        round_num=9,
        unlocked_cells=38,
        weapons_count=3,
        empty_cells=6,
        board_item_ids=["bloodletter", "soulstealer", "hooked_blade", "banana"],
        catalog=cat,
        stamina_demand_per_sec=1.9,
        stamina_regen=1.05,
        max_stamina_ratio=1.20,
        stamina_overdraft_penalty=14.0,
        gold=18,
    )
    assert sc_starved < 0.0, f"Expected negative score when demand exceeds budget, got {sc_starved} ({rsn_starved})"


def test_sim_engine_score_offer_delegates_to_live_hero_strategy() -> None:
    """VirtualMatchEngine._score_offer must match hero_strategy.score_hero_offer (no sim/live split)."""
    engine = VirtualMatchEngine()
    heroes = load_heroes()
    tracker = PersistentBoardTracker.for_hero("ronan", engine.catalog, heroes=heroes)
    tracker.round_num = 8
    tracker.gold = 14
    offer = ShopOffer(slot_index=0, item_id="wooden_sword", cost=3, on_sale=False, locked=False, confidence=1.0)
    score = engine._score_offer(
        offer,
        tracker,
        heroes.get("ronan"),
        StrategyConfig(),
        set(),
        set(),
    )
    # Late-game starter weapon is hard-rejected (-20.0) by hero_strategy.score_hero_offer.
    assert score <= -15.0, f"Expected hero_strategy late starter reject, got {score}"


def test_physical_device_recovery_force_stops_app_before_relaunch_on_anr() -> None:
    """ANR #6+ recovery on Tab S8+ must call stop_app before start_app."""
    calls: list[tuple[str, str]] = []

    class _TabletCtrl:
        def connect(self) -> bool:
            calls.append(("connect", ""))
            return True

        def stop_app(self, package: str) -> bool:
            calls.append(("stop_app", package))
            return True

        def start_app(self, intent: str) -> bool:
            calls.append(("start_app", intent))
            return True

    def _fake_run(cmd: list[str]) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="connected", stderr="")

    sup = DeviceSupervisor(run_cmd=_fake_run)
    res = sup.attempt_recovery(
        _TabletCtrl(),  # type: ignore[arg-type]
        serial="adb-R52T40JLJJL-HK6B6w._adb-tls-connect._tcp",
        force_emulator_restart=True,
    )
    assert res.recovered is True
    assert res.action == "network_reconnect"
    assert ("stop_app", "com.rapidfiregames.backpackbrawl") in calls
    assert ("start_app", DEFAULT_APP_INTENT) in calls
    assert calls.index(("stop_app", "com.rapidfiregames.backpackbrawl")) < calls.index(
        ("start_app", DEFAULT_APP_INTENT)
    )


def test_maa_adb_controller_uses_fast_timings_on_physical_tablet_and_enforces_ki03_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Tab S8+ uses PHYSICAL_DRAG_* profile (<0.6s/drag) and hung MaaFramework jobs raise TimeoutError (KI-03)."""
    sleeps: list[float] = []

    class _InstantJob:
        def __init__(self, succeeded: bool = True, done: bool = True) -> None:
            self.succeeded = succeeded
            self.done = done

        def wait(self) -> _InstantJob:
            return self

    class _FakeRaw:
        def post_touch_down(self, x: int, y: int, contact: int = 0) -> _InstantJob:
            del x, y, contact
            return _InstantJob(True)

        def post_touch_move(self, x: int, y: int, contact: int = 0) -> _InstantJob:
            del x, y, contact
            return _InstantJob(True)

        def post_touch_up(self, contact: int = 0) -> _InstantJob:
            del contact
            return _InstantJob(True)

        def post_click(self, x: int, y: int) -> _InstantJob:
            del x, y
            return _InstantJob(True, done=False)

    monkeypatch.setattr(ctrl_mod.time, "sleep", lambda s: sleeps.append(float(s)))
    tablet = ctrl_mod.MaaAdbController(address="adb-R52T40JLJJL-HK6B6w._adb-tls-connect._tcp")
    tablet._controller = _FakeRaw()  # type: ignore[assignment]

    assert tablet.drag(100, 1400, 500, 400, duration_ms=560) is True
    assert sleeps[0] == ctrl_mod.PHYSICAL_DRAG_PICKUP_HOLD_S
    assert sum(sleeps) < 0.75

    # KI-03 timeout test: a job with done=False must raise TimeoutError instead of hanging forever.
    now = [0.0]

    def _advancing_monotonic() -> float:
        now[0] += 0.05
        return now[0]

    monkeypatch.setattr(ctrl_mod.time, "monotonic", _advancing_monotonic)
    monkeypatch.setattr(ctrl_mod, "MAA_INPUT_TIMEOUT_S", 0.1)
    with pytest.raises(TimeoutError, match="post_click"):
        tablet.click(100, 200)


def test_live_feed_server_resolves_device_serial_from_env_when_omitted(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """create_live_feed_server(device_serial=None) must resolve via BBB_DEVICE / config/device.yaml."""
    from backpack_brawl_bot.api.live_feed import create_live_feed_server

    tablet_serial = "adb-R52T40JLJJL-HK6B6w._adb-tls-connect._tcp"
    monkeypatch.setenv("BBB_DEVICE", tablet_serial)
    captured: list[str] = []

    orig_validate = __import__(
        "backpack_brawl_bot.api.live_feed", fromlist=["_validate_device_serial"]
    )._validate_device_serial

    def _spy_validate(serial: str) -> str:
        captured.append(serial)
        return orig_validate(serial)

    monkeypatch.setattr("backpack_brawl_bot.api.live_feed._validate_device_serial", _spy_validate)
    srv = create_live_feed_server(
        host="127.0.0.1",
        port=0,
        runs_dir=tmp_path,
        screen_provider=lambda: b"\xff\xd8\xff\xd9",
    )
    try:
        assert captured and all(s == tablet_serial for s in captured)
    finally:
        srv.server_close()


def test_live_actions_does_not_instantiate_legacy_board_matcher() -> None:
    """Live runs (settle_delay_s > 0) must not instantiate legacy BoardItemRecognizer when gated off."""
    from backpack_brawl_bot.automation.controller import DryRunController
    from backpack_brawl_bot.vision import BoardRecognizer, TemplateLibrary, load_calibration

    cal = load_calibration()
    action = BackpackShopTurnAction(
        recognizer=BoardRecognizer(cal, TemplateLibrary()),
        catalog=load_full_catalog(),
        calibration=cal,
        controller=DryRunController(),
        hero="ronan",
        settle_delay_s=0.1,
    )
    assert action._board_matcher is None


def test_scrape_ingame_catalog_calls_device_online_and_prep(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """scrape_live_catalog must call ensure_device_online() and prepare_physical_device() for physical devices."""
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "scrape_ingame_catalog",
        Path(__file__).resolve().parents[1] / "scripts" / "scrape_ingame_catalog.py",
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    events: list[tuple[str, Any]] = []
    tablet_serial = "adb-R52T40JLJJL-HK6B6w._adb-tls-connect._tcp"
    monkeypatch.setattr(mod, "_is_bbb_live_running", lambda: False)
    monkeypatch.setattr(mod, "resolve_device_serial", lambda _d: tablet_serial)
    monkeypatch.setattr(mod, "ensure_device_online", lambda s: (events.append(("online", s)), True)[1])
    monkeypatch.setattr(mod, "prepare_physical_device", lambda s: events.append(("prep", s)))

    class _StopCtrl:
        def __init__(self, address: str) -> None:
            events.append(("ctrl", address))

        def connect(self) -> bool:
            return False

    monkeypatch.setattr("backpack_brawl_bot.automation.controller.MaaAdbController", _StopCtrl)
    with pytest.raises(RuntimeError, match="Could not connect"):
        mod.scrape_live_catalog(device=None, out_path=tmp_path / "out.json", force=True)

    assert events == [
        ("online", tablet_serial),
        ("prep", tablet_serial),
        ("ctrl", tablet_serial),
    ]


def test_runner_handles_screencap_timeout_error_and_triggers_recovery(tmp_path: Path) -> None:
    """KI-03 TimeoutError from ctrl.screencap() must be caught by BotRunner and trigger supervisor recovery."""
    from backpack_brawl_bot.automation.device_supervisor import RecoveryResult
    from backpack_brawl_bot.automation.runner import BotRunner
    from backpack_brawl_bot.vision import BoardRecognizer, TemplateLibrary, load_calibration

    class _TimeoutScreencapCtrl:
        def connect(self) -> bool:
            return True

        def screencap(self) -> Any:
            raise TimeoutError("MaaFramework post_screencap timed out after 15.0s")

        def click(self, x: int, y: int) -> bool:
            del x, y
            return True

        def drag(self, x1: int, y1: int, x2: int, y2: int, duration_ms: int = 300) -> bool:
            del x1, y1, x2, y2, duration_ms
            return True

        def drag_and_rotate(
            self,
            x1: int,
            y1: int,
            x2: int,
            y2: int,
            rotation_steps: int,
            tap_x: int = 800,
            tap_y: int = 1200,
            duration_ms: int = 350,
        ) -> bool:
            del x1, y1, x2, y2, rotation_steps, tap_x, tap_y, duration_ms
            return True

        def start_app(self, intent: str) -> bool:
            del intent
            return True

    recovery_calls: list[str] = []

    class _SpySupervisor:
        def attempt_recovery(self, ctrl: Any, *, serial: str = "", poll_delay_s: float | None = None, **kwargs: Any) -> RecoveryResult:
            del ctrl, poll_delay_s, kwargs
            recovery_calls.append(serial)
            return RecoveryResult(recovered=False, action="spy_stop", detail="stopped", attempts_in_window=1)

    cal = load_calibration()
    cat = load_full_catalog()
    runner = BotRunner(
        recognizer=BoardRecognizer(cal=cal, templates=TemplateLibrary(), catalog=cat),
        catalog=cat,
        calibration=cal,
        runs_dir=tmp_path,
    )
    rep = runner.run_live(
        controller=_TimeoutScreencapCtrl(),  # type: ignore[arg-type]
        poll_delay_s=0.0,
        collect_rewards=False,
        daily_revenue=False,
        device_address="adb-R52T40JLJJL-HK6B6w._adb-tls-connect._tcp",
        device_supervisor=_SpySupervisor(),  # type: ignore[arg-type]
    )
    assert rep.stop_reason == "screencap_disconnected"
    assert recovery_calls == ["adb-R52T40JLJJL-HK6B6w._adb-tls-connect._tcp"]


def test_physical_drag_default_uses_200ms_slide_not_320ms(monkeypatch: pytest.MonkeyPatch) -> None:
    """Default tablet.drag() without duration_ms must use PHYSICAL_DRAG_MIN_SLIDE_MS (200ms, ~0.43s total)."""
    sleeps: list[float] = []

    class _InstantJob:
        succeeded = True
        done = True

        def wait(self) -> _InstantJob:
            return self

    class _FakeRaw:
        def post_touch_down(self, x: int, y: int, contact: int = 0) -> _InstantJob:
            del x, y, contact
            return _InstantJob()

        def post_touch_move(self, x: int, y: int, contact: int = 0) -> _InstantJob:
            del x, y, contact
            return _InstantJob()

        def post_touch_up(self, contact: int = 0) -> _InstantJob:
            del contact
            return _InstantJob()

    monkeypatch.setattr(ctrl_mod.time, "sleep", lambda s: sleeps.append(float(s)))
    tablet = ctrl_mod.MaaAdbController(address="adb-R52T40JLJJL-HK6B6w._adb-tls-connect._tcp")
    tablet._controller = _FakeRaw()  # type: ignore[assignment]

    assert tablet.drag(100, 1400, 500, 400) is True
    assert sum(sleeps) == pytest.approx(0.43, abs=0.02)


def test_physical_device_recovery_falls_back_to_adb_force_stop_and_reports_failure() -> None:
    """When ctrl.stop_app fails, _recover_physical_device falls back to adb am force-stop and reports accurately."""
    cmds: list[list[str]] = []

    class _NoStopCtrl:
        def connect(self) -> bool:
            return True

        def start_app(self, intent: str) -> bool:
            del intent
            return True

    def _run_ok(cmd: list[str]) -> subprocess.CompletedProcess[str]:
        cmds.append(cmd)
        return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="ok", stderr="")

    serial = "adb-R52T40JLJJL-HK6B6w._adb-tls-connect._tcp"
    sup_ok = DeviceSupervisor(run_cmd=_run_ok)
    res_ok = sup_ok.attempt_recovery(_NoStopCtrl(), serial=serial, force_emulator_restart=True)  # type: ignore[arg-type]
    assert res_ok.recovered is True
    assert ["adb", "-s", serial, "shell", "am", "force-stop", "com.rapidfiregames.backpackbrawl"] in cmds
    assert "force-stopped and relaunched" in res_ok.detail

    def _run_stop_fail(cmd: list[str]) -> subprocess.CompletedProcess[str]:
        rc = 1 if "force-stop" in cmd else 0
        return subprocess.CompletedProcess(args=cmd, returncode=rc, stdout="", stderr="err" if rc else "")

    sup_fail = DeviceSupervisor(run_cmd=_run_stop_fail)
    res_fail = sup_fail.attempt_recovery(_NoStopCtrl(), serial=serial, force_emulator_restart=True)  # type: ignore[arg-type]
    assert res_fail.recovered is True
    assert "attempted force-stop (failed)" in res_fail.detail
