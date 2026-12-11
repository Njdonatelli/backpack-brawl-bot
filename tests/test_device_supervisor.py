"""Deterministic unit and integration tests for DeviceSupervisor and BotRunner recovery."""

from __future__ import annotations

import json
import subprocess
from dataclasses import FrozenInstanceError
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import backpack_brawl_bot.automation.runner as runner_mod
from backpack_brawl_bot.automation.controller import DryRunController, MaaAdbController
from backpack_brawl_bot.automation.device_supervisor import (
    DEFAULT_APP_INTENT,
    DEFAULT_EMULATOR_SCRIPT,
    DeviceHealthAdapter,
    DeviceSupervisor,
    RecoveryResult,
    _default_run_cmd,
)
from backpack_brawl_bot.automation.runner import BotRunner
from backpack_brawl_bot.automation.thought_feed import ThoughtFeed
from backpack_brawl_bot.models import ScreenState, load_catalog
from backpack_brawl_bot.vision import BoardRecognizer, TemplateLibrary, load_calibration


class _FakeClock:
    """Deterministic monotonic clock for rolling-window tests."""

    def __init__(self, start: float = 100.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class _FakeController:
    """Minimal live-like controller double (not DryRunController) for deterministic tests."""

    def __init__(
        self,
        *,
        connect_results: list[bool | Exception] | None = None,
        start_app_results: list[bool | Exception] | None = None,
        screencap_plan: list[np.ndarray | None | Exception] | None = None,
    ) -> None:
        self._connect_results = list(connect_results or [True])
        self._start_app_results = list(start_app_results or [True])
        self._screencap_plan = list(screencap_plan or [])
        self.connect_calls = 0
        self.start_app_intents: list[str] = []
        self.screencap_calls = 0
        self.clicks: list[tuple[int, int]] = []

    def connect(self) -> bool:
        self.connect_calls += 1
        idx = min(self.connect_calls - 1, len(self._connect_results) - 1)
        val = self._connect_results[idx]
        if isinstance(val, Exception):
            raise val
        return bool(val)

    def screencap(self) -> np.ndarray:
        self.screencap_calls += 1
        if not self._screencap_plan:
            raise RuntimeError("screencap offline")
        val = self._screencap_plan.pop(0)
        if isinstance(val, Exception):
            raise val
        return val  # type: ignore[return-value]

    def click(self, x: int, y: int) -> bool:
        self.clicks.append((int(x), int(y)))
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
        self.start_app_intents.append(intent)
        idx = min(len(self.start_app_intents) - 1, len(self._start_app_results) - 1)
        val = self._start_app_results[idx]
        if isinstance(val, Exception):
            raise val
        return bool(val)


class _SpyThoughtFeed(ThoughtFeed):
    """ThoughtFeed wrapper that records raw emit arguments (including ALERT tags)."""

    def __init__(self, path: Path) -> None:
        super().__init__(path=path, enabled=True, hero="ronan")
        self.events: list[dict[str, Any]] = []

    def emit(
        self,
        tag: str,
        message: str,
        *,
        level: str | None = None,
        match_idx: int | None = None,
        round_num: int | None = None,
        meta: dict[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        self.events.append({"tag": tag, "message": message, "level": level, "meta": meta})
        return super().emit(
            tag,
            message,
            level=level,
            match_idx=match_idx,
            round_num=round_num,
            meta=meta,
        )


def _ok_proc(cmd: list[str], stdout: str = "") -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess(args=cmd, returncode=0, stdout=stdout, stderr="")


def _fail_proc(cmd: list[str], stderr: str = "boom") -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess(args=cmd, returncode=1, stdout="", stderr=stderr)


def test_recovery_result_is_frozen_and_protocol_conforms() -> None:
    res = RecoveryResult(recovered=True, action="adb_restart", detail="ok", attempts_in_window=1)
    with pytest.raises(FrozenInstanceError):
        res.recovered = False  # type: ignore[misc]

    sup = DeviceSupervisor()
    assert isinstance(sup, DeviceHealthAdapter)


def test_adb_only_quick_heal_skips_emulator_cold_boot() -> None:
    clock = _FakeClock(100.0)
    cmds: list[list[str]] = []

    def fake_run(cmd: list[str]) -> subprocess.CompletedProcess[str]:
        cmds.append(cmd)
        return _ok_proc(cmd)

    ctrl = _FakeController(connect_results=[True])
    sup = DeviceSupervisor(clock=clock, run_cmd=fake_run, adb_task_name="BBB ADB Server")

    res = sup.attempt_recovery(ctrl, serial="emulator-5554")
    assert res.recovered is True
    assert res.action == "adb_restart"
    assert res.attempts_in_window == 1
    assert len(cmds) == 1
    assert "BBB ADB Server" in cmds[0][-1]
    assert "Stop-ScheduledTask" in cmds[0][-1]
    assert "Start-ScheduledTask" in cmds[0][-1]
    assert ctrl.connect_calls == 1
    assert ctrl.start_app_intents == []


def test_emulator_cold_boot_heal_preserves_gpu_flags_and_relaunches_app() -> None:
    clock = _FakeClock(200.0)
    cmds: list[list[str]] = []

    def fake_run(cmd: list[str]) -> subprocess.CompletedProcess[str]:
        cmds.append(cmd)
        return _ok_proc(cmd, stdout="Booted=True")

    # Step 1 connect raises RuntimeError; Step 2 connect succeeds.
    ctrl = _FakeController(connect_results=[RuntimeError("adb offline"), True])
    sup = DeviceSupervisor(
        clock=clock,
        run_cmd=fake_run,
        emulator_script=Path("scripts/start_emulator.ps1"),
    )

    res = sup.attempt_recovery(ctrl, serial="emulator-5554")
    assert res.recovered is True
    assert res.action == "emulator_cold_restart"
    assert res.attempts_in_window == 1
    assert len(cmds) == 2

    emu_cmd = cmds[1]
    assert emu_cmd[0] == "powershell"
    assert "-NoProfile" in emu_cmd
    assert "-WindowStyle" in emu_cmd
    assert emu_cmd[emu_cmd.index("-WindowStyle") + 1] == "Hidden"
    assert "-ExecutionPolicy" in emu_cmd
    assert "Bypass" in emu_cmd
    assert "-File" in emu_cmd
    assert Path(emu_cmd[emu_cmd.index("-File") + 1]) == Path("scripts/start_emulator.ps1")
    assert "-Restart" in emu_cmd
    assert "-WaitForBoot" in emu_cmd
    # Never override GPU flags; start_emulator.ps1 keeps -gpu swiftshader_indirect -memory 3072 -no-snapshot.
    assert not any("gpu" in arg.lower() for arg in emu_cmd)

    assert ctrl.connect_calls == 2
    assert ctrl.start_app_intents == [DEFAULT_APP_INTENT]


def test_emulator_cold_boot_failure_paths() -> None:
    clock = _FakeClock(300.0)

    # 1) Emulator script exits non-zero.
    def fail_emu(cmd: list[str]) -> subprocess.CompletedProcess[str]:
        if "-File" in cmd:
            return _fail_proc(cmd, stderr="avd missing")
        return _ok_proc(cmd)

    ctrl1 = _FakeController(connect_results=[False, True])
    sup1 = DeviceSupervisor(clock=clock, run_cmd=fail_emu)
    res1 = sup1.attempt_recovery(ctrl1)
    assert res1.recovered is False
    assert res1.action == "emulator_restart_failed"
    assert "avd missing" in res1.detail
    assert ctrl1.start_app_intents == []

    # 2) Emulator script succeeds but reconnect still fails.
    ctrl2 = _FakeController(connect_results=[False, False])
    sup2 = DeviceSupervisor(clock=clock, run_cmd=_ok_proc)
    res2 = sup2.attempt_recovery(ctrl2)
    assert res2.recovered is False
    assert res2.action == "emulator_reconnect_failed"
    assert ctrl2.start_app_intents == []

    # 3) Reconnect succeeds but app relaunch fails.
    ctrl3 = _FakeController(connect_results=[False, True], start_app_results=[False])
    sup3 = DeviceSupervisor(clock=clock, run_cmd=_ok_proc)
    res3 = sup3.attempt_recovery(ctrl3)
    assert res3.recovered is False
    assert res3.action == "app_relaunch_failed"
    assert ctrl3.start_app_intents == [DEFAULT_APP_INTENT]


def test_rolling_two_per_hour_budget_cap_blocks_third_until_3600s_elapse() -> None:
    clock = _FakeClock(1000.0)
    cmds: list[list[str]] = []

    def fake_run(cmd: list[str]) -> subprocess.CompletedProcess[str]:
        cmds.append(cmd)
        return _ok_proc(cmd)

    ctrl = _FakeController(connect_results=[True])
    sup = DeviceSupervisor(
        clock=clock,
        run_cmd=fake_run,
        max_recoveries_per_hour=2,
        window_s=3600.0,
    )

    r1 = sup.attempt_recovery(ctrl)
    assert r1.recovered is True
    assert r1.attempts_in_window == 1
    assert sup.remaining_budget() == 1

    clock.advance(900.0)  # t = 1900.0
    r2 = sup.attempt_recovery(ctrl)
    assert r2.recovered is True
    assert r2.attempts_in_window == 2
    assert sup.remaining_budget() == 0

    # At t = 4599.0 (3599s after r1), budget is still exhausted -> 0 new commands run.
    clock.advance(2699.0)
    cmds_before = len(cmds)
    r3 = sup.attempt_recovery(ctrl)
    assert r3.recovered is False
    assert r3.action == "budget_exhausted"
    assert r3.attempts_in_window == 2
    assert len(cmds) == cmds_before

    # Advance 1 more second to t = 4600.0 (3600s after r1) -> r1 expires, new attempt allowed.
    clock.advance(1.0)
    assert sup.attempts_in_window() == 1
    assert sup.remaining_budget() == 1
    r4 = sup.attempt_recovery(ctrl)
    assert r4.recovered is True
    assert r4.attempts_in_window == 2
    assert len(cmds) == cmds_before + 1


def test_never_runs_on_dry_run_controller_or_zero_poll_delay() -> None:
    cmds: list[list[str]] = []
    sup = DeviceSupervisor(
        clock=_FakeClock(0.0),
        run_cmd=lambda cmd: (cmds.append(cmd), _ok_proc(cmd))[1],
    )

    dry_ctrl = DryRunController()
    res_dry = sup.attempt_recovery(dry_ctrl)
    assert res_dry.recovered is False
    assert res_dry.action == "skipped_dry_run"
    assert res_dry.attempts_in_window == 0
    assert cmds == []

    live_fake = _FakeController(connect_results=[True])
    res_zero = sup.attempt_recovery(live_fake, poll_delay_s=0.0)
    assert res_zero.recovered is False
    assert res_zero.action == "skipped_zero_poll_delay"
    assert res_zero.attempts_in_window == 0
    assert cmds == []


def test_runner_integration_recovers_after_4_screencap_failures_and_resumes(tmp_path: Path) -> None:
    cal = load_calibration()
    catalog = load_catalog()
    match_end_frame = np.full((240, 180, 3), 42, dtype=np.uint8)
    match_end_frame[20:80, 20:100] = (15, 220, 90)
    tmpls = TemplateLibrary(screens={"match_end": match_end_frame[20:80, 20:100].copy()})
    recognizer = BoardRecognizer(cal=cal, templates=tmpls)
    assert recognizer.classify_screen(match_end_frame)[0] == ScreenState.MATCH_END

    # 4 outer iterations * 3 inner retries = 12 RuntimeErrors -> triggers recovery -> next frame succeeds.
    plan: list[np.ndarray | None | Exception] = [RuntimeError("adb dropped")] * 12 + [
        match_end_frame.copy()
    ]
    ctrl = _FakeController(connect_results=[True, True], screencap_plan=plan)
    cmds: list[list[str]] = []
    sup = DeviceSupervisor(
        clock=_FakeClock(10.0),
        run_cmd=lambda cmd: (cmds.append(cmd), _ok_proc(cmd))[1],
        max_recoveries_per_hour=2,
    )
    feed = _SpyThoughtFeed(tmp_path / "thoughts.jsonl")

    runner = BotRunner(
        catalog=catalog,
        calibration=cal,
        recognizer=recognizer,
        runs_dir=tmp_path,
    )
    report = runner.run_live(
        device_address="emulator-5554",
        hero="ronan",
        max_matches=1,
        max_turns=5,
        max_idle_polls=20,
        controller=ctrl,
        poll_delay_s=0.0,
        collect_rewards=False,
        daily_revenue=False,
        thought_feed=feed,
        device_supervisor=sup,
    )

    assert report.matches_completed == 1
    assert report.stop_reason != "screencap_disconnected"
    assert len(cmds) == 1
    assert sup.attempts_in_window() == 1

    alert_events = [e for e in feed.events if e["tag"] == "ALERT"]
    assert len(alert_events) == 1
    assert "Recovered device via adb_restart" in alert_events[0]["message"]

    log_records = [
        json.loads(line)
        for line in report.log_path.read_text(encoding="utf-8").strip().splitlines()
    ]
    recovery_events = [r for r in log_records if r.get("event") == "device_recovery"]
    assert len(recovery_events) == 1
    assert recovery_events[0]["recovered"] is True
    assert recovery_events[0]["action"] == "adb_restart"
    assert recovery_events[0]["attempts_in_window"] == 1


def test_runner_integration_stops_cleanly_when_recovery_budget_exhausted(tmp_path: Path) -> None:
    cal = load_calibration()
    catalog = load_catalog()
    recognizer = BoardRecognizer(cal=cal, templates=TemplateLibrary())

    # Screencap always raises RuntimeError -> recovers twice, 3rd outage hits 2/hr cap and stops.
    ctrl = _FakeController(connect_results=[True], screencap_plan=[])
    cmds: list[list[str]] = []
    sup = DeviceSupervisor(
        clock=_FakeClock(50.0),
        run_cmd=lambda cmd: (cmds.append(cmd), _ok_proc(cmd))[1],
        max_recoveries_per_hour=2,
        window_s=3600.0,
    )
    feed = _SpyThoughtFeed(tmp_path / "thoughts.jsonl")

    runner = BotRunner(
        catalog=catalog,
        calibration=cal,
        recognizer=recognizer,
        runs_dir=tmp_path,
    )
    report = runner.run_live(
        device_address="emulator-5554",
        hero="ronan",
        max_matches=1,
        max_turns=5,
        max_idle_polls=30,
        controller=ctrl,
        poll_delay_s=0.0,
        collect_rewards=False,
        daily_revenue=False,
        thought_feed=feed,
        device_supervisor=sup,
    )

    assert report.stop_reason == "screencap_disconnected"
    assert len(cmds) == 2
    assert sup.attempts_in_window() == 2

    alert_events = [e for e in feed.events if e["tag"] == "ALERT"]
    assert len(alert_events) == 3
    assert "budget_exhausted" in alert_events[-1]["message"]


def test_runner_auto_creates_supervisor_only_for_live_maa_controller(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cal = load_calibration()
    catalog = load_catalog()
    recognizer = BoardRecognizer(cal=cal, templates=TemplateLibrary())

    class _FakeMaaController(MaaAdbController):
        def connect(self) -> bool:
            return True

        def start_app(self, intent: str) -> bool:
            del intent
            return True

        def screencap(self) -> np.ndarray:
            raise RuntimeError("offline")

    created: list[str] = []

    class _RecordingSupervisor:
        def __init__(self) -> None:
            created.append("created")

        def attempt_recovery(
            self,
            ctrl: Any,
            *,
            serial: str = "emulator-5554",
            poll_delay_s: float | None = None,
        ) -> RecoveryResult:
            del ctrl, serial
            created.append(f"poll={poll_delay_s}")
            return RecoveryResult(
                recovered=False,
                action="test_abort",
                detail="forced stop",
                attempts_in_window=1,
            )

    monkeypatch.setattr(runner_mod, "DeviceSupervisor", _RecordingSupervisor)
    monkeypatch.setattr(runner_mod.time, "sleep", lambda _s: None)

    runner = BotRunner(
        catalog=catalog,
        calibration=cal,
        recognizer=recognizer,
        runs_dir=tmp_path,
    )

    # 1) poll_delay_s == 0 -> must NOT auto-create DeviceSupervisor even for MaaAdbController.
    rep_zero = runner.run_live(
        controller=_FakeMaaController(address="emulator-5554"),
        poll_delay_s=0.0,
        collect_rewards=False,
        daily_revenue=False,
    )
    assert rep_zero.stop_reason == "screencap_disconnected"
    assert created == []

    # 2) poll_delay_s > 0 + MaaAdbController -> auto-creates DeviceSupervisor and runs recovery.
    rep_live = runner.run_live(
        controller=_FakeMaaController(address="emulator-5554"),
        poll_delay_s=0.5,
        collect_rewards=False,
        daily_revenue=False,
    )
    assert rep_live.stop_reason == "screencap_disconnected"
    assert created == ["created", "poll=0.5"]

    # 3) DryRunController with failing screencap -> NEVER invokes even an explicit supervisor.
    class _FailingDryRun(DryRunController):
        def screencap(self) -> np.ndarray:
            raise RuntimeError("dry fail")

    spy_calls: list[str] = []

    class _SpySupervisor:
        def attempt_recovery(
            self,
            ctrl: Any,
            *,
            serial: str = "emulator-5554",
            poll_delay_s: float | None = None,
        ) -> RecoveryResult:
            del ctrl, poll_delay_s
            spy_calls.append(serial)
            return RecoveryResult(True, "unexpected", "should not run", 1)

    rep_dry = runner.run_live(
        controller=_FailingDryRun(),
        poll_delay_s=0.5,
        collect_rewards=False,
        daily_revenue=False,
        device_supervisor=_SpySupervisor(),
    )
    assert rep_dry.stop_reason == "screencap_disconnected"
    assert spy_calls == []


def test_default_emulator_script_is_repo_anchored_and_headless_creationflags(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert DEFAULT_EMULATOR_SCRIPT.is_absolute()
    assert DEFAULT_EMULATOR_SCRIPT.name == "start_emulator.ps1"

    captured_kwargs: dict[str, Any] = {}

    def _fake_subprocess_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        captured_kwargs.update(kwargs)
        return _ok_proc(cmd)

    monkeypatch.setattr(subprocess, "run", _fake_subprocess_run)
    _default_run_cmd(["powershell", "-NoProfile", "-WindowStyle", "Hidden", "-Command", "exit 0"])
    expected_flags = int(getattr(subprocess, "CREATE_NO_WINDOW", 0))
    assert captured_kwargs["creationflags"] == expected_flags


def test_check_guest_health_flags_sustained_load_or_swap_and_ignores_boot_burst() -> None:
    samples = [
        # Fresh boot (65s uptime): high load_1m=32.6 must NOT trigger false restart!
        "65.2 12.1\n---\n32.67 8.02 2.68 10/1000 999\n---\nMemAvailable: 1500000 kB\nSwapTotal: 2285944 kB\nSwapFree: 2177272 kB",
        # 9.4h uptime with load_5m=28.05 (thrashing guest): UNHEALTHY!
        "33840.0 900.0\n---\n28.75 28.05 21.24 10/1000 999\n---\nMemAvailable: 1359056 kB\nSwapTotal: 2285944 kB\nSwapFree: 1631556 kB",
        # 4h uptime with 1.8 GB swap used: UNHEALTHY!
        "14400.0 900.0\n---\n2.10 1.90 1.80 2/1000 999\n---\nMemAvailable: 900000 kB\nSwapTotal: 2285944 kB\nSwapFree: 400000 kB",
    ]
    idx = 0

    def fake_run(cmd: list[str]) -> subprocess.CompletedProcess[str]:
        nonlocal idx
        out = samples[idx]
        idx += 1
        return _ok_proc(cmd, stdout=out)

    sup = DeviceSupervisor(run_cmd=fake_run)
    h_boot = sup.check_guest_health("emulator-5554")
    assert h_boot.healthy is True
    assert h_boot.uptime_s == 65.2

    h_thrash = sup.check_guest_health("emulator-5554")
    assert h_thrash.healthy is False
    assert "load_5m=28.0" in h_thrash.reason or "load_5m=28.1" in h_thrash.reason

    h_swap = sup.check_guest_health("emulator-5554")
    assert h_swap.healthy is False
    assert "swap_used=" in h_swap.reason


def test_force_emulator_restart_skips_adb_quick_heal_and_cold_reboots() -> None:
    clock = _FakeClock(100.0)
    cmds: list[list[str]] = []

    def fake_run(cmd: list[str]) -> subprocess.CompletedProcess[str]:
        cmds.append(cmd)
        return _ok_proc(cmd)

    ctrl = _FakeController(connect_results=[True], start_app_results=[True])
    sup = DeviceSupervisor(clock=clock, run_cmd=fake_run)
    res = sup.attempt_recovery(ctrl, serial="emulator-5554", force_emulator_restart=True)

    assert res.recovered is True
    assert res.action == "emulator_cold_restart"
    assert len(cmds) == 1
    assert "-Restart" in cmds[0] and "-WaitForBoot" in cmds[0]
    assert ctrl.start_app_intents == [DEFAULT_APP_INTENT]


def test_runner_anr_storm_relaunches_app_at_3_and_cold_reboots_emulator_at_6(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cal = load_calibration()
    catalog = load_catalog()
    blank = np.zeros((1600, 720, 3), dtype=np.uint8)

    class _AnrController(_FakeController):
        def __init__(self) -> None:
            super().__init__(screencap_plan=[blank.copy() for _ in range(10)])
            self.stopped_pkgs: list[str] = []

        def stop_app(self, package: str) -> bool:
            self.stopped_pkgs.append(package)
            return True

    ctrl = _AnrController()
    recovery_calls: list[bool] = []

    class _MockSupervisor:
        def attempt_recovery(
            self,
            c: Any,
            *,
            serial: str = "emulator-5554",
            poll_delay_s: float | None = None,
            force_emulator_restart: bool = False,
        ) -> RecoveryResult:
            del c, serial, poll_delay_s
            recovery_calls.append(force_emulator_restart)
            return RecoveryResult(False, "budget_exhausted", "test cap", 2)

    monkeypatch.setattr(
        runner_mod,
        "_detect_android_anr_dismiss_point",
        lambda frame, ocr_fn: (214, 885, "wait"),
    )
    runner = BotRunner(
        recognizer=BoardRecognizer(cal=cal, templates=TemplateLibrary(), catalog=catalog),
        catalog=catalog,
        calibration=cal,
        runs_dir=tmp_path,
    )
    rep = runner.run_live(
        controller=ctrl,
        poll_delay_s=0.0,
        collect_rewards=False,
        daily_revenue=False,
        device_supervisor=_MockSupervisor(),
    )
    assert rep.stop_reason == "anr_loop_unrecoverable"
    assert ctrl.stopped_pkgs == ["com.rapidfiregames.backpackbrawl"]
    assert ctrl.start_app_intents == [DEFAULT_APP_INTENT, DEFAULT_APP_INTENT]
    assert recovery_calls == [True]



def test_network_device_recovery_reconnects_via_adb_connect_never_restarts_emulator() -> None:
    clock = _FakeClock(300.0)
    cmds: list[list[str]] = []

    def fake_run(cmd: list[str]) -> subprocess.CompletedProcess[str]:
        cmds.append(cmd)
        return _ok_proc(cmd, stdout="connected to 192.168.1.210:41234")

    ctrl = _FakeController(connect_results=[RuntimeError("adb offline"), True])
    sup = DeviceSupervisor(clock=clock, run_cmd=fake_run)

    res = sup.attempt_recovery(ctrl, serial="192.168.1.210:41234")
    assert res.recovered is True
    assert res.action == "network_reconnect"
    assert cmds[-1] == ["adb", "connect", "192.168.1.210:41234"]
    assert not any("start_emulator" in " ".join(c) for c in cmds)
    assert ctrl.start_app_intents == [DEFAULT_APP_INTENT]


@pytest.mark.parametrize("force", [False, True])
def test_usb_device_recovery_never_restarts_emulator(force: bool) -> None:
    clock = _FakeClock(400.0)
    cmds: list[list[str]] = []

    def fake_run(cmd: list[str]) -> subprocess.CompletedProcess[str]:
        cmds.append(cmd)
        return _ok_proc(cmd)

    ctrl = _FakeController(connect_results=[RuntimeError("adb offline")])
    sup = DeviceSupervisor(clock=clock, run_cmd=fake_run)

    res = sup.attempt_recovery(ctrl, serial="R5CWC1PGKRJ", force_emulator_restart=force)
    assert res.recovered is False
    assert res.action == "physical_device_unrecoverable"
    assert not any("start_emulator" in " ".join(c) for c in cmds)


def test_guest_health_skips_physical_devices_without_running_adb() -> None:
    cmds: list[list[str]] = []

    def fake_run(cmd: list[str]) -> subprocess.CompletedProcess[str]:
        cmds.append(cmd)
        return _ok_proc(cmd, stdout="SwapTotal: 8000000 kB\nSwapFree: 1000000 kB\n")

    sup = DeviceSupervisor(run_cmd=fake_run)
    status = sup.check_guest_health("192.168.1.211:40305")
    assert status.healthy is True
    assert cmds == []
