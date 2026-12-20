from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from backpack_brawl_bot.automation import device_target as dt

TABLET_MDNS = "adb-R52T40JLJJL-HK6B6w._adb-tls-connect._tcp"


class _FakeAdb:
    """Scripted adb: maps a command (joined by spaces) to stdout; records every call."""

    def __init__(self, replies: dict[str, str], *, state: str = "device") -> None:
        self.replies = replies
        self.state = state
        self.calls: list[str] = []

    def __call__(self, cmd: list[str]) -> subprocess.CompletedProcess[str]:
        joined = " ".join(cmd)
        self.calls.append(joined)
        if joined.endswith("get-state"):
            rc = 0 if self.state == "device" else 1
            return subprocess.CompletedProcess(cmd, rc, stdout=self.state if rc == 0 else "", stderr="")
        if cmd[:2] == ["adb", "connect"]:
            self.state = "device"
            return subprocess.CompletedProcess(cmd, 0, stdout="connected", stderr="")
        out = next((v for k, v in self.replies.items() if joined.endswith(k)), "")
        return subprocess.CompletedProcess(cmd, 0, stdout=out, stderr="")


def test_resolve_prefers_flag_then_env_then_config(tmp_path: Path) -> None:
    cfg = tmp_path / "device.yaml"
    cfg.write_text(f"serial: {TABLET_MDNS}\n", encoding="utf-8")
    env = {dt.DEVICE_ENV_VAR: "192.168.1.211:40305"}

    assert dt.resolve_device_serial("emulator-5556", environ=env, config_path=cfg) == "emulator-5556"
    assert dt.resolve_device_serial(None, environ=env, config_path=cfg) == "192.168.1.211:40305"
    assert dt.resolve_device_serial(None, environ={}, config_path=cfg) == TABLET_MDNS
    missing = tmp_path / "nope.yaml"
    assert dt.resolve_device_serial(None, environ={}, config_path=missing) == dt.DEFAULT_DEVICE


def test_resolve_rejects_shell_injection(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        dt.resolve_device_serial("emulator-5554; reboot", environ={}, config_path=tmp_path / "x")
    with pytest.raises(ValueError):
        dt.resolve_device_serial("-s", environ={}, config_path=tmp_path / "x")


@pytest.mark.parametrize(
    ("serial", "emulator", "network"),
    [
        ("emulator-5554", True, False),
        ("192.168.1.211:40305", False, True),
        (TABLET_MDNS, False, True),
        ("R52T40JLJJL", False, False),
    ],
)
def test_serial_kinds(serial: str, emulator: bool, network: bool) -> None:
    assert dt.is_emulator_serial(serial) is emulator
    assert dt.is_network_serial(serial) is network


def test_ensure_online_reconnects_wifi_but_not_usb() -> None:
    wifi = _FakeAdb({}, state="offline")
    assert dt.ensure_device_online(TABLET_MDNS, run=wifi) is True
    assert f"adb connect {TABLET_MDNS}" in wifi.calls

    usb = _FakeAdb({}, state="offline")
    assert dt.ensure_device_online("R52T40JLJJL", run=usb) is False
    assert not any(c.startswith("adb connect") for c in usb.calls)


def test_prepare_disables_samsung_touch_lock_and_flags_battery() -> None:
    adb = _FakeAdb(
        {
            "pm list packages -e com.samsung.android.game.gametools": "package:com.samsung.android.game.gametools",
            "settings get secure game_touchscreen_lock": "1",
            "wm size": "Physical size: 1752x2800\nOverride size: 1080x2400",
            "dumpsys battery": "  AC powered: false\n  USB powered: false\n  level: 38",
        }
    )
    report = dt.prepare_physical_device(TABLET_MDNS, run=adb)

    assert report.changed == [
        "samsung_game_booster_disabled",
        "samsung_game_touch_lock_disabled",
        "display_reset_to_native",
    ]
    assert any("pm disable-user --user 0 com.samsung.android.game.gametools" in c for c in adb.calls)
    assert any("settings put secure game_touchscreen_lock 0" in c for c in adb.calls)
    assert any("wm size reset" in c for c in adb.calls)
    assert any("wm density reset" in c for c in adb.calls)
    assert len(report.warnings) == 1 and "battery at 38%" in report.warnings[0]


def test_prepare_accepts_native_tablet_resolution_without_warnings() -> None:
    adb = _FakeAdb(
        {
            "settings get secure game_touchscreen_lock": "0",
            "wm size": "Physical size: 1752x2800",
            "dumpsys battery": "  AC powered: true\n  level: 90",
        }
    )
    report = dt.prepare_physical_device(TABLET_MDNS, run=adb)

    assert report.changed == []
    assert report.warnings == []
    assert not any("wm size" in c and "reset" in c for c in adb.calls)


def test_prepare_warns_when_physical_resolution_is_unsupported() -> None:
    adb = _FakeAdb(
        {
            "settings get secure game_touchscreen_lock": "0",
            "wm size": "Physical size: 1440x3120",
            "dumpsys battery": "  AC powered: true\n  level: 90",
        }
    )
    report = dt.prepare_physical_device(TABLET_MDNS, run=adb)

    assert report.changed == []
    assert len(report.warnings) == 1 and "wm size 1752x2800" in report.warnings[0]
    assert not any("settings put" in c for c in adb.calls)


def test_prepare_leaves_emulator_alone() -> None:
    adb = _FakeAdb({"settings get secure game_touchscreen_lock": "1"})
    report = dt.prepare_physical_device("emulator-5554", run=adb)
    assert report.changed == [] and report.warnings == [] and adb.calls == []


def test_boost_process_priority_never_raises() -> None:
    assert dt.boost_process_priority() in (True, False)


@pytest.mark.parametrize("override", ["720x1600", "1080x2400"])
def test_prepare_resets_stale_lower_res_override_on_native_tablet(override: str) -> None:
    adb = _FakeAdb(
        {
            "settings get secure game_touchscreen_lock": "0",
            "wm size": f"Physical size: 1752x2800\nOverride size: {override}",
            "dumpsys battery": "  AC powered: true\n  level: 90",
        }
    )
    report = dt.prepare_physical_device(TABLET_MDNS, run=adb)
    assert report.changed == ["display_reset_to_native"] and report.warnings == []
    assert any("wm size reset" in c for c in adb.calls)
    assert any("wm density reset" in c for c in adb.calls)
