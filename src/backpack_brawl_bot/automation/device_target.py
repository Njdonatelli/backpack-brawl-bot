"""Which ADB device the bot drives, and how to get a real device ready for it.

Every entry point (``bbb`` commands, the live feed, catalog tools) resolves its serial
through :func:`resolve_device_serial`, so switching between the emulator and a real
phone or tablet is one edit to ``config/device.yaml`` (or the ``BBB_DEVICE`` env var).
"""

from __future__ import annotations

import ctypes
import os
import re
import subprocess
import sys
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path

import yaml

DEFAULT_DEVICE = "emulator-5554"
DEVICE_ENV_VAR = "BBB_DEVICE"
DEVICE_CONFIG_PATH = Path(__file__).resolve().parents[3] / "config" / "device.yaml"

# Native Samsung Galaxy Tab S8+ (SM-X800) portrait resolution.
# Nick's rule (2026-12-14): always run physical tablets at native resolution
# (1752x2800 / density 340, paired with config/calibration_1752x2800.yaml) rather
# than overriding `wm size` down to 720x1600.
PREFERRED_DISPLAY_SIZE = "1752x2800"
PREFERRED_DISPLAY_DENSITY = 340
SUPPORTED_DISPLAY_SIZES = ("1752x2800", "1080x2400", "720x1600")
GAME_BOOSTER_PACKAGE = "com.samsung.android.game.gametools"

_VALID_SERIAL_RE = re.compile(r"^[A-Za-z0-9._:-]{1,64}$")
_EMULATOR_SERIAL_RE = re.compile(r"emulator-\d+")
_IP_PORT_SERIAL_RE = re.compile(r"\d{1,3}(?:\.\d{1,3}){3}:\d{1,5}")
# Wireless-debugging serial from mDNS discovery. Unlike ip:port it survives the port
# change that happens every time wireless debugging restarts, so prefer it in config.
_MDNS_TLS_SERIAL_RE = re.compile(r"adb-[A-Za-z0-9-]+\._adb-tls-connect\._tcp")

RunFn = Callable[[list[str]], subprocess.CompletedProcess[str]]


def _default_run(cmd: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, capture_output=True, text=True, timeout=10.0, check=False)


def validate_serial(serial: str) -> str:
    """Return the stripped serial, or raise ValueError if it could inject shell syntax."""
    cleaned = str(serial or "").strip()
    if not _VALID_SERIAL_RE.fullmatch(cleaned) or cleaned.startswith("-"):
        raise ValueError(f"Invalid ADB device serial: {serial!r}")
    return cleaned


def is_emulator_serial(serial: str) -> bool:
    return bool(_EMULATOR_SERIAL_RE.fullmatch(str(serial or "").strip()))


def is_network_serial(serial: str) -> bool:
    """True for Wi-Fi ADB serials, which ``adb connect`` can re-establish without a human."""
    s = str(serial or "").strip()
    return bool(_IP_PORT_SERIAL_RE.fullmatch(s) or _MDNS_TLS_SERIAL_RE.fullmatch(s))


def _serial_from_config(config_path: Path) -> str | None:
    try:
        data = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError):
        return None
    if not isinstance(data, dict):
        return None
    value = data.get("serial")
    return str(value).strip() if value else None


def resolve_device_serial(
    explicit: str | None = None,
    *,
    environ: Mapping[str, str] | None = None,
    config_path: Path = DEVICE_CONFIG_PATH,
) -> str:
    """Pick the device: explicit flag, then ``BBB_DEVICE``, then config/device.yaml, then the emulator."""
    env = os.environ if environ is None else environ
    for candidate in (explicit, env.get(DEVICE_ENV_VAR), _serial_from_config(config_path)):
        if candidate and str(candidate).strip():
            return validate_serial(str(candidate))
    return DEFAULT_DEVICE


def _adb_state(serial: str, run: RunFn) -> str:
    try:
        res = run(["adb", "-s", serial, "get-state"])
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    return (res.stdout or "").strip() if res.returncode == 0 else "offline"


def ensure_device_online(serial: str, *, run: RunFn = _default_run) -> bool:
    """Make sure ADB can reach ``serial``; re-runs ``adb connect`` for Wi-Fi devices."""
    clean = validate_serial(serial)
    if _adb_state(clean, run) == "device":
        return True
    if not is_network_serial(clean):
        return False
    try:
        run(["adb", "connect", clean])
    except (OSError, subprocess.SubprocessError):
        return False
    return _adb_state(clean, run) == "device"


@dataclass
class DevicePrepReport:
    """What :func:`prepare_physical_device` changed and what still needs a human."""

    changed: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def _shell(serial: str, command: str, run: RunFn) -> str:
    try:
        res = run(["adb", "-s", serial, "shell", command])
    except (OSError, subprocess.SubprocessError):
        return ""
    return (res.stdout or "").strip()


def get_device_display_size(serial: str, *, run: RunFn = _default_run) -> str:
    """Return effective ``WxH`` display size (override if set, else physical) or empty string."""
    clean = validate_serial(serial)
    wm_size = _shell(clean, "wm size", run)
    if not wm_size:
        return ""
    override = re.search(r"Override size: (\d+x\d+)", wm_size)
    physical = re.search(r"Physical size: (\d+x\d+)", wm_size)
    match = override or physical
    return match.group(1) if match else ""


def prepare_physical_device(serial: str, *, run: RunFn = _default_run) -> DevicePrepReport:
    """Undo device settings that silently break automation on a real phone or tablet.

    Emulators are left alone: ``scripts/start_emulator.ps1`` owns their setup.
    """
    clean = validate_serial(serial)
    report = DevicePrepReport()
    if is_emulator_serial(clean):
        return report

    # Samsung Game Booster "touch protection" draws a dimmed overlay over the game that
    # swallows every tap, including injected ones, and Game Booster re-arms it on its own
    # (seen twice on 2026-12-10). Disabling Game Booster is the only fix that holds.
    # Undo by hand: adb shell pm enable com.samsung.android.game.gametools
    if GAME_BOOSTER_PACKAGE in _shell(clean, f"pm list packages -e {GAME_BOOSTER_PACKAGE}", run):
        _shell(clean, f"pm disable-user --user 0 {GAME_BOOSTER_PACKAGE}", run)
        report.changed.append("samsung_game_booster_disabled")
    if _shell(clean, "settings get secure game_touchscreen_lock", run) == "1":
        _shell(clean, "settings put secure game_touchscreen_lock 0", run)
        report.changed.append("samsung_game_touch_lock_disabled")

    wm_size = _shell(clean, "wm size", run)
    if wm_size:
        override = re.search(r"Override size: (\d+x\d+)", wm_size)
        physical = re.search(r"Physical size: (\d+x\d+)", wm_size)
        physical_size = physical.group(1) if physical else ""
        effective = (override or physical).group(1) if (override or physical) else ""
        if override and physical_size in SUPPORTED_DISPLAY_SIZES:
            # Restore native tablet resolution whenever a stale lower-res override is active.
            _shell(clean, "wm size reset", run)
            _shell(clean, "wm density reset", run)
            report.changed.append("display_reset_to_native")
            effective = physical_size
        elif effective not in SUPPORTED_DISPLAY_SIZES:
            report.warnings.append(
                f"display is {effective or 'unknown'}, calibration supports {SUPPORTED_DISPLAY_SIZES}; "
                f"run: adb -s {clean} shell wm size {PREFERRED_DISPLAY_SIZE}; "
                f"adb -s {clean} shell wm density {PREFERRED_DISPLAY_DENSITY}"
            )

    battery = _shell(clean, "dumpsys battery", run)
    if battery and not re.search(r"(AC|USB|Wireless) powered: true", battery):
        level = re.search(r"level: (\d+)", battery)
        level_note = f" at {level.group(1)}%" if level else ""
        report.warnings.append(f"device is on battery{level_note}; plug it in for long runs")

    _shell(clean, "input keyevent KEYCODE_WAKEUP", run)
    return report


_HIGH_PRIORITY_CLASS = 0x00000080


def boost_process_priority() -> bool:
    """Raise this process to High priority on Windows so OCR wins CPU fights.

    Measured 2026-12-10 on a busy PC: full-frame OCR dropped from about 2.3 s to 1.4 s.
    Only for real devices: on the emulator it would starve QEMU, which renders the game.
    """
    if sys.platform != "win32":
        return False
    try:
        kernel32 = ctypes.windll.kernel32
        get_current_process = kernel32.GetCurrentProcess
        get_current_process.restype = ctypes.c_void_p
        set_priority_class = kernel32.SetPriorityClass
        set_priority_class.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        set_priority_class.restype = ctypes.c_bool
        return bool(set_priority_class(get_current_process(), _HIGH_PRIORITY_CLASS))
    except (AttributeError, OSError):
        return False
