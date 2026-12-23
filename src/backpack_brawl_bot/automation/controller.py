"""Device controller abstractions wrapping MaaFramework AdbController and DryRunController."""

from __future__ import annotations

import atexit
import math
import os
import re
import shutil
import struct
import subprocess
import tempfile
import threading
import time
from contextlib import suppress
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import cv2
import numpy as np
from maa.controller import AdbController
from maa.define import MaaAdbInputMethodEnum, MaaAdbScreencapMethodEnum
from maa.toolkit import Toolkit

from backpack_brawl_bot.automation.device_target import is_emulator_serial

_VALID_ADB_ADDRESS_RE = re.compile(r"^[A-Za-z0-9._:-]{1,64}$")

# KI-03: Hard deadlines for MaaFramework Job.wait() calls so wedged ADB/Unity IPC
# never hangs the bot indefinitely (101s freeze observed on 2026-12-08).
# Native high-res wireless ADB (e.g. Tab S8+ 1752x2800) needs ~25-35s for initial
# screencap-method probing during post_connection.
MAA_CONNECT_TIMEOUT_S: float = 45.0
MAA_SCREENCAP_TIMEOUT_S: float = 20.0
MAA_INPUT_TIMEOUT_S: float = 10.0
MAA_CLEANUP_TIMEOUT_S: float = 2.0
MAA_APP_TIMEOUT_S: float = 15.0
_JOB_POLL_INTERVAL_S: float = 0.01

# Generous SwiftShader-safe drag/rotate timings (emulator runs ~6-12 FPS = 83-167ms/frame).
# Enforced as floors inside MaaAdbController for emulator serials so every placement, repack,
# rescue, and sell caller benefits uniformly even when passing shorter legacy duration_ms hints.
DRAG_PICKUP_HOLD_S: float = 0.24
DRAG_MIN_SLIDE_MS: int = 560
DRAG_MOVE_STEPS: int = 12
DRAG_PRE_RELEASE_HOLD_S: float = 0.36
DRAG_POST_RELEASE_HOLD_S: float = 0.12
DRAG_PRE_ROTATE_HOLD_S: float = 0.28
DRAG_ROTATE_TAP_HOLD_S: float = 0.22
DRAG_ROTATE_TAP_GAP_S: float = 0.26
DRAG_ROTATE_PRE_RELEASE_HOLD_S: float = 0.38

# Faster 60-120Hz physical device drag/rotate timings (e.g. Galaxy Tab S8+ SM-X800).
# Cuts drag duration from ~1.3s to ~0.43s and 2-step rotate from ~2.5s to ~0.85s while
# still giving Unity enough frames to register pickup, smoothstep slide, rotate, and snap.
PHYSICAL_DRAG_PICKUP_HOLD_S: float = 0.08
PHYSICAL_DRAG_MIN_SLIDE_MS: int = 200
PHYSICAL_DRAG_MOVE_STEPS: int = 8
PHYSICAL_DRAG_PRE_RELEASE_HOLD_S: float = 0.10
PHYSICAL_DRAG_POST_RELEASE_HOLD_S: float = 0.05
PHYSICAL_DRAG_PRE_ROTATE_HOLD_S: float = 0.08
PHYSICAL_DRAG_ROTATE_TAP_HOLD_S: float = 0.06
PHYSICAL_DRAG_ROTATE_TAP_GAP_S: float = 0.08
PHYSICAL_DRAG_ROTATE_PRE_RELEASE_HOLD_S: float = 0.10

# On-device atomic MaaTouch batched drag parameters (zero mid-gesture ADB/Wi-Fi jitter).
# Target cruise speed (~4.5 px/ms at 1752x2800) keeps drag speed consistent across short
# 1-cell slides and full-board drags, with 12ms (~83Hz) on-device steps.
BATCHED_DRAG_STEP_MS: int = 12
BATCHED_DRAG_MIN_SLIDE_MS: int = 140
BATCHED_DRAG_MAX_SLIDE_MS: int = 340
BATCHED_DRAG_CRUISE_PX_PER_MS: float = 4.5
BATCHED_DRAG_RAMP_FRAC: float = 0.20
MAATOUCH_REMOTE_PATH: str = "/data/local/tmp/bbb_maatouch"


def _wait_job(job: Any, timeout_s: float, op_name: str) -> Any:
    """Wait for a MaaFramework Job with a bounded deadline (KI-03).

    Real MaaFramework Jobs expose a non-blocking boolean ``.done`` property; polling it
    avoids blocking forever in native ``Job.wait()`` when ADB or SurfaceFlinger wedges.
    Lightweight test stubs without a boolean ``.done`` fall through directly to ``.wait()``.
    """
    if isinstance(getattr(job, "done", None), bool):
        deadline = time.monotonic() + max(0.05, float(timeout_s))
        while not job.done:
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    f"MaaFramework {op_name} timed out after {timeout_s:.1f}s"
                )
            time.sleep(_JOB_POLL_INTERVAL_S)
    return job.wait()


def _decode_android_raw_screencap(
    raw: bytes,
    target_hw: tuple[int, int] | None = None,
) -> np.ndarray | None:
    """Decode an Android raw RGBA_8888 ``screencap`` dump (12- or 16-byte header) into BGR uint8."""
    if len(raw) < 16:
        return None
    w, h, fmt = struct.unpack_from("<III", raw, 0)
    if fmt != 1 or w <= 0 or h <= 0 or w > 8192 or h > 8192:
        return None
    pixel_bytes = w * h * 4
    hdr_len = len(raw) - pixel_bytes
    if hdr_len not in (12, 16):
        return None
    rgba = np.frombuffer(raw, dtype=np.uint8, offset=hdr_len, count=pixel_bytes).reshape((h, w, 4))
    bgr = cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGR)
    if target_hw is not None and (h, w) != target_hw:
        th, tw = int(target_hw[0]), int(target_hw[1])
        if th > 0 and tw > 0:
            bgr = cv2.resize(bgr, (tw, th), interpolation=cv2.INTER_AREA)
    return bgr


def _smoothstep(t: float) -> float:
    """Cubic S-curve (3t^2 - 2t^3): gentle pickup lift-off and decelerating snap landing."""
    c = max(0.0, min(1.0, t))
    return c * c * (3.0 - 2.0 * c)


def _trapezoidal_progress(t: float, ramp_frac: float = BATCHED_DRAG_RAMP_FRAC) -> float:
    """Trapezoidal velocity curve: linear ramp-up, constant-speed cruise, smooth ramp-down."""
    c = max(0.0, min(1.0, float(t)))
    r = max(0.01, min(0.49, float(ramp_frac)))
    v = 1.0 / (1.0 - r)
    if c < r:
        return (v / (2.0 * r)) * c * c
    if c <= 1.0 - r:
        return (v * r) / 2.0 + v * (c - r)
    rem = 1.0 - c
    return 1.0 - (v / (2.0 * r)) * rem * rem


def build_batched_drag_script(
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    *,
    touch_wh: tuple[int, int],
    pressure: int = 255,
    pickup_hold_ms: int = 80,
    pre_release_hold_ms: int = 100,
    rotation_steps: int = 0,
    tap_xy: tuple[int, int] | None = None,
    pre_rotate_hold_ms: int = 80,
    rotate_tap_hold_ms: int = 60,
    rotate_tap_gap_ms: int = 80,
    slide_ms: int | None = None,
    step_ms: int = BATCHED_DRAG_STEP_MS,
) -> tuple[str, int]:
    """Build a single atomic MaaTouch script: hold A -> consistent-speed ramp to B -> release.

    Uses MaaTouch's on-device `w <ms>` wait opcode so the entire gesture executes inside
    Android's ControlThread with zero mid-gesture ADB/Wi-Fi round-trips.
    Returns `(script_text, total_on_device_ms)`.
    """
    tw, th = max(1, int(touch_wh[0])), max(1, int(touch_wh[1]))

    def _clamp(px: int, py: int) -> tuple[int, int]:
        return max(0, min(tw - 1, int(px))), max(0, min(th - 1, int(py)))

    sx, sy = _clamp(x1, y1)
    ex, ey = _clamp(x2, y2)
    # MaaTouch InputThread divides pressure by 255 using integer division, so send max pressure (255).
    p = max(1, int(pressure))
    eff_step_ms = max(8, int(step_ms))

    if slide_ms is None:
        dist_px = math.hypot(ex - sx, ey - sy)
        # Scale cruise speed proportionally to screen diagonal (reference: 1752x2800).
        diag_scale = math.hypot(tw, th) / math.hypot(1752.0, 2800.0)
        px_per_ms = max(1.0, BATCHED_DRAG_CRUISE_PX_PER_MS * diag_scale)
        est_ms = round(dist_px / px_per_ms)
        eff_slide_ms = max(BATCHED_DRAG_MIN_SLIDE_MS, min(BATCHED_DRAG_MAX_SLIDE_MS, est_ms))
    else:
        eff_slide_ms = max(BATCHED_DRAG_MIN_SLIDE_MS, min(BATCHED_DRAG_MAX_SLIDE_MS, int(slide_ms)))

    steps = max(4, round(eff_slide_ms / eff_step_ms))
    actual_step_ms = max(8, round(eff_slide_ms / steps))

    lines: list[str] = []
    total_ms = 0

    # 1. Touch and hold point A so Unity registers item pickup cleanly.
    lines.append(f"d 0 {sx} {sy} {p}")
    hold_a = max(20, int(pickup_hold_ms))
    lines.append(f"w {hold_a}")
    total_ms += hold_a

    # 2. Ramp cursor up, cruise at consistent speed, and decelerate cleanly onto point B.
    for i in range(1, steps + 1):
        frac = 1.0 if i == steps else _trapezoidal_progress(i / steps)
        nx, ny = (ex, ey) if i == steps else _clamp(round(sx + (ex - sx) * frac), round(sy + (ey - sy) * frac))
        lines.append(f"m 0 {nx} {ny} {p}")
        lines.append(f"w {actual_step_ms}")
        total_ms += actual_step_ms

    # 3. Optional 2-finger rotate while holding contact 0 at point B.
    rot = int(rotation_steps) % 4
    if rot > 0 and tap_xy is not None:
        rtx, rty = _clamp(tap_xy[0], tap_xy[1])
        pre_rot = max(20, int(pre_rotate_hold_ms))
        lines.append(f"w {pre_rot}")
        total_ms += pre_rot
        tap_hold = max(20, int(rotate_tap_hold_ms))
        tap_gap = max(20, int(rotate_tap_gap_ms))
        for _ in range(rot):
            lines.append(f"d 1 {rtx} {rty} {p}")
            lines.append(f"w {tap_hold}")
            lines.append("u 1")
            lines.append(f"w {tap_gap}")
            total_ms += tap_hold + tap_gap

    # 4. Brief settle hold at point B so Unity's grid snap magnet locks, then release.
    hold_b = max(20, int(pre_release_hold_ms))
    lines.append(f"w {hold_b}")
    total_ms += hold_b
    lines.append("u 0")
    lines.append("c")
    return "\n".join(lines) + "\n", total_ms


class BatchedMaaTouchDriver:
    """Persistent on-device MaaTouch stdin pipe for jitter-free atomic drag/rotate gestures."""

    def __init__(self, adb_path: Path, address: str) -> None:
        self._adb_path = Path(adb_path)
        self._address = str(address)
        self._proc: subprocess.Popen[str] | None = None
        self._touch_wh: tuple[int, int] | None = None
        self._max_pressure: int = 255
        self._pushed: bool = False
        self._lock = threading.Lock()
        self._closed = False
        atexit.register(self.close)

    @staticmethod
    def _find_local_maatouch() -> Path | None:
        base = getattr(AdbController, "AGENT_BINARY_PATH", None)
        if not base:
            return None
        cand = Path(base) / "maatouch" / "universal" / "maatouch"
        return cand if cand.is_file() else None

    def _ensure_started(self) -> bool:
        if self._closed:
            return False
        if self._proc is not None and self._proc.poll() is None and self._touch_wh is not None:
            return True
        self._stop_proc()
        if not _VALID_ADB_ADDRESS_RE.fullmatch(self._address.strip()):
            return False
        local_bin = self._find_local_maatouch()
        if local_bin is None:
            return False
        if not self._pushed:
            try:
                push_res = subprocess.run(
                    [str(self._adb_path), "-s", self._address, "push", str(local_bin), MAATOUCH_REMOTE_PATH],
                    capture_output=True,
                    text=True,
                    timeout=10.0,
                    check=False,
                )
            except (OSError, subprocess.SubprocessError):
                return False
            if push_res.returncode != 0:
                return False
            self._pushed = True

        try:
            proc = subprocess.Popen(
                [
                    str(self._adb_path),
                    "-s",
                    self._address,
                    "shell",
                    f"CLASSPATH={MAATOUCH_REMOTE_PATH}",
                    "app_process",
                    "/",
                    "com.shxyke.MaaTouch.App",
                ],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
        except OSError:
            return False

        # Read the "^ <contacts> <max_x> <max_y> <max_pressure>" banner with a bounded timeout.
        banner_box: list[str] = []

        def _read_banner() -> None:
            assert proc.stdout is not None
            for _ in range(5):
                line = proc.stdout.readline()
                if not line:
                    break
                if line.startswith("^"):
                    banner_box.append(line.strip())
                    break

        t = threading.Thread(target=_read_banner, daemon=True)
        t.start()
        t.join(timeout=5.0)
        if not banner_box:
            with suppress(OSError):
                proc.terminate()
            return False

        parts = banner_box[0].split()
        try:
            max_x = int(parts[2])
            max_y = int(parts[3])
            max_p = int(parts[4]) if len(parts) >= 5 else 255
        except (IndexError, ValueError):
            with suppress(OSError):
                proc.terminate()
            return False
        if max_x <= 0 or max_y <= 0:
            with suppress(OSError):
                proc.terminate()
            return False

        self._proc = proc
        self._touch_wh = (max_x, max_y)
        self._max_pressure = max(1, max_p)
        return True

    def _stop_proc(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is None:
            return
        with suppress(OSError, ValueError):
            if proc.stdin is not None and proc.poll() is None:
                proc.stdin.write("r\nc\n")
                proc.stdin.flush()
                proc.stdin.close()
        with suppress(OSError):
            proc.terminate()
        with suppress(OSError, subprocess.SubprocessError):
            proc.wait(timeout=1.5)

    def close(self) -> None:
        """Cleanly reset contacts and stop the on-device MaaTouch daemon."""
        self._closed = True
        with self._lock:
            self._stop_proc()

    def execute_drag(
        self,
        x1: int,
        y1: int,
        x2: int,
        y2: int,
        *,
        frame_hw: tuple[int, int],
        pickup_hold_ms: int = 80,
        pre_release_hold_ms: int = 100,
        post_release_hold_s: float = 0.05,
        rotation_steps: int = 0,
        tap_xy: tuple[int, int] | None = None,
        pre_rotate_hold_ms: int = 80,
        rotate_tap_hold_ms: int = 60,
        rotate_tap_gap_ms: int = 80,
        slide_ms: int | None = None,
    ) -> bool:
        """Scale frame coordinates to native touch coordinates and execute drag atomically on-device."""
        fh, fw = int(frame_hw[0]), int(frame_hw[1])
        if fh <= 0 or fw <= 0:
            return False
        with self._lock:
            for _attempt in range(2):
                if not self._ensure_started() or self._touch_wh is None or self._proc is None or self._proc.stdin is None:
                    return False
                tw, th = self._touch_wh
                # Match orientation (portrait vs landscape) cleanly against the frame aspect ratio.
                if (fw < fh and tw > th) or (fw > fh and tw < th):
                    tw, th = th, tw
                sx = round(x1 * (tw / float(fw)))
                sy = round(y1 * (th / float(fh)))
                ex = round(x2 * (tw / float(fw)))
                ey = round(y2 * (th / float(fh)))
                scaled_tap = (
                    (round(tap_xy[0] * (tw / float(fw))), round(tap_xy[1] * (th / float(fh))))
                    if tap_xy is not None
                    else None
                )
                script, total_ms = build_batched_drag_script(
                    sx,
                    sy,
                    ex,
                    ey,
                    touch_wh=(tw, th),
                    pressure=self._max_pressure,
                    pickup_hold_ms=pickup_hold_ms,
                    pre_release_hold_ms=pre_release_hold_ms,
                    rotation_steps=rotation_steps,
                    tap_xy=scaled_tap,
                    pre_rotate_hold_ms=pre_rotate_hold_ms,
                    rotate_tap_hold_ms=rotate_tap_hold_ms,
                    rotate_tap_gap_ms=rotate_tap_gap_ms,
                    slide_ms=slide_ms,
                )
                try:
                    self._proc.stdin.write(script)
                    self._proc.stdin.flush()
                except (OSError, ValueError):
                    self._stop_proc()
                    continue
                time.sleep(total_ms / 1000.0 + max(0.0, float(post_release_hold_s)))
                return True
        return False

    def execute_flick(
        self,
        x1: int,
        y1: int,
        x2: int,
        y2: int,
        *,
        frame_hw: tuple[int, int],
        duration_ms: int = 42,
    ) -> bool:
        """Execute an atomic low-latency swipe flick (~42ms) with zero pickup/release hold."""
        fh, fw = int(frame_hw[0]), int(frame_hw[1])
        if fh <= 0 or fw <= 0:
            return False
        dur = max(24, min(120, int(duration_ms)))
        steps = 4
        step_ms = max(6, dur // steps)
        with self._lock:
            for _attempt in range(2):
                if not self._ensure_started() or self._touch_wh is None or self._proc is None or self._proc.stdin is None:
                    return False
                tw, th = self._touch_wh
                if (fw < fh and tw > th) or (fw > fh and tw < th):
                    tw, th = th, tw
                sx = max(0, min(tw - 1, round(x1 * (tw / float(fw)))))
                sy = max(0, min(th - 1, round(y1 * (th / float(fh)))))
                ex = max(0, min(tw - 1, round(x2 * (tw / float(fw)))))
                ey = max(0, min(th - 1, round(y2 * (th / float(fh)))))
                p = self._max_pressure
                lines = [f"d 0 {sx} {sy} {p}", f"w {step_ms}"]
                total_ms = step_ms
                for i in range(1, steps + 1):
                    frac = i / float(steps)
                    nx = max(0, min(tw - 1, round(sx + (ex - sx) * frac)))
                    ny = max(0, min(th - 1, round(sy + (ey - sy) * frac)))
                    lines.append(f"m 0 {nx} {ny} {p}")
                    lines.append(f"w {step_ms}")
                    total_ms += step_ms
                lines.append("u 0")
                lines.append("c")
                try:
                    self._proc.stdin.write("\n".join(lines) + "\n")
                    self._proc.stdin.flush()
                except (OSError, ValueError):
                    self._stop_proc()
                    continue
                time.sleep(total_ms / 1000.0)
                return True
        return False


@runtime_checkable
class DeviceController(Protocol):
    """Protocol for device input and screen capture."""

    def connect(self) -> bool:
        """Connect to the target device."""
        ...

    def screencap(self) -> np.ndarray:
        """Capture the current screen as a BGR uint8 numpy array."""
        ...

    def click(self, x: int, y: int) -> bool:
        """Tap at (x, y) in device coordinates."""
        ...

    def drag(
        self,
        x1: int,
        y1: int,
        x2: int,
        y2: int,
        duration_ms: int = 300,
    ) -> bool:
        """Swipe/drag from (x1, y1) to (x2, y2)."""
        ...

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
        """Drag an item with finger 0 while tapping with finger 1 to rotate it."""
        ...

    def start_app(self, intent: str) -> bool:
        """Launch an Android app by package/activity intent."""
        ...


class MaaAdbController:
    """Live device controller backed by MaaFramework's AdbController."""

    def __init__(
        self,
        address: str | None = None,
        adb_path: str | Path | None = None,
        screencap_methods: int = MaaAdbScreencapMethodEnum.Default,
        input_methods: int = (
            MaaAdbInputMethodEnum.Maatouch | MaaAdbInputMethodEnum.MinitouchAndAdbKey
        ),
        config: dict[str, Any] | None = None,
    ) -> None:
        self._address = address
        self._resolved_address: str | None = address
        self._adb_path = Path(adb_path) if adb_path is not None else None
        self._resolved_adb_path: Path | None = self._adb_path
        self._screencap_methods = screencap_methods
        self._input_methods = input_methods
        self._config = config or {}
        self._controller: AdbController | None = None
        self._live_screen_path = Path("runs") / "live_screen.jpg"
        self._last_live_screen_ts: float = 0.0
        self._maa_frame_shape: tuple[int, int] | None = None
        self._fast_raw_enabled: bool = os.environ.get("BBB_FAST_RAW_SCREENCAP", "1") != "0"
        self._fast_raw_failures: int = 0
        self._fast_raw_local_path = Path(tempfile.gettempdir()) / f"bbb_cap_{os.getpid()}.raw"
        self._batched_maatouch_enabled: bool = os.environ.get("BBB_BATCHED_MAATOUCH", "1") != "0"
        self._batched_maatouch: BatchedMaaTouchDriver | None = None
        self._batched_maatouch_failures: int = 0

    @property
    def raw_controller(self) -> AdbController:
        """Return the underlying MaaFramework AdbController."""
        if self._controller is None:
            raise RuntimeError("MaaAdbController is not connected; call connect() first.")
        return self._controller

    @staticmethod
    def _cleanup_stale_maa_tmp(adb_path: Path, address: str) -> None:
        """Prune leaked MaaFramework temp screencap/touch files in /data/local/tmp."""
        if not _VALID_ADB_ADDRESS_RE.fullmatch(str(address or "").strip()):
            return
        try:
            subprocess.run(
                [
                    str(adb_path),
                    "-s",
                    address,
                    "shell",
                    "rm -f /data/local/tmp/20[0-9][0-9].*",
                ],
                capture_output=True,
                timeout=5.0,
                check=False,
            )
        except (OSError, subprocess.SubprocessError):
            pass

    def connect(self) -> bool:
        """Discover ADB device if needed and establish MaaFramework connection."""
        adb_path = self._adb_path
        address = self._address
        if adb_path is None:
            which_adb = shutil.which("adb")
            if which_adb:
                adb_path = Path(which_adb)
        if adb_path is None or address is None:
            devices = Toolkit.find_adb_devices()
            if not devices:
                raise RuntimeError("No ADB devices found via Toolkit.find_adb_devices().")
            selected = None
            if address is not None:
                for dev in devices:
                    if dev.address == address:
                        selected = dev
                        break
            if selected is None:
                selected = devices[0]
            adb_path = adb_path or selected.adb_path
            address = address or selected.address

        self._resolved_address = str(address)
        self._resolved_adb_path = Path(adb_path)
        self._cleanup_stale_maa_tmp(self._resolved_adb_path, self._resolved_address)

        # On physical Android 14+ devices (e.g. Tab S8+ wireless ADB), Minicap/RawByNetcat fail
        # during MaaFramework's default speed_test (~18s wasted on every connect); jump straight
        # to EncodeToFileAndPull so connect finishes in ~7s instead of ~25s.
        eff_sc_methods = self._screencap_methods
        if self._is_physical_device() and eff_sc_methods == MaaAdbScreencapMethodEnum.Default:
            eff_sc_methods = MaaAdbScreencapMethodEnum.EncodeToFileAndPull

        self._controller = AdbController(
            adb_path=adb_path,
            address=address,
            screencap_methods=eff_sc_methods,
            input_methods=self._input_methods,
            config=self._config,
        )
        job = _wait_job(
            self._controller.post_connection(),
            MAA_CONNECT_TIMEOUT_S,
            "post_connection",
        )
        return bool(job.succeeded)

    def _is_physical_device(self) -> bool:
        addr = str(self._resolved_address or self._address or "").strip()
        return bool(addr) and not is_emulator_serial(addr)

    def _drag_timings(self) -> dict[str, float | int]:
        if self._is_physical_device():
            return {
                "pickup_hold_s": PHYSICAL_DRAG_PICKUP_HOLD_S,
                "min_slide_ms": PHYSICAL_DRAG_MIN_SLIDE_MS,
                "move_steps": PHYSICAL_DRAG_MOVE_STEPS,
                "step_floor_s": 0.015,
                "pre_release_hold_s": PHYSICAL_DRAG_PRE_RELEASE_HOLD_S,
                "post_release_hold_s": PHYSICAL_DRAG_POST_RELEASE_HOLD_S,
                "pre_rotate_hold_s": PHYSICAL_DRAG_PRE_ROTATE_HOLD_S,
                "rotate_tap_hold_s": PHYSICAL_DRAG_ROTATE_TAP_HOLD_S,
                "rotate_tap_gap_s": PHYSICAL_DRAG_ROTATE_TAP_GAP_S,
                "rotate_pre_release_hold_s": PHYSICAL_DRAG_ROTATE_PRE_RELEASE_HOLD_S,
            }
        return {
            "pickup_hold_s": DRAG_PICKUP_HOLD_S,
            "min_slide_ms": DRAG_MIN_SLIDE_MS,
            "move_steps": DRAG_MOVE_STEPS,
            "step_floor_s": 0.03,
            "pre_release_hold_s": DRAG_PRE_RELEASE_HOLD_S,
            "post_release_hold_s": DRAG_POST_RELEASE_HOLD_S,
            "pre_rotate_hold_s": DRAG_PRE_ROTATE_HOLD_S,
            "rotate_tap_hold_s": DRAG_ROTATE_TAP_HOLD_S,
            "rotate_tap_gap_s": DRAG_ROTATE_TAP_GAP_S,
            "rotate_pre_release_hold_s": DRAG_ROTATE_PRE_RELEASE_HOLD_S,
        }

    def _mirror_live_screen(self, frame: np.ndarray) -> None:
        """Atomically save a downscaled JPEG of the latest bot frame for BBB Live Feed VIEW.

        Avoids concurrent ADB screencap contention against SwiftShader SurfaceFlinger.
        """
        now = time.monotonic()
        if now - self._last_live_screen_ts < 1.5:
            return
        self._last_live_screen_ts = now
        try:
            import cv2

            h, w = frame.shape[:2]
            if h <= 0 or w <= 0:
                return
            img = frame
            if w > 540:
                img = cv2.resize(
                    frame,
                    (540, max(1, round(h * (540.0 / w)))),
                    interpolation=cv2.INTER_AREA,
                )
            ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 72])
            if not ok:
                return
            self._live_screen_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self._live_screen_path.with_suffix(".tmp.jpg")
            tmp.write_bytes(bytes(buf))
            tmp.replace(self._live_screen_path)
        except (OSError, ImportError, ValueError):
            pass

    def _fast_raw_screencap(self) -> np.ndarray | None:
        """Capture physical-device RGBA framebuffer via raw file+pull (~2.2s vs ~4.0s PNG)."""
        adb_path = self._resolved_adb_path
        address = self._resolved_address
        if (
            adb_path is None
            or not address
            or not _VALID_ADB_ADDRESS_RE.fullmatch(address.strip())
            or self._maa_frame_shape is None
        ):
            return None
        remote_tmp = "/data/local/tmp/bbb_fast.raw"
        local_tmp = self._fast_raw_local_path
        try:
            cap_res = subprocess.run(
                [str(adb_path), "-s", address, "shell", "screencap", remote_tmp],
                capture_output=True,
                timeout=MAA_SCREENCAP_TIMEOUT_S,
                check=False,
            )
            if cap_res.returncode != 0:
                return None
            pull_res = subprocess.run(
                [str(adb_path), "-s", address, "pull", remote_tmp, str(local_tmp)],
                capture_output=True,
                timeout=MAA_SCREENCAP_TIMEOUT_S,
                check=False,
            )
            if pull_res.returncode != 0 or not local_tmp.is_file():
                return None
            raw = local_tmp.read_bytes()
            return _decode_android_raw_screencap(raw, target_hw=self._maa_frame_shape)
        except (OSError, subprocess.SubprocessError, ValueError):
            return None

    def screencap(self) -> np.ndarray:
        """Capture a BGR screenshot from the connected device."""
        if (
            self._fast_raw_enabled
            and self._fast_raw_failures < 3
            and self._is_physical_device()
            and self._maa_frame_shape is not None
            and self._resolved_adb_path is not None
        ):
            fast_frame = self._fast_raw_screencap()
            if fast_frame is not None and fast_frame.size > 0:
                self._fast_raw_failures = 0
                self._mirror_live_screen(fast_frame)
                return fast_frame
            self._fast_raw_failures += 1

        job = _wait_job(
            self.raw_controller.post_screencap(),
            MAA_SCREENCAP_TIMEOUT_S,
            "post_screencap",
        )
        frame = job.get()
        if frame is not None and isinstance(frame, np.ndarray) and frame.size > 0:
            if self._maa_frame_shape is None and frame.ndim >= 2:
                self._maa_frame_shape = (int(frame.shape[0]), int(frame.shape[1]))
            self._mirror_live_screen(frame)
        return frame

    def click(self, x: int, y: int) -> bool:
        """Tap at (x, y)."""
        job = _wait_job(
            self.raw_controller.post_click(int(x), int(y)),
            MAA_INPUT_TIMEOUT_S,
            "post_click",
        )
        return bool(job.succeeded)

    def _try_batched_drag(
        self,
        x1: int,
        y1: int,
        x2: int,
        y2: int,
        *,
        rotation_steps: int = 0,
        tap_xy: tuple[int, int] | None = None,
    ) -> bool:
        """Run an atomic on-device MaaTouch drag/rotate when available on physical devices."""
        if (
            not self._batched_maatouch_enabled
            or self._batched_maatouch_failures >= 3
            or not self._is_physical_device()
            or self._maa_frame_shape is None
            or self._resolved_adb_path is None
            or not self._resolved_address
        ):
            return False
        if self._batched_maatouch is None:
            self._batched_maatouch = BatchedMaaTouchDriver(
                adb_path=self._resolved_adb_path,
                address=self._resolved_address,
            )
        t = self._drag_timings()
        ok = self._batched_maatouch.execute_drag(
            x1,
            y1,
            x2,
            y2,
            frame_hw=self._maa_frame_shape,
            pickup_hold_ms=round(float(t["pickup_hold_s"]) * 1000),
            pre_release_hold_ms=round(
                float(t["rotate_pre_release_hold_s"] if rotation_steps % 4 else t["pre_release_hold_s"]) * 1000
            ),
            post_release_hold_s=float(t["post_release_hold_s"]),
            rotation_steps=rotation_steps,
            tap_xy=tap_xy,
            pre_rotate_hold_ms=round(float(t["pre_rotate_hold_s"]) * 1000),
            rotate_tap_hold_ms=round(float(t["rotate_tap_hold_s"]) * 1000),
            rotate_tap_gap_ms=round(float(t["rotate_tap_gap_s"]) * 1000),
        )
        if ok:
            self._batched_maatouch_failures = 0
        else:
            self._batched_maatouch_failures += 1
        return ok

    def flick(
        self,
        x1: int,
        y1: int,
        x2: int,
        y2: int,
        duration_ms: int = 42,
    ) -> bool:
        """Fast atomic directional swipe (~42ms, no item-pickup hold) for 2048/minigame boards."""
        ix1, iy1, ix2, iy2 = int(x1), int(y1), int(x2), int(y2)
        if (
            self._batched_maatouch_enabled
            and self._batched_maatouch_failures < 3
            and self._is_physical_device()
            and self._maa_frame_shape is not None
            and self._resolved_adb_path is not None
            and self._resolved_address
        ):
            if self._batched_maatouch is None:
                self._batched_maatouch = BatchedMaaTouchDriver(
                    adb_path=self._resolved_adb_path,
                    address=self._resolved_address,
                )
            ok = self._batched_maatouch.execute_flick(
                ix1,
                iy1,
                ix2,
                iy2,
                frame_hw=self._maa_frame_shape,
                duration_ms=duration_ms,
            )
            if ok:
                self._batched_maatouch_failures = 0
                return True
            self._batched_maatouch_failures += 1
        job = _wait_job(
            self.raw_controller.post_swipe(ix1, iy1, ix2, iy2, max(30, int(duration_ms))),
            MAA_INPUT_TIMEOUT_S,
            "post_swipe",
        )
        return bool(job.succeeded)

    def drag(
        self,
        x1: int,
        y1: int,
        x2: int,
        y2: int,
        duration_ms: int | None = None,
    ) -> bool:
        """Smooth hold-ramp-release drag from (x1, y1) to (x2, y2) for Unity snapping."""
        ix1, iy1, ix2, iy2 = int(x1), int(y1), int(x2), int(y2)
        if self._try_batched_drag(ix1, iy1, ix2, iy2):
            return True
        ctrl = self.raw_controller
        t = self._drag_timings()
        min_slide_ms = int(t["min_slide_ms"])
        if duration_ms is None:
            eff_dur_ms = min_slide_ms
        elif self._is_physical_device():
            eff_dur_ms = max(min_slide_ms, min(int(duration_ms), 320))
        else:
            eff_dur_ms = max(min_slide_ms, int(duration_ms))
        if not _wait_job(ctrl.post_touch_down(ix1, iy1, contact=0), MAA_INPUT_TIMEOUT_S, "post_touch_down").succeeded:
            job = _wait_job(ctrl.post_swipe(ix1, iy1, ix2, iy2, eff_dur_ms), MAA_INPUT_TIMEOUT_S, "post_swipe")
            return bool(job.succeeded)
        contact0_down = True
        try:
            time.sleep(float(t["pickup_hold_s"]))
            steps = int(t["move_steps"])
            step_sleep = max(float(t["step_floor_s"]), eff_dur_ms / 1000.0 / steps)
            for i in range(1, steps + 1):
                frac = _smoothstep(i / steps)
                nx = ix2 if i == steps else round(ix1 + (ix2 - ix1) * frac)
                ny = iy2 if i == steps else round(iy1 + (iy2 - iy1) * frac)
                if not _wait_job(ctrl.post_touch_move(nx, ny, contact=0), MAA_INPUT_TIMEOUT_S, "post_touch_move").succeeded:
                    return False
                time.sleep(step_sleep)
            time.sleep(float(t["pre_release_hold_s"]))
            ok = bool(_wait_job(ctrl.post_touch_up(contact=0), MAA_INPUT_TIMEOUT_S, "post_touch_up").succeeded)
            contact0_down = False
            if ok:
                time.sleep(float(t["post_release_hold_s"]))
            return ok
        finally:
            if contact0_down:
                with suppress(RuntimeError, OSError):
                    _wait_job(ctrl.post_touch_up(contact=0), MAA_CLEANUP_TIMEOUT_S, "post_touch_up")

    def drag_and_rotate(
        self,
        x1: int,
        y1: int,
        x2: int,
        y2: int,
        rotation_steps: int,
        tap_x: int = 800,
        tap_y: int = 1200,
        duration_ms: int | None = None,
    ) -> bool:
        """Smoothly drag with contact=0, tap with contact=1 to rotate, settle, then release."""
        rot_steps = rotation_steps % 4
        if rot_steps == 0:
            return self.drag(x1, y1, x2, y2, duration_ms=duration_ms)

        ix1, iy1, ix2, iy2 = int(x1), int(y1), int(x2), int(y2)
        if self._try_batched_drag(
            ix1,
            iy1,
            ix2,
            iy2,
            rotation_steps=rot_steps,
            tap_xy=(int(tap_x), int(tap_y)),
        ):
            return True

        ctrl = self.raw_controller
        t = self._drag_timings()
        min_slide_ms = int(t["min_slide_ms"])
        if duration_ms is None:
            eff_dur_ms = min_slide_ms
        elif self._is_physical_device():
            eff_dur_ms = max(min_slide_ms, min(int(duration_ms), 320))
        else:
            eff_dur_ms = max(min_slide_ms, int(duration_ms))
        if not _wait_job(ctrl.post_touch_down(ix1, iy1, contact=0), MAA_INPUT_TIMEOUT_S, "post_touch_down").succeeded:
            return False
        contact0_down = True
        contact1_down = False
        try:
            time.sleep(float(t["pickup_hold_s"]))
            move_steps = int(t["move_steps"])
            step_sleep = max(float(t["step_floor_s"]), eff_dur_ms / 1000.0 / move_steps)
            for i in range(1, move_steps + 1):
                frac = _smoothstep(i / move_steps)
                nx = ix2 if i == move_steps else round(ix1 + (ix2 - ix1) * frac)
                ny = iy2 if i == move_steps else round(iy1 + (iy2 - iy1) * frac)
                if not _wait_job(ctrl.post_touch_move(nx, ny, contact=0), MAA_INPUT_TIMEOUT_S, "post_touch_move").succeeded:
                    return False
                time.sleep(step_sleep)

            time.sleep(float(t["pre_rotate_hold_s"]))
            itx, ity = int(tap_x), int(tap_y)
            for _ in range(rot_steps):
                _wait_job(ctrl.post_touch_down(itx, ity, contact=1), MAA_INPUT_TIMEOUT_S, "post_touch_down")
                contact1_down = True
                time.sleep(float(t["rotate_tap_hold_s"]))
                _wait_job(ctrl.post_touch_up(contact=1), MAA_INPUT_TIMEOUT_S, "post_touch_up")
                contact1_down = False
                time.sleep(float(t["rotate_tap_gap_s"]))

            time.sleep(float(t["rotate_pre_release_hold_s"]))
            ok = bool(_wait_job(ctrl.post_touch_up(contact=0), MAA_INPUT_TIMEOUT_S, "post_touch_up").succeeded)
            contact0_down = False
            if ok:
                time.sleep(float(t["post_release_hold_s"]))
            return ok
        finally:
            if contact1_down:
                with suppress(RuntimeError, OSError):
                    _wait_job(ctrl.post_touch_up(contact=1), MAA_CLEANUP_TIMEOUT_S, "post_touch_up")
            if contact0_down:
                with suppress(RuntimeError, OSError):
                    _wait_job(ctrl.post_touch_up(contact=0), MAA_CLEANUP_TIMEOUT_S, "post_touch_up")

    def start_app(self, intent: str) -> bool:
        """Start an Android application intent."""
        job = _wait_job(
            self.raw_controller.post_start_app(intent),
            MAA_APP_TIMEOUT_S,
            "post_start_app",
        )
        return bool(job.succeeded)

    def stop_app(self, package: str) -> bool:
        """Force-stop an Android application package."""
        job = _wait_job(
            self.raw_controller.post_stop_app(package),
            MAA_APP_TIMEOUT_S,
            "post_stop_app",
        )
        return bool(job.succeeded)


class DryRunController:
    """In-memory controller that records gestures without touching ADB."""

    def __init__(
        self,
        frames: list[np.ndarray] | None = None,
        resolution: tuple[int, int] = (1080, 2400),
    ) -> None:
        self._frames = list(frames) if frames is not None else []
        self._frame_idx = 0
        self._resolution = resolution
        self.connected = False
        self.gesture_log: list[dict[str, Any]] = []

    def connect(self) -> bool:
        """Mark dry-run controller as connected."""
        self.connected = True
        self.gesture_log.append({"op": "connect"})
        return True

    def screencap(self) -> np.ndarray:
        """Return next queued frame or a blank BGR frame."""
        if self._frames:
            frame = self._frames[self._frame_idx % len(self._frames)]
            self._frame_idx += 1
            return frame.copy()
        w, h = self._resolution
        return np.zeros((h, w, 3), dtype=np.uint8)

    def click(self, x: int, y: int) -> bool:
        """Record a click gesture."""
        self.gesture_log.append({"op": "click", "x": int(x), "y": int(y)})
        return True

    def drag(
        self,
        x1: int,
        y1: int,
        x2: int,
        y2: int,
        duration_ms: int = 300,
    ) -> bool:
        """Record a drag gesture."""
        self.gesture_log.append(
            {
                "op": "drag",
                "x1": int(x1),
                "y1": int(y1),
                "x2": int(x2),
                "y2": int(y2),
                "duration_ms": int(duration_ms),
            }
        )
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
        """Record a multi-touch drag_and_rotate gesture."""
        self.gesture_log.append(
            {
                "op": "drag_and_rotate",
                "x1": int(x1),
                "y1": int(y1),
                "x2": int(x2),
                "y2": int(y2),
                "rotation_steps": int(rotation_steps % 4),
                "tap_x": int(tap_x),
                "tap_y": int(tap_y),
                "duration_ms": int(duration_ms),
            }
        )
        return True

    def start_app(self, intent: str) -> bool:
        """Record an app launch."""
        self.gesture_log.append({"op": "start_app", "intent": intent})
        return True

    def stop_app(self, package: str) -> bool:
        """Record an app force-stop."""
        self.gesture_log.append({"op": "stop_app", "package": package})
        return True
