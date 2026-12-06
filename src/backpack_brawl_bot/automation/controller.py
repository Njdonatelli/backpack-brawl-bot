"""Device controller abstractions wrapping MaaFramework AdbController and DryRunController."""

from __future__ import annotations

import shutil
import subprocess
import time
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import numpy as np
from maa.controller import AdbController
from maa.define import MaaAdbInputMethodEnum, MaaAdbScreencapMethodEnum
from maa.toolkit import Toolkit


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
        self._adb_path = Path(adb_path) if adb_path is not None else None
        self._screencap_methods = screencap_methods
        self._input_methods = input_methods
        self._config = config or {}
        self._controller: AdbController | None = None
        self._live_screen_path = Path("runs") / "live_screen.jpg"
        self._last_live_screen_ts: float = 0.0

    @property
    def raw_controller(self) -> AdbController:
        """Return the underlying MaaFramework AdbController."""
        if self._controller is None:
            raise RuntimeError("MaaAdbController is not connected; call connect() first.")
        return self._controller

    @staticmethod
    def _cleanup_stale_maa_tmp(adb_path: Path, address: str) -> None:
        """Prune leaked MaaFramework temp screencap/touch files in /data/local/tmp."""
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

        self._cleanup_stale_maa_tmp(Path(adb_path), str(address))

        self._controller = AdbController(
            adb_path=adb_path,
            address=address,
            screencap_methods=self._screencap_methods,
            input_methods=self._input_methods,
            config=self._config,
        )
        job = self._controller.post_connection().wait()
        return bool(job.succeeded)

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

    def screencap(self) -> np.ndarray:
        """Capture a BGR screenshot from the connected device."""
        job = self.raw_controller.post_screencap().wait()
        frame = job.get()
        if frame is not None and isinstance(frame, np.ndarray) and frame.size > 0:
            self._mirror_live_screen(frame)
        return frame

    def click(self, x: int, y: int) -> bool:
        """Tap at (x, y)."""
        job = self.raw_controller.post_click(int(x), int(y)).wait()
        return bool(job.succeeded)

    def drag(
        self,
        x1: int,
        y1: int,
        x2: int,
        y2: int,
        duration_ms: int = 450,
    ) -> bool:
        """Smooth hold-drag-hold gesture from (x1, y1) to (x2, y2) for Unity snapping."""
        ctrl = self.raw_controller
        if not ctrl.post_touch_down(int(x1), int(y1), contact=0).wait().succeeded:
            job = ctrl.post_swipe(int(x1), int(y1), int(x2), int(y2), int(duration_ms)).wait()
            return bool(job.succeeded)
        time.sleep(0.08)
        steps = 8
        step_sleep = max(0.02, duration_ms / 1000.0 / steps)
        for i in range(1, steps + 1):
            nx = int(x1 + (x2 - x1) * i / steps)
            ny = int(y1 + (y2 - y1) * i / steps)
            ctrl.post_touch_move(nx, ny, contact=0).wait()
            time.sleep(step_sleep)
        time.sleep(0.15)
        return bool(ctrl.post_touch_up(contact=0).wait().succeeded)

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
        """Smoothly drag with contact=0, tap with contact=1 to rotate, settle, then release."""
        steps = rotation_steps % 4
        if steps == 0:
            return self.drag(x1, y1, x2, y2, duration_ms=duration_ms)

        ctrl = self.raw_controller
        if not ctrl.post_touch_down(int(x1), int(y1), contact=0).wait().succeeded:
            return False
        # Hold pickup for >=1-2 SwiftShader frames (~100ms/frame) so Unity registers item grab.
        time.sleep(0.16)
        move_steps = 8
        step_sleep = max(0.025, duration_ms / 1000.0 / move_steps)
        for i in range(1, move_steps + 1):
            nx = int(x1 + (x2 - x1) * i / move_steps)
            ny = int(y1 + (y2 - y1) * i / move_steps)
            if not ctrl.post_touch_move(nx, ny, contact=0).wait().succeeded:
                ctrl.post_touch_up(contact=0).wait()
                return False
            time.sleep(step_sleep)

        # Settle at destination before second-finger rotate tap; hold contact=1 for 160ms
        # (previous 60ms fell between ~100ms SwiftShader frames so Unity never saw contact=1).
        time.sleep(0.16)
        for _ in range(steps):
            ctrl.post_touch_down(int(tap_x), int(tap_y), contact=1).wait()
            time.sleep(0.16)
            ctrl.post_touch_up(contact=1).wait()
            time.sleep(0.18)

        time.sleep(0.22)
        return bool(ctrl.post_touch_up(contact=0).wait().succeeded)

    def start_app(self, intent: str) -> bool:
        """Start an Android application intent."""
        job = self.raw_controller.post_start_app(intent).wait()
        return bool(job.succeeded)

    def stop_app(self, package: str) -> bool:
        """Force-stop an Android application package."""
        job = self.raw_controller.post_stop_app(package).wait()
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
