"""Low-latency 30fps H.264 screen stream via scrcpy-server + PyAV for fast minigame loops.

Eliminates ~600-1,280ms per-frame raw framebuffer `adb screencap` + `adb pull` overhead while
providing exact frame-sequence tracking and animation-settle detection. Falls back cleanly to
standard `DeviceController.screencap()` whenever `scrcpy-server` or `av` is unavailable.
"""

from __future__ import annotations

import os
import secrets
import shutil
import socket
import subprocess
import threading
import time
from contextlib import suppress
from pathlib import Path
from typing import Self

import numpy as np

from backpack_brawl_bot.automation.device_target import is_emulator_serial
from backpack_brawl_bot.automation.rewards import _mean_frame_diff

_REMOTE_SERVER_PATH = "/data/local/tmp/scrcpy-server.jar"


def _find_scrcpy_server() -> tuple[Path, str] | None:
    """Locate local `scrcpy-server` binary and its matching `scrcpy` version string."""
    candidates: list[Path] = []
    which_scrcpy = shutil.which("scrcpy")
    if which_scrcpy:
        p = Path(which_scrcpy).resolve()
        candidates.append(p.with_name("scrcpy-server"))
        # Scoop shims point to `scoop/shims/scrcpy.exe`; check `scoop/apps/scrcpy/current/`.
        scoop_cur = p.parent.parent / "apps" / "scrcpy" / "current" / "scrcpy-server"
        candidates.append(scoop_cur)
    home = Path.home()
    candidates.append(home / "scoop" / "apps" / "scrcpy" / "current" / "scrcpy-server")

    server_path = next((c for c in candidates if c.is_file()), None)
    if server_path is None:
        return None

    version = "5.1"
    exe = server_path.with_name("scrcpy.exe")
    if exe.is_file():
        try:
            out = subprocess.run(
                [str(exe), "--version"],
                capture_output=True,
                text=True,
                timeout=3.0,
                check=False,
            ).stdout
            first = out.splitlines()[0].strip() if out else ""
            parts = first.split()
            if len(parts) >= 2 and parts[0].lower() == "scrcpy":
                version = parts[1]
        except (OSError, subprocess.SubprocessError):
            pass
    return server_path, version


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _roi_diff(
    a: np.ndarray,
    b: np.ndarray,
    roi: tuple[float, float, float, float],
) -> float:
    if a.shape[:2] != b.shape[:2]:
        return _mean_frame_diff(a, b)
    fh, fw = int(a.shape[0]), int(a.shape[1])
    x0, y0, x1, y1 = roi
    bx0, by0 = max(0, int(fw * x0)), max(0, int(fh * y0))
    bx1, by1 = min(fw, int(fw * x1)), min(fh, int(fh * y1))
    if bx1 <= bx0 or by1 <= by0:
        return _mean_frame_diff(a, b)
    return _mean_frame_diff(a[by0:by1, bx0:bx1], b[by0:by1, bx0:bx1])


class ScrcpyFrameStream:
    """Background 30fps hardware-encoded H.264 -> BGR24 frame grabber for physical ADB devices."""

    def __init__(
        self,
        *,
        adb_path: Path | str,
        serial: str,
        max_size: int = 1152,
        max_fps: int = 30,
        bit_rate: int = 16_000_000,
    ) -> None:
        self._adb_path = str(adb_path)
        self._serial = str(serial).strip()
        self._max_size = int(max_size)
        self._max_fps = int(max_fps)
        self._bit_rate = int(bit_rate)

        self._port: int | None = None
        self._srv: subprocess.Popen[bytes] | None = None
        self._sock: socket.socket | None = None
        self._thread: threading.Thread | None = None
        self._cond = threading.Condition()
        self._stop = False
        self._alive = False
        self._frame_seq = 0
        self._latest_frame: np.ndarray | None = None
        self._latest_ts: float = 0.0

    @property
    def is_alive(self) -> bool:
        return self._alive and not self._stop

    @property
    def frame_seq(self) -> int:
        with self._cond:
            return self._frame_seq

    def start(self, *, timeout_s: float = 6.0) -> bool:
        """Start `scrcpy-server` and wait for the first decoded BGR frame."""
        if not self._serial or is_emulator_serial(self._serial):
            return False
        found = _find_scrcpy_server()
        if found is None:
            return False
        try:
            import av  # noqa: F401
        except ImportError:
            return False

        server_path, version = found
        scid = secrets.token_hex(4)
        port = _find_free_port()
        self._port = port

        try:
            push = subprocess.run(
                [self._adb_path, "-s", self._serial, "push", str(server_path), _REMOTE_SERVER_PATH],
                capture_output=True,
                timeout=10.0,
                check=False,
            )
            if push.returncode != 0:
                return False
            fwd = subprocess.run(
                [self._adb_path, "-s", self._serial, "forward", f"tcp:{port}", f"localabstract:scrcpy_{scid}"],
                capture_output=True,
                timeout=5.0,
                check=False,
            )
            if fwd.returncode != 0:
                return False
        except (OSError, subprocess.SubprocessError):
            return False

        cmd = [
            self._adb_path,
            "-s",
            self._serial,
            "shell",
            f"CLASSPATH={_REMOTE_SERVER_PATH}",
            "app_process",
            "/",
            "com.genymobile.scrcpy.Server",
            version,
            f"scid={scid}",
            "tunnel_forward=true",
            "audio=false",
            "control=false",
            "raw_stream=true",
            f"max_size={self._max_size}",
            f"max_fps={self._max_fps}",
            f"video_bit_rate={self._bit_rate}",
            "cleanup=false",
            "stay_awake=true",
            "log_level=warn",
        ]
        try:
            self._srv = subprocess.Popen(
                cmd,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except OSError:
            self.close()
            return False

        # Connect TCP socket and confirm first H.264 bytes arrive.
        deadline = time.monotonic() + timeout_s
        first_chunk = b""
        sock: socket.socket | None = None
        while time.monotonic() < deadline:
            if self._srv.poll() is not None:
                self.close()
                return False
            try:
                s = socket.create_connection(("127.0.0.1", port), timeout=1.0)
                s.settimeout(1.5)
                d0 = s.recv(65536)
                if d0:
                    sock = s
                    first_chunk = d0
                    break
                s.close()
            except OSError:
                time.sleep(0.05)

        if sock is None or not first_chunk:
            self.close()
            return False

        self._sock = sock
        self._stop = False
        self._alive = True
        self._thread = threading.Thread(
            target=self._decode_loop,
            args=(sock, first_chunk),
            name="scrcpy-h264-decoder",
            daemon=True,
        )
        self._thread.start()

        # Wait for first decoded BGR frame.
        with self._cond:
            self._cond.wait_for(lambda: self._frame_seq > 0 or not self._alive, timeout=max(0.5, deadline - time.monotonic()))
            ok = self._frame_seq > 0 and self._latest_frame is not None
        if not ok:
            self.close()
        return ok

    def _decode_loop(self, sock: socket.socket, first_chunk: bytes) -> None:
        import av

        codec = av.CodecContext.create("h264", "r")
        sock.settimeout(1.0)
        chunk = first_chunk
        try:
            while not self._stop:
                if chunk:
                    for pkt in codec.parse(chunk):
                        for fr in codec.decode(pkt):
                            img = fr.to_ndarray(format="bgr24")
                            now = time.monotonic()
                            with self._cond:
                                self._latest_frame = img
                                self._latest_ts = now
                                self._frame_seq += 1
                                self._cond.notify_all()
                try:
                    chunk = sock.recv(65536)
                    if not chunk:
                        break
                except TimeoutError:
                    chunk = b""
                    continue
        except (OSError, av.AVError, RuntimeError):
            pass
        finally:
            with self._cond:
                self._alive = False
                self._cond.notify_all()

    def latest(self) -> tuple[int, np.ndarray | None]:
        """Return `(frame_seq, latest_bgr_copy)` immediately (< 0.2ms)."""
        with self._cond:
            if self._latest_frame is None:
                return self._frame_seq, None
            return self._frame_seq, self._latest_frame.copy()

    def wait_for_settled_change(
        self,
        prev_frame: np.ndarray,
        roi: tuple[float, float, float, float],
        *,
        after_seq: int,
        min_diff: float = 0.7,
        settle_diff: float = 0.35,
        min_wait_s: float = 0.11,
        max_wait_s: float = 0.42,
    ) -> tuple[np.ndarray | None, float]:
        """Wait for the swipe+merge+spawn animation to finish and return `(frame, board_diff)`."""
        t0 = time.monotonic()
        deadline = t0 + max(min_wait_s + 0.05, max_wait_s)
        if min_wait_s > 0:
            time.sleep(min_wait_s)

        seen_seq = after_seq
        prev_cand: np.ndarray | None = None
        last_frame: np.ndarray | None = None
        last_diff = 0.0

        while time.monotonic() < deadline and self.is_alive:
            with self._cond:
                rem = deadline - time.monotonic()
                if rem <= 0:
                    break
                if self._frame_seq <= seen_seq:
                    self._cond.wait(timeout=min(0.06, rem))
                if self._latest_frame is None:
                    continue
                cur_seq = self._frame_seq
                cand = self._latest_frame.copy()

            if cur_seq > seen_seq:
                seen_seq = cur_seq
                d_from_prev = _roi_diff(prev_frame, cand, roi)
                last_frame = cand
                last_diff = d_from_prev
                if d_from_prev >= min_diff:
                    if prev_cand is not None and _roi_diff(prev_cand, cand, roi) <= settle_diff:
                        return cand, d_from_prev
                    prev_cand = cand
                else:
                    prev_cand = None
            elif last_frame is not None and last_diff >= min_diff:
                # No new H.264 delta frame arrived for 60ms -> screen has completely stopped animating!
                return last_frame, last_diff

        if last_frame is not None:
            return last_frame, last_diff
        _, fallback = self.latest()
        if fallback is not None:
            return fallback, _roi_diff(prev_frame, fallback, roi)
        return None, 0.0

    def close(self) -> None:
        self._stop = True
        self._alive = False
        with self._cond:
            self._cond.notify_all()
        if self._sock is not None:
            with suppress(OSError):
                self._sock.close()
            self._sock = None
        if self._srv is not None:
            with suppress(OSError):
                self._srv.terminate()
                self._srv.wait(timeout=1.5)
            with suppress(OSError):
                if self._srv.poll() is None:
                    self._srv.kill()
            self._srv = None
        if self._port is not None:
            with suppress(OSError, subprocess.SubprocessError):
                subprocess.run(
                    [self._adb_path, "-s", self._serial, "forward", "--remove", f"tcp:{self._port}"],
                    capture_output=True,
                    timeout=3.0,
                    check=False,
                )
            self._port = None

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


def _env_scrcpy_enabled() -> bool:
    return os.environ.get("BBB_MM_SCRCPY", "1").strip().lower() not in ("0", "false", "no", "off")
