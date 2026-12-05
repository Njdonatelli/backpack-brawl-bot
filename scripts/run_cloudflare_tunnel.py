"""Supervise a local cloudflared Quick Tunnel for BBB Game Boy and register it with Cloudflare."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

TRYCF_RE = re.compile(r"https://[a-z0-9-]+\.trycloudflare\.com")
DEFAULT_CF_CANDIDATES = (
    Path(r"C:\Users\nicol\GitHub\KLR_HTML\klr-voice-receptionist\cloudflared.exe"),
    Path(r"C:\Program Files (x86)\cloudflared\cloudflared.exe"),
    Path(r"C:\Program Files\cloudflared\cloudflared.exe"),
)
DEFAULT_CONFIG_PATH = Path.home() / ".bbb_cloudflare.json"


def _find_cloudflared(explicit: str | None) -> Path:
    if explicit:
        p = Path(explicit)
        if p.exists():
            return p
        raise FileNotFoundError(f"cloudflared not found at {p}")
    which = shutil.which("cloudflared")
    if which:
        return Path(which)
    for cand in DEFAULT_CF_CANDIDATES:
        if cand.exists():
            return cand
    raise FileNotFoundError("cloudflared executable not found on PATH or default locations")


def _load_config(path: Path) -> tuple[str, str]:
    raw = json.loads(path.read_text(encoding="utf-8-sig"))
    worker_url = str(raw["worker_url"]).rstrip("/")
    register_secret = str(raw["register_secret"])
    return worker_url, register_secret


def _probe_origin(origin: str, timeout_s: float = 8.0) -> bool:
    """Return True when the public Quick Tunnel origin serves `/manifest.webmanifest` with HTTP 200."""
    probe_url = f"{origin}/manifest.webmanifest"
    try:
        with urllib.request.urlopen(probe_url, timeout=timeout_s) as resp:
            return resp.status == 200
    except (urllib.error.URLError, TimeoutError, OSError):
        return False


def _wait_for_origin(origin: str, timeout_s: float = 20.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if _probe_origin(origin, timeout_s=4.0):
            return True
        time.sleep(1.0)
    return False


def _register_origin(worker_url: str, secret: str, origin: str) -> bool:
    url = f"{worker_url}/_tunnel/register"
    payload = json.dumps({"origin": origin}).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=payload,
        method="POST",
        headers={
            "Authorization": f"Bearer {secret}",
            "Content-Type": "application/json",
            "User-Agent": "bbb-cloudflare-tunnel/1.0",
        },
    )
    for attempt in range(1, 5):
        try:
            with urllib.request.urlopen(req, timeout=10.0) as resp:
                if resp.status == 200:
                    return True
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            print(f"[tunnel] register attempt {attempt} failed: {exc}", flush=True)
            time.sleep(2.0 * attempt)
    return False


def _run_once(
    cf_bin: Path,
    local_url: str,
    worker_url: str,
    register_secret: str,
    *,
    health_interval_s: float = 60.0,
    max_health_failures: int = 3,
) -> int:
    empty_cfg = Path(__file__).resolve().parent.parent / "cloudflare" / "empty-cloudflared.yml"
    cmd = [
        str(cf_bin),
        "tunnel",
        "--config",
        str(empty_cfg),
        "--no-autoupdate",
        "--protocol",
        "http2",
        "--url",
        local_url,
    ]
    print(f"[tunnel] starting: {' '.join(cmd)}", flush=True)
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    )
    registered_origin: str | None = None
    stop_evt = threading.Event()
    watchdog_thread: threading.Thread | None = None

    def _health_watchdog(origin: str) -> None:
        consec_fails = 0
        while not stop_evt.wait(health_interval_s):
            if proc.poll() is not None:
                return
            if _probe_origin(origin, timeout_s=8.0):
                consec_fails = 0
                continue
            consec_fails += 1
            print(
                f"[tunnel] health probe failed ({consec_fails}/{max_health_failures}) for {origin}",
                flush=True,
            )
            if consec_fails >= max_health_failures:
                print(
                    f"[tunnel] origin dead after {consec_fails} consecutive failed probes; recycling cloudflared",
                    flush=True,
                )
                try:
                    proc.terminate()
                except OSError:
                    pass
                return

    assert proc.stdout is not None
    try:
        for line in proc.stdout:
            clean = line.rstrip()
            if clean:
                print(clean, flush=True)
            if registered_origin is None:
                m = TRYCF_RE.search(clean)
                if m:
                    origin = m.group(0)
                    print(f"[tunnel] discovered origin {origin}; waiting for edge readiness...", flush=True)
                    ready = _wait_for_origin(origin, timeout_s=25.0)
                    print(f"[tunnel] origin ready={ready}; registering with {worker_url}", flush=True)
                    if _register_origin(worker_url, register_secret, origin):
                        registered_origin = origin
                        print(f"[tunnel] REGISTERED {origin} -> {worker_url}/live", flush=True)
                        if health_interval_s > 0:
                            watchdog_thread = threading.Thread(
                                target=_health_watchdog,
                                args=(origin,),
                                name="bbb-tunnel-health",
                                daemon=True,
                            )
                            watchdog_thread.start()
    finally:
        stop_evt.set()
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                proc.kill()
        if watchdog_thread is not None:
            watchdog_thread.join(timeout=2.0)
    return int(proc.returncode or 0)


def main() -> None:
    parser = argparse.ArgumentParser(description="Keep BBB Game Boy Cloudflare Tunnel registered.")
    parser.add_argument("--local-url", default="http://127.0.0.1:8766")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--cloudflared", default=None)
    args = parser.parse_args()

    cf_bin = _find_cloudflared(args.cloudflared)
    worker_url, register_secret = _load_config(args.config)

    backoff_s = 2.0
    while True:
        started = time.monotonic()
        rc = _run_once(cf_bin, args.local_url, worker_url, register_secret)
        uptime = time.monotonic() - started
        if uptime > 60.0:
            backoff_s = 2.0
        print(f"[tunnel] cloudflared exited rc={rc} after {uptime:.1f}s; retrying in {backoff_s:.0f}s", flush=True)
        time.sleep(backoff_s)
        backoff_s = min(30.0, backoff_s * 2.0)


if __name__ == "__main__":
    os.environ.setdefault("PYTHONUNBUFFERED", "1")
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(0)
