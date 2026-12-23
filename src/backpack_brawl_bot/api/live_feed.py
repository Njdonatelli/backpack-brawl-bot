"""Zero-dependency stdlib ThreadingHTTPServer live video viewer and optional SSE feed."""

from __future__ import annotations

import functools
import ipaddress
import json
import re
import shutil
import socket
import struct
import subprocess
import threading
import time
import zlib
from collections import deque
from collections.abc import Callable
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from backpack_brawl_bot import __version__
from backpack_brawl_bot.automation.device_target import (
    resolve_device_serial,
    validate_serial,
)
from backpack_brawl_bot.automation.thought_feed import (
    parse_feed_line,
    read_tail_thoughts,
    resolve_live_feed_path,
)

MAX_STREAM_BUF_BYTES = 2 * 1024 * 1024
MAX_STREAM_CLIENTS = 6
MAX_SSE_CLIENTS = 8
DEFAULT_STREAM_FPS = 60
HANDLER_SOCKET_TIMEOUT_S = 10.0
_WM_SIZE_RE = re.compile(r"(Override|Physical)\s+size:\s*(\d+)x(\d+)", re.IGNORECASE)
DEFAULT_STREAM_SIZE = "360x800"
_ALLOWED_NETS = (
    ipaddress.ip_network("127.0.0.0/8"),
    ipaddress.ip_network("::1/128"),
    ipaddress.ip_network("10.0.0.0/8"),
    ipaddress.ip_network("172.16.0.0/12"),
    ipaddress.ip_network("192.168.0.0/16"),
    ipaddress.ip_network("fc00::/7"),
    ipaddress.ip_network("fe80::/10"),
)
_HTML_CSP = (
    "default-src 'self'; img-src 'self' data: blob:; "
    "style-src 'unsafe-inline'; script-src 'unsafe-inline'; "
    "connect-src 'self'; frame-ancestors 'self'"
)


def _is_allowed_client_ip(client_ip: str) -> bool:
    """Allow only loopback (local / cloudflared tunnel) and RFC 1918 / link-local LAN clients."""
    try:
        ip = ipaddress.ip_address(str(client_ip or "").strip())
    except ValueError:
        return False
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    return any(ip in net for net in _ALLOWED_NETS)


def _read_cloudflare_worker_url(config_path: Path | None = None) -> str | None:
    """Return the configured Cloudflare Worker URL from ~/.bbb_cloudflare.json if present."""
    path = config_path or (Path.home() / ".bbb_cloudflare.json")
    try:
        raw = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError, TypeError):
        return None
    if not isinstance(raw, dict):
        return None
    worker_url = str(raw.get("worker_url") or "").strip().rstrip("/")
    return worker_url if worker_url.startswith("https://") else None


def _parse_wm_size(raw: bytes | str) -> tuple[int, int] | None:
    """Parse Android `wm size` output, preferring Override size over Physical size."""
    text = raw.decode("utf-8", errors="ignore") if isinstance(raw, (bytes, bytearray)) else str(raw)
    override: tuple[int, int] | None = None
    physical: tuple[int, int] | None = None
    for kind, w_s, h_s in _WM_SIZE_RE.findall(text):
        w, h = int(w_s), int(h_s)
        if not (64 <= w <= 8192 and 64 <= h <= 8192):
            continue
        if kind.lower() == "override":
            override = (w, h)
        else:
            physical = (w, h)
    return override or physical


def _compute_stream_size(dev_w: int, dev_h: int, *, target_long: int = 800) -> str:
    """Pick a 16px-aligned WxH matching the device aspect ratio so screenrecord adds no black bars."""
    if dev_w <= 0 or dev_h <= 0:
        return DEFAULT_STREAM_SIZE
    aspect = dev_w / dev_h
    portrait = dev_h >= dev_w
    min_long = max(128, (round(target_long * 0.85) // 16) * 16)
    max_long = max(min_long, (round(target_long * 1.15) // 16) * 16)
    best_pair: tuple[int, int] | None = None
    best_score = float("inf")
    for long_dim in range(min_long, max_long + 1, 16):
        if portrait:
            h = long_dim
            w = max(64, round((h * aspect) / 16.0) * 16)
        else:
            w = long_dim
            h = max(64, round((w / aspect) / 16.0) * 16)
        rel_err = abs((w / h) - aspect) / aspect
        # Minimize aspect-ratio error first (prevents letterbox/pillarbox bars), break ties near target_long.
        score = rel_err + 0.0005 * abs(long_dim - target_long) / max(1, target_long)
        if score < best_score:
            best_score = score
            best_pair = (w, h)
    if best_pair is None:
        return DEFAULT_STREAM_SIZE
    return f"{best_pair[0]}x{best_pair[1]}"


def _resolve_device_stream_size(device_serial: str, *, target_long: int = 800) -> str:
    """Query the device display size over ADB and return a matching black-bar-free stream size."""
    raw, _err = _adb_socket_exec(device_serial, "shell:wm size", timeout_s=2.0)
    if not raw:
        return DEFAULT_STREAM_SIZE
    dims = _parse_wm_size(raw)
    if dims is None:
        return DEFAULT_STREAM_SIZE
    return _compute_stream_size(dims[0], dims[1], target_long=target_long)


def _validate_device_serial(serial: str) -> str:
    return validate_serial(serial)


def _extract_jpegs(buf: bytearray) -> list[bytes]:
    """Extract complete SOI..EOI JPEG frames from `buf`, preserving a trailing 0xFF byte."""
    frames: list[bytes] = []
    while True:
        s_idx = buf.find(b"\xff\xd8")
        if s_idx == -1:
            # Preserve a single trailing 0xFF in case the next chunk starts with 0xD8.
            if buf.endswith(b"\xff"):
                del buf[:-1]
            else:
                buf.clear()
            break
        e_idx = buf.find(b"\xff\xd9", s_idx + 2)
        if e_idx == -1:
            if s_idx > 0:
                del buf[:s_idx]
            if len(buf) > MAX_STREAM_BUF_BYTES:
                # Guard against malformed ffmpeg streams without EOI causing unbounded RAM growth.
                buf.clear()
            break
        frames.append(bytes(buf[s_idx : e_idx + 2]))
        del buf[: e_idx + 2]
    return frames


# Minimal 16x16 neutral geometric app icon (dark tile + 3x3 backpack grid + live signal dot).
_ICON_PALETTE: dict[str, tuple[int, int, int, int]] = {
    ".": (15, 17, 21, 255),      # #0F1115 neutral dark background
    "B": (34, 39, 49, 255),      # #222731 subtle tile border
    "F": (22, 25, 32, 255),      # #161920 tile fill
    "G": (62, 72, 88, 255),      # #3E4858 grid cell
    "W": (226, 232, 240, 255),   # #E2E8F0 active item cell
    "A": (59, 130, 246, 255),    # #3B82F6 primary accent cell
    "S": (74, 222, 128, 255),    # #4ADE80 live status dot
}

_ICON_GRID: tuple[str, ...] = (
    "................",
    "..BBBBBBBBBBBB..",
    ".BFFFFFFFFFFFFB.",
    ".BFWWFGGFGGFFSB.",
    ".BFWWFGGFGGFFSB.",
    ".BFFFFFFFFFFFFB.",
    ".BFGGFAAFAAGGFB.",
    ".BFGGFAAFAAGGFB.",
    ".BFFFFFFFFFFFFB.",
    ".BFWWFWWFGGFFFB.",
    ".BFWWFWWFGGFFFB.",
    ".BFFFFFFFFFFFFB.",
    ".BFGGFGGFAAFFFB.",
    ".BFFFFFFFFFFFFB.",
    "..BBBBBBBBBBBB..",
    "................",
)


def _png_chunk(chunk_type: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(chunk_type + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", crc)


@functools.lru_cache(maxsize=4)
def build_app_icon_png(size: int = 192) -> bytes:
    """Render a crisp nearest-neighbor neutral PNG app icon using Python stdlib only."""
    grid_n = len(_ICON_GRID)
    raw = bytearray()
    for y in range(size):
        raw.append(0)  # PNG filter type 0 (None)
        gy = min(grid_n - 1, (y * grid_n) // size)
        row_str = _ICON_GRID[gy]
        for x in range(size):
            gx = min(grid_n - 1, (x * grid_n) // size)
            r, g, b, a = _ICON_PALETTE[row_str[gx]]
            raw.extend((r, g, b, a))
    ihdr = struct.pack(">IIBBBBB", size, size, 8, 6, 0, 0, 0)
    idat = zlib.compress(bytes(raw), level=9)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", idat)
        + _png_chunk(b"IEND", b"")
    )


build_gameboy_icon_png = build_app_icon_png


MANIFEST_JSON = json.dumps(
    {
        "id": "/live",
        "name": "BBB Live",
        "short_name": "BBB Live",
        "description": "Live device video viewer for Backpack Brawl Bot.",
        "start_url": "/live",
        "scope": "/",
        "display": "standalone",
        "orientation": "any",
        "background_color": "#090B0F",
        "theme_color": "#0F1115",
        "icons": [
            {
                "src": "/icon-192.png",
                "sizes": "192x192",
                "type": "image/png",
                "purpose": "any maskable",
            },
            {
                "src": "/icon-512.png",
                "sizes": "512x512",
                "type": "image/png",
                "purpose": "any maskable",
            },
        ],
    },
    indent=2,
)

SERVICE_WORKER_JS = """const CACHE_NAME = "bbb-live-pwa-v16";
const SHELL_URLS = ["/live", "/manifest.webmanifest", "/icon-192.png", "/icon-512.png"];

self.addEventListener("install", (event) => {
  event.waitUntil(
    caches.open(CACHE_NAME).then((cache) => cache.addAll(SHELL_URLS)).then(() => self.skipWaiting())
  );
});

self.addEventListener("activate", (event) => {
  event.waitUntil(
    caches.keys().then((keys) =>
      Promise.all(keys.filter((k) => k !== CACHE_NAME).map((k) => caches.delete(k)))
    ).then(() => self.clients.claim())
  );
});

self.addEventListener("fetch", (event) => {
  if (event.request.method !== "GET") {
    return;
  }
  const url = new URL(event.request.url);
  if (url.origin !== self.location.origin || url.pathname.startsWith("/events") || url.pathname.startsWith("/api/")) {
    return;
  }
  if (event.request.mode === "navigate" || url.pathname === "/" || url.pathname === "/live") {
    event.respondWith(
      caches.open(CACHE_NAME).then((cache) => {
        const net = fetch(event.request).then((resp) => {
          if (resp && resp.status === 200) cache.put(event.request, resp.clone());
          return resp;
        });
        const fallback = new Promise((resolve) => {
          setTimeout(() => cache.match(event.request).then((c) => { if (c) resolve(c); }), 500);
        });
        return Promise.race([net, fallback]).catch(() => cache.match(event.request));
      })
    );
    return;
  }
  event.respondWith(
    caches.open(CACHE_NAME).then((cache) =>
      cache.match(event.request).then((cached) => {
        const net = fetch(event.request)
          .then((resp) => {
            if (resp && resp.status === 200) cache.put(event.request, resp.clone());
            return resp;
          })
          .catch(() => cached);
        return cached || net;
      })
    )
  );
});
"""

LIVE_FEED_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover">
<meta name="theme-color" content="#0F1115">
<meta name="mobile-web-app-capable" content="yes">
<meta name="apple-mobile-web-app-capable" content="yes">
<meta name="apple-mobile-web-app-status-bar-style" content="black-translucent">
<meta name="apple-mobile-web-app-title" content="BBB Live">
<title>BBB Live</title>
<link rel="manifest" href="/manifest.webmanifest">
<link rel="icon" type="image/png" sizes="192x192" href="/icon-192.png">
<link rel="apple-touch-icon" href="/icon-192.png">
<style>
:root{
  --bg:#090B0F;
  --surface:#0F1115;
  --surface-2:#1B1F27;
  --border:#262B36;
  --ink:#EDF0F5;
  --ink-2:#A8B2C3;
  --ok:#4ADE80;
  --accent:#2563EB;
  --accent-soft:rgba(37,99,235,.20);
  --accent-bd:#3B82F6;
  --sans:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Inter,sans-serif;
  --mono:ui-monospace,"SF Mono",SFMono-Regular,Menlo,Consolas,monospace;
  color-scheme:dark;
}
*{box-sizing:border-box}
html,body{margin:0;padding:0;height:100%;height:100dvh;overflow:hidden;background:var(--bg);color:var(--ink);font-family:var(--sans)}
body{display:flex;flex-direction:column;padding:env(safe-area-inset-top) env(safe-area-inset-right) env(safe-area-inset-bottom) env(safe-area-inset-left)}
.topbar{flex:0 0 auto;display:flex;align-items:center;justify-content:space-between;gap:10px;padding:8px 14px;background:var(--surface);border-bottom:1px solid var(--border)}
.brand{display:flex;align-items:center;gap:8px;min-width:0}
.dot{width:8px;height:8px;border-radius:50%;flex-shrink:0;background:var(--ink-2)}
.dot.on{background:var(--ok)}
.title{margin:0;font-size:14px;font-weight:600;white-space:nowrap}
.status{font:500 12px/1.2 var(--mono);font-variant-numeric:tabular-nums;color:var(--ink-2);white-space:nowrap;overflow:hidden;text-overflow:ellipsis;min-width:0}
.actions{display:flex;align-items:center;gap:6px;flex-shrink:0}
.route-switch{display:inline-flex;align-items:center;gap:2px;padding:2px;border-radius:7px;border:1px solid var(--border);background:var(--bg)}
.pill{display:inline-flex;align-items:center;min-height:26px;padding:0 9px;border-radius:5px;color:var(--ink-2);font:500 12px/1 var(--sans);text-decoration:none;white-space:nowrap}
.pill:hover{color:var(--ink);background:var(--surface-2)}
.pill.active{color:#fff;background:var(--accent-soft);box-shadow:inset 0 0 0 1px var(--accent-bd)}
.pill.hidden{display:none}
.btn{min-height:30px;padding:0 10px;border-radius:6px;border:1px solid var(--border);background:var(--surface-2);color:var(--ink);font:500 12px/1 var(--sans);cursor:pointer;white-space:nowrap}
.btn:hover{background:#252B36}
.btn.primary{background:var(--accent);border-color:var(--accent);color:#fff}
.btn.hidden{display:none}
.stage{flex:1;min-height:0;position:relative;display:flex;align-items:center;justify-content:center;background:var(--bg);overflow:hidden}
.screen-img{display:block;width:100%;height:100%;object-fit:contain}
.screen-img.hidden{display:none}
.placeholder{position:absolute;inset:0;display:flex;align-items:center;justify-content:center;padding:16px;text-align:center;font:500 13px/1.4 var(--mono);color:var(--ink-2);background:var(--bg)}
.placeholder.hidden{display:none}
@media (max-width:600px){
  .topbar{flex-wrap:wrap;gap:6px;padding:8px 10px}
  .status{max-width:170px}
  .btn{padding:0 8px}
}
</style>
</head>
<body>
<header class="topbar">
  <div class="brand">
    <span class="dot" id="dot" aria-hidden="true"></span>
    <h1 class="title">BBB Live</h1>
    <span class="status" id="screen-status">Connecting…</span>
  </div>
  <div class="actions">
    <nav class="route-switch" aria-label="Connection route">
      <a class="pill" id="route-local" href="__LOCAL_URL__">Local</a>
      <a class="pill" id="route-remote" href="__REMOTE_URL__">Cloudflare</a>
    </nav>
    <button class="btn primary hidden" id="install-btn" type="button">Install</button>
    <button class="btn" id="screen-full" type="button" title="Toggle fullscreen">Fullscreen</button>
  </div>
</header>
<main class="stage" id="screen-stage">
  <img class="screen-img hidden" id="screen-img" src="data:image/gif;base64,R0lGODlhAQABAIAAAAAAAP///ywAAAAAAQABAAACAUwAOw==" alt="Live device screen">
  <div class="placeholder" id="screen-placeholder">Connecting live stream…</div>
</main>
<script>
const BLANK_IMG="data:image/gif;base64,R0lGODlhAQABAIAAAAAAAP///ywAAAAAAQABAAACAUwAOw==";
const dotEl=document.getElementById("dot");
const statusEl=document.getElementById("screen-status");
const imgEl=document.getElementById("screen-img");
const placeholderEl=document.getElementById("screen-placeholder");
const fullBtn=document.getElementById("screen-full");
const stageEl=document.getElementById("screen-stage");
const localLink=document.getElementById("route-local");
const remoteLink=document.getElementById("route-remote");
const installBtn=document.getElementById("install-btn");

let streamActive=false;
let statusTimer=null;
let retryTimer=null;
let deferredPrompt=null;

const remoteHref=remoteLink.getAttribute("href")||"";
if(!remoteHref){
  remoteLink.classList.add("hidden");
}
const onRemote=location.protocol==="https:"||(remoteHref&&location.host===new URL(remoteHref,location.href).host);
localLink.classList.toggle("active",!onRemote);
remoteLink.classList.toggle("active",Boolean(onRemote&&remoteHref));

function clearTimers(){
  if(statusTimer){clearInterval(statusTimer);statusTimer=null;}
  if(retryTimer){clearTimeout(retryTimer);retryTimer=null;}
}
function stopStream(){
  clearTimers();
  streamActive=false;
  dotEl.classList.remove("on");
  imgEl.classList.add("hidden");
  imgEl.src=BLANK_IMG;
}
async function pollStatus(){
  if(document.visibilityState==="hidden")return;
  try{
    const r=await fetch("/api/stream/status",{cache:"no-store"});
    if(!r.ok)return;
    const d=await r.json();
    const src=typeof d.source_fps==="number"?d.source_fps.toFixed(1):"?";
    const dev=d.device||"device";
    const bk=d.backend==="screenrecord+ffmpeg"?"H264":"Fallback";
    statusEl.textContent=`${dev} · ${src}fps (${bk})`;
  }catch(_){}
}
function startStream(){
  clearTimers();
  if(document.visibilityState==="hidden")return;
  streamActive=true;
  dotEl.classList.remove("on");
  imgEl.classList.add("hidden");
  placeholderEl.textContent="Connecting live stream…";
  placeholderEl.classList.remove("hidden");
  statusEl.textContent="Connecting…";
  imgEl.onload=()=>{
    if(!streamActive)return;
    dotEl.classList.add("on");
    imgEl.classList.remove("hidden");
    placeholderEl.classList.add("hidden");
  };
  imgEl.onerror=()=>{
    if(!streamActive)return;
    dotEl.classList.remove("on");
    statusEl.textContent="Reconnecting…";
    retryTimer=setTimeout(()=>{
      if(document.visibilityState!=="hidden")startStream();
    },2000);
  };
  imgEl.src=`/api/stream.mjpeg?t=${Date.now()}`;
  pollStatus();
  statusTimer=setInterval(pollStatus,2000);
}
fullBtn.addEventListener("click",()=>{
  if(!document.fullscreenElement){
    stageEl.requestFullscreen?.().catch(()=>{});
  }else{
    document.exitFullscreen?.().catch(()=>{});
  }
});
window.addEventListener("beforeinstallprompt",e=>{
  e.preventDefault();
  deferredPrompt=e;
  installBtn.classList.remove("hidden");
});
window.addEventListener("appinstalled",()=>{
  deferredPrompt=null;
  installBtn.classList.add("hidden");
});
installBtn.addEventListener("click",async()=>{
  if(!deferredPrompt)return;
  deferredPrompt.prompt();
  await deferredPrompt.userChoice;
  deferredPrompt=null;
  installBtn.classList.add("hidden");
});
document.addEventListener("visibilitychange",()=>{
  if(document.visibilityState==="hidden"){
    stopStream();
    statusEl.textContent="Paused";
  }else{
    startStream();
  }
});
if("serviceWorker" in navigator){
  window.addEventListener("load",()=>{navigator.serviceWorker.register("/sw.js").catch(()=>{});});
}
startStream();
</script>
</body>
</html>
"""


def _adb_socket_exec(
    device_serial: str,
    service: str,
    *,
    host: str = "127.0.0.1",
    port: int = 5037,
    timeout_s: float = 10.0,
) -> tuple[bytes | None, str]:
    """Execute an ADB service over the running adb daemon's tcp:5037 protocol (zero subprocesses,
    zero adb.exe binary version-mismatch risk)."""
    try:
        device_serial = _validate_device_serial(device_serial)
    except ValueError:
        return None, "invalid_device_serial"

    def _send_cmd(sock: socket.socket, cmd: str) -> tuple[bool, str]:
        payload = f"{len(cmd):04x}{cmd}".encode("ascii")
        sock.sendall(payload)
        status = sock.recv(4)
        if status == b"OKAY":
            return True, ""
        if status == b"FAIL":
            len_hex = sock.recv(4).decode("ascii", errors="ignore")
            try:
                err_len = int(len_hex, 16)
                msg = sock.recv(min(256, max(0, err_len))).decode("utf-8", errors="ignore")
            except ValueError:
                msg = "adb_fail"
            return False, msg.strip() or "adb_fail"
        return False, "adb_protocol_error"

    try:
        with socket.create_connection((host, port), timeout=timeout_s) as sock:
            sock.settimeout(timeout_s)
            ok, err = _send_cmd(sock, f"host:transport:{device_serial}")
            if not ok:
                return None, err
            ok, err = _send_cmd(sock, service)
            if not ok:
                return None, err
            chunks: list[bytes] = []
            while True:
                buf = sock.recv(65536)
                if not buf:
                    break
                chunks.append(buf)
            return b"".join(chunks), ""
    except OSError as exc:
        return None, type(exc).__name__


def _encode_bgr_to_jpeg(bgr: Any, *, max_width: int, quality: int) -> bytes | None:
    """Downscale BGR ndarray to max_width and JPEG-encode for lightweight phone viewing."""
    import cv2

    h, w = bgr.shape[:2]
    if h <= 0 or w <= 0:
        return None
    if max_width > 0 and w > max_width:
        new_h = max(1, round(h * (max_width / w)))
        bgr = cv2.resize(bgr, (max_width, new_h), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    return bytes(buf) if ok else None


def _decode_raw_screencap_to_jpeg(raw: bytes, *, max_width: int, quality: int) -> bytes | None:
    """Decode Android raw RGBA screencap buffer (12- or 16-byte header) directly to JPEG."""
    if len(raw) < 16:
        return None
    w, h, _fmt = struct.unpack("<III", raw[:12])
    if not (64 <= w <= 4096 and 64 <= h <= 4096):
        return None
    expected = w * h * 4
    header_len = len(raw) - expected
    if header_len not in (12, 16):
        return None
    import numpy as np

    rgba = np.frombuffer(raw, dtype=np.uint8, offset=header_len, count=expected).reshape((h, w, 4))
    bgr = rgba[:, :, 2::-1]
    return _encode_bgr_to_jpeg(bgr, max_width=max_width, quality=quality)


def capture_emulator_jpeg(
    device_serial: str = "emulator-5554",
    *,
    max_width: int = 540,
    quality: int = 72,
    timeout_s: float = 10.0,
) -> tuple[bytes | None, str]:
    """Capture a single downscaled JPEG frame directly via ADB tcp:5037 raw screencap."""
    raw, err = _adb_socket_exec(device_serial, "exec:screencap", timeout_s=timeout_s)
    if raw:
        jpg = _decode_raw_screencap_to_jpeg(raw, max_width=max_width, quality=quality)
        if jpg is not None:
            return jpg, ""

    # Fallback: PNG screencap -p if device uses a non-RGBA framebuffer format.
    png, err_p = _adb_socket_exec(device_serial, "exec:screencap -p", timeout_s=timeout_s)
    if not png:
        return None, (err_p or err or "adb_screencap_failed")[:64]

    import cv2
    import numpy as np

    arr = np.frombuffer(png, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        return None, "decode_failed"
    jpg = _encode_bgr_to_jpeg(bgr, max_width=max_width, quality=quality)
    return (jpg, "") if jpg is not None else (None, "encode_failed")


class _EmulatorScreenCache:
    """Thread-safe TTL frame cache preventing concurrent or rapid ADB screencap storms."""

    def __init__(
        self,
        *,
        device_serial: str = "emulator-5554",
        ttl_s: float = 2.0,
        max_width: int = 540,
        quality: int = 72,
        provider: Callable[[], bytes | None] | None = None,
        shared_frame_path: Path | None = None,
        shared_frame_max_age_s: float = 10.0,
    ) -> None:
        self._device_serial = device_serial
        self._ttl_s = max(0.25, float(ttl_s))
        self._max_width = max_width
        self._quality = quality
        self._provider = provider
        self._shared_frame_path = shared_frame_path
        self._shared_frame_max_age_s = max(1.0, float(shared_frame_max_age_s))
        self._lock = threading.Lock()
        self._cached_jpg: bytes | None = None
        self._cached_mono: float = 0.0
        self._cached_at_str: str = ""
        self._last_capture_ms: int = 0

    def _try_read_shared_frame(self) -> tuple[bytes, str] | None:
        if self._provider is not None or self._shared_frame_path is None:
            return None
        try:
            st = self._shared_frame_path.stat()
            if (time.time() - st.st_mtime) > self._shared_frame_max_age_s:
                return None
            data = self._shared_frame_path.read_bytes()
            if len(data) < 128:
                return None
            return data, time.strftime("%H:%M:%S", time.localtime(st.st_mtime))
        except OSError:
            return None

    def get_jpeg(self, *, force: bool = False) -> tuple[bytes | None, dict[str, str], str]:
        with self._lock:
            if not force:
                shared = self._try_read_shared_frame()
                if shared is not None:
                    jpg, at_str = shared
                    return (
                        jpg,
                        {
                            "X-Device": self._device_serial,
                            "X-Captured-At": at_str,
                            "X-Capture-Ms": "2",
                            "X-Cache": "BOT-FRAME",
                        },
                        "",
                    )
            now = time.monotonic()
            if (
                not force
                and self._cached_jpg is not None
                and (now - self._cached_mono) < self._ttl_s
            ):
                return (
                    self._cached_jpg,
                    {
                        "X-Device": self._device_serial,
                        "X-Captured-At": self._cached_at_str,
                        "X-Capture-Ms": str(self._last_capture_ms),
                        "X-Cache": "HIT",
                    },
                    "",
                )
            t0 = time.monotonic()
            if self._provider is not None:
                jpg = self._provider()
                err = "" if jpg is not None else "provider_empty"
            else:
                jpg, err = capture_emulator_jpeg(
                    self._device_serial,
                    max_width=self._max_width,
                    quality=self._quality,
                )
            dur_ms = round((time.monotonic() - t0) * 1000)
            if jpg is None:
                return None, {"X-Device": self._device_serial}, err or "capture_failed"
            self._cached_jpg = jpg
            self._cached_mono = time.monotonic()
            self._cached_at_str = time.strftime("%H:%M:%S")
            self._last_capture_ms = dur_ms
            return (
                jpg,
                {
                    "X-Device": self._device_serial,
                    "X-Captured-At": self._cached_at_str,
                    "X-Capture-Ms": str(dur_ms),
                    "X-Cache": "MISS",
                },
                "",
            )


class _EmulatorVideoStream:
    """On-demand shared H.264 -> MJPEG video streamer (`adb screenrecord` + `ffmpeg`)."""

    def __init__(
        self,
        *,
        device_serial: str,
        screen_cache: _EmulatorScreenCache,
        use_screenrecord: bool = True,
        size: str | None = None,
        bit_rate: int = 2_400_000,
        jpeg_qscale: int = 7,
        target_fps: int = DEFAULT_STREAM_FPS,
        idle_shutdown_s: float = 4.0,
    ) -> None:
        self._device_serial = _validate_device_serial(device_serial)
        self._screen_cache = screen_cache
        self._configured_size = size
        self._size = size or DEFAULT_STREAM_SIZE
        self._bit_rate = bit_rate
        self._jpeg_qscale = jpeg_qscale
        self._target_fps = max(1, min(60, int(target_fps)))
        self._idle_shutdown_s = max(0.5, float(idle_shutdown_s))

        self._adb_exe = shutil.which("adb") if use_screenrecord else None
        self._ffmpeg_exe = shutil.which("ffmpeg") if use_screenrecord else None
        self._use_screenrecord = bool(
            use_screenrecord and self._adb_exe and self._ffmpeg_exe
        )

        self._cond = threading.Condition()
        self._clients = 0
        self._stop_requested = False
        self._worker: threading.Thread | None = None
        self._latest_jpg: bytes | None = None
        self._frame_seq = 0
        self._frame_times: deque[float] = deque(maxlen=360)
        self._backend = "screenrecord+ffmpeg" if self._use_screenrecord else "fallback"
        self._procs: list[subprocess.Popen[bytes]] = []
        self._last_error = ""

    def acquire(self) -> None:
        """Increment viewer count and spin up the shared producer thread if needed."""
        with self._cond:
            self._clients += 1
            self._stop_requested = False
            if self._worker is None or not self._worker.is_alive():
                self._worker = threading.Thread(
                    target=self._run_loop,
                    name="bbb-mjpeg-stream",
                    daemon=True,
                )
                self._worker.start()

    def release(self) -> None:
        """Decrement viewer count; producer self-stops once idle window elapses."""
        with self._cond:
            self._clients = max(0, self._clients - 1)
            self._cond.notify_all()

    def stop(self) -> None:
        """Immediately halt producer thread, kill child processes, and stop guest screenrecord."""
        with self._cond:
            self._stop_requested = True
            self._clients = 0
            procs = list(self._procs)
            self._cond.notify_all()
        for proc in procs:
            self._terminate_proc(proc)
        if self._use_screenrecord:
            self._stop_guest_screenrecord()

    def _stop_guest_screenrecord(self) -> None:
        """Send SIGINT to any lingering guest screenrecord process so idle CPU returns to 0%."""
        _adb_socket_exec(
            self._device_serial,
            "exec:pkill -2 screenrecord",
            timeout_s=1.5,
        )

    @staticmethod
    def _terminate_proc(proc: subprocess.Popen[bytes]) -> None:
        try:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=1.5)
                except subprocess.TimeoutExpired:
                    proc.kill()
        except OSError:
            pass

    def _publish_frame(self, jpg: bytes) -> None:
        now = time.monotonic()
        with self._cond:
            self._latest_jpg = jpg
            self._frame_seq += 1
            self._frame_times.append(now)
            self._cond.notify_all()

    def get_frame(self, *, wait_s: float = 0.05) -> bytes | None:
        """Return latest JPEG frame, waiting briefly if initial frame hasn't arrived yet."""
        with self._cond:
            if self._latest_jpg is None and wait_s > 0:
                self._cond.wait(timeout=wait_s)
            return self._latest_jpg

    def get_frame_if_newer(
        self,
        last_seq: int,
        *,
        wait_s: float = 0.25,
    ) -> tuple[bytes | None, int]:
        """Wait up to `wait_s` for `_frame_seq != last_seq` and return `(jpg, current_seq)`."""
        with self._cond:
            if self._frame_seq == last_seq and wait_s > 0 and not self._stop_requested:
                self._cond.wait(timeout=wait_s)
            return self._latest_jpg, self._frame_seq

    def status(self) -> dict[str, Any]:
        """Return live stream diagnostics (rolling source FPS, target FPS, active clients)."""
        now = time.monotonic()
        with self._cond:
            recent = [t for t in self._frame_times if (now - t) <= 3.0]
            if len(recent) >= 2:
                span = max(0.25, recent[-1] - recent[0])
                src_fps = round((len(recent) - 1) / span, 1)
            elif len(recent) == 1:
                src_fps = 1.0
            else:
                src_fps = 0.0
            return {
                "running": bool(self._worker is not None and self._worker.is_alive()),
                "clients": self._clients,
                "device": self._device_serial,
                "target_fps": self._target_fps,
                "source_fps": src_fps,
                "backend": self._backend,
                "size": self._size,
                "frame_bytes": len(self._latest_jpg) if self._latest_jpg else 0,
                "error": self._last_error,
            }

    def _has_viewers(self) -> bool:
        with self._cond:
            return not self._stop_requested and self._clients > 0

    def _run_loop(self) -> None:
        idle_since: float | None = None
        while True:
            if not self._has_viewers():
                if idle_since is None:
                    idle_since = time.monotonic()
                if (time.monotonic() - idle_since) >= self._idle_shutdown_s:
                    break
                with self._cond:
                    if self._stop_requested:
                        break
                    self._cond.wait(timeout=0.25)
                continue
            idle_since = None

            if self._use_screenrecord:
                ok = self._pump_screenrecord_session()
                if not ok and self._has_viewers():
                    jpg, _, _ = self._screen_cache.get_jpeg(force=False)
                    if jpg:
                        self._publish_frame(jpg)
                    time.sleep(0.4)
            else:
                self._backend = "fallback"
                jpg, _, err = self._screen_cache.get_jpeg(force=False)
                if jpg:
                    self._last_error = ""
                    self._publish_frame(jpg)
                elif err:
                    self._last_error = err
                time.sleep(1.0 / self._target_fps)

    def _pump_screenrecord_session(self) -> bool:
        """Run one `adb screenrecord -> ffmpeg mjpeg` segment (up to 180s) until viewers leave."""
        if not self._adb_exe or not self._ffmpeg_exe:
            return False
        if self._configured_size is None:
            resolved_size = _resolve_device_stream_size(self._device_serial)
            with self._cond:
                self._size = resolved_size
        creationflags = int(getattr(subprocess, "CREATE_NO_WINDOW", 0)) | int(
            getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0)
        )
        sr_cmd = [
            self._adb_exe,
            "-s",
            self._device_serial,
            "exec-out",
            "screenrecord",
            "--output-format=h264",
            "--size",
            self._size,
            "--bit-rate",
            str(self._bit_rate),
            "--time-limit",
            "180",
            "-",
        ]
        ff_cmd = [
            self._ffmpeg_exe,
            "-hide_banner",
            "-loglevel",
            "error",
            "-r",
            str(self._target_fps),
            "-probesize",
            "32768",
            "-analyzeduration",
            "0",
            "-f",
            "h264",
            "-i",
            "pipe:0",
            "-vf",
            f"fps={self._target_fps}",
            "-pix_fmt",
            "yuvj420p",
            "-strict",
            "unofficial",
            "-f",
            "mjpeg",
            "-q:v",
            str(self._jpeg_qscale),
            "-flush_packets",
            "1",
            "pipe:1",
        ]
        sr: subprocess.Popen[bytes] | None = None
        ff: subprocess.Popen[bytes] | None = None
        produced = False
        try:
            sr = subprocess.Popen(
                sr_cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                bufsize=0,
                creationflags=creationflags,
            )
            ff = subprocess.Popen(
                ff_cmd,
                stdin=sr.stdout,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                bufsize=0,
                creationflags=creationflags,
            )
            if sr.stdout is not None:
                sr.stdout.close()
            with self._cond:
                if self._stop_requested:
                    stop_early = True
                else:
                    self._procs = [sr, ff]
                    self._backend = "screenrecord+ffmpeg"
                    stop_early = False
            if stop_early:
                return False

            def _watch_idle() -> None:
                zero_since: float | None = None
                while ff is not None and ff.poll() is None:
                    with self._cond:
                        active = (not self._stop_requested) and self._clients > 0
                        stop_now = self._stop_requested
                        if not stop_now:
                            self._cond.wait(timeout=0.35)
                    if stop_now:
                        self._terminate_proc(sr)
                        self._terminate_proc(ff)
                        return
                    if active:
                        zero_since = None
                    else:
                        if zero_since is None:
                            zero_since = time.monotonic()
                        if (time.monotonic() - zero_since) >= self._idle_shutdown_s:
                            self._terminate_proc(sr)
                            self._terminate_proc(ff)
                            return

            watcher = threading.Thread(target=_watch_idle, daemon=True)
            watcher.start()

            buf = bytearray()
            out_pipe = ff.stdout
            if out_pipe is None:
                return False
            while True:
                chunk = out_pipe.read(16384)
                if not chunk:
                    break
                buf.extend(chunk)
                for jpg in _extract_jpegs(buf):
                    produced = True
                    self._last_error = ""
                    self._publish_frame(jpg)
        except OSError as exc:
            self._last_error = str(exc)[:64]
            return False
        finally:
            if sr is not None:
                self._terminate_proc(sr)
            if ff is not None:
                self._terminate_proc(ff)
            self._stop_guest_screenrecord()
            with self._cond:
                self._procs = []
        return produced


def get_lan_ip() -> str | None:
    """Return local LAN IPv4 address for phone browser access, or None if unavailable."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.connect(("8.8.8.8", 80))
        return str(sock.getsockname()[0])
    except OSError:
        return None
    finally:
        sock.close()


def create_live_feed_server(
    host: str = "127.0.0.1",
    port: int = 8765,
    *,
    runs_dir: Path = Path("runs"),
    explicit_file: Path | None = None,
    poll_interval_s: float = 0.25,
    device_serial: str | None = None,
    screen_cache_ttl_s: float = 2.0,
    screen_max_width: int = 540,
    screen_jpeg_quality: int = 72,
    screen_provider: Callable[[], bytes | None] | None = None,
    stream_fps: int = DEFAULT_STREAM_FPS,
    cloudflare_url: str | None = None,
    max_stream_clients: int = MAX_STREAM_CLIENTS,
    max_sse_clients: int = MAX_SSE_CLIENTS,
) -> ThreadingHTTPServer:
    """Create a stdlib ThreadingHTTPServer serving the video-only viewer and telemetry endpoints."""
    if device_serial is None:
        resolved_serial = resolve_device_serial()
    else:
        resolved_serial = device_serial
    clean_serial = _validate_device_serial(resolved_serial)
    cf_base = (cloudflare_url if cloudflare_url is not None else _read_cloudflare_worker_url()) or ""
    remote_live_url = f"{cf_base.rstrip('/')}/live" if cf_base.strip() else ""
    stream_client_limit = max(1, int(max_stream_clients))
    sse_client_limit = max(1, int(max_sse_clients))
    stop_event = threading.Event()
    stream_clients_lock = threading.Lock()
    active_stream_clients = 0
    sse_clients_lock = threading.Lock()
    active_sse_clients = 0

    screen_cache = _EmulatorScreenCache(
        device_serial=clean_serial,
        ttl_s=screen_cache_ttl_s,
        max_width=screen_max_width,
        quality=screen_jpeg_quality,
        provider=screen_provider,
        shared_frame_path=runs_dir / "live_screen.jpg",
    )
    video_stream = _EmulatorVideoStream(
        device_serial=clean_serial,
        screen_cache=screen_cache,
        use_screenrecord=(screen_provider is None),
        target_fps=max(1, min(60, int(stream_fps))),
    )

    class LiveFeedHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def setup(self) -> None:
            super().setup()
            self.request.settimeout(HANDLER_SOCKET_TIMEOUT_S)

        def log_message(self, format: str, *args: Any) -> None:
            del format, args

        def _send_bytes(
            self,
            status: int,
            content_type: str,
            body: bytes,
            *,
            cache_control: str = "no-store",
            extra_headers: dict[str, str] | None = None,
        ) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", cache_control)
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("X-Frame-Options", "SAMEORIGIN")
            # Release non-SSE sockets immediately so HTTP/1.1 keep-alive threads never stall Chrome.
            self.send_header("Connection", "close")
            self.close_connection = True
            if extra_headers:
                for k, v in extra_headers.items():
                    self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def _write_chunk(self, data: bytes) -> bool:
            """Write one RFC 9112 HTTP/1.1 chunked frame so proxies/Cloudflare stream immediately."""
            frame = f"{len(data):x}\r\n".encode("ascii") + data + b"\r\n"
            try:
                self.wfile.write(frame)
                self.wfile.flush()
                return True
            except (BrokenPipeError, ConnectionResetError, OSError):
                return False

        def _write_sse(self, event_name: str, payload: dict[str, Any]) -> bool:
            chunk = f"event: {event_name}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n".encode()
            return self._write_chunk(chunk)

        def _send_json(self, status: int, payload: dict[str, Any]) -> None:
            self._send_bytes(
                status,
                "application/json; charset=utf-8",
                json.dumps(payload, ensure_ascii=False).encode(),
            )

        def do_POST(self) -> None:
            self._send_bytes(
                HTTPStatus.METHOD_NOT_ALLOWED,
                "application/json; charset=utf-8",
                b'{"error":"method_not_allowed"}',
                extra_headers={"Allow": "GET"},
            )

        def do_GET(self) -> None:
            client_ip = str(self.client_address[0] if self.client_address else "")
            if not _is_allowed_client_ip(client_ip):
                self._send_json(HTTPStatus.FORBIDDEN, {"error": "lan_or_cloudflare_only"})
                return
            parsed = urlparse(self.path)
            route = parsed.path.rstrip("/") or "/"
            qs = parse_qs(parsed.query)

            if route in ("/", "/live"):
                bound_port = int(self.server.server_address[1])
                lan_ip = get_lan_ip()
                local_live_url = (
                    f"http://{lan_ip}:{bound_port}/live"
                    if lan_ip
                    else f"http://127.0.0.1:{bound_port}/live"
                )
                html = (
                    LIVE_FEED_HTML.replace("__LOCAL_URL__", local_live_url)
                    .replace("__REMOTE_URL__", remote_live_url)
                )
                self._send_bytes(
                    HTTPStatus.OK,
                    "text/html; charset=utf-8",
                    html.encode(),
                    extra_headers={"Content-Security-Policy": _HTML_CSP},
                )
                return

            if route == "/manifest.webmanifest":
                self._send_bytes(
                    HTTPStatus.OK,
                    "application/manifest+json; charset=utf-8",
                    MANIFEST_JSON.encode(),
                    cache_control="public, max-age=3600",
                )
                return

            if route == "/sw.js":
                self._send_bytes(
                    HTTPStatus.OK,
                    "application/javascript; charset=utf-8",
                    SERVICE_WORKER_JS.encode(),
                    cache_control="no-cache",
                    extra_headers={"Service-Worker-Allowed": "/"},
                )
                return

            if route == "/icon-192.png":
                self._send_bytes(
                    HTTPStatus.OK,
                    "image/png",
                    build_gameboy_icon_png(192),
                    cache_control="public, max-age=86400",
                )
                return

            if route == "/icon-512.png":
                self._send_bytes(
                    HTTPStatus.OK,
                    "image/png",
                    build_gameboy_icon_png(512),
                    cache_control="public, max-age=86400",
                )
                return

            if route == "/api/thoughts":
                try:
                    tail = max(1, min(800, int((qs.get("tail") or ["150"])[0])))
                except ValueError:
                    tail = 150
                feed_path = resolve_live_feed_path(runs_dir, explicit_file)
                items: list[dict[str, Any]] = []
                if feed_path is not None and feed_path.exists():
                    items, _ = read_tail_thoughts(feed_path, limit=tail)
                payload = {
                    "version": __version__,
                    "source": feed_path.name if feed_path is not None else None,
                    "count": len(items),
                    "thoughts": items,
                }
                self._send_json(HTTPStatus.OK, payload)
                return

            if route == "/api/screen.jpg":
                force = (qs.get("force") or ["0"])[0] == "1"
                jpg, hdrs, err = screen_cache.get_jpeg(force=force)
                if jpg is None:
                    self._send_json(
                        HTTPStatus.SERVICE_UNAVAILABLE,
                        {"error": "screen_unavailable", "device": clean_serial, "detail": err},
                    )
                    return
                hdrs["Cross-Origin-Resource-Policy"] = "same-origin"
                self._send_bytes(
                    HTTPStatus.OK,
                    "image/jpeg",
                    jpg,
                    cache_control="no-store",
                    extra_headers=hdrs,
                )
                return

            if route == "/api/stream/status":
                self._send_json(HTTPStatus.OK, video_stream.status())
                return

            if route == "/api/stream.mjpeg":
                nonlocal active_stream_clients
                with stream_clients_lock:
                    if active_stream_clients >= stream_client_limit:
                        self._send_json(
                            HTTPStatus.SERVICE_UNAVAILABLE,
                            {"error": "stream_client_limit_reached", "limit": stream_client_limit},
                        )
                        return
                    active_stream_clients += 1
                try:
                    try:
                        req_fps = int((qs.get("fps") or [str(stream_fps)])[0])
                    except ValueError:
                        req_fps = stream_fps
                    eff_fps = max(1, min(60, req_fps))
                    frame_period = 1.0 / eff_fps
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                    self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
                    self.send_header("Pragma", "no-cache")
                    self.send_header("X-Content-Type-Options", "nosniff")
                    self.send_header("X-Frame-Options", "SAMEORIGIN")
                    self.send_header("Referrer-Policy", "no-referrer")
                    self.send_header("Cross-Origin-Resource-Policy", "same-origin")
                    self.send_header("X-Accel-Buffering", "no")
                    self.send_header("X-Stream-Fps", str(eff_fps))
                    self.send_header("Connection", "close")
                    self.close_connection = True
                    self.end_headers()

                    video_stream.acquire()
                    try:
                        first_jpg, last_sent_seq = video_stream.get_frame_if_newer(0, wait_s=1.5)
                        if first_jpg is None:
                            first_jpg, _, _ = screen_cache.get_jpeg(force=False)
                        last_send_mono = 0.0
                        if first_jpg is not None:
                            part0 = (
                                b"--frame\r\n"
                                b"Content-Type: image/jpeg\r\n"
                                + f"Content-Length: {len(first_jpg)}\r\n\r\n".encode("ascii")
                                + first_jpg
                                + b"\r\n"
                            )
                            try:
                                self.wfile.write(part0)
                                self.wfile.flush()
                                last_send_mono = time.monotonic()
                            except (BrokenPipeError, ConnectionResetError, OSError):
                                return
                        next_tick = time.monotonic() + frame_period
                        while not stop_event.is_set():
                            jpg, seq = video_stream.get_frame_if_newer(last_sent_seq, wait_s=0.25)
                            if stop_event.is_set():
                                break
                            now_m = time.monotonic()
                            has_new = jpg is not None and seq != last_sent_seq
                            is_heartbeat = (jpg is not None or first_jpg is not None) and (
                                now_m - last_send_mono >= 1.0
                            )
                            if has_new or is_heartbeat:
                                payload_jpg = jpg if jpg is not None else first_jpg
                                if payload_jpg is not None:
                                    part = (
                                        b"--frame\r\n"
                                        b"Content-Type: image/jpeg\r\n"
                                        + f"Content-Length: {len(payload_jpg)}\r\n\r\n".encode("ascii")
                                        + payload_jpg
                                        + b"\r\n"
                                    )
                                    try:
                                        self.wfile.write(part)
                                        self.wfile.flush()
                                    except (BrokenPipeError, ConnectionResetError, OSError):
                                        break
                                    last_sent_seq = seq
                                    last_send_mono = time.monotonic()
                            sleep_s = next_tick - time.monotonic()
                            if sleep_s > 0:
                                time.sleep(sleep_s)
                                next_tick += frame_period
                            else:
                                next_tick = time.monotonic() + frame_period
                    finally:
                        video_stream.release()
                finally:
                    with stream_clients_lock:
                        active_stream_clients = max(0, active_stream_clients - 1)
                return

            if route == "/events":
                nonlocal active_sse_clients
                with sse_clients_lock:
                    if active_sse_clients >= sse_client_limit:
                        self._send_json(
                            HTTPStatus.SERVICE_UNAVAILABLE,
                            {"error": "sse_client_limit_reached", "limit": sse_client_limit},
                        )
                        return
                    active_sse_clients += 1
                try:
                    try:
                        tail = max(1, min(800, int((qs.get("tail") or ["150"])[0])))
                    except ValueError:
                        tail = 150
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                    self.send_header("Cache-Control", "no-cache, no-transform")
                    self.send_header("Content-Encoding", "identity")
                    self.send_header("Transfer-Encoding", "chunked")
                    self.send_header("Connection", "keep-alive")
                    self.send_header("X-Accel-Buffering", "no")
                    self.end_headers()
                    if not self._write_chunk(b": connected\n\n"):
                        return

                    active_path: Path | None = None
                    offset = 0
                    last_ping = time.monotonic()

                    while not stop_event.is_set():
                        target = resolve_live_feed_path(runs_dir, explicit_file)
                        if target != active_path:
                            active_path = target
                            offset = 0
                            if not self._write_sse(
                                "source",
                                {"path": active_path.name if active_path else "waiting", "version": __version__},
                            ):
                                return
                            if active_path is not None and active_path.exists():
                                backfill, offset = read_tail_thoughts(active_path, limit=tail)
                                for ev in backfill:
                                    if not self._write_sse("thought", ev):
                                        return
                        elif active_path is not None and active_path.exists():
                            size = active_path.stat().st_size
                            if size < offset:
                                offset = 0
                            if size > offset:
                                # Binary mode keeps byte offsets exact and avoids consuming partial lines.
                                with active_path.open("rb") as fh:
                                    fh.seek(offset)
                                    chunk = fh.read()
                                for raw_line in chunk.splitlines(keepends=True):
                                    if not raw_line.endswith(b"\n"):
                                        break
                                    offset += len(raw_line)
                                    ev = parse_feed_line(raw_line.decode("utf-8", errors="replace"))
                                    if ev is not None and not self._write_sse("thought", ev):
                                        return

                        now = time.monotonic()
                        if now - last_ping >= 10.0:
                            last_ping = now
                            if not self._write_chunk(b": keepalive\n\n"):
                                return
                        stop_event.wait(poll_interval_s)
                finally:
                    with sse_clients_lock:
                        active_sse_clients = max(0, active_sse_clients - 1)
                return

            self._send_bytes(
                HTTPStatus.NOT_FOUND,
                "application/json; charset=utf-8",
                b'{"error":"not_found"}',
            )

    class _LiveFeedServer(ThreadingHTTPServer):
        daemon_threads = True

        def server_close(self) -> None:
            stop_event.set()
            video_stream.stop()
            super().server_close()

    return _LiveFeedServer((host, port), LiveFeedHandler)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run the BBB Live device video viewer server.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--device", default=None, help="ADB serial. Default: BBB_DEVICE env, then config/device.yaml, then emulator-5554.")
    args = parser.parse_args()
    srv = create_live_feed_server(
        host=args.host,
        port=args.port,
        device_serial=resolve_device_serial(args.device),
    )
    lan = get_lan_ip()
    print(f"LOCAL: http://127.0.0.1:{args.port}/live", flush=True)
    if args.host == "0.0.0.0" and lan:
        print(f"LAN:   http://{lan}:{args.port}/live", flush=True)
    srv.serve_forever()
