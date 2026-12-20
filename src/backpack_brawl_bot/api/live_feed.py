"""Zero-dependency stdlib ThreadingHTTPServer + SSE live thought feed and emulator viewer PWA."""

from __future__ import annotations

import functools
import hmac
import json
import os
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
from backpack_brawl_bot.automation.device_target import resolve_device_serial
from backpack_brawl_bot.automation.thought_feed import (
    parse_feed_line,
    read_tail_thoughts,
    resolve_live_feed_path,
)
from backpack_brawl_bot.automation.user_feedback import (
    DEFAULT_FEEDBACK_PATH,
    build_item_directives,
    read_feedback,
    record_feedback,
)

MAX_FEEDBACK_BODY_BYTES = 4096
MAX_STREAM_BUF_BYTES = 2 * 1024 * 1024
MAX_STREAM_CLIENTS = 6
_FEEDBACK_RATE_WINDOW_S = 60.0
_FEEDBACK_RATE_MAX_PER_WINDOW = 30
_VALID_SERIAL_RE = re.compile(r"^[A-Za-z0-9._:-]{1,64}$")


def _validate_device_serial(serial: str) -> str:
    cleaned = str(serial or "").strip()
    if not _VALID_SERIAL_RE.fullmatch(cleaned):
        raise ValueError(f"Invalid ADB device serial: {serial!r}")
    return cleaned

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
        "description": "Live thought stream, emulator viewer, and steering console for Backpack Brawl Bot.",
        "start_url": "/live",
        "scope": "/",
        "display": "standalone",
        "orientation": "any",
        "background_color": "#0F1115",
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

SERVICE_WORKER_JS = """const CACHE_NAME = "bbb-live-pwa-v13";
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

self.addEventListener("notificationclick", (event) => {
  event.notification.close();
  event.waitUntil(
    self.clients.matchAll({ type: "window", includeUncontrolled: true }).then((list) => {
      if (list.length > 0 && "focus" in list[0]) return list[0].focus();
      if (self.clients.openWindow) return self.clients.openWindow("/live");
      return undefined;
    })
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
  // HTML navigations (/live): fast 500ms network-first so updates appear on first refresh,
  // falling back to cache immediately if the LAN server is offline.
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
  // Static icons/manifest: stale-while-revalidate.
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

LIVE_FEED_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover,interactive-widget=resizes-content">
<meta name="theme-color" id="meta-theme-color" content="#0F1115">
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
  --bg:#0F1115;
  --surface:#161920;
  --surface-2:#1E222B;
  --surface-hover:#242936;
  --border:#2A303C;
  --border-strong:#3B4354;
  --ink:#EDF0F5;
  --ink-2:#A8B2C3;
  --ink-muted:#8590A3;
  --accent:#2563EB;
  --accent-hover:#1D4ED8;
  --accent-bd:#3B82F6;
  --accent-fg:#FFFFFF;
  --accent-soft:rgba(59,130,246,.16);
  --accent-text:#93C5FD;
  --ok-bg:rgba(34,197,94,.14);
  --ok-fg:#4ADE80;
  --ok-bd:rgba(34,197,94,.32);
  --warn-bg:rgba(245,158,11,.15);
  --warn-fg:#FBBF24;
  --warn-bd:rgba(245,158,11,.34);
  --bad-bg:rgba(239,68,68,.16);
  --bad-fg:#F87171;
  --bad-bd:rgba(239,68,68,.36);
  --sig-bg:rgba(59,130,246,.16);
  --sig-fg:#7DD3FC;
  --sig-bd:rgba(59,130,246,.36);
  --sans:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Inter,"Helvetica Neue",sans-serif;
  --mono:ui-monospace,"SF Mono",SFMono-Regular,Menlo,Consolas,monospace;
  --radius:8px;
  --radius-sm:6px;
  color-scheme:dark;
}
:root[data-theme="light"]{
  --bg:#F5F7FA;
  --surface:#FFFFFF;
  --surface-2:#EEF1F6;
  --surface-hover:#E5E9F1;
  --border:#DCE1EA;
  --border-strong:#C4CCD9;
  --ink:#111827;
  --ink-2:#4B5563;
  --ink-muted:#596374;
  --accent:#2563EB;
  --accent-hover:#1D4ED8;
  --accent-bd:#2563EB;
  --accent-fg:#FFFFFF;
  --accent-soft:rgba(37,99,235,.09);
  --accent-text:#1D4ED8;
  --ok-bg:rgba(22,163,74,.10);
  --ok-fg:#166534;
  --ok-bd:rgba(22,163,74,.28);
  --warn-bg:rgba(217,119,6,.11);
  --warn-fg:#92400E;
  --warn-bd:rgba(217,119,6,.30);
  --bad-bg:rgba(220,38,38,.10);
  --bad-fg:#991B1B;
  --bad-bd:rgba(220,38,38,.30);
  --sig-bg:rgba(37,99,235,.10);
  --sig-fg:#1D4ED8;
  --sig-bd:rgba(37,99,235,.30);
  color-scheme:light;
}
*{box-sizing:border-box}
::selection{background:var(--accent-soft);color:var(--ink)}
:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
html,body{
  margin:0;padding:0;
  height:100%;height:var(--app-h,100dvh);
  overflow:hidden;
  background:var(--bg);color:var(--ink);
  font-family:var(--sans);font-size:14px;line-height:1.45;
  -webkit-font-smoothing:antialiased;
}
body{
  display:flex;flex-direction:column;
  padding-top:env(safe-area-inset-top);
  padding-bottom:env(safe-area-inset-bottom);
  padding-left:env(safe-area-inset-left);
  padding-right:env(safe-area-inset-right);
}
.shell{
  flex:1;min-height:0;width:100%;max-width:1120px;
  margin:0 auto;display:flex;flex-direction:column;
  background:var(--bg);
}
/* Top bar */
.topbar{
  flex:0 0 auto;display:flex;align-items:center;justify-content:space-between;
  gap:10px;padding:10px 16px;
  background:var(--surface);border-bottom:1px solid var(--border);
}
.brand{display:flex;align-items:center;gap:8px;min-width:0}
.status-dot{
  width:8px;height:8px;border-radius:50%;flex-shrink:0;
  background:var(--ink-muted);transition:background .15s ease;
}
.status-dot.on{background:var(--ok-fg)}
.app-title{
  margin:0;font-size:15px;font-weight:600;letter-spacing:-.01em;
  color:var(--ink);white-space:nowrap;
}
.conn-badge{
  font:600 11px/1 var(--mono);font-variant-numeric:tabular-nums;
  padding:4px 7px;border-radius:999px;white-space:nowrap;
  background:var(--ok-bg);color:var(--ok-fg);border:1px solid var(--ok-bd);
}
.conn-badge.off{
  background:var(--surface-2);color:var(--ink-2);border-color:var(--border);
}
.src-line{
  font:500 12px/1.2 var(--mono);color:var(--ink-muted);
  white-space:nowrap;overflow:hidden;text-overflow:ellipsis;max-width:240px;
}
.head-actions{display:flex;align-items:center;gap:6px;flex-shrink:0}
.btn{
  display:inline-flex;align-items:center;justify-content:center;gap:5px;
  font:500 12.5px/1 var(--sans);
  min-height:34px;padding:0 11px;border-radius:var(--radius-sm);
  border:1px solid var(--border);background:var(--surface-2);color:var(--ink);
  cursor:pointer;white-space:nowrap;touch-action:manipulation;
  transition:background .15s ease,border-color .15s ease,color .15s ease;
}
.btn:hover{background:var(--surface-hover);border-color:var(--border-strong)}
.btn:disabled{opacity:.5;cursor:not-allowed}
.btn.on,.btn.active{
  background:var(--accent-soft);border-color:var(--accent-bd);color:var(--accent-text);
}
.btn.primary{
  background:var(--accent);border-color:var(--accent);color:var(--accent-fg);
}
.btn.primary:hover{background:var(--accent-hover);border-color:var(--accent-hover)}
.btn.paused{
  background:var(--warn-bg);border-color:var(--warn-bd);color:var(--warn-fg);
}
.btn.hidden{display:none}
.btn-sm{min-height:30px;padding:0 9px;font-size:12px}

/* Telemetry strip */
.kpis{
  flex:0 0 auto;display:grid;grid-template-columns:repeat(4,minmax(0,1fr));
  background:var(--surface);border-bottom:1px solid var(--border);
}
.kpi{
  display:flex;align-items:baseline;justify-content:space-between;gap:8px;
  padding:8px 16px;min-width:0;border-right:1px solid var(--border);
}
.kpi:last-child{border-right:none}
.kpi .k{
  font:500 12px/1.2 var(--sans);color:var(--ink-muted);white-space:nowrap;
}
.kpi .v{
  font:600 13px/1.2 var(--mono);font-variant-numeric:tabular-nums;
  color:var(--ink);white-space:nowrap;overflow:hidden;text-overflow:ellipsis;
}

/* Filter + search toolbar */
.controls{
  flex:0 0 auto;display:flex;align-items:center;gap:10px;
  padding:8px 16px;background:var(--bg);border-bottom:1px solid var(--border);
}
.filters{
  display:flex;align-items:center;gap:4px;flex-shrink:0;
}
.seg-btn{
  font:500 12.5px/1 var(--sans);
  min-height:32px;padding:0 11px;border-radius:var(--radius-sm);
  border:1px solid transparent;background:transparent;color:var(--ink-2);
  cursor:pointer;white-space:nowrap;touch-action:manipulation;
  transition:background .15s ease,color .15s ease,border-color .15s ease;
}
.seg-btn:hover{background:var(--surface-2);color:var(--ink)}
.seg-btn.active{
  background:var(--surface-2);border-color:var(--border-strong);color:var(--ink);font-weight:600;
}
.search-row{flex:1;min-width:0;display:flex;align-items:center;gap:6px}
.search{
  flex:1;min-width:0;min-height:34px;padding:0 11px;border-radius:var(--radius-sm);
  border:1px solid var(--border);background:var(--surface);color:var(--ink);
  font:400 13.5px/1.2 var(--sans);
  transition:border-color .15s ease;
}
.search:focus{outline:none;border-color:var(--accent)}
.search::placeholder{color:var(--ink-muted)}

/* Banners */
.install-tip{
  flex:0 0 auto;display:none;padding:9px 16px;
  background:var(--surface-2);border-bottom:1px solid var(--border);
  font:400 12.5px/1.45 var(--sans);color:var(--ink-2);
}
.install-tip.show{display:block}
.toast{
  flex:0 0 auto;display:none;padding:9px 16px;
  background:var(--accent-soft);border-bottom:1px solid var(--accent);
  color:var(--ink);font:500 13px/1.35 var(--sans);cursor:pointer;word-break:break-word;
}
.toast.show{display:block}

/* Main workspace */
.workspace{
  flex:1;min-height:0;display:flex;flex-direction:column;overflow:hidden;
}
.feed-col{
  flex:1;min-height:0;min-width:0;position:relative;
  display:flex;flex-direction:column;
}

/* Live emulator screen pane */
.screen-pane{
  display:none;flex:0 0 auto;flex-direction:column;
  background:var(--surface);border-bottom:1px solid var(--border);
}
.screen-pane.show{display:flex}
.screen-bar{
  display:flex;align-items:center;justify-content:space-between;gap:8px;
  padding:7px 14px;border-bottom:1px solid var(--border);
}
.screen-status{
  font:500 12px/1.2 var(--mono);font-variant-numeric:tabular-nums;
  color:var(--ink-2);white-space:nowrap;overflow:hidden;text-overflow:ellipsis;min-width:0;
}
.screen-btns{display:flex;align-items:center;gap:5px;flex-shrink:0}
.screen-stage{
  position:relative;display:flex;align-items:center;justify-content:center;
  width:100%;height:40vh;min-height:200px;max-height:420px;
  background:#090B0F;overflow:hidden;cursor:pointer;
}
.screen-img{
  display:block;max-width:100%;max-height:100%;width:auto;height:auto;object-fit:contain;
}
.screen-img.hidden{display:none}
.screen-placeholder{
  position:absolute;inset:0;display:flex;align-items:center;justify-content:center;
  padding:16px;text-align:center;font:500 12.5px/1.4 var(--mono);
  color:#C4CDD9;background:#090B0F;
}
.screen-placeholder.hidden{display:none}

/* Teach / Steering composer */
.teach{
  display:none;flex:0 0 auto;flex-direction:column;gap:8px;
  padding:10px 16px;background:var(--surface);border-bottom:1px solid var(--border);
}
.teach.show{display:flex}
.teach-target{
  display:none;align-items:center;justify-content:space-between;gap:8px;
  padding:6px 10px;border-radius:var(--radius-sm);
  border:1px solid var(--accent);background:var(--accent-soft);
}
.teach-target.show{display:flex}
.teach-target-txt{
  font:500 12.5px/1.3 var(--sans);color:var(--ink);
  overflow:hidden;text-overflow:ellipsis;white-space:nowrap;min-width:0;
}
.kinds{display:flex;flex-wrap:wrap;gap:5px}
.teach-status{
  font:400 12px/1.35 var(--mono);color:var(--ink-2);word-break:break-word;
}

/* Thought stream */
.feed{
  flex:1;min-height:0;overflow-y:auto;
  -webkit-overflow-scrolling:touch;overscroll-behavior:contain;
  padding:6px 12px 16px;display:flex;flex-direction:column;gap:4px;
}
.feed::-webkit-scrollbar{width:8px;height:8px}
.feed::-webkit-scrollbar-track{background:transparent}
.feed::-webkit-scrollbar-thumb{background:var(--border-strong);border-radius:999px}
.row{
  display:flex;flex-direction:column;gap:3px;
  padding:8px 11px;border-radius:var(--radius-sm);
  border:1px solid var(--border);background:var(--surface);
  cursor:pointer;touch-action:manipulation;-webkit-tap-highlight-color:transparent;
  transition:background .12s ease,border-color .12s ease;
}
.row:hover{background:var(--surface-2);border-color:var(--border-strong)}
.row.lvl-muted{background:transparent;border-color:transparent}
.row.lvl-muted:hover{background:var(--surface);border-color:var(--border)}
.row.lvl-muted .msg{color:var(--ink-2)}
.row.lvl-bad{border-color:var(--bad-bd);background:var(--bad-bg)}
.row.lvl-warn{border-color:var(--warn-bd)}
.row.lvl-ok{border-color:var(--ok-bd)}
.row.selected{
  border-color:var(--accent-bd);background:var(--accent-soft);
}
.row-head{display:flex;align-items:center;gap:8px;flex-wrap:wrap}
.ts{
  font:500 12px/1.2 var(--mono);font-variant-numeric:tabular-nums;
  color:var(--ink-muted);white-space:nowrap;
}
.tag{
  display:inline-flex;align-items:center;
  font:600 11px/1 var(--mono);letter-spacing:.03em;
  padding:3px 6px;border-radius:4px;white-space:nowrap;
  border:1px solid var(--border);background:var(--surface-2);color:var(--ink-2);
}
.tag.lvl-ok{background:var(--ok-bg);border-color:var(--ok-bd);color:var(--ok-fg)}
.tag.lvl-sig{background:var(--sig-bg);border-color:var(--sig-bd);color:var(--sig-fg)}
.tag.lvl-warn{background:var(--warn-bg);border-color:var(--warn-bd);color:var(--warn-fg)}
.tag.lvl-bad{background:var(--bad-bg);border-color:var(--bad-bd);color:var(--bad-fg)}
.tag.lvl-muted{background:transparent;border-color:var(--border);color:var(--ink-muted)}
.ctx{
  font:500 12px/1.2 var(--mono);font-variant-numeric:tabular-nums;
  color:var(--ink-muted);white-space:nowrap;
}
.msg{
  font:400 13.5px/1.45 var(--sans);color:var(--ink);word-break:break-word;
}
.empty{
  padding:40px 16px;text-align:center;font:500 13px/1.5 var(--sans);color:var(--ink-muted);
}

/* Jump-to-latest bar when scrolled up (in-flow so it never occludes log text) */
.jump-btn{
  flex:0 0 auto;display:none;align-items:center;justify-content:center;gap:6px;
  width:100%;min-height:36px;padding:6px 14px;border:none;
  border-top:1px solid var(--accent-bd);background:var(--surface);color:var(--accent-text);
  font:600 12.5px/1 var(--sans);cursor:pointer;
}
.jump-btn:hover{background:var(--surface-2)}
.jump-btn.show{display:flex}

/* View expand & desktop split layout */
body.view-big .kpis,
body.view-big .controls,
body.view-big .feed-col{display:none}
body.view-big .screen-pane{flex:1;min-height:0;border-bottom:none}
body.view-big .screen-stage{flex:1;height:auto;max-height:none;min-height:0}
body.view-big .screen-img{width:100%;height:100%;object-fit:contain}

@media (min-width:900px){
  body.view-open .shell{max-width:1480px}
  body.view-open:not(.view-big) .workspace{flex-direction:row}
  body.view-open:not(.view-big) .screen-pane{
    flex:0 0 420px;max-width:44%;min-height:0;
    border-bottom:none;border-right:1px solid var(--border);
  }
  body.view-open:not(.view-big) .screen-stage{
    flex:1;height:auto;min-height:0;max-height:none;
  }
}

/* Keyboard-aware mobile compaction */
body.kbd-open .kpis{display:none}
body.kbd-open.kbd-teach .controls{display:none}
body.kbd-open .topbar{padding:6px 10px}
body.kbd-open .teach{padding:7px 10px;gap:6px}
body.kbd-open .feed{padding:4px 8px 10px}

@media (min-width:1120px){
  .shell{border-left:1px solid var(--border);border-right:1px solid var(--border)}
}
@media (max-width:680px){
  body.view-open.teach-open:not(.view-big) .screen-stage{height:24vh;min-height:148px}
  .topbar{padding:8px 10px;flex-wrap:wrap;gap:6px}
  .src-line{display:none}
  .head-actions{width:100%;display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:5px}
  .head-actions.has-install{grid-template-columns:repeat(6,minmax(0,1fr))}
  .head-actions .btn{min-height:36px;padding:0 6px;font-size:12px}
  .kpis{grid-template-columns:repeat(2,minmax(0,1fr))}
  .kpi{padding:6px 10px;border-bottom:1px solid var(--border)}
  .kpi:nth-child(2n){border-right:none}
  .kpi:nth-child(n+3){border-bottom:none}
  .controls{flex-direction:column;align-items:stretch;gap:6px;padding:8px 10px}
  .filters{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:4px}
  .seg-btn{min-height:34px;padding:0 4px;font-size:12px;text-align:center}
  .search{min-height:36px;font-size:14px}
  .teach{padding:8px 10px}
  .kinds{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:4px}
  .kinds .btn{padding:0 4px;font-size:12px}
  .feed{padding:6px 8px 14px}
  .row{padding:8px 10px}
  .msg{font-size:14px}
}
@media (prefers-reduced-motion:reduce){*{transition:none!important;animation:none!important}}
</style>
</head>
<body>
<div class="shell">
  <header class="topbar">
    <div class="brand">
      <span class="status-dot" id="led" aria-hidden="true"></span>
      <h1 class="app-title">BBB Live</h1>
      <span class="conn-badge off" id="conn-badge">Connecting</span>
      <span class="src-line" id="source-line">connecting…</span>
    </div>
    <div class="head-actions" id="head-actions">
      <button class="btn primary hidden" id="install-btn" type="button">Install</button>
      <button class="btn" id="view-btn" type="button" title="Toggle live emulator screen">Screen</button>
      <button class="btn" id="teach-btn" type="button" title="Send feedback or item steering">Teach</button>
      <button class="btn" id="bell-btn" type="button" title="Toggle event alerts and chime">Alerts</button>
      <button class="btn" id="pause-btn" type="button" title="Pause or resume auto-scroll">Pause</button>
      <button class="btn" id="theme-btn" type="button" title="Switch dark or light appearance">Light</button>
    </div>
  </header>

  <section class="kpis" aria-label="Run status">
    <div class="kpi"><span class="k">Round</span><span class="v" id="m-round">--</span></div>
    <div class="kpi"><span class="k">Gold</span><span class="v" id="m-gold">--</span></div>
    <div class="kpi"><span class="k">Board</span><span class="v" id="m-board">--</span></div>
    <div class="kpi"><span class="k">W–L</span><span class="v" id="m-record">0–0</span></div>
  </section>

  <div class="controls">
    <div class="filters" role="group" aria-label="Filter thoughts">
      <button class="seg-btn active" data-group="ALL" type="button">All</button>
      <button class="seg-btn" data-group="SHOP" type="button">Shop</button>
      <button class="seg-btn" data-group="BOARD" type="button">Board</button>
      <button class="seg-btn" data-group="COMBAT" type="button">Combat</button>
      <button class="seg-btn" data-group="ALERTS" type="button">Alerts</button>
    </div>
    <div class="search-row">
      <input class="search" id="q" type="search" aria-label="Filter events" placeholder="Filter item, tag, or score…">
      <button class="btn btn-sm" id="clear-btn" type="button" title="Clear displayed log">Clear</button>
    </div>
  </div>

  <div class="install-tip" id="install-tip"></div>
  <div class="toast" id="toast" role="status" aria-live="assertive"></div>

  <main class="workspace">
    <section class="screen-pane" id="screen-pane" aria-label="Live emulator screen">
      <div class="screen-bar">
        <span class="screen-status" id="screen-status">Screen off</span>
        <div class="screen-btns">
          <button class="btn btn-sm" id="screen-rate" type="button" title="Cycle 30FPS live stream or snapshot interval">30FPS</button>
          <button class="btn btn-sm" id="screen-big" type="button" title="Toggle full viewport screen">Expand</button>
          <button class="btn btn-sm" id="screen-now" type="button" title="Reconnect stream or capture now">Refresh</button>
        </div>
      </div>
      <div class="screen-stage" id="screen-stage" title="Tap to toggle expanded view">
        <img class="screen-img hidden" id="screen-img" src="data:image/gif;base64,R0lGODlhAQABAIAAAAAAAP///ywAAAAAAQABAAACAUwAOw==" alt="Live emulator screen">
        <div class="screen-placeholder" id="screen-placeholder">Connecting 30FPS stream…</div>
      </div>
    </section>

    <div class="feed-col">
      <section class="teach" id="teach" aria-label="Teach the bot">
        <div class="teach-target" id="teach-target">
          <span class="teach-target-txt" id="teach-target-txt"></span>
          <button class="btn btn-sm" id="teach-target-clr" type="button" aria-label="Clear target">Clear</button>
        </div>
        <div class="kinds" role="group" aria-label="Feedback type">
          <button class="btn btn-sm active" data-kind="note" type="button">Note</button>
          <button class="btn btn-sm" data-kind="bad" type="button">Bad</button>
          <button class="btn btn-sm" data-kind="avoid" type="button">Avoid</button>
          <button class="btn btn-sm" data-kind="prefer" type="button">Prefer</button>
          <button class="btn btn-sm" data-kind="rule" type="button">Rule</button>
        </div>
        <div class="search-row">
          <input class="search" id="teach-text" type="text" maxlength="600" autocomplete="off" aria-label="Feedback message" placeholder="Note for the tuning agent…">
          <button class="btn primary" id="teach-send" type="button">Send</button>
        </div>
        <div class="teach-status" id="teach-status">Steering: none</div>
      </section>

      <div class="feed" id="feed" aria-live="polite">
        <div class="empty" id="empty-msg">Waiting for live thoughts…</div>
      </div>
      <button class="jump-btn" id="jump-btn" type="button">Jump to latest ↓</button>
    </div>
  </main>
</div>
<script>
const GROUPS={
  ALL:null,
  SHOP:new Set(["THINK","INSPECT","OFFER","BUY","SKIP","BANISH","LOCK","REROLL","CRAFT"]),
  BOARD:new Set(["INSPECT","PLACE","SELL","REPACK","RESCUE","VISION","CPSAT","CRAFT"]),
  COMBAT:new Set(["BATTLE","STATS","SCREEN","ACTION"]),
  ALERTS:new Set(["SESSION","ALERT","WATCHDOG","REASSESS","BANISH","MINIGAME","EVENT","REVENUE","REWARD","HEART","YOU"])
};
const NOTIFY_TAGS=new Set(["MINIGAME","EVENT","REVENUE","REWARD","REASSESS","WATCHDOG"]);
const state={
  group:"ALL",query:"",paused:false,autoFollow:true,unread:0,
  rows:[],wins:0,losses:0,hero:"",maxRows:800,deferredPrompt:null,connectedAt:0
};
const rowEvMap=new WeakMap();
let teachKind="note";
let selectedTarget=null;
let autoFilledVal="";
let notifyOn=false;
let toastTimer=null;

const feedEl=document.getElementById("feed");
const emptyEl=document.getElementById("empty-msg");
const jumpBtn=document.getElementById("jump-btn");
const ledEl=document.getElementById("led");
const connBadge=document.getElementById("conn-badge");
const srcLine=document.getElementById("source-line");
const pauseBtn=document.getElementById("pause-btn");
const themeBtn=document.getElementById("theme-btn");
const bellBtn=document.getElementById("bell-btn");
const installBtn=document.getElementById("install-btn");
const headActions=document.getElementById("head-actions");
const installTip=document.getElementById("install-tip");
const toastEl=document.getElementById("toast");
const metaThemeColor=document.getElementById("meta-theme-color");

function esc(s){return String(s??"").replace(/[&<>"']/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));}
function cap(s){const t=String(s||"").trim();return t?t[0].toUpperCase()+t.slice(1):"";}
function isNearBottom(){return (feedEl.scrollHeight-feedEl.scrollTop-feedEl.clientHeight)<48;}
function syncJumpBtn(){
  const show=(!state.autoFollow||state.paused)&&state.rows.length>0;
  jumpBtn.classList.toggle("show",show);
  jumpBtn.textContent=state.unread>0?`${state.unread} new · Jump to latest ↓`:"Jump to latest ↓";
}
function scrollToLatest(){
  state.autoFollow=true;
  state.unread=0;
  feedEl.scrollTop=feedEl.scrollHeight;
  syncJumpBtn();
}
let lastFeedH=feedEl.clientHeight;
function keepPinnedOnResize(){
  if(state.autoFollow&&!state.paused){
    feedEl.scrollTop=feedEl.scrollHeight;
  }
  syncJumpBtn();
}
if(typeof ResizeObserver!=="undefined"){
  new ResizeObserver(()=>{
    const h=feedEl.clientHeight;
    if(h!==lastFeedH){lastFeedH=h;keepPinnedOnResize();}
  }).observe(feedEl);
}
feedEl.addEventListener("scroll",()=>{
  const h=feedEl.clientHeight;
  if(lastFeedH&&h!==lastFeedH){
    lastFeedH=h;
    keepPinnedOnResize();
    return;
  }
  lastFeedH=h;
  const near=isNearBottom();
  if(near&&!state.paused){
    state.autoFollow=true;
    state.unread=0;
  }else if(!near){
    state.autoFollow=false;
  }
  syncJumpBtn();
},{passive:true});
jumpBtn.addEventListener("click",()=>{
  if(state.paused){
    state.paused=false;
    pauseBtn.textContent="Pause";
    pauseBtn.classList.remove("paused");
  }
  scrollToLatest();
});

function matchesFilter(ev){
  const grp=GROUPS[state.group];
  if(grp&&!grp.has((ev.tag||"").toUpperCase()))return false;
  if(state.query){
    const hay=`${ev.tag||""} ${ev.msg||""} ${ev.hero||""}`.toLowerCase();
    if(!hay.includes(state.query))return false;
  }
  return true;
}
function updateKpis(ev){
  if(ev.hero)state.hero=cap(ev.hero);
  if(ev.match_idx||ev.round_num||state.hero){
    const m=ev.match_idx?`M${ev.match_idx}`:"";
    const r=ev.round_num?`R${ev.round_num}`:"";
    const mr=`${m}${r}`;
    const lbl=state.hero&&mr?`${state.hero} · ${mr}`:(mr||state.hero);
    if(lbl)document.getElementById("m-round").textContent=lbl;
  }
  const meta=ev.meta||{};
  if(meta.gold!==undefined&&meta.gold!==null)document.getElementById("m-gold").textContent=`${meta.gold}g`;
  if(meta.gold_after!==undefined)document.getElementById("m-gold").textContent=`${meta.gold_after}g`;
  if(meta.occupied_cells!==undefined&&meta.unlocked_cells!==undefined){
    const sb=meta.storage_blobs!==undefined?` · S${meta.storage_blobs}`:"";
    document.getElementById("m-board").textContent=`${meta.occupied_cells}/${meta.unlocked_cells}${sb}`;
  }else if(meta.unlocked_cells!==undefined){
    document.getElementById("m-board").textContent=`${meta.unlocked_cells} cells`;
  }
  if(ev.tag==="STATS"&&meta.outcome){
    if(meta.outcome==="WIN")state.wins+=1;
    else if(meta.outcome==="LOSS")state.losses+=1;
    document.getElementById("m-record").textContent=`${state.wins}–${state.losses}`;
  }
}
function makeRow(ev){
  const lvl=["ok","warn","bad","info","sig","muted"].includes(ev.level)?ev.level:"info";
  const ctx=(ev.match_idx>0&&ev.round_num>0)?`M${ev.match_idx}R${ev.round_num}`:(ev.match_idx>0?`M${ev.match_idx}`:"");
  const div=document.createElement("div");
  div.className=`row lvl-${lvl}`;
  if(selectedTarget&&selectedTarget.ev===ev)div.classList.add("selected");
  div.innerHTML=`<div class="row-head"><span class="ts">${esc(ev.time||"--:--:--")}</span>`+
    `<span class="tag lvl-${lvl}">${esc(ev.tag||"THINK")}</span>`+
    `${ctx?`<span class="ctx">${esc(ctx)}</span>`:""}</div>`+
    `<div class="msg">${esc(ev.msg||"")}</div>`;
  if((ev.tag||"").toUpperCase()!=="YOU"){
    rowEvMap.set(div,ev);
  }
  return div;
}
feedEl.addEventListener("click",e=>{
  const row=e.target&&e.target.closest?e.target.closest(".row"):null;
  if(!row)return;
  const ev=rowEvMap.get(row);
  if(ev)selectFeedTarget(ev,row);
});
function renderAll(){
  feedEl.innerHTML="";
  const vis=state.rows.filter(matchesFilter);
  if(!vis.length){
    const e=document.createElement("div");
    e.className="empty";
    e.textContent=state.rows.length?"No matching events.":"Waiting for live thoughts…";
    feedEl.appendChild(e);
    syncJumpBtn();
    return;
  }
  const frag=document.createDocumentFragment();
  for(const ev of vis)frag.appendChild(makeRow(ev));
  feedEl.appendChild(frag);
  if(!state.paused&&state.autoFollow)feedEl.scrollTop=feedEl.scrollHeight;
  syncJumpBtn();
}
function pushEvent(ev,isLive){
  state.rows.push(ev);
  if(state.rows.length>state.maxRows)state.rows.shift();
  updateKpis(ev);
  if(isLive)maybeNotifyEvent(ev);
  if(!matchesFilter(ev))return;
  if(emptyEl&&emptyEl.parentNode)emptyEl.remove();
  if(feedEl.firstElementChild&&feedEl.firstElementChild.classList.contains("empty"))feedEl.innerHTML="";
  feedEl.appendChild(makeRow(ev));
  while(feedEl.children.length>state.maxRows)feedEl.removeChild(feedEl.firstElementChild);
  if(!state.paused&&state.autoFollow){
    feedEl.scrollTop=feedEl.scrollHeight;
  }else if(isLive){
    state.unread+=1;
    syncJumpBtn();
  }
}

document.querySelectorAll(".filters .seg-btn").forEach(btn=>{
  btn.addEventListener("click",()=>{
    document.querySelectorAll(".filters .seg-btn").forEach(b=>b.classList.remove("active"));
    btn.classList.add("active");
    state.group=btn.dataset.group;
    renderAll();
  });
});
document.getElementById("q").addEventListener("input",e=>{state.query=e.target.value.trim().toLowerCase();renderAll();});
pauseBtn.addEventListener("click",()=>{
  state.paused=!state.paused;
  pauseBtn.textContent=state.paused?"Resume":"Pause";
  pauseBtn.classList.toggle("paused",state.paused);
  if(!state.paused)scrollToLatest();
  else syncJumpBtn();
});
document.getElementById("clear-btn").addEventListener("click",()=>{state.rows=[];state.unread=0;renderAll();});

function applyTheme(mode){
  const isLight=mode==="light";
  if(isLight){
    document.documentElement.setAttribute("data-theme","light");
    themeBtn.textContent="Dark";
    if(metaThemeColor)metaThemeColor.setAttribute("content","#F5F7FA");
  }else{
    document.documentElement.removeAttribute("data-theme");
    themeBtn.textContent="Light";
    if(metaThemeColor)metaThemeColor.setAttribute("content","#0F1115");
  }
  try{localStorage.setItem("bbb_theme",isLight?"light":"dark");}catch(_){}
}
try{
  let saved=localStorage.getItem("bbb_theme");
  if(!saved){
    const legacy=localStorage.getItem("bbb_gb_theme");
    if(legacy==="dmg")saved="light";
    else if(legacy==="night")saved="dark";
    else saved=(window.matchMedia&&window.matchMedia("(prefers-color-scheme: light)").matches)?"light":"dark";
  }
  applyTheme(saved);
}catch(_){}
themeBtn.addEventListener("click",()=>{
  const isLight=document.documentElement.getAttribute("data-theme")==="light";
  applyTheme(isLight?"dark":"light");
});

if("serviceWorker" in navigator){
  window.addEventListener("load",()=>{navigator.serviceWorker.register("/sw.js").catch(()=>{});});
}
window.addEventListener("beforeinstallprompt",(e)=>{
  e.preventDefault();
  state.deferredPrompt=e;
  installBtn.classList.remove("hidden");
  headActions.classList.add("has-install");
});
window.addEventListener("appinstalled",()=>{
  state.deferredPrompt=null;
  installBtn.classList.add("hidden");
  headActions.classList.remove("has-install");
  installTip.classList.remove("show");
});
installBtn.addEventListener("click",async()=>{
  if(state.deferredPrompt){
    state.deferredPrompt.prompt();
    await state.deferredPrompt.userChoice;
    state.deferredPrompt=null;
    installBtn.classList.add("hidden");
    headActions.classList.remove("has-install");
  }else{
    installTip.textContent="In Chrome menu (⋮), tap 'Install app' or 'Add to Home screen'. For full standalone install over LAN, open via HTTPS (Tailscale) or enable chrome://flags/#unsafely-treat-insecure-origin-as-secure.";
    installTip.classList.toggle("show");
  }
});

function showToast(txt){
  toastEl.textContent=txt;
  toastEl.classList.add("show");
  if(toastTimer)clearTimeout(toastTimer);
  toastTimer=setTimeout(()=>toastEl.classList.remove("show"),6500);
}
toastEl.addEventListener("click",()=>toastEl.classList.remove("show"));
function playNotifyChime(){
  try{
    const AC=window.AudioContext||window.webkitAudioContext;
    if(!AC)return;
    const ac=new AC();
    const now=ac.currentTime;
    [[587.3,0,0.08],[880,0.08,0.14]].forEach(([f,dt,dur])=>{
      const o=ac.createOscillator(),g=ac.createGain();
      o.type="sine";o.frequency.value=f;
      g.gain.setValueAtTime(0.05,now+dt);g.gain.exponentialRampToValueAtTime(0.001,now+dt+dur);
      o.connect(g);g.connect(ac.destination);o.start(now+dt);o.stop(now+dt+dur);
    });
    setTimeout(()=>ac.close().catch(()=>{}),400);
  }catch(_){}
}
function applyBellUi(){
  bellBtn.classList.toggle("on",notifyOn);
  bellBtn.textContent=notifyOn?"Alerts on":"Alerts";
}
try{
  const savedNotify=localStorage.getItem("bbb_notify")??localStorage.getItem("bbb_gb_notify");
  notifyOn=savedNotify==="1";
}catch(_){}
applyBellUi();
bellBtn.addEventListener("click",async()=>{
  notifyOn=!notifyOn;
  try{localStorage.setItem("bbb_notify",notifyOn?"1":"0");}catch(_){}
  applyBellUi();
  if(!notifyOn){showToast("Browser alerts muted (lock-screen SMS still active).");return;}
  playNotifyChime();
  if("Notification" in window&&window.isSecureContext){
    try{
      const perm=await Notification.requestPermission();
      showToast(perm==="granted"?"Push alerts on (OS + chime + SMS).":"Chime + toast on (browser permission denied; SMS still active).");
      return;
    }catch(_){}
  }
  showToast("Chime + toast on. Lock-screen SMS is active; OS browser push requires HTTPS (Tailscale).");
});
function maybeNotifyEvent(ev){
  if(!state.connectedAt||(Date.now()-state.connectedAt)<1800)return;
  const tag=String(ev.tag||"").toUpperCase();
  const meta=ev.meta||{};
  if(!meta.notify&&!NOTIFY_TAGS.has(tag))return;
  const title=meta.title||`BBB ${tag}`;
  const body=String(ev.msg||"");
  showToast(`[${tag}] ${body}`);
  if(!notifyOn)return;
  playNotifyChime();
  if("Notification" in window&&Notification.permission==="granted"){
    const opts={body:body,icon:"/icon-192.png",tag:`bbb-${tag.toLowerCase()}`};
    if(navigator.serviceWorker&&navigator.serviceWorker.ready){
      navigator.serviceWorker.ready.then(reg=>reg.showNotification(title,opts)).catch(()=>{try{new Notification(title,opts);}catch(_){}});
    }else{
      try{new Notification(title,opts);}catch(_){}
    }
  }
}

const seenEventKeys=new Set();
function pushUniqueEvent(ev,allowNotify){
  const key=ev&&ev.seq!=null?`${ev.ts||""}|s:${ev.seq}`:`${ev&&ev.ts||""}|${ev&&ev.tag||""}|${ev&&ev.msg||""}`;
  if(seenEventKeys.has(key))return;
  seenEventKeys.add(key);
  if(seenEventKeys.size>1200){
    const first=seenEventKeys.values().next().value;
    if(first!==undefined)seenEventKeys.delete(first);
  }
  pushEvent(ev,allowNotify);
}

function connect(){
  let sseLive=false;
  let pollTimer=null;
  let es=null;
  let initialLoaded=false;

  async function pollThoughts(){
    if(document.visibilityState==="hidden"&&initialLoaded)return;
    try{
      const r=await fetch("/api/thoughts?tail=150",{cache:"no-store"});
      if(r.status===401){location.reload();return;}
      if(!r.ok)throw new Error(`HTTP ${r.status}`);
      const d=await r.json();
      const name=(d.source||"waiting").split(/[\\/]/).pop();
      srcLine.textContent=`${name} · v${d.version||"?"}`;
      const allowNotify=initialLoaded;
      (d.thoughts||[]).forEach(ev=>pushUniqueEvent(ev,allowNotify));
      if(!state.connectedAt)state.connectedAt=Date.now();
      initialLoaded=true;
      ledEl.classList.add("on");
      connBadge.classList.remove("off");
      connBadge.textContent="Live";
    }catch(_){
      if(!sseLive){
        ledEl.classList.remove("on");
        connBadge.classList.add("off");
        connBadge.textContent="Reconnecting";
      }
    }
  }

  function startPollFallback(){
    if(pollTimer)return;
    if(es){try{es.close();}catch(_){} es=null;}
    pollThoughts();
    pollTimer=setInterval(pollThoughts,2500);
  }

  pollThoughts();

  if(typeof EventSource!=="undefined"){
    es=new EventSource("/events?tail=150");
    const sseWatchdog=setTimeout(()=>{if(!sseLive)startPollFallback();},3000);
    es.addEventListener("open",()=>{
      if(!state.connectedAt)state.connectedAt=Date.now();
      ledEl.classList.add("on");
      connBadge.classList.remove("off");
      connBadge.textContent="Live";
    });
    es.addEventListener("source",e=>{
      sseLive=true;
      clearTimeout(sseWatchdog);
      if(pollTimer){clearInterval(pollTimer);pollTimer=null;}
      try{
        const d=JSON.parse(e.data);
        const name=(d.path||"waiting").split(/[\\/]/).pop();
        srcLine.textContent=`${name} · v${d.version||"?"}`;
      }catch(_){}
    });
    es.addEventListener("thought",e=>{
      sseLive=true;
      clearTimeout(sseWatchdog);
      try{pushUniqueEvent(JSON.parse(e.data),true);}catch(_){}
    });
    es.addEventListener("error",()=>{
      if(!sseLive){
        clearTimeout(sseWatchdog);
        startPollFallback();
      }else{
        ledEl.classList.remove("on");
        connBadge.classList.add("off");
        connBadge.textContent="Reconnecting";
      }
    });
  }else{
    startPollFallback();
  }

  document.addEventListener("visibilitychange",()=>{
    if(document.visibilityState==="visible"&&!sseLive)pollThoughts();
  });
}

const TEACH_HINTS={
  note:"Note for the tuning agent…",
  bad:"What went wrong this round?",
  avoid:"Item to never buy (e.g. Treasure Chest)",
  prefer:"Item to buy more (e.g. Banana)",
  rule:"Game fact (e.g. Leather Boots give no stamina)"
};
const teachEl=document.getElementById("teach");
const teachBtn=document.getElementById("teach-btn");
const teachText=document.getElementById("teach-text");
const teachSend=document.getElementById("teach-send");
const teachStatus=document.getElementById("teach-status");
const teachTargetEl=document.getElementById("teach-target");
const teachTargetTxt=document.getElementById("teach-target-txt");
const teachTargetClr=document.getElementById("teach-target-clr");
const filterInput=document.getElementById("q");

function syncKeyboardLayout(){
  const vv=window.visualViewport;
  const active=document.activeElement;
  const inTeach=active===teachText;
  const inInput=inTeach||active===filterInput;
  const shrunk=vv?(vv.height<window.innerHeight*0.80):false;
  const kbd=shrunk||(inInput&&window.innerWidth<=760);
  if(vv){
    document.documentElement.style.setProperty("--app-h",`${Math.round(vv.height)}px`);
  }
  document.body.classList.toggle("kbd-open",kbd);
  document.body.classList.toggle("kbd-teach",kbd&&inTeach);
}
if(window.visualViewport){
  window.visualViewport.addEventListener("resize",syncKeyboardLayout);
  window.visualViewport.addEventListener("scroll",syncKeyboardLayout);
}
[teachText,filterInput].forEach(inp=>{
  inp.addEventListener("focus",()=>setTimeout(syncKeyboardLayout,60));
  inp.addEventListener("blur",()=>setTimeout(syncKeyboardLayout,120));
});

function extractTargetItem(ev){
  const meta=ev.meta||{};
  const cand=meta.name||meta.item||meta.item_id||"";
  if(cand&&!/^slot#\\d+$/i.test(String(cand).trim())){
    return String(cand).replace(/_/g," ").trim();
  }
  const msg=String(ev.msg||"");
  const patterns=[
    /(?:Candidate|Pass)\\s+[+-]?\\d+(?:\\.\\d+)?\\s*·\\s*([^(:]+?)\\s*\\(/i,
    /(?:Bought|Secured)\\s+([^(:]+?)\\s*\\(/i,
    /Banished\\s+[A-Z]+\\s+([^(:]+?)\\s*\\(/i,
    /pocket for\\s+([^(:]+?)(?:\\s*\\(|$)/i,
    /^([^(:]+?)\\s+bounced into Storage/i
  ];
  for(const rx of patterns){
    const m=msg.match(rx);
    if(m&&m[1])return m[1].trim();
  }
  return "";
}
function syncTeachTargetUi(){
  if(!selectedTarget){
    teachTargetEl.classList.remove("show");
    teachTargetTxt.textContent="";
    if(autoFilledVal&&teachText.value===autoFilledVal)teachText.value="";
    autoFilledVal="";
    teachText.placeholder=TEACH_HINTS[teachKind]||"";
    return;
  }
  const t=selectedTarget;
  const label=t.item||`${t.tag}: ${t.shortMsg}`;
  teachTargetTxt.textContent=`Target: ${t.ctx?`${t.ctx} · `:""}${label}`;
  teachTargetEl.classList.add("show");
  const isDir=teachKind==="avoid"||teachKind==="prefer";
  if(isDir&&t.item){
    if(!teachText.value.trim()||teachText.value===autoFilledVal){
      teachText.value=t.item;
      autoFilledVal=t.item;
    }
  }else if(autoFilledVal&&teachText.value===autoFilledVal){
    teachText.value="";
    autoFilledVal="";
  }
  if(teachKind==="bad"){
    teachText.placeholder=`Why bad (${label})? Or click Send directly`;
  }else if(isDir){
    teachText.placeholder=t.item?`Item: ${t.item}`:(TEACH_HINTS[teachKind]||"");
  }else{
    teachText.placeholder=`${teachKind==="rule"?"Rule":"Note"} on ${label}${t.ctx?` (${t.ctx})`:""}…`;
  }
}
function clearFeedTarget(){
  selectedTarget=null;
  document.querySelectorAll(".row.selected").forEach(r=>r.classList.remove("selected"));
  syncTeachTargetUi();
}
function selectFeedTarget(ev,rowEl){
  if(selectedTarget&&selectedTarget.ev===ev){
    clearFeedTarget();
    return;
  }
  document.querySelectorAll(".row.selected").forEach(r=>r.classList.remove("selected"));
  rowEl.classList.add("selected");
  const ctx=(ev.match_idx>0&&ev.round_num>0)?`M${ev.match_idx}R${ev.round_num}`:(ev.match_idx>0?`M${ev.match_idx}`:"");
  const tag=String(ev.tag||"THINK").toUpperCase();
  const msg=String(ev.msg||"");
  selectedTarget={
    ev:ev,
    item:extractTargetItem(ev),
    ctx:ctx,
    tag:tag,
    shortMsg:msg.slice(0,56),
    lastEvent:`${tag}: ${msg.slice(0,200)}`
  };
  if(!teachEl.classList.contains("show")){
    teachEl.classList.add("show");
    teachBtn.classList.add("on");
    document.body.classList.add("teach-open");
    refreshSteering();
  }
  syncTeachTargetUi();
  rowEl.scrollIntoView({block:"nearest"});
}
teachTargetClr.addEventListener("click",clearFeedTarget);

function renderSteering(d){
  const av=(d.directives&&d.directives.avoid)||[];
  const pr=(d.directives&&d.directives.prefer)||[];
  const parts=[];
  if(av.length)parts.push(`Avoid: ${av.join(", ")}`);
  if(pr.length)parts.push(`Prefer: ${pr.join(", ")}`);
  teachStatus.textContent=parts.length?`Steering · ${parts.join(" · ")}`:"Steering: none";
}
async function refreshSteering(){
  try{const r=await fetch("/api/feedback?tail=0",{cache:"no-store"});if(r.ok)renderSteering(await r.json());}catch(_){}
}
teachBtn.addEventListener("click",()=>{
  const show=!teachEl.classList.contains("show");
  teachEl.classList.toggle("show",show);
  teachBtn.classList.toggle("on",show);
  document.body.classList.toggle("teach-open",show);
  if(show){refreshSteering();}
  else{teachText.blur();}
});
document.querySelectorAll(".kinds .btn").forEach(btn=>{
  btn.addEventListener("click",()=>{
    document.querySelectorAll(".kinds .btn").forEach(b=>b.classList.remove("active"));
    btn.classList.add("active");
    teachKind=btn.dataset.kind;
    syncTeachTargetUi();
  });
});
async function sendTeach(){
  let text=teachText.value.trim();
  const isDir=teachKind==="avoid"||teachKind==="prefer";
  if(!text&&selectedTarget){
    if(isDir&&selectedTarget.item)text=selectedTarget.item;
    else if(teachKind==="bad")text=`Bad move: ${selectedTarget.item||selectedTarget.shortMsg}`;
  }
  if(!text)return;
  const payload={kind:teachKind,text:text};
  if(selectedTarget){
    if(selectedTarget.item&&!isDir)payload.item=selectedTarget.item;
    payload.target={
      match_idx:selectedTarget.ev.match_idx||null,
      round_num:selectedTarget.ev.round_num||null,
      version:selectedTarget.ev.version||null,
      last_event:selectedTarget.lastEvent
    };
  }
  teachSend.disabled=true;
  try{
    const r=await fetch("/api/feedback",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(payload)});
    const d=await r.json();
    if(!r.ok)throw new Error(d.error||`HTTP ${r.status}`);
    const rec=d.record||{};
    const ctx=(rec.match_idx&&rec.round_num)?` @M${rec.match_idx}R${rec.round_num}`:"";
    const itemTag=rec.item&&!isDir?` [${rec.item}]`:"";
    pushEvent({tag:"YOU",level:"sig",time:(rec.time||"").slice(11),match_idx:rec.match_idx||0,round_num:rec.round_num||0,msg:`${teachKind.toUpperCase()}${ctx}${itemTag}: ${text}`});
    teachText.value="";
    autoFilledVal="";
    clearFeedTarget();
    renderSteering(d);
  }catch(err){
    teachStatus.textContent=`Send failed: ${err.message||err}`;
  }finally{teachSend.disabled=false;}
}
teachSend.addEventListener("click",sendTeach);
teachText.addEventListener("keydown",e=>{if(e.key==="Enter"){e.preventDefault();sendTeach();}});

const viewBtn=document.getElementById("view-btn");
const screenPane=document.getElementById("screen-pane");
const screenStage=document.getElementById("screen-stage");
const screenImg=document.getElementById("screen-img");
const screenPlaceholder=document.getElementById("screen-placeholder");
const screenStatus=document.getElementById("screen-status");
const screenRateBtn=document.getElementById("screen-rate");
const screenBigBtn=document.getElementById("screen-big");
const screenNowBtn=document.getElementById("screen-now");
const SCREEN_RATES=["30fps",2,3,5,0];
let viewOn=false;
let viewBig=false;
let viewRate="30fps";
let screenTimer=null;
let streamStatusTimer=null;
let screenFetching=false;
let screenObjUrl=null;
let streamActive=false;

function isStreamMode(){return viewRate==="30fps";}
function syncViewUi(){
  viewBtn.classList.toggle("on",viewOn);
  screenPane.classList.toggle("show",viewOn);
  document.body.classList.toggle("view-open",viewOn);
  document.body.classList.toggle("view-big",viewOn&&viewBig);
  screenBigBtn.classList.toggle("active",viewBig);
  screenBigBtn.textContent=viewBig?"Split":"Expand";
  screenRateBtn.textContent=isStreamMode()?"30FPS":(viewRate>0?`${viewRate}s`:"Manual");
}
function stopScreenPoll(){
  if(screenTimer){clearTimeout(screenTimer);screenTimer=null;}
}
function stopStreamStatus(){
  if(streamStatusTimer){clearInterval(streamStatusTimer);streamStatusTimer=null;}
}
const BLANK_IMG="data:image/gif;base64,R0lGODlhAQABAIAAAAAAAP///ywAAAAAAQABAAACAUwAOw==";
function stopLiveStream(){
  stopStreamStatus();
  if(streamActive){
    streamActive=false;
    screenImg.classList.add("hidden");
    screenImg.src=BLANK_IMG;
  }
}
async function pollStreamStatus(){
  if(!viewOn||!isStreamMode()||document.visibilityState==="hidden")return;
  try{
    const r=await fetch("/api/stream/status",{cache:"no-store"});
    if(!r.ok)return;
    const d=await r.json();
    const src=typeof d.source_fps==="number"?d.source_fps.toFixed(1):"?";
    const tgt=d.target_fps||30;
    const dev=d.device||"emulator";
    const bk=d.backend==="screenrecord+ffmpeg"?"H264":"Fallback";
    screenStatus.textContent=`${dev} · ${tgt}FPS (${bk}, src ${src}fps)`;
  }catch(_){}
}
function startLiveStream(){
  stopScreenPoll();
  stopStreamStatus();
  if(!viewOn||document.visibilityState==="hidden")return;
  if(screenObjUrl){URL.revokeObjectURL(screenObjUrl);screenObjUrl=null;}
  streamActive=true;
  screenImg.classList.add("hidden");
  screenPlaceholder.textContent="Connecting 30FPS stream…";
  screenPlaceholder.classList.remove("hidden");
  screenStatus.textContent="Streaming · 30FPS…";
  screenImg.onload=()=>{
    if(!streamActive)return;
    screenImg.classList.remove("hidden");
    screenPlaceholder.classList.add("hidden");
  };
  screenImg.onerror=()=>{
    if(!streamActive)return;
    screenStatus.textContent="Stream reconnecting…";
    setTimeout(()=>{if(viewOn&&isStreamMode()&&document.visibilityState!=="hidden")startLiveStream();},2000);
  };
  screenImg.src=`/api/stream.mjpeg?fps=30&t=${Date.now()}`;
  pollStreamStatus();
  streamStatusTimer=setInterval(pollStreamStatus,2000);
}
function scheduleNextFrame(){
  stopScreenPoll();
  if(!viewOn||isStreamMode()||viewRate<=0||document.visibilityState==="hidden")return;
  screenTimer=setTimeout(()=>fetchScreenFrame(false),viewRate*1000);
}
async function fetchScreenFrame(force){
  if(!viewOn||screenFetching)return;
  if(isStreamMode()){startLiveStream();return;}
  if(!force&&document.visibilityState==="hidden")return;
  screenFetching=true;
  if(force)screenNowBtn.disabled=true;
  try{
    const url=`/api/screen.jpg?t=${Date.now()}${force?"&force=1":""}`;
    const r=await fetch(url,{cache:"no-store"});
    if(!r.ok){
      let detail=`HTTP ${r.status}`;
      try{const j=await r.json();if(j.detail)detail=j.detail;}catch(_){}
      screenStatus.textContent=`Offline · ${detail}`;
      if(!screenObjUrl){
        screenPlaceholder.textContent=`Screen unavailable (${detail})`;
        screenPlaceholder.classList.remove("hidden");
      }
      return;
    }
    const blob=await r.blob();
    const nextUrl=URL.createObjectURL(blob);
    screenImg.onload=null;
    screenImg.onerror=null;
    screenImg.src=nextUrl;
    screenImg.classList.remove("hidden");
    if(screenObjUrl)URL.revokeObjectURL(screenObjUrl);
    screenObjUrl=nextUrl;
    screenPlaceholder.classList.add("hidden");
    const capAt=r.headers.get("X-Captured-At")||new Date().toTimeString().slice(0,8);
    const capMs=r.headers.get("X-Capture-Ms");
    const dev=r.headers.get("X-Device")||"emulator";
    screenStatus.textContent=`${dev} · ${capAt}${capMs?` (${capMs}ms)`:""}`;
  }catch(err){
    screenStatus.textContent=`Error · ${err.message||"network"}`;
  }finally{
    screenFetching=false;
    screenNowBtn.disabled=false;
    scheduleNextFrame();
  }
}
try{
  const savedRaw=localStorage.getItem("bbb_view_rate")??localStorage.getItem("bbb_gb_view_rate");
  if(savedRaw==="30fps")viewRate="30fps";
  else if(savedRaw!==null){
    const n=parseInt(savedRaw,10);
    if(SCREEN_RATES.includes(n))viewRate=n;
  }
  const savedBig=localStorage.getItem("bbb_view_big")??localStorage.getItem("bbb_gb_view_big");
  const savedView=localStorage.getItem("bbb_view")??localStorage.getItem("bbb_gb_view");
  viewBig=savedBig==="1";
  viewOn=savedView==="1";
}catch(_){}
syncViewUi();
if(viewOn&&document.visibilityState!=="hidden"){
  if(isStreamMode())startLiveStream();
  else fetchScreenFrame(false);
}

viewBtn.addEventListener("click",()=>{
  viewOn=!viewOn;
  try{localStorage.setItem("bbb_view",viewOn?"1":"0");}catch(_){}
  syncViewUi();
  if(viewOn){
    if(isStreamMode()){
      startLiveStream();
    }else{
      if(!screenObjUrl){
        screenPlaceholder.textContent="Loading emulator frame…";
        screenPlaceholder.classList.remove("hidden");
      }
      fetchScreenFrame(true);
    }
  }else{
    stopScreenPoll();
    stopLiveStream();
    screenStatus.textContent="Screen off";
  }
});
screenRateBtn.addEventListener("click",()=>{
  const idx=SCREEN_RATES.indexOf(viewRate);
  viewRate=SCREEN_RATES[(idx+1)%SCREEN_RATES.length];
  try{localStorage.setItem("bbb_view_rate",String(viewRate));}catch(_){}
  syncViewUi();
  if(isStreamMode()){
    startLiveStream();
  }else{
    stopLiveStream();
    fetchScreenFrame(true);
  }
});
function toggleViewBig(){
  viewBig=!viewBig;
  try{localStorage.setItem("bbb_view_big",viewBig?"1":"0");}catch(_){}
  syncViewUi();
}
screenBigBtn.addEventListener("click",toggleViewBig);
screenStage.addEventListener("click",toggleViewBig);
screenNowBtn.addEventListener("click",()=>{
  if(isStreamMode())startLiveStream();
  else fetchScreenFrame(true);
});
document.addEventListener("visibilitychange",()=>{
  if(!viewOn)return;
  if(document.visibilityState==="hidden"){
    stopScreenPoll();
    stopLiveStream();
    screenStatus.textContent="Paused (tab hidden)";
  }else if(isStreamMode()){
    startLiveStream();
  }else{
    fetchScreenFrame(false);
  }
});

connect();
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
    """On-demand shared H.264 -> MJPEG video streamer (`adb screenrecord` + `ffmpeg`).

    Starts capturing only while >= 1 client is connected to `/api/stream.mjpeg` and
    terminates subprocesses after `idle_shutdown_s` with 0 viewers so idle guest CPU
    stays at 0%. Falls back seamlessly to `_EmulatorScreenCache` when `adb`/`ffmpeg`
    is unavailable or a test `screen_provider` is configured.
    """

    def __init__(
        self,
        *,
        device_serial: str,
        screen_cache: _EmulatorScreenCache,
        use_screenrecord: bool = True,
        size: str = "360x800",
        bit_rate: int = 1_500_000,
        jpeg_qscale: int = 7,
        target_fps: int = 30,
        idle_shutdown_s: float = 4.0,
    ) -> None:
        self._device_serial = _validate_device_serial(device_serial)
        self._screen_cache = screen_cache
        self._size = size
        self._bit_rate = bit_rate
        self._jpeg_qscale = jpeg_qscale
        self._target_fps = max(30, int(target_fps))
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
        self._frame_times: deque[float] = deque(maxlen=120)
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
        """Send SIGINT to any lingering guest screenrecord process so SwiftShader CPU returns to 0%."""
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
                span = max(0.25, now - recent[0])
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
                    # Brief fallback frame so clients never hang on a blank screen during restart.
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
        creationflags = int(getattr(subprocess, "CREATE_NO_WINDOW", 0))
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
            "30",
            "-probesize",
            "32768",
            "-analyzeduration",
            "0",
            "-f",
            "h264",
            "-i",
            "pipe:0",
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
                self._procs = [sr, ff]
                self._backend = "screenrecord+ffmpeg"

            # Watchdog thread terminates subprocesses cleanly if all viewers disconnect.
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
                while True:
                    s_idx = buf.find(b"\xff\xd8")
                    if s_idx == -1:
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
                    jpg = bytes(buf[s_idx : e_idx + 2])
                    del buf[: e_idx + 2]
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
    feedback_path: Path = DEFAULT_FEEDBACK_PATH,
    device_serial: str | None = None,
    screen_cache_ttl_s: float = 2.0,
    screen_max_width: int = 540,
    screen_jpeg_quality: int = 72,
    screen_provider: Callable[[], bytes | None] | None = None,
    stream_fps: int = 30,
    auth_token: str | None = None,
    max_stream_clients: int = MAX_STREAM_CLIENTS,
) -> ThreadingHTTPServer:
    """Create a stdlib ThreadingHTTPServer serving the live thought feed and device viewer PWA."""
    if device_serial is None:
        from backpack_brawl_bot.automation.device_target import resolve_device_serial

        resolved_serial = resolve_device_serial()
    else:
        resolved_serial = device_serial
    clean_serial = _validate_device_serial(resolved_serial)
    expected_token = (auth_token or "").strip() or None
    stream_client_limit = max(1, int(max_stream_clients))
    feedback_rate_lock = threading.Lock()
    feedback_rate_hits: dict[str, deque[float]] = {}
    stream_clients_lock = threading.Lock()
    active_stream_clients = 0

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
        target_fps=max(30, int(stream_fps)),
    )

    class LiveFeedHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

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

        def _is_authorized(self, qs: dict[str, list[str]]) -> bool:
            """Check optional bearer/header/query auth token when configured."""
            if expected_token is None:
                return True
            hdr = (self.headers.get("Authorization") or "").strip()
            candidate = ""
            if hdr.lower().startswith("bearer "):
                candidate = hdr[7:].strip()
            if not candidate:
                candidate = (self.headers.get("X-BBB-Token") or "").strip()
            if not candidate:
                candidate = ((qs.get("token") or [""])[0]).strip()
            return bool(candidate) and hmac.compare_digest(candidate, expected_token)

        def _check_feedback_rate_limit(self) -> bool:
            """Enforce per-client sliding-window rate cap on POST /api/feedback."""
            client_ip = str(self.client_address[0] if self.client_address else "unknown")
            now = time.monotonic()
            with feedback_rate_lock:
                hits = feedback_rate_hits.setdefault(client_ip, deque())
                while hits and (now - hits[0]) > _FEEDBACK_RATE_WINDOW_S:
                    hits.popleft()
                if len(hits) >= _FEEDBACK_RATE_MAX_PER_WINDOW:
                    return False
                hits.append(now)
                return True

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

        def _feedback_payload(self, *, tail: int) -> dict[str, Any]:
            entries = read_feedback(feedback_path)
            directives = build_item_directives(entries)
            return {
                "version": __version__,
                "count": len(entries),
                "entries": entries[-tail:] if tail else [],
                "directives": {
                    "avoid": sorted(directives.avoid),
                    "prefer": sorted(directives.prefer),
                },
            }

        def _live_context(self) -> dict[str, Any]:
            """Tag feedback with the bot's current match/round and latest thought."""
            feed_path = resolve_live_feed_path(runs_dir, explicit_file)
            if feed_path is None or not feed_path.exists():
                return {}
            items, _ = read_tail_thoughts(feed_path, limit=1)
            if not items:
                return {}
            last = items[-1]
            return {
                "match_idx": last.get("match_idx") or None,
                "round_num": last.get("round_num") or None,
                "version": last.get("version"),
                "last_event": f"{last.get('tag', '')}: {str(last.get('msg', ''))[:200]}",
            }

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            route = parsed.path.rstrip("/") or "/"
            qs = parse_qs(parsed.query)
            if route != "/api/feedback":
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "not_found"})
                return
            if not self._is_authorized(qs):
                self._send_json(HTTPStatus.UNAUTHORIZED, {"error": "unauthorized"})
                return
            origin = (self.headers.get("Origin") or "").strip()
            req_host = (self.headers.get("Host") or "").strip()
            if origin and req_host:
                origin_host = urlparse(origin).netloc
                if origin_host and origin_host != req_host:
                    self._send_json(HTTPStatus.FORBIDDEN, {"error": "cross_origin_forbidden"})
                    return
            if not self._check_feedback_rate_limit():
                self._send_json(HTTPStatus.TOO_MANY_REQUESTS, {"error": "rate_limited"})
                return
            try:
                length = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                length = 0
            if length <= 0 or length > MAX_FEEDBACK_BODY_BYTES:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "body must be 1-4096 bytes of JSON"})
                return
            try:
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                if not isinstance(body, dict):
                    raise TypeError("JSON body must be an object")
                ctx = self._live_context()
                target = body.get("target")
                if isinstance(target, dict):
                    for k in ("match_idx", "round_num", "version", "last_event"):
                        if target.get(k) not in (None, ""):
                            ctx[k] = target[k]
                rec = record_feedback(
                    str(body.get("kind") or "note"),
                    str(body.get("text") or ""),
                    item=(str(body["item"]) if body.get("item") else None),
                    context=ctx,
                    path=feedback_path,
                )
            except (UnicodeDecodeError, json.JSONDecodeError, ValueError, TypeError) as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return
            payload = self._feedback_payload(tail=0)
            payload["record"] = rec
            self._send_json(HTTPStatus.OK, payload)

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            route = parsed.path.rstrip("/") or "/"
            qs = parse_qs(parsed.query)

            if route in ("/", "/live"):
                self._send_bytes(
                    HTTPStatus.OK,
                    "text/html; charset=utf-8",
                    LIVE_FEED_HTML.encode(),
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
                if not self._is_authorized(qs):
                    self._send_json(HTTPStatus.UNAUTHORIZED, {"error": "unauthorized"})
                    return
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
                self._send_bytes(
                    HTTPStatus.OK,
                    "application/json; charset=utf-8",
                    json.dumps(payload, ensure_ascii=False).encode(),
                )
                return

            if route == "/api/screen.jpg":
                if not self._is_authorized(qs):
                    self._send_json(HTTPStatus.UNAUTHORIZED, {"error": "unauthorized"})
                    return
                force = (qs.get("force") or ["0"])[0] == "1"
                jpg, hdrs, err = screen_cache.get_jpeg(force=force)
                if jpg is None:
                    self._send_json(
                        HTTPStatus.SERVICE_UNAVAILABLE,
                        {"error": "screen_unavailable", "device": clean_serial, "detail": err},
                    )
                    return
                self._send_bytes(
                    HTTPStatus.OK,
                    "image/jpeg",
                    jpg,
                    cache_control="no-store",
                    extra_headers=hdrs,
                )
                return

            if route == "/api/stream/status":
                if not self._is_authorized(qs):
                    self._send_json(HTTPStatus.UNAUTHORIZED, {"error": "unauthorized"})
                    return
                self._send_json(HTTPStatus.OK, video_stream.status())
                return

            if route == "/api/stream.mjpeg":
                nonlocal active_stream_clients
                if not self._is_authorized(qs):
                    self._send_json(HTTPStatus.UNAUTHORIZED, {"error": "unauthorized"})
                    return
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
                    eff_fps = max(30, min(60, req_fps))
                    frame_period = 1.0 / eff_fps
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                    self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
                    self.send_header("Pragma", "no-cache")
                    self.send_header("X-Content-Type-Options", "nosniff")
                    self.send_header("X-Accel-Buffering", "no")
                    self.send_header("X-Stream-Fps", str(eff_fps))
                    self.send_header("Connection", "close")
                    self.close_connection = True
                    self.end_headers()

                    video_stream.acquire()
                    try:
                        # Wait briefly for the first H.264->JPEG frame, falling back to cached frame immediately if slow.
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
                        while True:
                            # Wait for a newly decoded frame instead of spamming identical JPEGs 30x/s;
                            # emit a 1 Hz keepalive frame only if the source is temporarily static.
                            jpg, seq = video_stream.get_frame_if_newer(last_sent_seq, wait_s=0.25)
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

            if route == "/api/feedback":
                if not self._is_authorized(qs):
                    self._send_json(HTTPStatus.UNAUTHORIZED, {"error": "unauthorized"})
                    return
                try:
                    tail = max(0, min(200, int((qs.get("tail") or ["30"])[0])))
                except ValueError:
                    tail = 30
                self._send_json(HTTPStatus.OK, self._feedback_payload(tail=tail))
                return

            if route == "/events":
                if not self._is_authorized(qs):
                    self._send_json(HTTPStatus.UNAUTHORIZED, {"error": "unauthorized"})
                    return
                try:
                    tail = max(0, min(800, int((qs.get("tail") or ["150"])[0])))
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

                while True:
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
                            with active_path.open("r", encoding="utf-8", errors="replace") as fh:
                                fh.seek(offset)
                                for raw in fh:
                                    ev = parse_feed_line(raw)
                                    if ev is not None and not self._write_sse("thought", ev):
                                        return
                                offset = fh.tell()

                    now = time.monotonic()
                    if now - last_ping >= 10.0:
                        last_ping = now
                        if not self._write_chunk(b": keepalive\n\n"):
                            return
                    time.sleep(poll_interval_s)

            self._send_bytes(
                HTTPStatus.NOT_FOUND,
                "application/json; charset=utf-8",
                b'{"error":"not_found"}',
            )

    class _LiveFeedServer(ThreadingHTTPServer):
        daemon_threads = True

        def server_close(self) -> None:
            video_stream.stop()
            super().server_close()

    return _LiveFeedServer((host, port), LiveFeedHandler)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run the BBB live thought feed server.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--device", default=None, help="ADB serial. Default: BBB_DEVICE env, then config/device.yaml, then emulator-5554.")
    parser.add_argument(
        "--token",
        default=os.environ.get("BBB_LIVE_TOKEN", ""),
        help="Optional bearer/query token required for API and stream endpoints.",
    )
    args = parser.parse_args()
    srv = create_live_feed_server(
        host=args.host,
        port=args.port,
        device_serial=resolve_device_serial(args.device),
        auth_token=(args.token.strip() or None),
    )
    lan = get_lan_ip()
    print(f"LOCAL: http://127.0.0.1:{args.port}/live", flush=True)
    if args.host == "0.0.0.0" and lan:
        print(f"LAN:   http://{lan}:{args.port}/live", flush=True)
    srv.serve_forever()
