"""Zero-dependency stdlib ThreadingHTTPServer + SSE live thought feed for PC and mobile."""

from __future__ import annotations

import json
import socket
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from backpack_brawl_bot import __version__
from backpack_brawl_bot.automation.thought_feed import (
    parse_feed_line,
    read_tail_thoughts,
    resolve_live_feed_path,
)

LIVE_FEED_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover">
<title>Backpack Brawl Bot · Live Thought Feed</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Archivo:wdth,wght@100..125,400..700&family=IBM+Plex+Mono:wght@400;500&display=swap">
<style>
:root{
  --ink-50:#FAF9F7;--ink-100:#F2F0EC;--ink-200:#E4E1DB;--ink-300:#CFCBC2;--ink-400:#A8A399;
  --ink-500:#7D7871;--ink-600:#5C5852;--ink-700:#423F3A;--ink-750:#37342F;--ink-800:#2B2926;
  --ink-850:#1E1D1B;--ink-900:#1A1917;--ink-925:#141312;--ink-950:#0E0D0C;--ink-975:#10100F;
  --sig-50:#FFF4EC;--sig-100:#FFE3D0;--sig-200:#FFC5A1;--sig-300:#FF9F6B;--sig-400:#F97A38;
  --sig-500:#E85D10;--sig-600:#C44A08;--sig-700:#9A3B08;--sig-800:#712D08;--sig-900:#4A1E06;
  --dt-bg:#141312;--dt-bg-sunk:#10100F;--dt-surface:#1E1D1B;
  --dt-text:#FAF9F7;--dt-text-muted:#A8A399;--dt-text-faint:#7D7871;--dt-text-on-signal:#0E0D0C;
  --dt-border:#2B2926;--dt-border-strong:#7D7871;--dt-border-strong-raised:#A8A399;
  --dt-signal:#F97A38;--dt-signal-hover:#FF9F6B;--dt-signal-tint:#2A150A;--dt-signal-text:#FF9F6B;--dt-focus:#F97A38;
  --dt-success:#4FBF85;--dt-success-tint:#0E2419;--dt-warning:#E8B93A;--dt-warning-tint:#2A2008;
  --dt-danger:#F2726A;--dt-danger-tint:#2B100D;--dt-info:#6BA9EE;--dt-info-tint:#0E1A28;
  --dt-elev-0-bg:#141312;--dt-elev-0-line:#2B2926;--dt-elev-0-shadow:none;
  --dt-elev-1-bg:#1E1D1B;--dt-elev-1-line:#423F3A;--dt-elev-1-shadow:0 1px 2px rgba(0,0,0,.5);
  --dt-elev-2-bg:#2B2926;--dt-elev-2-line:#423F3A;--dt-elev-2-shadow:0 2px 4px rgba(0,0,0,.5),0 4px 12px rgba(0,0,0,.45);
  --sans:"Archivo","Helvetica Neue",Arial,sans-serif;
  --mono:"IBM Plex Mono",ui-monospace,"SF Mono",Menlo,monospace;
  --dt-radius-xs:2px;--dt-radius-sm:4px;--dt-radius-md:6px;
  --dt-ease:cubic-bezier(.2,0,0,1);--dt-fast:120ms;
  color-scheme:dark;
}
:root[data-theme="light"]{
  --dt-bg:#FAF9F7;--dt-bg-sunk:#F2F0EC;--dt-surface:#FFFFFF;
  --dt-text:#1A1917;--dt-text-muted:#5C5852;--dt-text-faint:#7D7871;--dt-text-on-signal:#0E0D0C;
  --dt-border:#E4E1DB;--dt-border-strong:#7D7871;--dt-border-strong-raised:#7D7871;
  --dt-signal:#E85D10;--dt-signal-hover:#C44A08;--dt-signal-tint:#FFF4EC;--dt-signal-text:#9A3B08;--dt-focus:#E85D10;
  --dt-success:#1F7A4D;--dt-success-tint:#E8F5EE;--dt-warning:#8A6100;--dt-warning-tint:#FFF6DD;
  --dt-danger:#B42318;--dt-danger-tint:#FDECEA;--dt-info:#1E5FA8;--dt-info-tint:#E9F1FB;
  --dt-elev-0-bg:#FAF9F7;--dt-elev-0-line:#E4E1DB;--dt-elev-0-shadow:none;
  --dt-elev-1-bg:#FFFFFF;--dt-elev-1-line:#E4E1DB;--dt-elev-1-shadow:0 1px 2px rgba(14,13,12,.06);
  --dt-elev-2-bg:#FFFFFF;--dt-elev-2-line:#E4E1DB;--dt-elev-2-shadow:0 2px 4px rgba(14,13,12,.06);
  color-scheme:light;
}
*{box-sizing:border-box}
::selection{background:var(--dt-signal-tint);color:var(--dt-text)}
body{margin:0;background:var(--dt-bg);color:var(--dt-text);font:400 14px/1.5 var(--sans);-webkit-font-smoothing:antialiased}
code,.mono{font-family:var(--mono);font-variant-numeric:tabular-nums}
:focus-visible{outline:2px solid var(--dt-focus);outline-offset:2px}
.shell{max-width:960px;margin:0 auto;padding:16px 16px 40px}
.topbar{display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:12px;padding-bottom:12px;border-bottom:1px solid var(--dt-border)}
h1{margin:0;font:600 24px/1.2 var(--sans);letter-spacing:-.011em}
h1 .dot{color:var(--dt-signal)}
.sub{font:400 12px/1.4 var(--mono);color:var(--dt-text-muted);margin-top:4px;word-break:break-all}
.status-row{display:flex;align-items:center;gap:8px}
.live-pill{display:inline-flex;align-items:center;gap:6px;font:500 11px/1.2 var(--mono);letter-spacing:.08em;text-transform:uppercase;padding:4px 8px;border-radius:var(--dt-radius-xs);border:1px solid var(--dt-border);background:var(--dt-elev-1-bg);color:var(--dt-success)}
.live-pill.off{color:var(--dt-warning)}
.live-dot{width:7px;height:7px;border-radius:50%;background:currentColor}
.metrics{display:grid;grid-template-columns:repeat(auto-fit,minmax(130px,1fr));gap:8px;margin-top:12px}
.metric{background:var(--dt-elev-1-bg);border:1px solid var(--dt-elev-1-line);border-radius:var(--dt-radius-md);padding:10px 12px;box-shadow:var(--dt-elev-1-shadow)}
.metric .k{font:500 12px/1.3 var(--mono);color:var(--dt-text-muted)}
.metric .v{font:600 20px/1.2 var(--mono);font-variant-numeric:tabular-nums;margin-top:2px}
.controls{display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin-top:12px}
.filters{display:flex;flex-wrap:wrap;gap:6px}
.btn{font:500 13px/1.4 var(--sans);min-height:36px;border-radius:var(--dt-radius-sm);padding:6px 12px;border:1px solid var(--dt-border-strong);background:transparent;color:var(--dt-text);cursor:pointer;transition:background var(--dt-fast) var(--dt-ease)}
.btn:hover{background:var(--dt-bg-sunk)}
.btn.active{background:var(--dt-elev-2-bg);border-color:var(--dt-text)}
.btn-primary{background:var(--dt-signal);border-color:transparent;color:var(--dt-text-on-signal)}
.btn-primary:hover{background:var(--dt-signal-hover)}
.search{flex:1 1 180px;min-height:36px;padding:6px 10px;border-radius:var(--dt-radius-sm);border:1px solid var(--dt-border-strong);background:var(--dt-surface);color:var(--dt-text);font:400 13px/1.4 var(--sans)}
.search::placeholder{color:var(--dt-text-faint)}
.feed{margin-top:12px;background:var(--dt-bg-sunk);border:1px solid var(--dt-elev-1-line);border-radius:var(--dt-radius-md);padding:8px;display:flex;flex-direction:column;gap:6px;min-height:55vh;max-height:72vh;overflow-y:auto}
.row{display:grid;grid-template-columns:auto auto 1fr;gap:8px;align-items:baseline;padding:8px 10px;border-radius:var(--dt-radius-sm);border:1px solid var(--dt-border);background:var(--dt-elev-1-bg)}
.ts{font:400 12px/1.4 var(--mono);color:var(--dt-text-muted);white-space:nowrap}
.badge{font:500 11px/1.2 var(--mono);letter-spacing:.08em;text-transform:uppercase;padding:3px 7px;border-radius:var(--dt-radius-xs);white-space:nowrap}
.b-ok{background:var(--dt-success-tint);color:var(--dt-success)}
.b-warn{background:var(--dt-warning-tint);color:var(--dt-warning)}
.b-bad{background:var(--dt-danger-tint);color:var(--dt-danger)}
.b-info{background:var(--dt-info-tint);color:var(--dt-info)}
.b-sig{background:var(--dt-signal-tint);color:var(--dt-signal-text)}
.b-muted{background:var(--dt-bg-sunk);color:var(--dt-text-muted);border:1px solid var(--dt-border)}
.msg{font:400 13px/1.45 var(--sans);color:var(--dt-text);word-break:break-word}
.ctx{font:500 12px/1.4 var(--mono);color:var(--dt-text-muted);margin-right:6px}
.empty{padding:24px;text-align:center;color:var(--dt-text-muted);font:400 13px/1.5 var(--mono)}
@media (max-width:520px){
  .shell{padding:12px 12px 32px}
  .row{grid-template-columns:auto 1fr;gap:6px}
  .msg{grid-column:1 / -1}
}
</style>
</head>
<body>
<div class="shell">
  <div class="topbar">
    <div>
      <h1>Live Thought Feed<span class="dot">.</span></h1>
      <div class="sub" id="source-line">Connecting to stream...</div>
    </div>
    <div class="status-row">
      <span class="live-pill off" id="conn-pill"><span class="live-dot"></span><span id="conn-txt">CONNECTING</span></span>
      <button class="btn" id="theme-btn" type="button">Light</button>
    </div>
  </div>

  <div class="metrics">
    <div class="metric"><div class="k">Match / Round</div><div class="v" id="m-round">--</div></div>
    <div class="metric"><div class="k">Gold</div><div class="v" id="m-gold">--</div></div>
    <div class="metric"><div class="k">Board / Storage</div><div class="v" id="m-board">--</div></div>
    <div class="metric"><div class="k">Battle W-L</div><div class="v" id="m-record">0-0</div></div>
  </div>

  <div class="controls">
    <div class="filters" role="group" aria-label="Filter thoughts">
      <button class="btn active" data-group="ALL" type="button">All</button>
      <button class="btn" data-group="SHOP" type="button">Shop</button>
      <button class="btn" data-group="BOARD" type="button">Board</button>
      <button class="btn" data-group="COMBAT" type="button">Combat</button>
      <button class="btn" data-group="ALERTS" type="button">Alerts</button>
    </div>
    <input class="search" id="q" type="search" placeholder="Filter item, score, reason...">
    <button class="btn btn-primary" id="pause-btn" type="button">Pause Scroll</button>
    <button class="btn" id="clear-btn" type="button">Clear</button>
  </div>

  <div class="feed" id="feed" aria-live="polite">
    <div class="empty" id="empty-msg">Waiting for live bot thoughts...</div>
  </div>
</div>
<script>
const GROUPS={
  ALL:null,
  SHOP:new Set(["THINK","OFFER","BUY","SKIP","BANISH","LOCK","REROLL"]),
  BOARD:new Set(["SELL","REPACK","RESCUE"]),
  COMBAT:new Set(["BATTLE","STATS","SCREEN"]),
  ALERTS:new Set(["SESSION","WATCHDOG","REASSESS","BANISH"])
};
const state={group:"ALL",query:"",paused:false,rows:[],wins:0,losses:0,maxRows:400};
const feedEl=document.getElementById("feed");
const emptyEl=document.getElementById("empty-msg");
const pillEl=document.getElementById("conn-pill");
const connTxt=document.getElementById("conn-txt");
const srcLine=document.getElementById("source-line");
const pauseBtn=document.getElementById("pause-btn");
const themeBtn=document.getElementById("theme-btn");

function esc(s){return String(s??"").replace(/[&<>"']/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));}
function matchesFilter(ev){
  const grp=GROUPS[state.group];
  if(grp&&!grp.has((ev.tag||"").toUpperCase()))return false;
  if(state.query){
    const hay=`${ev.tag||""} ${ev.msg||""}`.toLowerCase();
    if(!hay.includes(state.query))return false;
  }
  return true;
}
function updateKpis(ev){
  if(ev.match_idx||ev.round_num){
    const m=ev.match_idx?`M${ev.match_idx}`:"";
    const r=ev.round_num?`R${ev.round_num}`:"";
    if(m||r)document.getElementById("m-round").textContent=`${m} ${r}`.trim();
  }
  const meta=ev.meta||{};
  if(meta.gold!==undefined&&meta.gold!==null)document.getElementById("m-gold").textContent=`${meta.gold}g`;
  if(meta.gold_after!==undefined)document.getElementById("m-gold").textContent=`${meta.gold_after}g`;
  if(meta.occupied_cells!==undefined&&meta.unlocked_cells!==undefined){
    const sb=meta.storage_blobs!==undefined?` · S${meta.storage_blobs}`:"";
    document.getElementById("m-board").textContent=`${meta.occupied_cells}/${meta.unlocked_cells}${sb}`;
  }
  if(ev.tag==="STATS"&&meta.outcome){
    if(meta.outcome==="WIN")state.wins+=1;
    else if(meta.outcome==="LOSS")state.losses+=1;
    document.getElementById("m-record").textContent=`${state.wins}-${state.losses}`;
  }
}
function makeRow(ev){
  const lvl=["ok","warn","bad","info","sig","muted"].includes(ev.level)?ev.level:"info";
  const ctx=(ev.match_idx>0&&ev.round_num>0)?`M${ev.match_idx}R${ev.round_num}`:(ev.match_idx>0?`M${ev.match_idx}`:"");
  const div=document.createElement("div");
  div.className="row";
  div.innerHTML=`<span class="ts">${esc(ev.time||"--:--:--")}</span>`+
    `<span class="badge b-${lvl}">${esc(ev.tag||"THINK")}</span>`+
    `<div class="msg">${ctx?`<span class="ctx">${esc(ctx)}</span>`:""}${esc(ev.msg||"")}</div>`;
  return div;
}
function renderAll(){
  feedEl.innerHTML="";
  const vis=state.rows.filter(matchesFilter);
  if(!vis.length){
    const e=document.createElement("div");e.className="empty";e.textContent="No matching thought events yet.";
    feedEl.appendChild(e);return;
  }
  const frag=document.createDocumentFragment();
  for(const ev of vis)frag.appendChild(makeRow(ev));
  feedEl.appendChild(frag);
  if(!state.paused)feedEl.scrollTop=feedEl.scrollHeight;
}
function pushEvent(ev){
  state.rows.push(ev);
  if(state.rows.length>state.maxRows)state.rows.shift();
  updateKpis(ev);
  if(!matchesFilter(ev))return;
  if(emptyEl&&emptyEl.parentNode)emptyEl.remove();
  if(feedEl.firstElementChild&&feedEl.firstElementChild.classList.contains("empty"))feedEl.innerHTML="";
  feedEl.appendChild(makeRow(ev));
  while(feedEl.children.length>state.maxRows)feedEl.removeChild(feedEl.firstElementChild);
  if(!state.paused)feedEl.scrollTop=feedEl.scrollHeight;
}

document.querySelectorAll(".filters .btn").forEach(btn=>{
  btn.addEventListener("click",()=>{
    document.querySelectorAll(".filters .btn").forEach(b=>b.classList.remove("active"));
    btn.classList.add("active");
    state.group=btn.dataset.group;
    renderAll();
  });
});
document.getElementById("q").addEventListener("input",e=>{state.query=e.target.value.trim().toLowerCase();renderAll();});
pauseBtn.addEventListener("click",()=>{
  state.paused=!state.paused;
  pauseBtn.textContent=state.paused?"Resume Scroll":"Pause Scroll";
  if(!state.paused)feedEl.scrollTop=feedEl.scrollHeight;
});
document.getElementById("clear-btn").addEventListener("click",()=>{state.rows=[];renderAll();});
themeBtn.addEventListener("click",()=>{
  const isLight=document.documentElement.getAttribute("data-theme")==="light";
  if(isLight){document.documentElement.removeAttribute("data-theme");themeBtn.textContent="Light";}
  else{document.documentElement.setAttribute("data-theme","light");themeBtn.textContent="Dark";}
});

function connect(){
  const es=new EventSource("/events?tail=80");
  es.addEventListener("open",()=>{pillEl.classList.remove("off");connTxt.textContent="LIVE";});
  es.addEventListener("source",e=>{
    try{const d=JSON.parse(e.data);srcLine.textContent=`Source: ${d.path||"waiting"} · bot v${d.version||"?"}`;}catch(_){}
  });
  es.addEventListener("thought",e=>{
    try{pushEvent(JSON.parse(e.data));}catch(_){}
  });
  es.addEventListener("error",()=>{pillEl.classList.add("off");connTxt.textContent="RECONNECTING";});
}
connect();
</script>
</body>
</html>
"""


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
) -> ThreadingHTTPServer:
    """Create a stdlib ThreadingHTTPServer serving the SSE live thought feed."""

    class LiveFeedHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            del format, args

        def _send_bytes(self, status: int, content_type: str, body: bytes) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _write_sse(self, event_name: str, payload: dict[str, Any]) -> bool:
            chunk = f"event: {event_name}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n".encode()
            try:
                self.wfile.write(chunk)
                self.wfile.flush()
                return True
            except (BrokenPipeError, ConnectionResetError, OSError):
                return False

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            route = parsed.path.rstrip("/") or "/"
            qs = parse_qs(parsed.query)

            if route in ("/", "/live"):
                self._send_bytes(
                    HTTPStatus.OK,
                    "text/html; charset=utf-8",
                    LIVE_FEED_HTML.encode("utf-8"),
                )
                return

            if route == "/api/thoughts":
                try:
                    tail = max(1, min(500, int((qs.get("tail") or ["80"])[0])))
                except ValueError:
                    tail = 80
                feed_path = resolve_live_feed_path(runs_dir, explicit_file)
                items: list[dict[str, Any]] = []
                if feed_path is not None and feed_path.exists():
                    items, _ = read_tail_thoughts(feed_path, limit=tail)
                payload = {
                    "version": __version__,
                    "source": str(feed_path) if feed_path is not None else None,
                    "count": len(items),
                    "thoughts": items,
                }
                self._send_bytes(
                    HTTPStatus.OK,
                    "application/json; charset=utf-8",
                    json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                )
                return

            if route == "/events":
                try:
                    tail = max(0, min(500, int((qs.get("tail") or ["80"])[0])))
                except ValueError:
                    tail = 80
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "keep-alive")
                self.send_header("X-Accel-Buffering", "no")
                self.end_headers()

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
                            {"path": str(active_path) if active_path else "waiting", "version": __version__},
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
                        try:
                            self.wfile.write(b": keepalive\n\n")
                            self.wfile.flush()
                        except (BrokenPipeError, ConnectionResetError, OSError):
                            return
                    time.sleep(poll_interval_s)

            self._send_bytes(
                HTTPStatus.NOT_FOUND,
                "application/json; charset=utf-8",
                b'{"error":"not_found"}',
            )

    return ThreadingHTTPServer((host, port), LiveFeedHandler)
