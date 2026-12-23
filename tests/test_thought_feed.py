"""Unit tests for the live ThoughtFeed emitter, terminal formatter, and Web SSE feed."""

from __future__ import annotations

import json
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any

from typer.testing import CliRunner

from backpack_brawl_bot.api.live_feed import create_live_feed_server
from backpack_brawl_bot.automation.thought_feed import (
    ThoughtFeed,
    format_thought_line,
    read_tail_thoughts,
    resolve_live_feed_path,
    run_record_to_thought,
)
from backpack_brawl_bot.cli import app


def test_thought_feed_emit_tail_filter_and_format(tmp_path: Path) -> None:
    feed_path = tmp_path / "live_thoughts.jsonl"
    feed = ThoughtFeed(path=feed_path, hero="ronan", bot_version="0.9.5")
    feed.set_context(match_idx=2, round_num=7)
    feed.emit("THINK", "Entered Shop · 18g · 32 cells unlocked")
    feed.emit("OFFER", "Candidate +35.3 · Spiked Shield (7g)", meta={"cost": 7, "score": 35.3})
    feed.emit("BUY", "Bought Spiked Shield (7g, score +35.3)", meta={"cost": 7})

    all_events, offset = read_tail_thoughts(feed_path, limit=10)
    assert len(all_events) == 3
    assert offset > 0
    assert all_events[2]["tag"] == "BUY"
    assert all_events[2]["match_idx"] == 2
    assert all_events[2]["round_num"] == 7

    only_buys, _ = read_tail_thoughts(feed_path, limit=10, allowed_tags={"BUY"})
    assert len(only_buys) == 1
    plain = format_thought_line(only_buys[0], ansi=False)
    assert "[BUY     ]" in plain
    assert "M2R7" in plain
    assert "Spiked Shield" in plain


def test_run_record_adapter_and_live_path_fallback(tmp_path: Path) -> None:
    run_log = tmp_path / "run_20261202_100000.jsonl"
    records = [
        {"event": "live_start", "bot_version": "0.9.4", "hero": "ronan", "device": "emulator-5554"},
        {
            "turn": 4,
            "screen": "SHOP",
            "round_num": 4,
            "gold": 11,
            "buys": 2,
            "sells": 0,
            "rerolls": 1,
            "weapons_tracked": 2,
            "occupied_cells": 18,
            "unlocked_cells": 24,
            "storage_blobs": 0,
            "bought_names": ["Spiked Shield", "Banana"],
        },
        {
            "event": "battle_log_assessment",
            "match_idx": 1,
            "round_num": 4,
            "outcome": "WIN",
            "summary_line": "WIN 28.0s | DPS 24.5 vs 15.1 | Focus: dominant_win",
            "player": {"dps": 24.5, "armor": 140, "blocked": 95, "out_of_stamina": 0},
            "opponent": {"dps": 15.1},
            "primary_bottleneck": "dominant_win",
        },
    ]
    run_log.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")

    resolved = resolve_live_feed_path(tmp_path)
    assert resolved == run_log

    thoughts, _ = read_tail_thoughts(run_log, limit=10)
    assert [t["tag"] for t in thoughts] == ["SESSION", "BUY", "STATS"]
    assert "Spiked Shield, Banana" in thoughts[1]["msg"]
    assert thoughts[2]["level"] == "ok"
    assert run_record_to_thought({"screen": "UNKNOWN", "action": "unmatched_ocr"}) is None


def test_web_sse_server_serves_html_json_and_live_events(tmp_path: Path) -> None:
    feed_path = tmp_path / "live_thoughts.jsonl"
    feed = ThoughtFeed(path=feed_path, hero="ronan", bot_version="0.9.5")
    feed.set_context(match_idx=1, round_num=3)
    feed.emit("BUY", "Bought Fanged Axe (4g)")

    server = create_live_feed_server(
        host="127.0.0.1",
        port=0,
        runs_dir=tmp_path,
        poll_interval_s=0.05,
    )
    port = int(server.server_address[1])
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        # 1. Video-only HTML page & route switcher (no rate/manual/refresh/token/teach controls)
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/live", timeout=3) as resp:
            html = resp.read().decode("utf-8")
            assert resp.status == 200
            assert "--bg:#090B0F" in html
            assert "--lcd-0" not in html
            assert "/manifest.webmanifest" in html
            assert "/api/stream.mjpeg" in html
            assert "route-local" in html
            assert "route-remote" in html
            assert "beforeinstallprompt" in html
            assert "EventSource" not in html
            assert "teach" not in html.lower()
            for removed in ("screen-rate", "screen-now", "auth-bar", "30FPS", "Manual", "Refresh"):
                assert removed not in html, f"Unexpected removed UI control: {removed}"
            assert "Content-Security-Policy" in resp.headers

        # 1b. PWA manifest, service worker, and 192/512 PNG icons
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/manifest.webmanifest", timeout=3) as resp:
            manifest = json.loads(resp.read().decode("utf-8"))
            assert resp.status == 200
            assert manifest["display"] == "standalone"
            assert manifest["start_url"] == "/live"
            assert len(manifest["icons"]) == 2

        with urllib.request.urlopen(f"http://127.0.0.1:{port}/sw.js", timeout=3) as resp:
            sw = resp.read().decode("utf-8")
            assert resp.status == 200
            assert 'url.pathname.startsWith("/events")' in sw

        for icon_size in (192, 512):
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/icon-{icon_size}.png", timeout=3) as resp:
                png = resp.read()
                assert resp.status == 200
                assert png.startswith(b"\x89PNG\r\n\x1a\n")
                assert len(png) > 200

        # 2. JSON snapshot endpoint
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/thoughts?tail=10", timeout=3) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            assert data["count"] == 1
            assert data["thoughts"][0]["tag"] == "BUY"

        # 3. Live SSE stream receives backfill + newly emitted thought
        req = urllib.request.Request(f"http://127.0.0.1:{port}/events?tail=10")
        with urllib.request.urlopen(req, timeout=4) as resp:
            seen_lines: list[str] = []

            def _emit_later() -> None:
                time.sleep(0.15)
                feed.emit("BANISH", "Banished EPIC Frost Emblem (-2g)")

            threading.Thread(target=_emit_later, daemon=True).start()
            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline:
                raw = resp.readline().decode("utf-8")
                if raw:
                    seen_lines.append(raw)
                joined = "".join(seen_lines)
                if "Fanged Axe" in joined and "Frost Emblem" in joined:
                    break
            joined = "".join(seen_lines)
            assert "event: source" in joined
            assert "Fanged Axe" in joined
            assert "Frost Emblem" in joined
    finally:
        server.shutdown()
        server.server_close()


def test_cli_watch_once_prints_filtered_snapshot(tmp_path: Path) -> None:
    feed_path = tmp_path / "live_thoughts.jsonl"
    feed = ThoughtFeed(path=feed_path, hero="ronan", bot_version="0.9.5")
    feed.emit("SKIP", "Pass -20.0 · Rock")
    feed.emit("BUY", "Bought Heater Shield (10g)")

    runner = CliRunner()
    res = runner.invoke(
        app,
        ["watch", "--once", "--no-color", "--runs-dir", str(tmp_path), "--tags", "BUY"],
    )
    assert res.exit_code == 0
    assert "Heater Shield" in res.stdout
    assert "Rock" not in res.stdout


def test_mjpeg_stream_delivers_30fps_frames_and_status(tmp_path: Path) -> None:
    fake_jpg = b"\xff\xd8\xff\xe0" + (b"\x00" * 64) + b"\xff\xd9"
    server = create_live_feed_server(
        host="127.0.0.1",
        port=0,
        runs_dir=tmp_path,
        poll_interval_s=0.05,
        screen_provider=lambda: fake_jpg,
    )
    port = int(server.server_address[1])
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/live", timeout=3) as resp:
            html = resp.read().decode("utf-8")
            assert "/api/stream.mjpeg" in html
            assert "route-local" in html
            assert "route-remote" in html
            for removed in ("screen-rate", "screen-now", "auth-bar", "30FPS", "Manual", "Refresh"):
                assert removed not in html

        req = urllib.request.Request(f"http://127.0.0.1:{port}/api/stream.mjpeg")
        with urllib.request.urlopen(req, timeout=4) as resp:
            assert resp.status == 200
            assert "multipart/x-mixed-replace" in resp.headers.get("Content-Type", "")
            assert int(resp.headers.get("X-Stream-Fps", "0")) == 60

            # Read at least 5 complete MJPEG frames and verify stream status reports active client.
            buf = bytearray()
            deadline = time.monotonic() + 2.0
            while buf.count(b"\xff\xd9") < 5 and time.monotonic() < deadline:
                chunk = resp.read(256)
                if not chunk:
                    break
                buf.extend(chunk)
            assert buf.count(b"\xff\xd8") >= 5
            assert buf.count(b"\xff\xd9") >= 5

            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/stream/status", timeout=3) as st_resp:
                st = json.loads(st_resp.read().decode("utf-8"))
                assert st["target_fps"] == 60
                assert st["clients"] >= 1
    finally:
        server.shutdown()
        server.server_close()


def test_every_thought_tags_preserved_and_routed_in_ui(tmp_path: Path) -> None:
    from backpack_brawl_bot.automation.thought_feed import VALID_TAGS

    feed_path = tmp_path / "live_thoughts.jsonl"
    feed = ThoughtFeed(path=feed_path, hero="ronan", bot_version="0.9.45")
    expected_tags = ("INSPECT", "ACTION", "PLACE", "VISION", "CPSAT", "CRAFT", "ALERT")
    for tag in expected_tags:
        assert tag in VALID_TAGS
        rec = feed.emit(tag, f"Sample {tag} thought")
        assert rec is not None
        assert rec["tag"] == tag

    events, _ = read_tail_thoughts(feed_path, limit=20)
    assert [e["tag"] for e in events] == list(expected_tags)


def test_tooltip_inspection_emits_click_and_observation_thoughts(tmp_path: Path) -> None:
    from types import SimpleNamespace

    import numpy as np

    from backpack_brawl_bot.vision.tooltip import inspect_shop_offer_tooltip

    frame = np.zeros((2400, 1080, 3), dtype=np.uint8)
    clicks: list[tuple[int, int]] = []
    emitted: list[tuple[str, str]] = []

    class _FakeCtrl:
        def click(self, x: int, y: int) -> bool:
            clicks.append((x, y))
            return True

        def screencap(self) -> np.ndarray:
            return frame

    class _FakeOcr:
        def detect_boxes(self, _img: np.ndarray) -> list[Any]:
            return [
                SimpleNamespace(text="Spiked Shield", cx=400, cy=300),
                SimpleNamespace(text="Rare Armor", cx=400, cy=350),
                SimpleNamespace(text="Craft Recipe", cx=400, cy=400),
            ]

    rec = SimpleNamespace(ocr_fn=_FakeOcr())
    cache: dict[str, Any] = {}

    def _on_event(tag: str, msg: str, **_kw: Any) -> None:
        emitted.append((tag, msg))

    # First call: live tap + OCR observation
    tip1 = inspect_shop_offer_tooltip(
        _FakeCtrl(),
        rec,
        frame,
        (360, 560),
        cache,
        slot_index=2,
        cost=7,
        on_event=_on_event,
    )
    assert tip1 is not None and tip1.name == "Spiked Shield"
    assert len(clicks) == 2  # tap offer + dismiss
    assert any(t == "INSPECT" and "Clicking slot #2 (7g)" in m for t, m in emitted)
    assert any(t == "INSPECT" and "Observed slot #2 (7g) (OCR) -> Spiked Shield" in m for t, m in emitted)

    # Second call: cache hit still emits observation thought
    emitted.clear()
    tip2 = inspect_shop_offer_tooltip(
        _FakeCtrl(),
        rec,
        frame,
        (360, 560),
        cache,
        slot_index=2,
        cost=7,
        on_event=_on_event,
    )
    assert tip2 is not None and tip2.name == "Spiked Shield"
    assert any(t == "INSPECT" and "Observed slot #2 (7g) (cached) -> Spiked Shield" in m for t, m in emitted)


def test_stream_size_matches_device_aspect_ratio_without_black_bars(
    monkeypatch: Any,
) -> None:
    from backpack_brawl_bot.api import live_feed

    assert live_feed._parse_wm_size(b"Physical size: 1752x2800\n") == (1752, 2800)
    assert (
        live_feed._parse_wm_size(b"Physical size: 1752x2800\nOverride size: 720x1600\n")
        == (720, 1600)
    )
    assert live_feed._parse_wm_size(b"error: device offline") is None

    # Tab S8+ 1752x2800 (10:16 portrait) -> 480x768 (exact 16px alignment, <0.2% aspect error).
    assert live_feed._compute_stream_size(1752, 2800) == "480x768"
    # 9:20 emulator -> 368x816 (16px aligned, <0.3% aspect error).
    assert live_feed._compute_stream_size(1080, 2400) == "368x816"
    # 9:16 portrait -> 432x768 (exact match).
    assert live_feed._compute_stream_size(1080, 1920) == "432x768"
    # Landscape tablet -> 768x480.
    assert live_feed._compute_stream_size(2800, 1752) == "768x480"

    monkeypatch.setattr(
        live_feed,
        "_adb_socket_exec",
        lambda _serial, _svc, **_kw: (b"Physical size: 1752x2800\n", ""),
    )
    assert live_feed._resolve_device_stream_size("R52T40JLJJL") == "480x768"

    monkeypatch.setattr(
        live_feed,
        "_adb_socket_exec",
        lambda _serial, _svc, **_kw: (None, "offline"),
    )
    assert live_feed._resolve_device_stream_size("R52T40JLJJL") == live_feed.DEFAULT_STREAM_SIZE

    assert "object-fit:contain" in live_feed.LIVE_FEED_HTML


def test_extract_jpegs_preserves_split_soi_across_chunks() -> None:
    from backpack_brawl_bot.api.live_feed import _extract_jpegs

    buf = bytearray(b"junk\xff")
    assert _extract_jpegs(buf) == []
    assert buf == bytearray(b"\xff")
    buf.extend(b"\xd8\x01\x02\xff\xd9tail")
    assert _extract_jpegs(buf) == [b"\xff\xd8\x01\x02\xff\xd9"]


def test_screen_cache_force_bypasses_shared_frame(tmp_path: Path) -> None:
    from backpack_brawl_bot.api.live_feed import _EmulatorScreenCache

    shared = tmp_path / "live_screen.jpg"
    shared.write_bytes(b"\xff\xd8" + b"\x11" * 200 + b"\xff\xd9")
    fresh = b"\xff\xd8" + b"\x22" * 200 + b"\xff\xd9"
    calls = 0

    def _cap() -> bytes:
        nonlocal calls
        calls += 1
        return fresh

    cache = _EmulatorScreenCache(
        device_serial="emulator-5554",
        provider=None,
        shared_frame_path=shared,
        shared_frame_max_age_s=60.0,
    )
    # Normal read uses fresh shared frame without calling capture.
    data, hdrs, err = cache.get_jpeg(force=False)
    assert err == "" and hdrs["X-Cache"] == "BOT-FRAME" and data == shared.read_bytes()

    # Force bypasses shared frame and invokes capture directly.
    import backpack_brawl_bot.api.live_feed as lf

    orig = lf.capture_emulator_jpeg
    lf.capture_emulator_jpeg = lambda *_a, **_kw: (_cap(), "")
    try:
        data_f, hdrs_f, err_f = cache.get_jpeg(force=True)
        assert err_f == "" and hdrs_f["X-Cache"] == "MISS" and data_f == fresh and calls == 1
    finally:
        lf.capture_emulator_jpeg = orig


def test_sse_binary_tail_preserves_split_line_write(tmp_path: Path) -> None:
    feed_path = tmp_path / "live_thoughts.jsonl"
    first = json.dumps({"seq": 1, "tag": "SESSION", "msg": "start"}) + "\n"
    second = json.dumps({"seq": 2, "tag": "BUY", "msg": "split-line-ok"}) + "\n"
    feed_path.write_bytes(first.encode("utf-8"))

    server = create_live_feed_server(
        host="127.0.0.1",
        port=0,
        runs_dir=tmp_path,
        poll_interval_s=0.05,
    )
    port = int(server.server_address[1])
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/events?tail=5", timeout=5) as resp:
            def _write_split() -> None:
                time.sleep(0.1)
                mid = len(second) // 2
                with feed_path.open("ab") as fh:
                    fh.write(second[:mid].encode("utf-8"))
                time.sleep(0.15)
                with feed_path.open("ab") as fh:
                    fh.write(second[mid:].encode("utf-8"))

            threading.Thread(target=_write_split, daemon=True).start()
            seen = ""
            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline and "split-line-ok" not in seen:
                seen += resp.readline().decode("utf-8", errors="replace")
            assert "split-line-ok" in seen
    finally:
        server.shutdown()
        server.server_close()



