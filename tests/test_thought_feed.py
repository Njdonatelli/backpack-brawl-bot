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
        # 1. HTML page with neutral UX-first layout & PWA install hooks
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/live", timeout=3) as resp:
            html = resp.read().decode("utf-8")
            assert resp.status == 200
            assert "--bg:#0F1115" in html
            assert "--lcd-0" not in html
            assert "/manifest.webmanifest" in html
            assert "beforeinstallprompt" in html
            assert "EventSource" in html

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
        stream_fps=30,
    )
    port = int(server.server_address[1])
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/live", timeout=3) as resp:
            html = resp.read().decode("utf-8")
            assert "/api/stream.mjpeg" in html
            assert "workspace" in html
            assert "30FPS" in html

        req = urllib.request.Request(f"http://127.0.0.1:{port}/api/stream.mjpeg?fps=30")
        with urllib.request.urlopen(req, timeout=4) as resp:
            assert resp.status == 200
            assert "multipart/x-mixed-replace" in resp.headers.get("Content-Type", "")
            assert int(resp.headers.get("X-Stream-Fps", "0")) >= 30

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
                assert st["target_fps"] >= 30
                assert st["clients"] >= 1
    finally:
        server.shutdown()
        server.server_close()


def test_every_thought_tags_preserved_and_routed_in_ui(tmp_path: Path) -> None:
    from backpack_brawl_bot.api.live_feed import LIVE_FEED_HTML
    from backpack_brawl_bot.automation.thought_feed import VALID_TAGS

    feed_path = tmp_path / "live_thoughts.jsonl"
    feed = ThoughtFeed(path=feed_path, hero="ronan", bot_version="0.9.45")
    expected_tags = ("INSPECT", "ACTION", "PLACE", "VISION", "CPSAT", "CRAFT", "ALERT")
    for tag in expected_tags:
        assert tag in VALID_TAGS
        rec = feed.emit(tag, f"Sample {tag} thought")
        assert rec is not None
        assert rec["tag"] == tag
        assert f'"{tag}"' in LIVE_FEED_HTML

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


