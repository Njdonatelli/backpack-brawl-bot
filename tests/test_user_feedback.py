"""Tests for the Game Boy TEACH feedback channel and settled end-of-fight board capture."""

from __future__ import annotations

import json
import threading
import urllib.request
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np

from backpack_brawl_bot.automation.user_feedback import (
    AVOID_SCORE,
    PREFER_BONUS,
    DirectiveCache,
    build_item_directives,
    read_feedback,
    record_feedback,
    summarize_feedback_for_report,
)


def test_record_and_fold_directives(tmp_path: Path) -> None:
    fb = tmp_path / "user_feedback.jsonl"
    record_feedback("avoid", "Treasure Chest", path=fb, context={"match_idx": 2, "round_num": 16})
    record_feedback("prefer", "Banana", path=fb)
    record_feedback("note", "Stop buying a 3rd shield", path=fb)
    record_feedback("avoid", "Bite Trap", path=fb)
    record_feedback("clear", "bite trap", path=fb)

    entries = read_feedback(fb)
    assert len(entries) == 5
    assert entries[0]["match_idx"] == 2 and entries[0]["round_num"] == 16

    d = build_item_directives(entries)
    assert d.avoid == frozenset({"treasure chest"})
    assert d.prefer == frozenset({"banana"})
    assert d.delta_for("Treasure Chest")[0] == AVOID_SCORE
    assert d.delta_for("Banana")[0] == PREFER_BONUS
    assert d.delta_for("Bite Trap") == (0.0, None)

    cache = DirectiveCache(fb)
    assert "treasure chest" in cache.get().avoid


def test_record_feedback_rejects_bad_input(tmp_path: Path) -> None:
    fb = tmp_path / "user_feedback.jsonl"
    for kind, text in (("shout", "x"), ("avoid", "ab"), ("note", "   ")):
        try:
            record_feedback(kind, text, path=fb)
        except ValueError:
            continue
        raise AssertionError(f"{kind!r}/{text!r} should be rejected")
    assert not fb.exists()


def test_summary_lines_include_context(tmp_path: Path) -> None:
    fb = tmp_path / "user_feedback.jsonl"
    record_feedback("bad", "Bought Treasure Chest at R16", path=fb, context={"match_idx": 1, "round_num": 16})
    lines = summarize_feedback_for_report(fb)
    assert len(lines) == 1 and "M1R16 BAD" in lines[0]


def test_live_feed_post_feedback_roundtrip(tmp_path: Path) -> None:
    from backpack_brawl_bot.api.live_feed import create_live_feed_server

    runs = tmp_path / "runs"
    runs.mkdir()
    (runs / "live_thoughts.jsonl").write_text(
        json.dumps({"seq": 1, "tag": "BUY", "msg": "Bought Banana", "match_idx": 3, "round_num": 7, "version": "0.9.x"})
        + "\n",
        encoding="utf-8",
    )
    fb = runs / "user_feedback.jsonl"
    srv = create_live_feed_server(host="127.0.0.1", port=0, runs_dir=runs, feedback_path=fb)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/feedback",
            data=json.dumps({"kind": "avoid", "text": "Treasure Chest"}).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            body = json.loads(resp.read())
        assert body["record"]["match_idx"] == 3 and body["record"]["round_num"] == 7
        assert body["directives"]["avoid"] == ["treasure chest"]

        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/feedback?tail=5", timeout=5) as resp:
            got = json.loads(resp.read())
        assert got["count"] == 1 and got["entries"][0]["kind"] == "avoid"

        with urllib.request.urlopen(f"http://127.0.0.1:{port}/live", timeout=5) as resp:
            html = resp.read().decode()
        assert 'id="teach-btn"' in html and "/api/feedback" in html
        assert 'id="teach-target"' in html and "selectFeedTarget" in html
        assert 'id="bell-btn"' in html and "interactive-widget=resizes-content" in html
        assert "fonts.googleapis.com" not in html.split("</head>")[0]

        # Selecting an older feed row overrides live context with that row's round/event/item.
        req2 = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/feedback",
            data=json.dumps({
                "kind": "bad",
                "text": "Should buy this instead of skipping",
                "item": "Wooden Buckler",
                "target": {
                    "match_idx": 1,
                    "round_num": 11,
                    "last_event": "OFFER: Candidate +43.3 · Wooden Buckler (2g)",
                },
            }).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req2, timeout=5) as resp:
            b2 = json.loads(resp.read())
        r2 = b2["record"]
        assert r2["match_idx"] == 1 and r2["round_num"] == 11
        assert r2["item"] == "Wooden Buckler"
        assert "Wooden Buckler" in r2["last_event"]
    finally:
        srv.shutdown()
        srv.server_close()


def test_read_tail_thoughts_seeks_large_file(tmp_path: Path) -> None:
    from backpack_brawl_bot.automation.thought_feed import read_tail_thoughts

    p = tmp_path / "big_thoughts.jsonl"
    # >128 KB so binary EOF windowing triggers and expands accurately when filtered.
    lines = [
        json.dumps({"seq": i, "tag": "BUY" if i % 50 == 0 else "SKIP", "msg": f"row {i} " + ("x" * 160)})
        for i in range(1000)
    ]
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")

    tail, offset = read_tail_thoughts(p, limit=15)
    assert offset == p.stat().st_size
    assert [e["seq"] for e in tail] == list(range(985, 1000))

    filtered, offset_f = read_tail_thoughts(p, limit=10, allowed_tags={"BUY"})
    assert offset_f == p.stat().st_size
    assert [e["seq"] for e in filtered] == [i for i in range(500, 1000, 50)]


def test_push_event_result_emits_thought_and_sms(tmp_path: Path, monkeypatch: object) -> None:
    import subprocess
    from types import SimpleNamespace

    from backpack_brawl_bot.automation.notifications import push_event_result
    from backpack_brawl_bot.automation.thought_feed import read_tail_thoughts

    calls: list[list[str]] = []

    def fake_run(cmd: list[str], **_kw: object) -> SimpleNamespace:
        calls.append(cmd)
        return SimpleNamespace(returncode=0, stdout='{"id":"1"}', stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)  # type: ignore[attr-defined]
    tp = tmp_path / "live_thoughts.jsonl"
    res = push_event_result(
        "Merge Madness Done",
        "2 run(s) | Best 42,100 | Rewards claimed: 5",
        tag="MINIGAME",
        sms_to="6199079955@tmomail.net",
        thoughts_path=tp,
    )
    assert res["sms_ok"] is True
    assert len(calls) == 1 and "6199079955@tmomail.net" in calls[0]
    evts, _ = read_tail_thoughts(tp, limit=5)
    assert len(evts) == 1
    assert evts[0]["tag"] == "MINIGAME"
    assert evts[0]["meta"]["notify"] is True


def test_capture_settled_end_board_peeks_and_restores(tmp_path: Path) -> None:
    from backpack_brawl_bot.vision.battle_log import capture_settled_end_board
    from backpack_brawl_bot.vision.calibration import CalibrationConfig
    from backpack_brawl_bot.vision.ocr import OcrBox

    banner = [OcrBox(text="Victory!", score=0.9, x=10, y=10, w=80, h=20)]
    clean: list[OcrBox] = []
    ctrl = MagicMock()
    ctrl.screencap.return_value = np.zeros((1600, 720, 3), dtype=np.uint8)
    rec = MagicMock()
    # settled overlay -> eye hides banner -> eye restores banner
    rec.ocr_fn.detect_boxes.side_effect = [banner, clean, banner]
    cal = MagicMock(spec=CalibrationConfig)
    cal.scale_to.return_value = MagicMock(buttons={}, resolution=MagicMock(width=720, height=1600))

    frame, gestures, saved = capture_settled_end_board(
        ctrl, rec, cal, save_dir=tmp_path, prefix="ronan_m1_r3", settle_s=0.0
    )
    assert gestures == 2
    assert [Path(p).name for p in saved] == ["ronan_m1_r3_end_overlay.jpg", "ronan_m1_r3_end_board.jpg"]
    assert all(Path(p).exists() for p in saved)
    assert frame is not None
