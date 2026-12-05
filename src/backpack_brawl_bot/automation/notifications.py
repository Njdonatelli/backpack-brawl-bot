"""Unified push notifications for Backpack Brawl minigame & event results.

Delivers results to the Live Thought Feed (`runs/live_thoughts.jsonl`, `meta.notify = True`) ->
triggers instant Browser/PWA notifications + toast/chime in the Game Boy app over SSE.

Gmail / `@tmomail.net` email-to-SMS delivery is permanently disabled (2026-12-03) because T-Mobile's
gateway throttles Gmail (`452 AUP#MXRT`) and floods the mailbox with bounce notifications.
"""

from __future__ import annotations

import os
import re
import subprocess
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from backpack_brawl_bot.automation.thought_feed import DEFAULT_THOUGHTS_PATH, ThoughtFeed

DEFAULT_PUSH_SMS = ""
_DISABLE_TOKENS = frozenset({"", "0", "false", "no", "none", "off"})
_SMS_COOLDOWN_UNTIL: float = 0.0
_GMAIL_SMS_DISABLED = True


def resolve_notify_sms(explicit: str | None = None) -> str | None:
    """Resolve SMS gateway destination (permanently disabled to prevent Gmail/@tmomail bounces)."""
    if _GMAIL_SMS_DISABLED:
        return None
    if explicit is None and "PYTEST_CURRENT_TEST" in os.environ:
        return None
    raw = explicit if explicit is not None else os.environ.get("BBB_NOTIFY_SMS", DEFAULT_PUSH_SMS)
    val = str(raw or "").strip()
    if val.lower() in _DISABLE_TOKENS:
        return None
    return val


def _sanitize_cli_text(text: str, *, max_len: int = 240) -> str:
    clean = (
        text.replace("\r", " ")
        .replace("\n", " ; ")
        .replace("|", ";")
        .replace("&", "and")
        .replace(">", "gt")
        .replace("<", "lt")
    )
    return " ".join(clean.split())[:max_len]


def _save_mms_preview(frame: np.ndarray, out_path: Path, max_bytes: int = 140_000) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    h, w = frame.shape[:2]
    scale = min(1.0, 540.0 / max(1, w))
    img = cv2.resize(frame, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
    for quality in (82, 72, 60, 48):
        ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        if ok and len(buf) <= max_bytes:
            out_path.write_bytes(buf.tobytes())
            return out_path
    cv2.imwrite(str(out_path), img, [int(cv2.IMWRITE_JPEG_QUALITY), 42])
    return out_path


def push_event_result(
    title: str,
    body: str,
    *,
    tag: str = "EVENT",
    sms_to: str | None = None,
    image_frame: np.ndarray | None = None,
    image_path: Path | None = None,
    meta: dict[str, Any] | None = None,
    thought_feed: ThoughtFeed | None = None,
    thoughts_path: Path = DEFAULT_THOUGHTS_PATH,
    send_sms: bool = True,
) -> dict[str, Any]:
    """Emit a minigame/event result to the Game Boy PWA stream and push SMS/MMS to Nick's phone."""
    global _SMS_COOLDOWN_UNTIL
    norm_tag = (tag or "EVENT").strip().upper()
    msg = f"{title} — {body}" if title and title not in body else body
    payload_meta: dict[str, Any] = {**(meta or {}), "notify": True, "title": title}

    # 1. Live Thought Feed -> Game Boy PWA SSE push notification + toast.
    try:
        feed = thought_feed or ThoughtFeed(path=thoughts_path, enabled=True, echo_stdout=False)
        feed.emit(norm_tag, msg, level="sig", meta=payload_meta)
    except OSError:
        pass

    # 2. Phone lock-screen SMS/MMS push via Gmail CLI (never round emails).
    dest = resolve_notify_sms(sms_to) if send_sms else None
    sms_ok = False
    err_msg = ""
    if dest and time.monotonic() < _SMS_COOLDOWN_UNTIL:
        err_msg = "gmail_429_cooldown_active"
    elif dest:
        safe_subj = _sanitize_cli_text(title, max_len=120)
        safe_body = _sanitize_cli_text(body, max_len=280)
        cmd: list[str]
        if image_frame is not None:
            slug = re.sub(r"[^a-z0-9]+", "_", title.lower()).strip("_") or "event"
            jpg = image_path or (thoughts_path.parent / "notify_previews" / f"{slug}_{int(time.time())}.jpg")
            _save_mms_preview(image_frame, jpg)
            cmd = [
                "gmail",
                "mutate",
                "send-with-attachment",
                "--json",
                "--to",
                dest,
                "--subject",
                safe_subj,
                "--body",
                safe_body,
                "--file",
                str(jpg),
            ]
        else:
            cmd = [
                "gmail",
                "mutate",
                "send",
                "--json",
                "--to",
                dest,
                "--subject",
                safe_subj,
                "--body",
                safe_body,
            ]
        try:
            proc = subprocess.run(
                cmd,
                shell=True,
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            sms_ok = proc.returncode == 0
            if not sms_ok:
                err_msg = (proc.stderr or proc.stdout or "").strip()[:200]
                if "429" in err_msg or "rateLimitExceeded" in err_msg:
                    _SMS_COOLDOWN_UNTIL = time.monotonic() + 1800.0
        except (OSError, subprocess.SubprocessError) as exc:
            err_msg = str(exc)[:200]

    return {
        "tag": norm_tag,
        "title": title,
        "body": body,
        "sms_to": dest,
        "sms_ok": sms_ok,
        "error": err_msg,
    }
