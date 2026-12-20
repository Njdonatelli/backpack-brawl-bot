"""BotRunner orchestrating dry-run and live MaaFramework execution."""

from __future__ import annotations

import json
import logging
import os
import re
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

import cv2
import numpy as np

logger = logging.getLogger(__name__)

from backpack_brawl_bot import __version__
from backpack_brawl_bot.automation.actions import (
    SHOP_TURN_MAX_S,
    BackpackShopTurnAction,
    _button_center,
    _recognize_game_state,
)
from backpack_brawl_bot.automation.controller import (
    DeviceController,
    DryRunController,
    MaaAdbController,
)
from backpack_brawl_bot.automation.daily_revenue import DailyRevenueConfig, collect_daily_revenue
from backpack_brawl_bot.automation.device_supervisor import (
    DeviceHealthAdapter,
    DeviceSupervisor,
)
from backpack_brawl_bot.automation.device_target import (
    boost_process_priority,
    ensure_device_online,
    is_emulator_serial,
    prepare_physical_device,
    resolve_device_serial,
)
from backpack_brawl_bot.automation.reassessment import (
    build_reassessment_report,
    save_reassessment_report,
)
from backpack_brawl_bot.automation.revenue_ledger import (
    DailyRevenueState,
    parse_daily_reset_remaining_seconds,
)
from backpack_brawl_bot.automation.rewards import collect_home_rewards
from backpack_brawl_bot.automation.storage_vision import (
    _is_dimmed_modal_open,
    _is_storage_drawer_open,
)
from backpack_brawl_bot.automation.storage_vision import (
    detect_android_anr_dismiss_point as _detect_android_anr_dismiss_point,
)
from backpack_brawl_bot.automation.thought_feed import ThoughtFeed
from backpack_brawl_bot.models import Catalog, HeroDef, ScreenState, load_heroes
from backpack_brawl_bot.solver import PlacementSolver
from backpack_brawl_bot.solver.ladder_scheduler import load_owned_heroes, recommend_ladder_hero
from backpack_brawl_bot.state import PersistentBoardTracker
from backpack_brawl_bot.vision import (
    BoardRecognizer,
    CalibrationConfig,
    capture_and_assess_battle_log,
    detect_extra_heart_offer,
)
from backpack_brawl_bot.vision.battle_log import capture_settled_end_board


@dataclass
class RunReport:
    """Summary of a completed BotRunner session."""

    mode: str
    log_path: Path
    turns_executed: int
    matches_completed: int
    gestures_count: int
    wins: int = 0
    max_win_streak: int = 0
    consecutive_wins: int = 0
    stop_reason: str = ""
    reassessment_path: Path | None = None


def _save_preview(frame: np.ndarray, path: Path, max_bytes: int = 150_000) -> Path:
    """Save a mobile-safe (<150 KB) 540x1200 JPEG preview."""
    path.parent.mkdir(parents=True, exist_ok=True)
    small = cv2.resize(frame, (540, 1200), interpolation=cv2.INTER_AREA)
    for quality in (78, 65, 52, 40, 30):
        ok, buf = cv2.imencode(".jpg", small, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        if ok and (len(buf) < max_bytes or quality == 30):
            path.write_bytes(buf.tobytes())
            return path
    cv2.imwrite(str(path), small, [int(cv2.IMWRITE_JPEG_QUALITY), 30])
    return path


def _detect_rolled_shop_hero(
    frame: np.ndarray | None,
    cal: CalibrationConfig,
    catalog: Catalog,
    dinov2_matcher: Any | None = None,
    unlocked_mask: list[list[bool]] | None = None,
) -> tuple[str | None, str]:
    """Identify which owned hero was rolled after entering SHOP via Random Hero.

    Checks Round-1 DINOv2 board/storage items for a hero-exclusive item first (100% skin-independent),
    then falls back to multi-scale matching against `data/hero_portraits/*.png`.
    """
    if frame is None or frame.size == 0:
        return None, "empty_frame"

    # 1. Skin-independent check: hero-exclusive starting item via DINOv2.
    if dinov2_matcher is not None and unlocked_mask is not None:
        try:
            vis_placed, vis_storage, _meta = dinov2_matcher.recognize_board_and_storage(
                frame, cal, unlocked_mask, scan_storage=True
            )
            votes: dict[str, int] = {}
            for p in vis_placed:
                idef = catalog.items.get(p.item_id)
                if idef is not None and idef.hero:
                    h_key = idef.hero.strip().lower()
                    if h_key and h_key not in ("shared", "neutral"):
                        votes[h_key] = votes.get(h_key, 0) + 2
            for sid in vis_storage:
                idef = catalog.items.get(sid)
                if idef is not None and idef.hero:
                    h_key = idef.hero.strip().lower()
                    if h_key and h_key not in ("shared", "neutral"):
                        votes[h_key] = votes.get(h_key, 0) + 1
            if votes:
                best_h, best_v = max(votes.items(), key=lambda kv: kv[1])
                return best_h, f"dinov2_hero_item(votes={best_v})"
        except (RuntimeError, ValueError, TypeError, OSError, AttributeError):
            pass

    # 2. Multi-scale portrait template match on top-left circular hero portrait.
    pdir = Path("data/hero_portraits")
    if pdir.is_dir():
        fh, fw = int(frame.shape[0]), int(frame.shape[1])
        play_x = max(0, int(cal.board_grid.x))
        play_w = max(200, int(cal.board_grid.width))
        x0 = max(0, play_x - int(play_w * 0.04))
        x1 = min(fw, play_x + int(play_w * 0.34))
        y0 = int(fh * 0.01)
        y1 = int(fh * 0.17)
        search = frame[y0:y1, x0:x1]
        if search.size > 0:
            best_score = -1.0
            best_name: str | None = None
            for p_file in sorted(pdir.glob("*.png")):
                ref = cv2.imread(str(p_file))
                if ref is None or ref.size == 0:
                    continue
                ref_sq = cv2.resize(ref, (64, 64))
                for scale in (0.75, 0.90, 1.05, 1.20, 1.35):
                    sz = max(24, int(play_w * 0.16 * scale))
                    if sz >= search.shape[0] or sz >= search.shape[1]:
                        continue
                    tpl = cv2.resize(ref_sq, (sz, sz))
                    sc = float(cv2.matchTemplate(search, tpl, cv2.TM_CCOEFF_NORMED).max())
                    if sc > best_score:
                        best_score = sc
                        best_name = p_file.stem.lower()
            if best_name is not None and best_score >= 0.32:
                return best_name, f"portrait_match({best_score:.3f})"

    return None, "unmatched"


def _read_shop_trophies(frame: np.ndarray, recognizer: BoardRecognizer) -> int | None:
    """Read the trophy counter next to the heart on SHOP screens (returns 0..15)."""
    if recognizer.ocr_fn is None or frame is None or frame.size == 0:
        return None
    fh, fw = frame.shape[:2]
    crop = frame[int(fh * 0.054) : int(fh * 0.092), int(fw * 0.389) : int(fw * 0.477)]
    if crop.size == 0:
        return None
    txt = str(recognizer.ocr_fn(crop) or "").strip()
    m = re.search(r"\d+", txt)
    if not m:
        return None
    val = int(m.group(0))
    return val if 0 <= val <= 15 else None


_GMAIL_ROUND_COOLDOWN_UNTIL: float = 0.0


def _send_screencap_sms(
    frame: np.ndarray,
    jpg_path: Path,
    subject: str,
    body: str,
    sms_to: str | None,
    log_path: Path,
    append_fn: Any,
    event_name: str,
    extra: dict[str, Any] | None = None,
    move_to_label_id: str | None = None,
) -> bool:
    """Save a <150 KB screencap JPEG locally (Gmail/SMS sending disabled 2026-12-03)."""
    jpg_path.parent.mkdir(parents=True, exist_ok=True)
    _save_preview(frame, jpg_path)
    del subject, body, move_to_label_id
    payload: dict[str, Any] = {
        "event": event_name,
        "path": str(jpg_path),
        "sms_to": None,
        "sms_ok": False,
        "error": "email_sms_disabled" if sms_to else "",
    }
    if extra:
        payload.update(extra)
    append_fn(log_path, payload)
    return False


def _send_trophy_milestone_sms(
    frame: np.ndarray,
    milestone: int,
    match_idx: int,
    hero: str,
    save_previews_dir: Path | None,
    sms_to: str | None,
    log_path: Path,
    append_fn: Any,
) -> None:
    """Save a <150 KB milestone screencap and text it via Gmail MMS gateway if configured."""
    out_dir = save_previews_dir or log_path.parent
    jpg_path = out_dir / f"{hero.lower()}_m{match_idx}_trophies_{milestone}.jpg"
    subj = f"{hero.title()} {milestone} Trophies (Match {match_idx})"
    body = f"{hero.title()} earned {milestone} trophies in Ranked Match {match_idx}."
    _send_screencap_sms(
        frame=frame,
        jpg_path=jpg_path,
        subject=subj,
        body=body,
        sms_to=sms_to,
        log_path=log_path,
        append_fn=append_fn,
        event_name="trophy_milestone",
        extra={"match_idx": match_idx, "milestone": milestone},
    )


BATTLE_VICTORY_POLL_S = 5.0


def _sleep_until_next_battle_check(battle_started_ts: float | None, poll_delay_s: float) -> None:
    """Sleep until the next 5-second victory-status check after battle start."""
    if poll_delay_s <= 0:
        return
    if battle_started_ts is None:
        time.sleep(BATTLE_VICTORY_POLL_S)
        return
    elapsed = max(0.0, time.monotonic() - battle_started_ts)
    next_tick = (int(elapsed // BATTLE_VICTORY_POLL_S) + 1) * BATTLE_VICTORY_POLL_S
    wait_s = next_tick - elapsed
    time.sleep(max(0.5, min(BATTLE_VICTORY_POLL_S, wait_s)))


def _handle_unknown_screen(
    frame: np.ndarray,
    recognizer: BoardRecognizer,
    ctrl: DeviceController,
    idle_polls: int,
    hero: str = "ronan",
    allow_extra_heart: bool = True,
    loading_elapsed_s: float = 0.0,
    optional_update_dismiss_attempts: int = 0,
    precomputed_boxes: list[Any] | None = None,
) -> tuple[str, bool, list[str]]:
    """Use OCR on UNKNOWN screens to handle Loading, Cloud Sync, Extra Hearts, Relic picks, and modals.

    Returns `(action_taken, is_match_end_signal, ocr_texts)`.
    """
    detect_boxes = getattr(recognizer.ocr_fn, "detect_boxes", None)
    if precomputed_boxes is None and detect_boxes is None:
        return "none", False, []

    boxes = precomputed_boxes if precomputed_boxes is not None else detect_boxes(frame)
    texts = [b.text for b in boxes[:12]]
    if not boxes:
        if idle_polls >= 6:
            h, w = frame.shape[:2]
            ctrl.click(int(w * 0.5), int(h * 0.86))
            return "tap_neutral_bottom", False, texts
        return "no_ocr_text", False, texts

    joined = " ".join(b.text.lower() for b in boxes)

    # 0. Safety exit if an Android system popup (e.g. Samsung Software Update) stole focus.
    if "software update" in joined or "update ready to install" in joined:
        ctrl.start_app("com.rapidfiregames.backpackbrawl/com.unity3d.player.UnityPlayerActivity")
        return "relaunch_over_os_popup", False, texts

    # 0. Safety exit if left on the Fight Statistics screen.
    if "fight statistics" in joined:
        h, w = frame.shape[:2]
        scaled_cal = recognizer.cal.scale_to(h, w)
        back_btn = scaled_cal.buttons.get("battle_log_back")
        if back_btn is not None:
            bx, by = back_btn.center()
            ctrl.click(bx, by)
        else:
            ctrl.click(int(w * 0.083), int(h * 0.046))
        return "battle_log_back", False, texts

    # 0a. Safety exit if stranded on a Home/Daily-Revenue sub-screen (e.g. Chests, Quests,
    # Wild Garden, Endless Riches) — never tap greyed-out Bonus Chest 'Claim!' or treat
    # 'Bronze Victory Chest' as a match-end Victory! screen.
    if any(
        k in joined
        for k in (
            "bonus chest",
            "victory chest",
            "daily quests",
            "weekly quests",
            "weekly rewards",
            "daily rewards",
            "quests",
            "season pass",
            "guilds",
            "endless riches",
            "wild garden",
            "flower market",
        )
    ) and not any(
        k in joined
        for k in ("play", "ranked", "fight!", "next fight", "trophies", "defeat!", "victory!")
    ):
        h, w = frame.shape[:2]
        if idle_polls <= 2:
            ctrl.click(int(w * 0.082), int(h * 0.960))
        elif idle_polls == 3:
            ctrl.click(int(w * 0.895), int(h * 0.145))
        else:
            ctrl.click(int(w * 0.500), int(h * 0.953))
        return "subscreen_back", False, texts

    # 0b. Extra Heart ('Get 1 ❤️', Uses: 1/2 or 2/2) on post-battle Victory!/Defeat! screens.
    # Always revive before tapping Finish (0 hearts left), and claim up to 2 free hearts per battle.
    heart_box, heart_uses = detect_extra_heart_offer(boxes)
    can_use_heart = (
        heart_box is not None
        and heart_uses > 0
        and any(k in joined for k in ("defeat", "victory", "finish", "next fight"))
        and (allow_extra_heart or "finish" in joined)
    )
    if can_use_heart and heart_box is not None:
        ctrl.click(heart_box.cx, heart_box.cy)
        return f"extra_heart:uses_{heart_uses}", False, texts

    is_match_end = "next fight" not in joined and not can_use_heart and any(
        kw in joined
        for kw in (
            "trophies",
            "rating",
            "victory bonus",
            "tap to continue",
            "finish",
            "survival",
            "match over",
            "rewards",
            "claim",
        )
    )

    # 1. Splash / Loading / Connecting — never send BACK on the startup splash ("AZUR GAMES RAPIDFIRE"),
    # never abort active "% Downloading..." asset fetches, and use wall-clock elapsed time (PM-035)
    # alongside idle_polls so real ~60s/poll OCR cycles recover stuck GAIN12 loading in ~3.5 min
    # instead of sitting hung for ~37 min waiting on idle_polls >= 35.
    is_splash = ("azur" in joined and "rapidfire" in joined) or ("rapidfire" in joined and "games" in joined)
    has_play_btn = any(b.text.strip().lower() == "play" for b in boxes)
    if (is_splash or "loading" in joined or "connecting" in joined) and not (
        has_play_btn
        or any(kw in joined for kw in ("get from cloud", "upload to cloud", "continue", "claim"))
    ):
        is_downloading = "downloading" in joined
        has_stuck_cue = (
            "stuck loading" in joined
            or "contact support" in joined
            or ("support" in joined and "loading" in joined)
        )
        if (
            (is_downloading and loading_elapsed_s >= 900.0)
            or (
                not is_downloading
                and (
                    (has_stuck_cue and (idle_polls >= 20 or loading_elapsed_s >= 240.0))
                    or idle_polls >= 40
                    or loading_elapsed_s >= 320.0
                )
            )
        ):
            if hasattr(ctrl, "stop_app"):
                ctrl.stop_app("com.rapidfiregames.backpackbrawl")
                time.sleep(1.0)
            ctrl.start_app("com.rapidfiregames.backpackbrawl/com.unity3d.player.UnityPlayerActivity")
            return "relaunch_app", False, texts
        return "loading_wait", False, texts

    # 2. Cloud Sync (Choose Progress) — click the button, not the column header.
    # KI-01: only ever "Get from cloud". On a cleared app or a new device the local save is
    # blank, and "Upload to cloud" would overwrite the real account. If Get is not readable,
    # tap nothing so a human resolves the prompt.
    if "get from cloud" in joined or "upload to cloud" in joined or (
        "choose progress" in joined and "cloud" in joined
    ):
        for b in boxes:
            if "get from cloud" in b.text.lower():
                ctrl.click(b.cx, b.cy)
                return f"cloud_sync:{b.text}", False, texts
        return "cloud_sync_blocked_needs_human", False, texts

    # 2b. Select Hero screen — always lock onto target hero before Play
    if "select hero" in joined:
        h, _w = frame.shape[:2]
        top_ok = any(hero.lower() in b.text.lower() for b in boxes if b.cy < h * 0.28)
        if not top_ok:
            for b in boxes:
                if hero.lower() in b.text.lower() and b.cy >= h * 0.35:
                    ctrl.click(b.cx, b.cy)
                    return f"select_hero:{hero}", False, texts
        for b in boxes:
            if b.text.strip().lower() in ("play", "continue") and b.cy >= h * 0.75:
                ctrl.click(b.cx, b.cy)
                return f"ocr_tap:{b.text}", False, texts

    # 3. Launcher / Off-app / Play Games Sidekick recovery
    if "progress saved" not in joined and any(
        kw in joined
        for kw in ("sidekick", "play games", "achievements", "see quest", "streaks", "prodigy")
    ):
        h_sk, w_sk = frame.shape[:2]
        ctrl.click(int(w_sk * 0.93), int(h_sk * 0.032))
        return "dismiss_sidekick", False, texts
    if "backpack brawl" in joined and ("google play" in joined or "uninstall" in joined):
        # PM-032 (hardened): Dismiss optional Google Play in-app Flexible Update bottom sheets
        # ONLY when bottom-sheet geometry holds (Play + Update labels in bottom ~58%), no forced
        # cue ("to use this app" / "required") appears, and either an explicit dismiss button
        # ("no thanks" / "not now" / "later") exists or this is the first scrim-dismiss attempt
        # (idle_polls <= 1). Forced updates fall straight through to ocr_tap:Update (zero loop!).
        if (
            "google play" in joined
            and "uninstall" not in joined
            and "update available" in joined
            and "to use this app" not in joined
            and "required" not in joined
        ):
            h_u, w_u = frame.shape[:2]
            gp_box = next((b for b in boxes if "google play" in b.text.strip().lower()), None)
            ua_box = next((b for b in boxes if "update available" in b.text.strip().lower()), None)
            is_bottom_sheet = (
                gp_box is not None
                and ua_box is not None
                and gp_box.cy >= h_u * 0.42
                and ua_box.cy >= h_u * 0.42
            )
            close_b = next(
                (
                    b
                    for b in boxes
                    if (
                        b.text.strip().lower() in ("no thanks", "not now", "later")
                        and b.cy >= h_u * 0.42
                    )
                    or (
                        b.text.strip().lower() in ("x", "×", "✕")
                        and b.cx >= w_u * 0.78
                        and h_u * 0.42 <= b.cy <= h_u * 0.72
                    )
                ),
                None,
            )
            # PM-036: Use dedicated optional_update_dismiss_attempts counter (not idle_polls,
            # which already reaches 5+ during normal boot Loading..) while still capping at 2
            # so any stubborn/forced update falls cleanly through to ocr_tap:Update.
            if is_bottom_sheet and optional_update_dismiss_attempts < 2:
                if close_b is not None:
                    ctrl.click(int(close_b.cx), int(close_b.cy))
                else:
                    ctrl.click(int(w_u * 0.50), int(h_u * 0.20))
                return "dismiss_optional_update", False, texts
        upd_b = next((b for b in boxes if b.text.strip().lower() == "update"), None)
        if upd_b is not None:
            ctrl.click(int(upd_b.cx), int(upd_b.cy))
            return "ocr_tap:Update", False, texts
        if any(k in joined for k in ("pending", "installing", "cancel")):
            return "loading_wait", False, texts
        ctrl.start_app("com.rapidfiregames.backpackbrawl/com.unity3d.player.UnityPlayerActivity")
        return "relaunch_app", False, texts
    if any(
        kw in joined
        for kw in (
            "play store",
            "google play",
            "uninstall",
            "why this one stands out",
            "meet gleam",
            "tv apps",
            "mobile apps",
            "system tracing",
            "projectivy",
        )
    ):
        ctrl.start_app("com.rapidfiregames.backpackbrawl/com.unity3d.player.UnityPlayerActivity")
        return "relaunch_app", False, texts
    if idle_polls >= 4 and any(
        kw in joined
        for kw in (
            "settings",
            "search apps",
            "delivering to",
            "sort + filter",
            "chrome",
            "target",
        )
    ):
        ctrl.start_app("com.rapidfiregames.backpackbrawl/com.unity3d.player.UnityPlayerActivity")
        return "relaunch_app", False, texts
    # 3a. Paused battle / opponent profile modal ("0.0x") waiting for a safe margin tap to resume
    if idle_polls >= 1 and "0.0x" in joined:
        h, w = frame.shape[:2]
        ctrl.click(int(w * 0.08), int(h * 0.22))
        return "tap_start_battle", False, texts

    # 3b. Active battle vs post-battle Board Review (non-zero timer e.g. "22.4s" + HP/stamina "/"
    # bars, NOT the "0.0s"/"0.0x" pre-battle VS splash, and no Victory/Defeat/Next fight overlay).
    # Live battles display a speed button (1.0x / 2.0x / 3.0x); do not tap Back mid-fight.
    timer_m = re.search(r"\b(\d+\.\d+)s\b", joined)
    if (
        timer_m is not None
        and float(timer_m.group(1)) > 0.0
        and "0.0x" not in joined
        and "/" in joined
        and not any(
            kw in joined for kw in ("fight!", "gold", "next fight", "finish", "defeat", "victory")
        )
    ):
        if any(spd in joined for spd in ("1.0x", "2.0x", "3.0x")):
            return "battle_in_progress", False, texts
        if idle_polls >= 2:
            h, w = frame.shape[:2]
            ctrl.click(int(w * 0.083), int(h * 0.047))
            return "battle_review_back", False, texts

    if idle_polls >= 8 and not any(
        kw in joined for kw in ("loading", "connecting", "battle", "fight", "defeat")
    ) and not ("victory" in joined and "victory chest" not in joined):
        if idle_polls < 11:
            h, w = frame.shape[:2]
            if idle_polls == 9:
                ctrl.click(int(w * 0.088), int(h * 0.960))
            else:
                ctrl.click(int(w * 0.083), int(h * 0.047))
            return "unmatched_back_tap", False, texts
        if hasattr(ctrl, "stop_app"):
            ctrl.stop_app("com.rapidfiregames.backpackbrawl")
            time.sleep(1.0)
        ctrl.start_app("com.rapidfiregames.backpackbrawl/com.unity3d.player.UnityPlayerActivity")
        return "relaunch_app", False, texts

    # 4. Relic / Unique choice modal
    if any(kw in joined for kw in ("relic", "unique", "pick one")) or (
        "choose" in joined and "progress" not in joined
    ):
        h, w = frame.shape[:2]
        ctrl.click(int(w * 0.50), int(h * 0.50))
        time.sleep(0.8)
        for btn_kw in ("select", "confirm", "take", "continue"):
            for b in boxes:
                if btn_kw in b.text.lower():
                    ctrl.click(b.cx, b.cy)
                    return f"relic_{btn_kw}", False, texts
        return "relic_center_tap", False, texts

    # 5. Priority OCR buttons (never tap "survival", ads, real-money prices, gem-reroll, or destructive exits)
    has_spend_or_iap_signal = any(
        sig in joined
        for sig in (
            "$",
            "usd",
            "buy",
            "purchase",
            "limited offer",
            "special offer",
            "empty tiles",
            "gems",
            "next opponent",
        )
    )
    for kw in (
        "finish",
        "claim",
        "collect",
        "next fight",
        "continue",
        "tap to continue",
        "confirm",
        "fight",
        "play",
        "done",
        "next",
        "ok",
        "skip",
        "close",
        "back",
        "menu",
        "home",
    ):
        if has_spend_or_iap_signal and kw in ("confirm", "continue", "ok", "play"):
            continue
        max_len = 22 if kw == "tap to continue" else 18
        pat = re.compile(rf"\b{re.escape(kw)}\b")
        for b in boxes:
            txt = b.text.strip()
            low = txt.lower()
            if (
                len(txt) <= max_len
                and "$" not in txt
                and not any(
                    bad in low for bad in ("survival", "buy", "gems", "pass", "watch ad", "reroll")
                )
                and low != "ad"
                and pat.search(low)
            ):
                ctrl.click(b.cx, b.cy)
                return f"ocr_tap:{txt}", is_match_end, texts

    if idle_polls >= 12:
        h, w = frame.shape[:2]
        ctrl.click(int(w * 0.5), int(h * 0.15))
        return "tap_neutral_top", is_match_end, texts
    return "unmatched_ocr", is_match_end, texts


class BotRunner:
    """Orchestrates dry-run simulation or live MaaFramework ranked-mode runs."""

    def __init__(
        self,
        catalog: Catalog,
        calibration: CalibrationConfig,
        recognizer: BoardRecognizer,
        runs_dir: Path = Path("runs"),
        resource_dir: Path = Path("assets/maa_resource"),
        heroes: dict[str, HeroDef] | None = None,
        device_supervisor: DeviceHealthAdapter | None = None,
    ) -> None:
        self._catalog = catalog
        self._calibration = calibration
        self._recognizer = recognizer
        self._runs_dir = runs_dir
        self._resource_dir = resource_dir
        self._device_supervisor = device_supervisor
        if heroes is not None:
            self._heroes: dict[str, HeroDef] = heroes
        else:
            try:
                self._heroes = load_heroes()
            except (FileNotFoundError, OSError, ValueError):
                self._heroes = {}

    def _get_hero_def(self, hero: str) -> HeroDef | None:
        """Return HeroDef for `hero`, falling back to `load_heroes()` safely."""
        key = hero.strip().lower()
        found = self._heroes.get(key) or self._heroes.get(hero) or self._heroes.get(hero.title())
        if found is not None:
            return found
        try:
            loaded = load_heroes()
            self._heroes.update(loaded)
            return loaded.get(key)
        except (FileNotFoundError, OSError, ValueError):
            return None

    def _new_tracker(self, hero: str, live_start: bool = False) -> PersistentBoardTracker:
        return PersistentBoardTracker.for_hero(
            hero,
            self._catalog,
            heroes=self._heroes,
            rows=self._calibration.board_grid.rows,
            cols=self._calibration.board_grid.cols,
            live_start=live_start,
        )

    def _new_log_path(self) -> Path:
        self._runs_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(tz=UTC).strftime("%Y%m%d_%H%M%S_%f")
        return self._runs_dir / f"run_{stamp}.jsonl"

    @staticmethod
    def _append_jsonl(path: Path, record: dict[str, Any]) -> None:
        with path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")

    def _archive_fight_end(
        self,
        ctrl: Any,
        *,
        save_dir: Path | None,
        prefix: str,
        log_path: Path,
        tracker: PersistentBoardTracker,
        match_idx: int,
        round_num: int,
        outcome: str,
    ) -> tuple[np.ndarray | None, int]:
        """Save settled end-of-fight board screenshots + a structured board snapshot for this round."""
        if save_dir is None:
            return None, 0
        try:
            frame, gestures, saved = capture_settled_end_board(
                ctrl,
                self._recognizer,
                self._calibration,
                save_dir=save_dir,
                prefix=prefix,
                settle_s=2.5,
                peek_board=os.environ.get("BBB_END_BOARD_EYE", "1") != "0",
            )
        except (OSError, cv2.error, RuntimeError) as exc:
            self._append_jsonl(log_path, {"event": "fight_end_snapshot_failed", "error": str(exc)})
            return None, 0
        self._append_jsonl(
            log_path,
            {
                "event": "fight_end_snapshot",
                "match_idx": match_idx,
                "round_num": round_num,
                "outcome": outcome,
                "gold": getattr(tracker, "gold", None),
                "lives": getattr(tracker, "lives", None),
                "board_items": [
                    {
                        "item_id": ti.item_id,
                        "row": ti.origin.row,
                        "col": ti.origin.col,
                        "rotation": ti.rotation,
                    }
                    for ti in getattr(tracker, "placed_items", [])
                ],
                "screenshots": saved,
            },
        )
        return frame, gestures

    def run_dry(
        self,
        controller: DryRunController | None = None,
        max_matches: int = 1,
        max_turns: int = 20,
        hero: str = "ronan",
    ) -> RunReport:
        """Run the bot loop against a DryRunController and write JSONL telemetry."""
        ctrl = controller or DryRunController()
        ctrl.connect()
        log_path = self._new_log_path()
        tracker = self._new_tracker(hero, live_start=True)
        shop_action = BackpackShopTurnAction(
            recognizer=self._recognizer,
            catalog=self._catalog,
            calibration=self._calibration,
            controller=ctrl,
            hero=hero,
            tracker=tracker,
            hero_def=self._get_hero_def(hero),
        )

        turns = 0
        matches = 0
        match_idx = 1
        for turn_idx in range(max_turns):
            frame = ctrl.screencap()
            state = _recognize_game_state(self._recognizer, frame)
            if state.screen == ScreenState.MATCH_END:
                matches += 1
                tracker.save_json(log_path.parent / f"{log_path.stem}_m{match_idx}_state.json")
                self._append_jsonl(
                    log_path,
                    {
                        "turn": turn_idx + 1,
                        "screen": state.screen.value,
                        "event": "match_end",
                        "matches_completed": matches,
                    },
                )
                if matches >= max_matches:
                    break
                match_idx += 1
                tracker = self._new_tracker(hero, live_start=True)
                shop_action.set_tracker(tracker)
                continue

            summary = shop_action.execute_turn(
                state, frame_shape=(int(frame.shape[0]), int(frame.shape[1]))
            )
            turns += 1
            tracker.save_json(log_path.parent / f"{log_path.stem}_m{match_idx}_state.json")
            self._append_jsonl(
                log_path,
                {
                    "turn": turn_idx + 1,
                    "mode": "dry_run",
                    **summary,
                },
            )

        return RunReport(
            mode="dry_run",
            log_path=log_path,
            turns_executed=turns,
            matches_completed=matches,
            gestures_count=len(ctrl.gesture_log),
        )

    def run_live(
        self,
        device_address: str | None = None,
        hero: str = "ronan",
        max_matches: int = 1,
        max_turns: int = 30,
        max_idle_polls: int = 45,
        target_win_streak: int = 0,
        save_previews_dir: Path | None = None,
        controller: DeviceController | None = None,
        poll_delay_s: float = 2.0,
        milestone_sms_to: str | None = None,
        every_round_sms: bool = False,
        round_email_to: str | None = None,
        round_email_label: str | None = "Label_41",
        reassess_every_matches: int = 0,
        reassess_every_turns: int = 0,
        audit_every_matches: int = 5,
        collect_rewards: bool = True,
        daily_revenue: bool = True,
        rewards_cooldown_s: float = 600.0,
        battle_stats_mode: str = "losses",
        thought_feed: ThoughtFeed | None = None,
        device_supervisor: DeviceHealthAdapter | None = None,
    ) -> RunReport:
        """Run the bot loop against a live ADB device via MaaAdbController."""
        if hero.strip().lower() == "auto":
            ledger_init = DailyRevenueState.load(self._runs_dir / "daily_revenue_state.json")
            owned = load_owned_heroes(Path("data/unlocked_heroes.json"))
            recs = recommend_ladder_hero(owned, ledger_init.active_quests, preferred_hero="ronan")
            hero = recs[0].hero if recs else "ronan"
        device_address = resolve_device_serial(device_address)
        prep_report = None
        if controller is None:
            # Wi-Fi ADB drops when the tablet sleeps or wireless debugging restarts.
            if not ensure_device_online(device_address):
                raise RuntimeError(f"ADB device {device_address} is not online")
            prep_report = prepare_physical_device(device_address)
            if not is_emulator_serial(device_address):
                boost_process_priority()
            for note in prep_report.changed + prep_report.warnings:
                logger.warning("Device prep (%s): %s", device_address, note)
        ctrl: DeviceController = controller or MaaAdbController(address=device_address)
        if not ctrl.connect():
            raise RuntimeError(f"Failed to connect to ADB device {device_address}")
        ctrl.start_app("com.rapidfiregames.backpackbrawl/com.unity3d.player.UnityPlayerActivity")
        if poll_delay_s > 0:
            time.sleep(2.0)

        configured_supervisor = (
            device_supervisor if device_supervisor is not None else self._device_supervisor
        )
        supervisor: DeviceHealthAdapter | None
        if isinstance(ctrl, DryRunController):
            supervisor = None
        elif configured_supervisor is not None:
            supervisor = configured_supervisor
        elif poll_delay_s > 0 and isinstance(ctrl, MaaAdbController):
            supervisor = DeviceSupervisor()
        else:
            supervisor = None

        log_path = self._new_log_path()
        feed = thought_feed or ThoughtFeed(
            path=self._runs_dir / "live_thoughts.jsonl",
            enabled=(poll_delay_s > 0),
            hero=hero,
            bot_version=__version__,
        )
        start_rec = {
            "event": "live_start",
            "bot_version": __version__,
            "device": device_address,
            "hero": hero,
            "max_matches": max_matches,
            "max_turns": max_turns,
        }
        self._append_jsonl(log_path, start_rec)
        feed.emit(
            "SESSION",
            f"Live run started · v{__version__} · {hero.title()} on {device_address} "
            f"(reassess {reassess_every_matches}m/{reassess_every_turns}t)",
            meta={"device": device_address, "log_path": str(log_path)},
        )
        if prep_report is not None and (prep_report.changed or prep_report.warnings):
            self._append_jsonl(
                log_path,
                {
                    "event": "device_prep",
                    "changed": prep_report.changed,
                    "warnings": prep_report.warnings,
                },
            )
            for note in prep_report.warnings:
                feed.emit("ALERT", f"Device: {note}", level="warn")

        is_random_hero_mode = hero.strip().lower() == "random"
        active_hero = "ronan" if is_random_hero_mode else hero.strip().lower()
        random_hero_resolved = not is_random_hero_mode

        tracker = self._new_tracker(active_hero, live_start=True)
        shop_action = BackpackShopTurnAction(
            recognizer=self._recognizer,
            catalog=self._catalog,
            calibration=self._calibration,
            controller=ctrl,
            max_shop_steps=14,
            settle_delay_s=0.3 if poll_delay_s > 0 else 0.0,
            # Live turns now have up to 10 minutes, so give CP-SAT 6 s (was 1.5 s) to pack
            # bigger late-game boards to OPTIMAL instead of settling for FEASIBLE.
            solver=PlacementSolver(time_limit_s=6.0) if poll_delay_s > 0 else None,
            hero=active_hero,
            tracker=tracker,
            hero_def=self._get_hero_def(hero),
            thought_feed=feed,
        )

        turns = 0
        matches = 0
        wins = 0
        consecutive_wins = 0
        max_win_streak = 0
        match_idx = 1
        match_turns = 0
        match_outcome = "UNKNOWN"
        idle_polls = 0
        gestures = 0
        match_end_seen = False
        round_start_ts = time.monotonic()
        relaunch_resets_this_round = 0
        round_durations: list[float] = []
        max_avg_round_s = 0.0
        consecutive_shop_turns = 0
        saw_battle_this_round = False
        assessed_battle_this_round = False
        extra_heart_taps_this_battle = 0
        last_battle_summary: str | None = None
        sent_milestones: set[int] = set()
        last_rewards_sweep_ts = -1e9
        stop_reason = ""
        last_emitted_screen: str | None = None
        last_battle_frame: Any = None
        static_battle_polls = 0
        last_unknown_act: str = ""
        same_unknown_act_streak = 0
        battle_started_ts: float | None = None
        loading_since_ts: float | None = None
        optional_update_dismiss_attempts = 0
        consecutive_screencap_fails = 0
        consecutive_anr = 0
        anr_timestamps: list[float] = []
        healthy_screen_streak = 0
        last_shop_unlocked = 0
        hero_select_attempts = 0
        last_rule_sweep_ts = 0.0
        rule_sweep_attempts: dict[str, int] = {}
        last_recorded_ledger_match_idx = -1

        def _should_scrape_battle_stats(outcome: str, is_match_end: bool) -> bool:
            norm_mode = (battle_stats_mode or "losses").strip().lower().replace("-", "_")
            if norm_mode == "all":
                return True
            if norm_mode == "match_end_loss":
                return outcome != "WIN" and is_match_end
            # Default ("losses"): scrape on losses (and unreadable banners), skip wins.
            return outcome != "WIN"

        def _record_banner_battle_outcome(outcome: str, *, is_match_end: bool) -> None:
            nonlocal last_battle_summary
            if outcome not in ("WIN", "LOSS"):
                return
            summary_txt = f"{outcome} (banner fast-path; Fight Statistics skipped)"
            bn_tag = "banner_win" if outcome == "WIN" else "banner_loss"
            last_battle_summary = summary_txt
            # Clear stale prior loss assessment on a fast-path WIN so mid-game macro audit
            # never re-triggers on an older defeat.
            if outcome == "WIN":
                shop_action.record_battle_assessment(None)
            self._append_jsonl(
                log_path,
                {
                    "event": "battle_log_assessment",
                    "match_idx": match_idx,
                    "round_num": match_turns,
                    "is_match_end": is_match_end,
                    "stats_scraped": False,
                    "outcome": outcome,
                    "duration_s": 0.0,
                    "primary_bottleneck": bn_tag,
                    "summary_line": summary_txt,
                },
            )
            feed.emit(
                "STATS",
                summary_txt,
                level="ok" if outcome == "WIN" else "bad",
                meta={
                    "outcome": outcome,
                    "is_match_end": is_match_end,
                    "stats_scraped": False,
                },
            )

        def _record_match_to_ledger(trophies_val: int, m_idx: int) -> None:
            """Opus R8b C2: Gate, deduplicate, and error-handle ranked ladder ledger writes."""
            nonlocal last_recorded_ledger_match_idx
            if (
                not daily_revenue
                or poll_delay_s <= 0
                or isinstance(ctrl, DryRunController)
                or last_recorded_ledger_match_idx == m_idx
            ):
                return
            try:
                ledger_p = self._runs_dir / "daily_revenue_state.json"
                ledger_st = DailyRevenueState.load(ledger_p)
                ledger_st.record_ranked_ladder(trophies_val)
                ledger_st.save(ledger_p)
                last_recorded_ledger_match_idx = m_idx
            except (OSError, ValueError) as exc:
                logger.warning("Failed to persist ranked ladder ledger for match %d: %s", m_idx, exc)

        # Proactive pre-run guest health guard: cold-reboot a wedged/thrashing emulator
        # BEFORE starting a match instead of discovering a 30-ANR storm 20 minutes later.
        if (
            poll_delay_s > 0
            and supervisor is not None
            and not isinstance(ctrl, DryRunController)
            and hasattr(supervisor, "check_guest_health")
        ):
            pre_health = supervisor.check_guest_health(device_address)
            if not pre_health.healthy:
                feed.emit(
                    "ALERT",
                    f"Guest unhealthy before run ({pre_health.reason}, uptime={int(pre_health.uptime_s)}s); "
                    "cold-restarting emulator proactively",
                    level="warn",
                )
                pre_rec = supervisor.attempt_recovery(
                    ctrl,
                    serial=device_address,
                    poll_delay_s=poll_delay_s,
                    force_emulator_restart=True,
                )
                self._append_jsonl(
                    log_path,
                    {
                        "event": "proactive_guest_health_recovery",
                        "reason": pre_health.reason,
                        "recovered": pre_rec.recovered,
                        "action": pre_rec.action,
                        "detail": pre_rec.detail,
                    },
                )

        try:
            while matches < max_matches and turns < max_turns and idle_polls < max_idle_polls:
                feed.set_context(match_idx=match_idx, round_num=match_turns)
                frame = None
                for _sc_try in range(3):
                    try:
                        frame = ctrl.screencap()
                        if frame is not None:
                            break
                    except (RuntimeError, OSError):
                        if poll_delay_s > 0:
                            time.sleep(1.5)
                if frame is None:
                    consecutive_screencap_fails += 1
                    idle_polls += 1
                    if consecutive_screencap_fails >= 4:
                        if supervisor is not None:
                            rec_res = supervisor.attempt_recovery(
                                ctrl,
                                serial=device_address,
                                poll_delay_s=(
                                    None if configured_supervisor is not None else poll_delay_s
                                ),
                            )
                            self._append_jsonl(
                                log_path,
                                {
                                    "event": "device_recovery",
                                    "recovered": rec_res.recovered,
                                    "action": rec_res.action,
                                    "detail": rec_res.detail,
                                    "attempts_in_window": rec_res.attempts_in_window,
                                    "device": device_address,
                                },
                            )
                            if rec_res.recovered:
                                consecutive_screencap_fails = 0
                                feed.emit(
                                    "ALERT",
                                    f"Recovered device via {rec_res.action} "
                                    f"({rec_res.attempts_in_window} in window): {rec_res.detail}",
                                    level="warn",
                                    meta={
                                        "action": rec_res.action,
                                        "attempts_in_window": rec_res.attempts_in_window,
                                    },
                                )
                                continue
                            stop_reason = "screencap_disconnected"
                            feed.emit(
                                "ALERT",
                                f"Stopped: {consecutive_screencap_fails} consecutive screencap failures "
                                f"(recovery {rec_res.action}: {rec_res.detail})",
                                level="error",
                                meta={
                                    "action": rec_res.action,
                                    "attempts_in_window": rec_res.attempts_in_window,
                                },
                            )
                            break
                        stop_reason = "screencap_disconnected"
                        feed.emit(
                            "ALERT",
                            f"Stopped: {consecutive_screencap_fails} consecutive screencap failures (ADB/emulator offline)",
                            level="error",
                        )
                        break
                    continue
                consecutive_screencap_fails = 0
                fh, fw = int(frame.shape[0]), int(frame.shape[1])
                anr_hit = _detect_android_anr_dismiss_point(frame, self._recognizer.ocr_fn)
                if anr_hit is not None:
                    now_anr = time.monotonic()
                    anr_timestamps = [t for t in anr_timestamps if (now_anr - t) <= 90.0]
                    anr_timestamps.append(now_anr)
                    consecutive_anr = max(consecutive_anr + 1, len(anr_timestamps))
                    healthy_screen_streak = 0
                    ax, ay, alabel = anr_hit
                    ctrl.click(ax, ay)
                    gestures += 1
                    self._append_jsonl(
                        log_path,
                        {
                            "event": "android_anr_dismissed",
                            "button": alabel,
                            "x": ax,
                            "y": ay,
                            "consecutive_anr": consecutive_anr,
                        },
                    )
                    feed.emit(
                        "ALERT",
                        f"Dismissed Android ANR modal #{consecutive_anr} via '{alabel}' ({ax},{ay})",
                        level="warn",
                    )
                    # Stage 1 escalation (ANR #3): force-stop & relaunch Backpack Brawl to clear a hung Unity activity.
                    if consecutive_anr == 3 and hasattr(ctrl, "stop_app") and hasattr(ctrl, "start_app"):
                        ctrl.stop_app("com.rapidfiregames.backpackbrawl")
                        if poll_delay_s > 0:
                            time.sleep(1.5)
                        ctrl.start_app(
                            "com.rapidfiregames.backpackbrawl/com.unity3d.player.UnityPlayerActivity"
                        )
                        self._append_jsonl(
                            log_path,
                            {"event": "android_anr_app_relaunch", "consecutive_anr": consecutive_anr},
                        )
                        feed.emit(
                            "ALERT",
                            "3 consecutive ANRs — force-stopped and relaunched Backpack Brawl",
                            level="warn",
                        )
                        if poll_delay_s > 0:
                            time.sleep(6.0)
                        continue
                    # Stage 2 escalation (ANR #6+): Android guest OS itself is thrashing/wedged — cold-reboot emulator!
                    if consecutive_anr >= 6:
                        if supervisor is not None:
                            try:
                                rec_res = supervisor.attempt_recovery(
                                    ctrl,
                                    serial=device_address,
                                    poll_delay_s=(
                                        None if configured_supervisor is not None else poll_delay_s
                                    ),
                                    force_emulator_restart=True,
                                )
                            except TypeError:
                                rec_res = supervisor.attempt_recovery(
                                    ctrl,
                                    serial=device_address,
                                    poll_delay_s=(
                                        None if configured_supervisor is not None else poll_delay_s
                                    ),
                                )
                            self._append_jsonl(
                                log_path,
                                {
                                    "event": "anr_storm_device_recovery",
                                    "consecutive_anr": consecutive_anr,
                                    "recovered": rec_res.recovered,
                                    "action": rec_res.action,
                                    "detail": rec_res.detail,
                                    "attempts_in_window": rec_res.attempts_in_window,
                                },
                            )
                            if rec_res.recovered:
                                consecutive_anr = 0
                                anr_timestamps.clear()
                                healthy_screen_streak = 0
                                idle_polls = 0
                                round_start_ts = time.monotonic()
                                feed.emit(
                                    "ALERT",
                                    f"Recovered from ANR storm via {rec_res.action}: {rec_res.detail}",
                                    level="warn",
                                )
                                continue
                            stop_reason = "anr_loop_unrecoverable"
                            feed.emit(
                                "ALERT",
                                f"Stopped: {consecutive_anr} consecutive ANRs "
                                f"(recovery {rec_res.action}: {rec_res.detail})",
                                level="error",
                            )
                            break
                        stop_reason = "anr_loop_unrecoverable"
                        feed.emit(
                            "ALERT",
                            f"Stopped: {consecutive_anr} consecutive ANRs with no supervisor available",
                            level="error",
                        )
                        break
                    if poll_delay_s > 0:
                        time.sleep(0.8)
                    continue
                cal = self._calibration.scale_to(fh, fw)
                screen, conf = self._recognizer.classify_screen(frame)
                if screen in (
                    ScreenState.HOME,
                    ScreenState.SHOP,
                    ScreenState.BATTLE,
                    ScreenState.POST_BATTLE,
                    ScreenState.MATCH_END,
                ):
                    healthy_screen_streak += 1
                    # Require 2 consecutive healthy gameplay screens before clearing ANR streak so
                    # flickering ANR->flash->ANR storms still escalate to Stage 1/2 recovery.
                    if healthy_screen_streak >= 2:
                        consecutive_anr = 0
                else:
                    healthy_screen_streak = 0
                if screen in (
                    ScreenState.HOME,
                    ScreenState.SHOP,
                    ScreenState.BATTLE,
                    ScreenState.POST_BATTLE,
                    ScreenState.MATCH_END,
                ):
                    hero_select_attempts = 0
                if screen.value != last_emitted_screen:
                    last_emitted_screen = screen.value
                    feed.emit(
                        "BATTLE" if screen == ScreenState.BATTLE else "SCREEN",
                        f"Screen -> {screen.value} (conf={conf:.2f})",
                    )

                if screen == ScreenState.BATTLE and not saw_battle_this_round:
                    # Entering a brand-new BATTLE proves the preceding shop turn completed;
                    # reset the round timer so live combat isn't killed by shop-turn latency.
                    round_start_ts = time.monotonic()
                    consecutive_shop_turns = 0

                if (
                    poll_delay_s > 0
                    and screen != ScreenState.HOME
                    and not (screen == ScreenState.SHOP and saw_battle_this_round)
                    and (match_turns > 0 or consecutive_shop_turns >= 3)
                ):
                    elapsed_s = time.monotonic() - round_start_ts
                    baseline_avg = (
                        max_avg_round_s
                        if len(round_durations) >= 3
                        else max(max_avg_round_s, 60.0)
                    )
                    # A shop turn may run SHOP_TURN_MAX_S (600 s); leave 180 s for the
                    # Fight! transition, popups and screen reads before calling it stuck.
                    limit_s = max(SHOP_TURN_MAX_S + 180.0, 2.2 * baseline_avg)
                    eff_limit_s = limit_s
                    if screen == ScreenState.BATTLE or (
                        saw_battle_this_round
                        and screen in (ScreenState.POST_BATTLE, ScreenState.MATCH_END, ScreenState.UNKNOWN)
                    ):
                        # SwiftShader battles (~230s) + Fight Statistics capture (~60s) + post-battle
                        # transitions (~50s) can exceed 420s; grant a 540s ceiling so live post-battle
                        # progress is never aborted on Next fight / Victory! / Defeat!.
                        eff_limit_s = max(limit_s + 120.0, 540.0)
                    if elapsed_s > eff_limit_s or (
                        consecutive_shop_turns >= 3 and screen != ScreenState.BATTLE
                    ):
                        wd_dir = save_previews_dir or log_path.parent
                        wd_path = wd_dir / f"watchdog_m{match_idx}_r{match_turns}.jpg"
                        _save_preview(frame, wd_path)
                        self._append_jsonl(
                            log_path,
                            {
                                "event": "round_watchdog_triggered",
                                "match_idx": match_idx,
                                "match_turns": match_turns,
                                "elapsed_s": round(elapsed_s, 1),
                                "max_avg_s": round(baseline_avg, 1),
                                "limit_s": round(limit_s, 1),
                                "consecutive_shop_turns": consecutive_shop_turns,
                                "screen": screen.value,
                                "path": str(wd_path),
                            },
                        )
                        print(
                            f"[WATCHDOG] Round exceeded limit: elapsed={elapsed_s:.1f}s "
                            f"(limit={limit_s:.1f}s, max_avg={baseline_avg:.1f}s), "
                            f"consecutive_shop_turns={consecutive_shop_turns}, "
                            f"screen={screen.value}, saved={wd_path}",
                            flush=True,
                        )
                        feed.emit(
                            "WATCHDOG",
                            f"Halted: elapsed={elapsed_s:.1f}s > limit={limit_s:.1f}s on {screen.value} ({wd_path.name})",
                            level="bad",
                        )
                        stop_reason = "round_watchdog"
                        break

                if screen == ScreenState.HOME:
                    round_start_ts = time.monotonic()
                    consecutive_shop_turns = 0
                    if match_turns > 0:
                        # Distinguish Play (new match -> previous finished) vs Continue (resume).
                        detect_boxes = getattr(self._recognizer.ocr_fn, "detect_boxes", None)
                        home_boxes = detect_boxes(frame) if detect_boxes is not None else []
                        home_txt = " ".join(b.text.lower() for b in home_boxes)
                        has_play_btn = any(
                            len(b.text.strip()) <= 12 and re.search(r"\bplay\b", b.text.lower())
                            for b in home_boxes
                        )
                        if has_play_btn and "continue" not in home_txt:
                            matches += 1
                            match_trophies = max(
                                int(getattr(tracker, "trophies", 0) or 0),
                                15 if match_outcome == "WIN" else 0,
                            )
                            rev_ledger_path = self._runs_dir / "daily_revenue_state.json"
                            _record_match_to_ledger(match_trophies, match_idx)
                            rev_ledger = None
                            if daily_revenue and poll_delay_s > 0 and not isinstance(ctrl, DryRunController):
                                try:
                                    rev_ledger = DailyRevenueState.load(rev_ledger_path)
                                except (OSError, ValueError):
                                    rev_ledger = None
                            tracker.save_json(
                                log_path.parent / f"{log_path.stem}_m{match_idx}_state.json"
                            )
                            if match_outcome == "WIN":
                                wins += 1
                                consecutive_wins += 1
                                max_win_streak = max(max_win_streak, consecutive_wins)
                            else:
                                consecutive_wins = 0
                            self._append_jsonl(
                                log_path,
                                {
                                    "event": "match_summary",
                                    "match_idx": match_idx,
                                    "outcome": match_outcome,
                                    "trophies": match_trophies,
                                    "match_turns": match_turns,
                                    "matches_completed": matches,
                                    "wins": wins,
                                    "consecutive_wins": consecutive_wins,
                                    "max_win_streak": max_win_streak,
                                },
                            )
                            should_stop_here = (
                                (target_win_streak > 0 and consecutive_wins >= target_win_streak)
                                or (target_win_streak == 0 and matches >= max_matches)
                                or (reassess_every_matches > 0 and matches >= reassess_every_matches)
                            )
                            if (
                                should_stop_here
                                and collect_rewards
                                and daily_revenue
                                and poll_delay_s > 0
                                and rev_ledger is not None
                            ):
                                reset_rem = parse_daily_reset_remaining_seconds(home_boxes, fh)
                                full_trig, timer_trigs = rev_ledger.evaluate_collection_triggers(
                                    reset_remaining_s=reset_rem
                                )
                                if full_trig is not None or timer_trigs:
                                    rev_cfg = DailyRevenueConfig(
                                        max_sweep_s=60.0,
                                        settle_delay_s=0.65,
                                        ledger_path=rev_ledger_path,
                                    )
                                    rev_res, frame, _ = collect_daily_revenue(
                                        ctrl,
                                        self._recognizer,
                                        frame,
                                        config=rev_cfg,
                                        thought_feed=feed,
                                    )
                                    gestures += rev_res.gestures
                                    if rev_res.surfaces_run or rev_res.claims_made:
                                        self._append_jsonl(
                                            log_path,
                                            {
                                                "event": "daily_revenue_sweep",
                                                "match_idx": match_idx,
                                                **rev_res.to_dict(),
                                            },
                                        )
                            if target_win_streak > 0 and consecutive_wins >= target_win_streak:
                                stop_reason = f"target_win_streak_reached({consecutive_wins})"
                                break
                            if target_win_streak == 0 and matches >= max_matches:
                                stop_reason = f"max_matches_reached({matches})"
                                break
                            if reassess_every_matches > 0 and matches >= reassess_every_matches:
                                stop_reason = (
                                    f"periodic_reassessment_matches({matches}/{reassess_every_matches})"
                                )
                                break
                            match_idx += 1
                            match_turns = 0
                            match_outcome = "UNKNOWN"
                            match_end_seen = False
                            consecutive_shop_turns = 0
                            saw_battle_this_round = False
                            assessed_battle_this_round = False
                            extra_heart_taps_this_battle = 0
                            last_battle_summary = None
                            round_start_ts = time.monotonic()
                            sent_milestones.clear()
                            last_shop_unlocked = 0
                            random_hero_resolved = not is_random_hero_mode
                            if is_random_hero_mode:
                                active_hero = "ronan"
                            tracker = self._new_tracker(active_hero, live_start=True)
                            shop_action.set_hero(active_hero)
                            shop_action.set_tracker(tracker)
                    # Sweep due/badged Home revenue surfaces (Chests, Endless Riches, Quests, Yule/Advent,
                    # Store Free Gift + Coin Daily Deals, Wild Garden, Relic Mining, Events, Pass, Guilds)
                    # at session start, between matches, or whenever a bounded trophy/ladder/timer rule triggers.
                    rev_rule_due = False
                    active_rule_key = ""
                    now_home_ts = time.monotonic()
                    rule_backoff_ok = (now_home_ts - last_rule_sweep_ts) >= max(300.0, rewards_cooldown_s)
                    if (
                        collect_rewards
                        and daily_revenue
                        and poll_delay_s > 0
                        and not isinstance(ctrl, DryRunController)
                        and match_turns == 0
                        and rule_backoff_ok
                    ):
                        try:
                            detect_boxes_trig = getattr(self._recognizer.ocr_fn, "detect_boxes", None)
                            trig_boxes = detect_boxes_trig(frame) if detect_boxes_trig is not None else []
                            trig_ledger = DailyRevenueState.load(self._runs_dir / "daily_revenue_state.json")
                            full_trig_h, timer_trigs_h = trig_ledger.evaluate_collection_triggers(
                                reset_remaining_s=parse_daily_reset_remaining_seconds(trig_boxes, fh)
                            )
                            if full_trig_h is not None or timer_trigs_h:
                                active_rule_key = f"{full_trig_h or ''}:{','.join(sorted(str(t) for t in timer_trigs_h))}"
                                rev_rule_due = rule_sweep_attempts.get(active_rule_key, 0) < 2
                        except (OSError, ValueError) as exc:
                            logger.warning("Skipping daily revenue trigger check: %s", exc)
                    if (
                        collect_rewards
                        and poll_delay_s > 0
                        and match_turns == 0
                        and (
                            rev_rule_due
                            or (now_home_ts - last_rewards_sweep_ts) >= max(0.0, rewards_cooldown_s)
                        )
                    ):
                        if rev_rule_due and active_rule_key:
                            last_rule_sweep_ts = now_home_ts
                            rule_sweep_attempts[active_rule_key] = rule_sweep_attempts.get(active_rule_key, 0) + 1
                        if daily_revenue:
                            rev_cfg = DailyRevenueConfig(
                                max_sweep_s=60.0,
                                settle_delay_s=0.65,
                                ledger_path=self._runs_dir / "daily_revenue_state.json",
                            )
                            rev_res, frame, _rev_ledger = collect_daily_revenue(
                                ctrl,
                                self._recognizer,
                                frame,
                                config=rev_cfg,
                                thought_feed=feed,
                            )
                            last_rewards_sweep_ts = time.monotonic()
                            round_start_ts = time.monotonic()
                            gestures += rev_res.gestures
                            if rev_res.surfaces_run or rev_res.claims_made:
                                self._append_jsonl(
                                    log_path,
                                    {
                                        "event": "daily_revenue_sweep",
                                        "match_idx": match_idx,
                                        **rev_res.to_dict(),
                                    },
                                )
                            if not rev_res.returned_home:
                                if poll_delay_s > 0:
                                    time.sleep(0.5)
                                continue
                        else:
                            sweep_res, frame = collect_home_rewards(
                                ctrl,
                                self._recognizer,
                                frame,
                                settle_delay_s=0.65,
                                max_sweep_s=60.0,
                                thought_feed=feed,
                            )
                            last_rewards_sweep_ts = time.monotonic()
                            round_start_ts = time.monotonic()
                            gestures += sweep_res.gestures
                            if sweep_res.pages_checked or sweep_res.claims_made:
                                self._append_jsonl(
                                    log_path,
                                    {
                                        "event": "home_rewards_sweep",
                                        "match_idx": match_idx,
                                        **sweep_res.to_dict(),
                                    },
                                )
                        fh, fw = frame.shape[:2]
                        cal = self._calibration.scale_to(fh, fw)
                    detect_boxes_h = getattr(self._recognizer.ocr_fn, "detect_boxes", None)
                    h_boxes = detect_boxes_h(frame) if detect_boxes_h is not None else []
                    top_hero_ok = any(
                        hero.lower() in b.text.lower() for b in h_boxes if b.cy < fh * 0.28
                    )
                    if not top_hero_ok:
                        hero_tile = next(
                            (
                                b
                                for b in h_boxes
                                if hero.lower() in b.text.lower() and b.cy >= fh * 0.35
                            ),
                            None,
                        )
                        if hero_tile is not None:
                            feed.emit(
                                "ACTION",
                                f"HOME -> selecting hero tile '{hero.title()}' @({int(hero_tile.cx)},{int(hero_tile.cy)})",
                            )
                            ctrl.click(int(hero_tile.cx), int(hero_tile.cy))
                            gestures += 1
                            self._append_jsonl(
                                log_path,
                                {
                                    "screen": "HOME",
                                    "conf": round(conf, 3),
                                    "action": f"select_hero:{hero}",
                                },
                            )
                            if poll_delay_s > 0:
                                time.sleep(0.8)
                            continue
                    btn = _button_center(cal, "play_ranked")
                    if btn is not None:
                        feed.emit(
                            "ACTION",
                            f"HOME -> tapping Play/Continue @({btn[0]},{btn[1]})",
                        )
                        ctrl.click(*btn)
                        gestures += 1
                    idle_polls += 1
                    self._append_jsonl(
                        log_path, {"screen": "HOME", "conf": round(conf, 3), "action": "play_ranked"}
                    )
                    if poll_delay_s > 0:
                        time.sleep(poll_delay_s)

                elif screen == ScreenState.HERO_SELECT:
                    detect_boxes_hs = getattr(self._recognizer.ocr_fn, "detect_boxes", None)
                    hs_boxes = detect_boxes_hs(frame) if detect_boxes_hs is not None else []
                    hero_low = hero.lower().strip()

                    def _matches_hero_label(text: str, target: str = hero_low) -> bool:
                        tl = text.lower().strip()
                        if not tl:
                            return False
                        if target in tl:
                            return True
                        if len(target) >= 5 and len(tl) >= 4:
                            return SequenceMatcher(None, target, tl).ratio() >= 0.80
                        return False

                    active_hs_frame = frame
                    active_hs_boxes = hs_boxes
                    top_hs_ok = any(
                        _matches_hero_label(b.text) for b in active_hs_boxes if b.cy < fh * 0.28
                    )
                    if not top_hs_ok:
                        not_owned_box = next(
                            (
                                b
                                for b in active_hs_boxes
                                if "not owned" in b.text.lower() and b.cy >= fh * 0.35
                            ),
                            None,
                        )
                        hero_select_attempts += 1
                        ocr_tile = next(
                            (
                                b
                                for b in active_hs_boxes
                                if _matches_hero_label(b.text) and b.cy >= fh * 0.35
                            ),
                            None,
                        )
                        hero_btn = _button_center(cal, f"hero_{hero_low}")
                        # Opus R8b W2: Immediate skip on positive below-divider match; for an
                        # off-screen unowned hero (ocr_tile is None below divider), corroborate
                        # across 2 live polls so a 1-frame OCR miss retries instead of aborting.
                        positive_below_not_owned = not_owned_box is not None and (
                            (ocr_tile is not None and ocr_tile.cy > not_owned_box.cy)
                            or (
                                ocr_tile is None
                                and hero_btn is not None
                                and hero_btn[1] > not_owned_box.cy
                            )
                        )
                        missing_above_not_owned = (
                            not_owned_box is not None
                            and ocr_tile is None
                            and hero_btn is None
                            and (hero_select_attempts >= 2 or poll_delay_s <= 0)
                        )
                        is_below_not_owned = positive_below_not_owned or missing_above_not_owned
                        if is_below_not_owned:
                            stop_reason = f"hero_unowned:{hero_low}"
                            feed.emit(
                                "ALERT",
                                f"HERO_SELECT -> '{hero.title()}' is not owned — skipping cleanly (zero-gem guard)",
                                level="warn",
                            )
                            self._append_jsonl(
                                log_path,
                                {
                                    "event": "hero_unowned_skip",
                                    "hero": hero,
                                    "reason": stop_reason,
                                },
                            )
                            if poll_delay_s > 0:
                                ctrl.click(int(fw * 0.09), int(fh * 0.955))
                                gestures += 1
                                time.sleep(0.5)
                            break
                        # Prefer OCR tile on attempt 1, then calibrated tile (falling back to OCR tile
                        # on retries for heroes without calibrated hero_<name> coordinates).
                        if ocr_tile is not None and (hero_select_attempts == 1 or hero_btn is None):
                            tile_x = int(ocr_tile.cx)
                            tile_y = max(int(fh * 0.38), int(ocr_tile.cy - fh * 0.03))
                            feed.emit(
                                "ACTION",
                                f"HERO_SELECT -> tapping '{hero.title()}' @({tile_x},{tile_y})",
                            )
                            ctrl.click(tile_x, tile_y)
                            gestures += 1
                        elif hero_btn is not None:
                            feed.emit(
                                "ACTION",
                                f"HERO_SELECT -> tapping calibrated '{hero.title()}' @({hero_btn[0]},{hero_btn[1]})",
                            )
                            ctrl.click(*hero_btn)
                            gestures += 1
                        if poll_delay_s > 0:
                            time.sleep(0.85)
                            active_hs_frame = ctrl.screencap()
                            if active_hs_frame is None:
                                hero_select_attempts = max(0, hero_select_attempts - 1)
                                time.sleep(poll_delay_s)
                                continue
                            active_hs_boxes = (
                                detect_boxes_hs(active_hs_frame)
                                if detect_boxes_hs is not None
                                else []
                            )
                            afh = int(active_hs_frame.shape[0])
                            top_hs_ok = any(
                                _matches_hero_label(b.text)
                                for b in active_hs_boxes
                                if b.cy < afh * 0.28
                            )
                            if not top_hs_ok:
                                if hero_select_attempts >= 3:
                                    stop_reason = f"hero_select_unconfirmed:{hero_low}"
                                    feed.emit(
                                        "ALERT",
                                        f"HERO_SELECT failed to confirm '{hero.title()}' after 3 attempts — aborting safely (never tapping Play blindly)",
                                        level="error",
                                    )
                                    self._append_jsonl(
                                        log_path,
                                        {
                                            "event": "hero_select_abort",
                                            "hero": hero,
                                            "reason": stop_reason,
                                        },
                                    )
                                    break
                                feed.emit(
                                    "THINK",
                                    f"HERO_SELECT -> waiting for top banner to confirm '{hero.title()}' ({hero_select_attempts}/3)",
                                    level="warn",
                                )
                                time.sleep(poll_delay_s)
                                continue

                    # Gem-spend / locked-hero safety guard: allow-list 'Play' in bottom 15% of
                    # HERO_SELECT and hard-abort on any Unlock/Buy/price cue or missing 'Play' on live runs.
                    afh_btn = int(active_hs_frame.shape[0])
                    bottom_boxes = [b for b in active_hs_boxes if b.cy >= afh_btn * 0.85]
                    bottom_texts = [b.text.strip().lower() for b in bottom_boxes]
                    has_play_label = any(
                        t == "play" or t.startswith("play ") or " play" in t for t in bottom_texts
                    )
                    has_purchase_cue = any(
                        any(k in t for k in ("unlock", "unl0ck", "buy", "gem", "purchase"))
                        or re.search(r"\btry\b", t) is not None
                        or any(
                            int(m.replace(",", "")) >= 50
                            for m in re.findall(r"\d[\d,]*", t)
                        )
                        for t in bottom_texts
                    )
                    if has_purchase_cue or (
                        (bottom_boxes or (poll_delay_s > 0 and bool(active_hs_boxes)))
                        and not has_play_label
                    ):
                        stop_reason = f"hero_locked_or_not_play:{hero_low}"
                        feed.emit(
                            "ALERT",
                            f"HERO_SELECT blocked Play tap for '{hero.title()}': bottom button texts={bottom_texts} (zero-gem guard)",
                            level="error",
                        )
                        self._append_jsonl(
                            log_path,
                            {
                                "event": "hero_select_abort",
                                "hero": hero,
                                "reason": stop_reason,
                                "bottom_texts": bottom_texts,
                            },
                        )
                        if poll_delay_s > 0:
                            ctrl.click(int(fw * 0.09), int(fh * 0.955))
                            gestures += 1
                            time.sleep(0.5)
                        break

                    play_btn = _button_center(cal, "hero_play")
                    play_ocr_box = next(
                        (
                            b
                            for b in bottom_boxes
                            if b.text.strip().lower() == "play"
                            or b.text.strip().lower().startswith("play ")
                            or " play" in b.text.strip().lower()
                        ),
                        None,
                    )
                    if (
                        play_ocr_box is not None
                        and play_btn is not None
                        and abs(int(play_ocr_box.cx) - play_btn[0]) <= int(fw * 0.25)
                        and abs(int(play_ocr_box.cy) - play_btn[1]) <= int(fh * 0.12)
                    ):
                        play_btn = (int(play_ocr_box.cx), int(play_ocr_box.cy))
                    if play_btn is not None:
                        feed.emit(
                            "ACTION",
                            f"HERO_SELECT -> tapping Play @({play_btn[0]},{play_btn[1]})",
                        )
                        ctrl.click(*play_btn)
                        gestures += 1
                    hero_select_attempts = 0
                    idle_polls = 0
                    round_start_ts = time.monotonic()
                    self._append_jsonl(
                        log_path,
                        {"screen": "HERO_SELECT", "conf": round(conf, 3), "hero": hero},
                    )
                    if poll_delay_s > 0:
                        time.sleep(poll_delay_s)

                elif screen == ScreenState.SHOP:
                    last_unknown_act = ""
                    same_unknown_act_streak = 0
                    battle_started_ts = None
                    was_after_battle = saw_battle_this_round
                    if saw_battle_this_round:
                        dur = time.monotonic() - round_start_ts
                        if 3.0 <= dur <= 540.0:
                            round_durations.append(dur)
                            cur_avg = sum(round_durations) / len(round_durations)
                            max_avg_round_s = max(max_avg_round_s, cur_avg)
                        round_start_ts = time.monotonic()
                        relaunch_resets_this_round = 0
                        consecutive_shop_turns = 0
                        saw_battle_this_round = False
                        assessed_battle_this_round = False
                        extra_heart_taps_this_battle = 0
                        if reassess_every_turns > 0 and turns >= reassess_every_turns:
                            stop_reason = (
                                f"periodic_reassessment_turns({turns}/{reassess_every_turns})"
                            )
                            break
                    elif match_turns == 0:
                        round_start_ts = time.monotonic()
                    consecutive_shop_turns += 1
                    # Wait for post-battle -> shop fade-in, round-income coins, board items, and shop
                    # price badges to settle before parsing state (fixes 0-board / stale-gold Pass 1).
                    if poll_delay_s > 0 and (was_after_battle or match_turns == 0):
                        time.sleep(1.8 if was_after_battle else 0.8)
                        settled_frame = ctrl.screencap()
                        if settled_frame is not None:
                            frame = settled_frame
                            fh, fw = int(frame.shape[0]), int(frame.shape[1])
                            cal = self._calibration.scale_to(fh, fw)
                    if poll_delay_s > 0 and _is_storage_drawer_open(frame):
                        close_btn = _button_center(cal, "storage_close") or (
                            int(fw * 0.50),
                            int(fh * 0.553),
                        )
                        feed.emit(
                            "ACTION",
                            f"SHOP -> closing expanded Storage drawer @({close_btn[0]},{close_btn[1]})",
                        )
                        ctrl.click(*close_btn)
                        gestures += 1
                        # PM-051: Poll up to 2x on live runs so the Storage drawer close animation
                        # fully settles before parsing unlocked cells / gold.
                        for _close_try in range(1 if isinstance(ctrl, DryRunController) else 2):
                            time.sleep(0.75)
                            closed_frame = ctrl.screencap()
                            if closed_frame is not None:
                                frame = closed_frame
                                fh, fw = int(frame.shape[0]), int(frame.shape[1])
                                cal = self._calibration.scale_to(fh, fw)
                                if not _is_storage_drawer_open(frame):
                                    break
                    # PM-059: Dismiss stray dimmed item tooltips (e.g. from double-tapping Continue
                    # onto the newly opened board) BEFORE parsing gold/unlocked mask so a tooltip
                    # covering the gold pouch never turns a 34g turn into 1g!
                    if (
                        poll_delay_s > 0
                        and not isinstance(ctrl, DryRunController)
                        and _is_dimmed_modal_open(frame)
                    ):
                        feed.emit(
                            "ACTION",
                            "SHOP -> dimmed modal/tooltip open on entry — tapping safe margin to dismiss",
                        )
                        ctrl.click(int(fw * 0.05), int(fh * 0.22))
                        gestures += 1
                        time.sleep(0.35)
                        cleared_frame = ctrl.screencap()
                        if cleared_frame is not None:
                            frame = cleared_frame
                            fh, fw = int(frame.shape[0]), int(frame.shape[1])
                            cal = self._calibration.scale_to(fh, fw)
                    skip_grid_tmpls = getattr(shop_action, "_dinov2_matcher", None) is not None
                    state = _recognize_game_state(
                        self._recognizer, frame, skip_grid_templates=skip_grid_tmpls
                    )
                    is_live_ctrl = not isinstance(ctrl, DryRunController)
                    cur_unlk_pre = sum(sum(r) for r in state.grid.unlocked_mask)
                    stale_post_battle_gold = (
                        is_live_ctrl
                        and was_after_battle
                        and state.gold is not None
                        and tracker.gold is not None
                        and state.gold <= tracker.gold
                    )
                    phantom_unlock_jump = (
                        is_live_ctrl
                        and last_shop_unlocked >= 10
                        and cur_unlk_pre > last_shop_unlocked + 2
                    )
                    if poll_delay_s > 0 and (
                        len(state.shop_offers) < 2
                        or stale_post_battle_gold
                        or phantom_unlock_jump
                    ):
                        time.sleep(1.0)
                        retry_frame = ctrl.screencap()
                        if retry_frame is not None:
                            retry_state = _recognize_game_state(
                                self._recognizer, retry_frame, skip_grid_templates=skip_grid_tmpls
                            )
                            retry_unlk = sum(sum(r) for r in retry_state.grid.unlocked_mask)
                            retry_gold_improved = (
                                stale_post_battle_gold
                                and retry_state.gold is not None
                                and tracker.gold is not None
                                and retry_state.gold > tracker.gold
                            )
                            retry_unlk_improved = (
                                phantom_unlock_jump and retry_unlk < cur_unlk_pre
                            )
                            if retry_state.screen == ScreenState.SHOP and (
                                len(retry_state.shop_offers) > len(state.shop_offers)
                                or (
                                    len(retry_state.shop_offers) >= len(state.shop_offers)
                                    and (
                                        not (stale_post_battle_gold or phantom_unlock_jump)
                                        or retry_gold_improved
                                        or retry_unlk_improved
                                    )
                                )
                                or (
                                    (retry_gold_improved or retry_unlk_improved)
                                    and len(retry_state.shop_offers) >= 2
                                )
                            ):
                                frame = retry_frame
                                fh, fw = int(frame.shape[0]), int(frame.shape[1])
                                cal = self._calibration.scale_to(fh, fw)
                                state = retry_state
                    # Detect missed match-reset boundary: bags can never shrink by >=12 cells back to
                    # <=20 within the same match, so a drop like 51 -> 18 proves a brand-new R1 match started.
                    # Confirm over 2 frames + trophy check on live runs so a single occluded tooltip/fade
                    # frame can never wipe an active match mid-run.
                    cur_shop_unlocked = sum(sum(r) for r in state.grid.unlocked_mask)
                    suspect_reset = (
                        match_turns >= 3
                        and last_shop_unlocked >= 28
                        and 8 <= cur_shop_unlocked <= 20
                        and (last_shop_unlocked - cur_shop_unlocked) >= 12
                    )
                    confirmed_reset = False
                    if suspect_reset:
                        if poll_delay_s > 0:
                            time.sleep(0.6)
                            confirm_frame = ctrl.screencap()
                            if confirm_frame is not None:
                                confirm_mask = self._recognizer.detect_unlocked_mask(confirm_frame)
                                confirm_unlocked = sum(sum(r) for r in confirm_mask)
                                confirm_trophies = _read_shop_trophies(confirm_frame, self._recognizer)
                                trophies_ok = confirm_trophies is None or confirm_trophies <= 1
                                if (
                                    8 <= confirm_unlocked <= 20
                                    and (last_shop_unlocked - confirm_unlocked) >= 12
                                    and trophies_ok
                                ):
                                    confirmed_reset = True
                                    frame = confirm_frame
                                    fh, fw = int(frame.shape[0]), int(frame.shape[1])
                                    cal = self._calibration.scale_to(fh, fw)
                                    state = _recognize_game_state(
                                        self._recognizer, frame, skip_grid_templates=skip_grid_tmpls
                                    )
                                    cur_shop_unlocked = confirm_unlocked
                                elif confirm_unlocked > cur_shop_unlocked:
                                    # Confirmation frame recovered from transient occlusion; adopt it so
                                    # the turn runs on the real board and last_shop_unlocked isn't poisoned.
                                    frame = confirm_frame
                                    fh, fw = int(frame.shape[0]), int(frame.shape[1])
                                    cal = self._calibration.scale_to(fh, fw)
                                    state = _recognize_game_state(
                                        self._recognizer, frame, skip_grid_templates=skip_grid_tmpls
                                    )
                                    cur_shop_unlocked = confirm_unlocked
                        else:
                            confirm_trophies = _read_shop_trophies(frame, self._recognizer)
                            confirmed_reset = confirm_trophies is None or confirm_trophies <= 1
                    if confirmed_reset:
                        matches += 1
                        tracker.save_json(
                            log_path.parent / f"{log_path.stem}_m{match_idx}_state.json"
                        )
                        if match_outcome == "WIN" or getattr(tracker, "trophies", 0) >= 15:
                            wins += 1
                            consecutive_wins += 1
                            max_win_streak = max(max_win_streak, consecutive_wins)
                        else:
                            consecutive_wins = 0
                        self._append_jsonl(
                            log_path,
                            {
                                "event": "implicit_match_reset",
                                "match_idx": match_idx,
                                "prev_unlocked": last_shop_unlocked,
                                "cur_unlocked": cur_shop_unlocked,
                                "match_turns": match_turns,
                                "matches_completed": matches,
                            },
                        )
                        feed.emit(
                            "ALERT",
                            f"Detected fresh match start (unlocked {last_shop_unlocked}->{cur_shop_unlocked}); "
                            f"resetting round & buy caps for Match {match_idx + 1}",
                            level="warn",
                        )
                        if target_win_streak > 0 and consecutive_wins >= target_win_streak:
                            stop_reason = f"target_win_streak_reached({consecutive_wins})"
                            break
                        if target_win_streak == 0 and matches >= max_matches:
                            stop_reason = f"max_matches_reached({matches})"
                            break
                        if reassess_every_matches > 0 and matches >= reassess_every_matches:
                            stop_reason = (
                                f"periodic_reassessment_matches({matches}/{reassess_every_matches})"
                            )
                            break
                        match_idx += 1
                        match_turns = 0
                        match_outcome = "UNKNOWN"
                        match_end_seen = False
                        consecutive_shop_turns = 1
                        saw_battle_this_round = False
                        assessed_battle_this_round = False
                        extra_heart_taps_this_battle = 0
                        last_battle_summary = None
                        round_start_ts = time.monotonic()
                        sent_milestones.clear()
                        last_shop_unlocked = cur_shop_unlocked
                        random_hero_resolved = not is_random_hero_mode
                        if is_random_hero_mode:
                            active_hero = "ronan"
                        tracker = self._new_tracker(active_hero, live_start=True)
                        shop_action.set_hero(active_hero)
                        shop_action.set_tracker(tracker)
                    if is_random_hero_mode and not random_hero_resolved:
                        rolled, roll_src = _detect_rolled_shop_hero(
                            frame,
                            cal,
                            self._catalog,
                            dinov2_matcher=getattr(shop_action, "_dinov2_matcher", None),
                            unlocked_mask=state.grid.unlocked_mask,
                        )
                        if rolled:
                            active_hero = rolled
                            tracker = self._new_tracker(active_hero, live_start=True)
                            shop_action.set_hero(active_hero)
                            shop_action.set_tracker(tracker)
                            if hasattr(feed, "_hero"):
                                feed._hero = active_hero
                            feed.emit(
                                "SESSION",
                                f"Random Hero resolved -> {active_hero.title()} ({roll_src})",
                                level="ok",
                                meta={"rolled_hero": active_hero, "source": roll_src},
                            )
                            self._append_jsonl(
                                log_path,
                                {
                                    "event": "random_hero_detected",
                                    "match_idx": match_idx,
                                    "rolled_hero": active_hero,
                                    "source": roll_src,
                                },
                            )
                        random_hero_resolved = True
                    turns += 1
                    match_turns += 1
                    shop_trophies = _read_shop_trophies(frame, self._recognizer)
                    # When resuming a live match mid-run (e.g. after watchdog/restart), infer
                    # approximate round from trophies/unlocked cells so R12+ boards never run R1 rules.
                    if match_turns == 1 and poll_delay_s > 0 and (
                        cur_shop_unlocked >= 28 or (shop_trophies is not None and shop_trophies >= 3)
                    ):
                        inferred_r = max(
                            (shop_trophies or 0) + 1,
                            max(1, (cur_shop_unlocked - 8) // 3),
                        )
                        match_turns = max(match_turns, min(20, inferred_r))
                    tracker.round_num = match_turns
                    state.round_num = match_turns
                    idle_polls = 0
                    round_dest = round_email_to or (milestone_sms_to if every_round_sms else None)
                    hit_milestone: int | None = None
                    if shop_trophies is not None and shop_trophies <= match_turns + 1:
                        tracker.trophies = shop_trophies
                        for ms in (5, 10, 15):
                            if shop_trophies >= ms and ms not in sent_milestones:
                                sent_milestones.add(ms)
                                hit_milestone = ms
                                # Reserve SMS texts strictly for 10 and 15 trophy milestones.
                                if (
                                    ms in (10, 15)
                                    and milestone_sms_to
                                    and milestone_sms_to != round_dest
                                ):
                                    _send_trophy_milestone_sms(
                                        frame,
                                        ms,
                                        match_idx,
                                        hero,
                                        save_previews_dir,
                                        milestone_sms_to,
                                        log_path,
                                        self._append_jsonl,
                                    )
                    if save_previews_dir is not None:
                        prefix = f"{hero.lower()}_m{match_idx}"
                        if match_turns == 1:
                            _save_preview(frame, save_previews_dir / f"{prefix}_r1_shop.jpg")
                        elif match_turns == 5:
                            _save_preview(frame, save_previews_dir / f"{prefix}_mid_shop.jpg")
                    try:
                        summary = shop_action.execute_turn(
                            state, frame_shape=(fh, fw), initial_frame=frame
                        )
                    except (RuntimeError, OSError) as exc:
                        # KI-03 / wireless ADB drop mid-shop: recover via DeviceSupervisor
                        # instead of crashing bbb run.
                        feed.emit(
                            "WARN",
                            f"Shop turn interrupted by ADB/screencap error ({exc}); recovering",
                            level="warn",
                        )
                        self._append_jsonl(
                            log_path,
                            {"event": "shop_turn_error", "error": str(exc), "turn": turns},
                        )
                        if supervisor is not None:
                            rec_res = supervisor.attempt_recovery(
                                ctrl,
                                serial=device_address,
                                poll_delay_s=(
                                    None if configured_supervisor is not None else poll_delay_s
                                ),
                            )
                            self._append_jsonl(
                                log_path,
                                {
                                    "event": "device_recovery",
                                    "recovered": rec_res.recovered,
                                    "action": rec_res.action,
                                    "detail": rec_res.detail,
                                    "attempts_in_window": rec_res.attempts_in_window,
                                    "device": device_address,
                                },
                            )
                        if poll_delay_s > 0:
                            time.sleep(2.0)
                        continue
                    eff_unlocked = max(cur_shop_unlocked, int(summary.get("unlocked_cells") or 0))
                    if eff_unlocked >= 8:
                        last_shop_unlocked = eff_unlocked
                    tracker.save_json(log_path.parent / f"{log_path.stem}_m{match_idx}_state.json")
                    gestures += int(summary.get("ops_count", 0))
                    self._append_jsonl(
                        log_path,
                        {"turn": turns, "mode": "live", "conf": round(conf, 3), **summary},
                    )
                    bought_list = ", ".join(summary.get("bought_names") or []) or "none"
                    feed.emit(
                        "THINK",
                        f"Finished Shop T{turns} R{match_turns} · {summary.get('gold')}g left · "
                        f"buys={summary.get('buys', 0)} [{bought_list}] · sells={summary.get('sells', 0)} · "
                        f"rr={summary.get('rerolls', 0)} · board={summary.get('occupied_cells', 0)}/{summary.get('unlocked_cells', 0)} · "
                        f"storage={summary.get('storage_blobs', 0)}",
                        meta={
                            "gold": summary.get("gold"),
                            "occupied_cells": summary.get("occupied_cells"),
                            "unlocked_cells": summary.get("unlocked_cells"),
                            "storage_blobs": summary.get("storage_blobs"),
                        },
                    )
                    if consecutive_shop_turns == 1:
                        # Shop turn completed cleanly (Fight! tapped); reset the round timer so
                        # the immediate Shop->Battle UNKNOWN transition never trips round_watchdog.
                        round_start_ts = time.monotonic()
                        battle_started_ts = round_start_ts
                    if round_dest:
                        pre_frame = (
                            shop_action.last_prefight_frame
                            if shop_action.last_prefight_frame is not None
                            else frame
                        )
                        out_dir_r = save_previews_dir or log_path.parent
                        jpg_r = (
                            out_dir_r
                            / f"{hero.lower()}_m{match_idx}_r{match_turns}_prefight.jpg"
                        )
                        t_disp = (
                            shop_trophies
                            if shop_trophies is not None
                            else tracker.trophies
                        )
                        ms_tag = f"[{hit_milestone}T!] " if hit_milestone is not None else ""
                        bought_s = ", ".join(summary.get("bought_names") or []) or "none"
                        subj_r = (
                            f"{ms_tag}{hero.title()} M{match_idx} R{match_turns} "
                            f"({t_disp}T) Pre-Fight"
                        )
                        body_r = (
                            f"Bought: {bought_s} | "
                            f"Cells: {summary.get('occupied_cells')}/{summary.get('unlocked_cells')} | "
                            f"Gold: {summary.get('gold')}"
                        )
                        if last_battle_summary:
                            body_r = f"{body_r} | Last fight: {last_battle_summary}"
                        _send_screencap_sms(
                            frame=pre_frame,
                            jpg_path=jpg_r,
                            subject=subj_r,
                            body=body_r,
                            sms_to=round_dest,
                            log_path=log_path,
                            append_fn=self._append_jsonl,
                            event_name="round_prefight_sms",
                            extra={
                                "match_idx": match_idx,
                                "round_num": match_turns,
                                "trophies": t_disp,
                                "milestone": hit_milestone,
                            },
                            move_to_label_id=round_email_label if round_email_to else None,
                        )
                    if consecutive_shop_turns == 1 and poll_delay_s > 0:
                        # Check victory status at 5s after battle start (avoids wasted mid-fight polls
                        # while catching quick 3s wins right on the first 5s check).
                        _sleep_until_next_battle_check(battle_started_ts, poll_delay_s)

                elif screen == ScreenState.POPUP:
                    if idle_polls >= 2:
                        detect_boxes = getattr(self._recognizer.ocr_fn, "detect_boxes", None)
                        if detect_boxes is not None:
                            boxes = detect_boxes(frame)
                            joined_p = " ".join(b.text.lower() for b in boxes)
                            if "play offline" in joined_p:
                                feed.emit("ACTION", "POPUP -> tapping Play Offline OK")
                                ctrl.click(int(fw * 0.72), int(fh * 0.58))
                                gestures += 1
                                idle_polls = 0
                                self._append_jsonl(
                                    log_path,
                                    {
                                        "screen": "POPUP",
                                        "conf": round(conf, 3),
                                        "action": "play_offline_ok",
                                    },
                                )
                                if poll_delay_s > 0:
                                    time.sleep(1.5)
                                continue
                    # Opus R8b W3: Check for unowned trial "Buy hero" modal BEFORE idle_polls >= 5
                    # falls back to _handle_unknown_screen so generic ocr_tap:Play can never launch
                    # a free-rotation trial hero!
                    if poll_delay_s > 0:
                        detect_boxes_pre = getattr(self._recognizer.ocr_fn, "detect_boxes", None)
                        if detect_boxes_pre is not None:
                            pre_p_boxes = detect_boxes_pre(frame)
                            pre_p_joined = " ".join(b.text.lower() for b in pre_p_boxes)
                            if "buy hero" in pre_p_joined:
                                hero_low_p = hero.lower().strip()
                                stop_reason = f"hero_unowned_trial:{hero_low_p}"
                                feed.emit(
                                    "ALERT",
                                    f"POPUP -> '{hero.title()}' is an unowned free-rotation trial hero ('Buy hero' modal) — skipping cleanly",
                                    level="warn",
                                )
                                self._append_jsonl(
                                    log_path,
                                    {
                                        "event": "hero_unowned_skip",
                                        "hero": hero,
                                        "reason": stop_reason,
                                    },
                                )
                                ctrl.click(int(fw * 0.08), int(fh * 0.08))
                                gestures += 1
                                time.sleep(0.4)
                                ctrl.click(int(fw * 0.09), int(fh * 0.955))
                                gestures += 1
                                time.sleep(0.5)
                                break
                    if idle_polls >= 5:
                        # Opus R7 C1: Pass PM-035/PM-036 recovery state on POPUP_FALLBACK too so
                        # forced updates never loop and wall-clock loading recovery stays consistent.
                        pop_loading_elapsed = (
                            (time.monotonic() - loading_since_ts)
                            if loading_since_ts is not None
                            else 0.0
                        )
                        action_tag, _ended_by_ocr, _texts = _handle_unknown_screen(
                            frame,
                            self._recognizer,
                            ctrl,
                            idle_polls,
                            hero=hero,
                            loading_elapsed_s=pop_loading_elapsed,
                            optional_update_dismiss_attempts=optional_update_dismiss_attempts,
                        )
                        if action_tag == "loading_wait":
                            if loading_since_ts is None:
                                loading_since_ts = time.monotonic()
                        elif action_tag != "unmatched_ocr":
                            loading_since_ts = None
                        if action_tag == "dismiss_optional_update":
                            optional_update_dismiss_attempts += 1
                        elif action_tag != "loading_wait":
                            optional_update_dismiss_attempts = 0
                        self._append_jsonl(
                            log_path,
                            {
                                "screen": "POPUP_FALLBACK",
                                "conf": round(conf, 3),
                                "idle_polls": idle_polls,
                                "action": action_tag,
                            },
                        )
                        if action_tag == "cloud_sync_blocked_needs_human":
                            # KI-01: same hard stop on the POPUP fallback path.
                            stop_reason = "cloud_sync_needs_human"
                            feed.emit(
                                "ALERT",
                                "Choose Progress shown without a readable 'Get from cloud' button; stopping for a human (KI-01)",
                                level="bad",
                            )
                            break
                        if action_tag == "relaunch_app":
                            idle_polls = 0
                        elif action_tag.startswith(("ocr_tap:", "cloud_sync:", "select_hero:")):
                            gestures += 1
                            idle_polls = 0
                        else:
                            idle_polls += 1
                        if poll_delay_s > 0:
                            time.sleep(1.5)
                        continue
                    btn = _button_center(cal, "popup_fight")
                    if poll_delay_s > 0:
                        detect_boxes = getattr(self._recognizer.ocr_fn, "detect_boxes", None)
                        if detect_boxes is not None:
                            p_boxes = detect_boxes(frame)
                            p_joined = " ".join(b.text.lower() for b in p_boxes)
                            if idle_polls == 0 and (
                                "don't show" in p_joined or "gold unspent" in p_joined
                            ):
                                # Permanently suppress "Gold unspent" / confirmation popups (tap once only).
                                ctrl.click(int(fw * 0.854), int(fh * 0.538))
                                gestures += 1
                                time.sleep(0.22)
                            not_now_box = next(
                                (
                                    b
                                    for b in p_boxes
                                    if b.text.strip().lower() in ("not now", "no thanks", "later")
                                    and ("available" in p_joined or "update" in p_joined)
                                    and int(fh * 0.35) <= b.cy <= int(fh * 0.78)
                                ),
                                None,
                            )
                            update_box = next(
                                (
                                    b
                                    for b in p_boxes
                                    if b.text.strip().lower() == "update"
                                    and "available" in p_joined
                                    and int(fh * 0.35) <= b.cy <= int(fh * 0.75)
                                ),
                                None,
                            )
                            fight_box = next(
                                (
                                    b
                                    for b in p_boxes
                                    if b.text.strip().lower() in ("fight!", "fight")
                                    and int(fh * 0.35) <= b.cy <= int(fh * 0.65)
                                ),
                                None,
                            )
                            # Weekly free-rotation trial hero modal ("Buy hero" | "Play"):
                            # Owned heroes NEVER show "Buy hero" — abort cleanly as unowned trial
                            # without clicking Play or Buy hero (0 gems spent, 0 trial runs played).
                            if "buy hero" in p_joined:
                                hero_low_p = hero.lower().strip()
                                stop_reason = f"hero_unowned_trial:{hero_low_p}"
                                feed.emit(
                                    "ALERT",
                                    f"POPUP -> '{hero.title()}' is an unowned free-rotation trial hero ('Buy hero' modal) — skipping cleanly",
                                    level="warn",
                                )
                                self._append_jsonl(
                                    log_path,
                                    {
                                        "event": "hero_unowned_skip",
                                        "hero": hero,
                                        "reason": stop_reason,
                                    },
                                )
                                if poll_delay_s > 0:
                                    # Dismiss modal backdrop, then return Home via bottom-left Back.
                                    ctrl.click(int(fw * 0.08), int(fh * 0.08))
                                    gestures += 1
                                    time.sleep(0.4)
                                    ctrl.click(int(fw * 0.09), int(fh * 0.955))
                                    gestures += 1
                                    time.sleep(0.5)
                                break
                            if not_now_box is not None and idle_polls <= 2:
                                # PM-034: Dismiss optional in-game "New update! ... [Not now] [Update]"
                                # popups via explicit "Not now" button; forced updates without "Not now"
                                # still fall through to update_box below.
                                btn = (int(not_now_box.cx), int(not_now_box.cy))
                            elif update_box is not None:
                                btn = (int(update_box.cx), int(update_box.cy))
                            elif fight_box is not None:
                                btn = (int(fight_box.cx), int(fight_box.cy))
                            elif "gold unspent" in p_joined:
                                btn = (int(fw * 0.67), int(fh * 0.465))
                    if btn is not None:
                        feed.emit("ACTION", f"POPUP -> tapping confirm/Fight! @({btn[0]},{btn[1]})")
                        ctrl.click(*btn)
                        gestures += 1
                    idle_polls += 1
                    self._append_jsonl(
                        log_path, {"screen": "POPUP", "conf": round(conf, 3), "action": "popup_fight"}
                    )
                    if poll_delay_s > 0:
                        time.sleep(1.5)

                elif screen == ScreenState.BATTLE:
                    idle_polls = 0
                    last_unknown_act = ""
                    same_unknown_act_streak = 0
                    if battle_started_ts is None:
                        battle_started_ts = time.monotonic()
                    saw_battle_this_round = True
                    assessed_battle_this_round = False
                    extra_heart_taps_this_battle = 0
                    consecutive_shop_turns = 0
                    if (
                        poll_delay_s > 0
                        and last_battle_frame is not None
                        and getattr(last_battle_frame, "shape", None) == getattr(frame, "shape", None)
                        and float(np.abs(frame.astype(np.int16) - last_battle_frame.astype(np.int16)).mean()) < 1.2
                    ):
                        static_battle_polls += 1
                        if static_battle_polls >= 2:
                            fh_b, fw_b = int(frame.shape[0]), int(frame.shape[1])
                            # Defense-in-depth: before assuming a stray mid-battle tooltip, check
                            # whether OCR shows a Victory!/Defeat! post-battle button so a false
                            # BATTLE match can never trap the runner until round_watchdog.
                            escaped_pb = False
                            detect_boxes_b = getattr(self._recognizer.ocr_fn, "detect_boxes", None)
                            if detect_boxes_b is not None:
                                b_boxes = detect_boxes_b(frame)
                                b_joined = " ".join(b.text.lower() for b in b_boxes)
                                if any(
                                    k in b_joined
                                    for k in ("victory", "defeat", "bonus rounds", "your rewards")
                                ):
                                    pb_btn = next(
                                        (
                                            b
                                            for b in b_boxes
                                            if any(
                                                lbl in b.text.strip().lower()
                                                for lbl in ("next fight", "finish", "claim", "tap to continue")
                                            )
                                        ),
                                        None,
                                    )
                                    if pb_btn is not None:
                                        bx, by = int(pb_btn.cx), int(pb_btn.cy)
                                        feed.emit(
                                            "ACTION",
                                            f"BATTLE static screen is post-battle -> tapping '{pb_btn.text}' @({bx},{by})",
                                            level="warn",
                                        )
                                        ctrl.click(bx, by)
                                        gestures += 1
                                        static_battle_polls = 0
                                        escaped_pb = True
                                        self._append_jsonl(
                                            log_path,
                                            {
                                                "event": "battle_static_postbattle_escape",
                                                "match_idx": match_idx,
                                                "round_num": match_turns,
                                                "button": pb_btn.text,
                                            },
                                        )
                            if not escaped_pb:
                                # An accidental tooltip popup during BATTLE pauses the fight; tap safe border to dismiss it.
                                feed.emit(
                                    "ACTION",
                                    "BATTLE paused/static — tapping safe border to dismiss stray tooltip",
                                    level="warn",
                                )
                                ctrl.click(int(fw_b * 0.04), int(fh_b * 0.14))
                                gestures += 1
                                static_battle_polls = 0
                                self._append_jsonl(
                                    log_path,
                                    {"event": "battle_tooltip_dismissed", "match_idx": match_idx, "round_num": match_turns},
                                )
                    else:
                        static_battle_polls = 0
                    last_battle_frame = frame
                    if save_previews_dir is not None:
                        _save_preview(
                            frame, save_previews_dir / f"{hero.lower()}_m{match_idx}_late_battle.jpg"
                        )
                    self._append_jsonl(log_path, {"screen": "BATTLE", "conf": round(conf, 3)})
                    _sleep_until_next_battle_check(battle_started_ts, poll_delay_s)

                elif screen == ScreenState.POST_BATTLE:
                    detect_pb = getattr(self._recognizer.ocr_fn, "detect_boxes", None)
                    pb_boxes = detect_pb(frame) if detect_pb is not None else []
                    pb_joined = " ".join(b.text.lower() for b in pb_boxes)
                    if not assessed_battle_this_round:
                        pb_out = (
                            "WIN"
                            if ("victory" in pb_joined and "defeat" not in pb_joined)
                            else ("LOSS" if "defeat" in pb_joined else "UNKNOWN")
                        )
                        is_pb_match_end = any(k in pb_joined for k in ("finish", "claim"))
                        if _should_scrape_battle_stats(pb_out, is_pb_match_end):
                            capture_full_diag = pb_out != "WIN" or is_pb_match_end
                            if poll_delay_s > 0 and capture_full_diag:
                                end_frame, end_g = self._archive_fight_end(
                                    ctrl,
                                    save_dir=save_previews_dir,
                                    prefix=f"{hero.lower()}_m{match_idx}_r{max(1, match_turns)}",
                                    log_path=log_path,
                                    tracker=tracker,
                                    match_idx=match_idx,
                                    round_num=match_turns,
                                    outcome=pb_out,
                                )
                                gestures += end_g
                                if end_frame is not None:
                                    frame = end_frame
                            feed.emit(
                                "INSPECT",
                                f"POST_BATTLE ({pb_out}) -> opening Fight Statistics"
                                + (" & Items log" if capture_full_diag else " (fast Stats)"),
                            )
                            assessment, log_g = capture_and_assess_battle_log(
                                ctrl,
                                self._recognizer,
                                frame,
                                self._calibration,
                                outcome=pb_out,
                                capture_opponent=True,
                                save_opponent=capture_full_diag,
                                capture_items=capture_full_diag,
                                capture_opponent_items=False,
                                settle_delay_s=(0.55 if poll_delay_s > 0 else 0.0),
                                save_dir=save_previews_dir,
                                prefix=f"{hero.lower()}_m{match_idx}_r{max(1, match_turns)}",
                            )
                            assessed_battle_this_round = True
                            gestures += log_g
                            if assessment is not None:
                                last_battle_summary = assessment.summary_line
                                shop_action.record_battle_assessment(assessment.to_dict())
                                self._append_jsonl(
                                    log_path,
                                    {
                                        "event": "battle_log_assessment",
                                        "match_idx": match_idx,
                                        "round_num": match_turns,
                                        "is_match_end": is_pb_match_end,
                                        **assessment.to_dict(),
                                    },
                                )
                                feed.emit(
                                    "STATS",
                                    assessment.summary_line,
                                    level="ok" if assessment.outcome == "WIN" else "bad",
                                    meta={"outcome": assessment.outcome, "is_match_end": is_pb_match_end},
                                )
                                frame = ctrl.screencap()
                                pb_boxes = detect_pb(frame) if detect_pb is not None else []
                                pb_joined = " ".join(b.text.lower() for b in pb_boxes)
                        else:
                            assessed_battle_this_round = True
                            _record_banner_battle_outcome(pb_out, is_match_end=is_pb_match_end)
                        crafted_live = tracker.apply_pending_crafts(self._catalog)
                        if crafted_live:
                            self._append_jsonl(
                                log_path,
                                {
                                    "event": "live_crafts_applied",
                                    "match_idx": match_idx,
                                    "round_num": match_turns,
                                    "crafted": [
                                        {"ing_a": a, "ing_b": b, "result_id": r}
                                        for a, b, r in crafted_live
                                    ],
                                },
                            )
                            feed.emit(
                                "CRAFT",
                                "Applied post-battle crafts: "
                                + ", ".join(r for _, _, r in crafted_live),
                                level="ok",
                            )
                    hb_pb, h_uses_pb = detect_extra_heart_offer(pb_boxes)
                    if (
                        hb_pb is not None
                        and h_uses_pb > 0
                        and any(k in pb_joined for k in ("defeat", "victory", "finish", "next fight"))
                        and extra_heart_taps_this_battle < 2
                    ):
                        ctrl.click(hb_pb.cx, hb_pb.cy)
                        gestures += 1
                        extra_heart_taps_this_battle += 1
                        saw_battle_this_round = True
                        tracker.lives = min(5, tracker.lives + 1)
                        idle_polls = 0
                        self._append_jsonl(
                            log_path,
                            {
                                "event": "extra_heart_used",
                                "screen": "POST_BATTLE",
                                "match_idx": match_idx,
                                "round_num": match_turns,
                                "uses_before": h_uses_pb,
                            },
                        )
                        feed.emit(
                            "HEART",
                            f"Claimed free extra heart (Uses: {h_uses_pb}/2 -> {max(0, h_uses_pb - 1)}/2)",
                            level="ok",
                            meta={"screen": "POST_BATTLE", "uses_before": h_uses_pb},
                        )
                        round_start_ts = time.monotonic()
                        if poll_delay_s > 0:
                            time.sleep(1.0)
                        continue
                    btn = _button_center(cal, "next_round")
                    if btn is not None:
                        feed.emit("ACTION", f"POST_BATTLE -> tapping Next Round @({btn[0]},{btn[1]})")
                        ctrl.click(*btn)
                        gestures += 1
                    saw_battle_this_round = True
                    idle_polls = 0
                    self._append_jsonl(
                        log_path,
                        {"screen": "POST_BATTLE", "conf": round(conf, 3), "action": "next_round"},
                    )
                    if poll_delay_s > 0:
                        time.sleep(poll_delay_s)

                elif screen == ScreenState.MATCH_END:
                    detect_me = getattr(self._recognizer.ocr_fn, "detect_boxes", None)
                    me_boxes = detect_me(frame) if detect_me is not None else []
                    me_joined = " ".join(b.text.lower() for b in me_boxes)
                    if not assessed_battle_this_round:
                        me_out = (
                            "WIN"
                            if ("victory" in me_joined and "defeat" not in me_joined)
                            else ("LOSS" if "defeat" in me_joined else "UNKNOWN")
                        )
                        if _should_scrape_battle_stats(me_out, True):
                            if poll_delay_s > 0:
                                end_frame, end_g = self._archive_fight_end(
                                    ctrl,
                                    save_dir=save_previews_dir,
                                    prefix=f"{hero.lower()}_m{match_idx}_r{max(1, match_turns)}",
                                    log_path=log_path,
                                    tracker=tracker,
                                    match_idx=match_idx,
                                    round_num=match_turns,
                                    outcome=me_out,
                                )
                                gestures += end_g
                                if end_frame is not None:
                                    frame = end_frame
                            feed.emit("INSPECT", f"MATCH_END ({me_out}) -> opening Fight Statistics & Items log")
                            assessment, log_g = capture_and_assess_battle_log(
                                ctrl,
                                self._recognizer,
                                frame,
                                self._calibration,
                                outcome=me_out,
                                capture_opponent=True,
                                save_opponent=True,
                                capture_items=True,
                                capture_opponent_items=False,
                                settle_delay_s=(0.55 if poll_delay_s > 0 else 0.0),
                                save_dir=save_previews_dir,
                                prefix=f"{hero.lower()}_m{match_idx}_r{max(1, match_turns)}",
                            )
                            assessed_battle_this_round = True
                            saw_battle_this_round = True
                            gestures += log_g
                            if assessment is not None:
                                last_battle_summary = assessment.summary_line
                                shop_action.record_battle_assessment(assessment.to_dict())
                                self._append_jsonl(
                                    log_path,
                                    {
                                        "event": "battle_log_assessment",
                                        "match_idx": match_idx,
                                        "round_num": match_turns,
                                        "is_match_end": True,
                                        **assessment.to_dict(),
                                    },
                                )
                                feed.emit(
                                    "STATS",
                                    assessment.summary_line,
                                    level="ok" if assessment.outcome == "WIN" else "bad",
                                    meta={"outcome": assessment.outcome, "is_match_end": True},
                                )
                                frame = ctrl.screencap()
                                me_boxes = detect_me(frame) if detect_me is not None else []
                                me_joined = " ".join(b.text.lower() for b in me_boxes)
                        else:
                            assessed_battle_this_round = True
                            saw_battle_this_round = True
                            _record_banner_battle_outcome(me_out, is_match_end=True)
                    # Always claim free extra hearts (Uses: 2/2 or 1/2) BEFORE ending the match on Finish!
                    hb_me, h_uses_me = detect_extra_heart_offer(me_boxes)
                    if (
                        hb_me is not None
                        and h_uses_me > 0
                        and extra_heart_taps_this_battle < 2
                    ):
                        ctrl.click(hb_me.cx, hb_me.cy)
                        gestures += 1
                        extra_heart_taps_this_battle += 1
                        saw_battle_this_round = True
                        tracker.lives = min(5, tracker.lives + 1)
                        idle_polls = 0
                        self._append_jsonl(
                            log_path,
                            {
                                "event": "extra_heart_used",
                                "screen": "MATCH_END",
                                "match_idx": match_idx,
                                "round_num": match_turns,
                                "uses_before": h_uses_me,
                            },
                        )
                        feed.emit(
                            "HEART",
                            f"Claimed free extra heart before Finish (Uses: {h_uses_me}/2 -> {max(0, h_uses_me - 1)}/2)",
                            level="ok",
                            meta={"screen": "MATCH_END", "uses_before": h_uses_me},
                        )
                        round_start_ts = time.monotonic()
                        if poll_delay_s > 0:
                            time.sleep(1.0)
                        continue
                    matches += 1
                    match_end_seen = True
                    me_trophies = max(
                        int(getattr(tracker, "trophies", 0) or 0),
                        15 if match_outcome == "WIN" else 0,
                    )
                    _record_match_to_ledger(me_trophies, match_idx)
                    tracker.save_json(log_path.parent / f"{log_path.stem}_m{match_idx}_state.json")
                    if save_previews_dir is not None:
                        _save_preview(
                            frame, save_previews_dir / f"{hero.lower()}_m{match_idx}_summary.jpg"
                        )
                    btn = _button_center(cal, "continue") or _button_center(cal, "claim")
                    if btn is not None:
                        feed.emit("ACTION", f"MATCH_END -> tapping Continue/Claim @({btn[0]},{btn[1]})")
                        ctrl.click(*btn)
                        gestures += 1
                    self._append_jsonl(
                        log_path,
                        {
                            "screen": "MATCH_END",
                            "conf": round(conf, 3),
                            "matches_completed": matches,
                        },
                    )
                    if matches < max_matches:
                        match_idx += 1
                        match_turns = 0
                        random_hero_resolved = not is_random_hero_mode
                        if is_random_hero_mode:
                            active_hero = "ronan"
                        tracker = self._new_tracker(active_hero, live_start=True)
                        shop_action.set_hero(active_hero)
                        shop_action.set_tracker(tracker)
                    if poll_delay_s > 0:
                        time.sleep(poll_delay_s)

                else:
                    # Capture post-battle Fight Statistics once per battle before dismissing overlay.
                    pre_boxes_for_unk: list[Any] | None = None
                    if not assessed_battle_this_round:
                        detect_unk = getattr(self._recognizer.ocr_fn, "detect_boxes", None)
                        pre_boxes = detect_unk(frame) if detect_unk is not None else []
                        pre_boxes_for_unk = pre_boxes if detect_unk is not None else None
                        pre_joined = " ".join(b.text.lower() for b in pre_boxes)
                        is_pb_overlay = (
                            "fight statistics" not in pre_joined
                            and "bonus chest" not in pre_joined
                            and "victory chest" not in pre_joined
                            and any(k in pre_joined for k in ("victory", "defeat"))
                            and any(
                                k in pre_joined
                                for k in ("next fight", "finish", "get1", "get 1", "claim", "continue")
                            )
                        )
                        if is_pb_overlay:
                            pb_out = (
                                "WIN"
                                if ("victory" in pre_joined and "defeat" not in pre_joined)
                                else "LOSS"
                            )
                            is_unk_match_end = any(k in pre_joined for k in ("finish", "claim"))
                            if _should_scrape_battle_stats(pb_out, is_unk_match_end):
                                capture_full_unk = pb_out != "WIN" or is_unk_match_end
                                if poll_delay_s > 0 and capture_full_unk:
                                    end_frame, end_g = self._archive_fight_end(
                                        ctrl,
                                        save_dir=save_previews_dir,
                                        prefix=f"{hero.lower()}_m{match_idx}_r{max(1, match_turns)}",
                                        log_path=log_path,
                                        tracker=tracker,
                                        match_idx=match_idx,
                                        round_num=match_turns,
                                        outcome=pb_out,
                                    )
                                    gestures += end_g
                                    if end_frame is not None:
                                        frame = end_frame
                                        pre_boxes_for_unk = None
                                assessment, log_g = capture_and_assess_battle_log(
                                    ctrl,
                                    self._recognizer,
                                    frame,
                                    self._calibration,
                                    outcome=pb_out,
                                    capture_opponent=True,
                                    save_opponent=capture_full_unk,
                                    capture_items=capture_full_unk,
                                    capture_opponent_items=False,
                                    settle_delay_s=(0.55 if poll_delay_s > 0 else 0.0),
                                    save_dir=save_previews_dir,
                                    prefix=f"{hero.lower()}_m{match_idx}_r{max(1, match_turns)}",
                                )
                                assessed_battle_this_round = True
                                saw_battle_this_round = True
                                gestures += log_g
                                pre_boxes_for_unk = None
                                if assessment is not None:
                                    last_battle_summary = assessment.summary_line
                                    shop_action.record_battle_assessment(assessment.to_dict())
                                    self._append_jsonl(
                                        log_path,
                                        {
                                            "event": "battle_log_assessment",
                                            "match_idx": match_idx,
                                            "round_num": match_turns,
                                            "is_match_end": is_unk_match_end,
                                            **assessment.to_dict(),
                                        },
                                    )
                                    feed.emit(
                                        "STATS",
                                        assessment.summary_line,
                                        level="ok" if assessment.outcome == "WIN" else "bad",
                                        meta={"outcome": assessment.outcome, "is_match_end": is_unk_match_end},
                                    )
                                    frame = ctrl.screencap()
                                    pre_boxes_for_unk = None
                            else:
                                assessed_battle_this_round = True
                                saw_battle_this_round = True
                                _record_banner_battle_outcome(pb_out, is_match_end=is_unk_match_end)

                    loading_elapsed = (
                        (time.monotonic() - loading_since_ts)
                        if loading_since_ts is not None
                        else 0.0
                    )
                    act, is_end, ocr_texts = _handle_unknown_screen(
                        frame,
                        self._recognizer,
                        ctrl,
                        idle_polls + 1,
                        hero=hero,
                        allow_extra_heart=(extra_heart_taps_this_battle < 2),
                        loading_elapsed_s=loading_elapsed,
                        optional_update_dismiss_attempts=optional_update_dismiss_attempts,
                        precomputed_boxes=pre_boxes_for_unk,
                    )
                    if act == "cloud_sync_blocked_needs_human":
                        # KI-01: Stop instead of idling, so later fallback taps (neutral-bottom,
                        # stuck-OCR back) can never land on "Upload to cloud".
                        stop_reason = "cloud_sync_needs_human"
                        self._append_jsonl(
                            log_path,
                            {"event": "cloud_sync_needs_human", "screen": "UNKNOWN", "ocr_texts": ocr_texts},
                        )
                        feed.emit(
                            "ALERT",
                            "Choose Progress shown without a readable 'Get from cloud' button; stopping for a human (KI-01)",
                            level="bad",
                        )
                        break
                    if act == "loading_wait":
                        if loading_since_ts is None:
                            loading_since_ts = time.monotonic()
                    elif act != "unmatched_ocr":
                        loading_since_ts = None
                    if act == "dismiss_optional_update":
                        optional_update_dismiss_attempts += 1
                    elif act != "loading_wait":
                        optional_update_dismiss_attempts = 0
                    if act.startswith("ocr_tap:"):
                        if act == last_unknown_act:
                            same_unknown_act_streak += 1
                        else:
                            last_unknown_act = act
                            same_unknown_act_streak = 1
                        if same_unknown_act_streak >= 3 and poll_delay_s > 0:
                            # Repeated identical OCR tap produced no screen change (e.g. disabled grey button):
                            # escape via bottom-left Back -> top-left Back -> Battle tab instead of looping to loop_limit.
                            uh, uw = frame.shape[:2]
                            if same_unknown_act_streak == 3:
                                ctrl.click(int(uw * 0.082), int(uh * 0.960))
                            elif same_unknown_act_streak == 4:
                                ctrl.click(int(uw * 0.083), int(uh * 0.047))
                            else:
                                ctrl.click(int(uw * 0.500), int(uh * 0.953))
                            act = f"stuck_ocr_back:{same_unknown_act_streak}"
                            is_end = False
                            gestures += 1
                    else:
                        last_unknown_act = ""
                        same_unknown_act_streak = 0
                    if act and act != "unmatched_ocr" and not act.startswith("extra_heart:"):
                        joined_low = " ".join(str(t).lower() for t in (ocr_texts or []))
                        if any(k in joined_low for k in ("google play", "payment", "account")):
                            ocr_preview = "[redacted]"
                        else:
                            safe_parts = [
                                re.sub(
                                    r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b",
                                    "[email]",
                                    re.sub(r"\d{4,}", "[num]", str(t)),
                                )
                                for t in (ocr_texts or [])[:5]
                            ]
                            ocr_preview = " | ".join(safe_parts)
                        feed.emit(
                            "ACTION",
                            f"UNKNOWN screen -> {act}" + (f" (saw: {ocr_preview})" if ocr_preview else ""),
                            meta={"action": act, "idle_polls": idle_polls + 1},
                        )
                    if act.lower().startswith("ocr_tap:next fight"):
                        saw_battle_this_round = True
                        battle_started_ts = None
                    if act.startswith("extra_heart:"):
                        gestures += 1
                        idle_polls = 0
                        extra_heart_taps_this_battle += 1
                        saw_battle_this_round = True
                        tracker.lives = min(5, tracker.lives + 1)
                        self._append_jsonl(
                            log_path,
                            {
                                "event": "extra_heart_used",
                                "screen": "UNKNOWN",
                                "match_idx": match_idx,
                                "round_num": match_turns,
                                "action": act,
                                "ocr_texts": ocr_texts,
                            },
                        )
                        feed.emit(
                            "HEART",
                            f"Claimed free extra heart ({act})",
                            level="ok",
                            meta={"screen": "UNKNOWN", "action": act},
                        )
                        round_start_ts = time.monotonic()
                        if poll_delay_s > 0:
                            time.sleep(1.0)
                        continue
                    if act == "battle_in_progress":
                        if battle_started_ts is None:
                            battle_started_ts = time.monotonic()
                        saw_battle_this_round = True
                        idle_polls = 0
                        self._append_jsonl(
                            log_path,
                            {
                                "screen": "BATTLE",
                                "conf": round(conf, 3),
                                "action": "battle_in_progress",
                                "ocr_texts": ocr_texts,
                            },
                        )
                        _sleep_until_next_battle_check(battle_started_ts, poll_delay_s)
                        continue
                    if act == "relaunch_app":
                        # Reset round watchdog timer at most once per round across cold app relaunch
                        # (~20s Unity boot) so repeated relaunches can never mask a genuine hang.
                        if relaunch_resets_this_round < 1:
                            round_start_ts = time.monotonic()
                            relaunch_resets_this_round += 1
                        consecutive_shop_turns = 0
                        idle_polls = 0
                    else:
                        idle_polls += 1
                    if act == "unmatched_ocr" and idle_polls in (5, 10) and poll_delay_s > 0:
                        ctrl.start_app(
                            "com.rapidfiregames.backpackbrawl/com.unity3d.player.UnityPlayerActivity"
                        )
                        # PM-058: Bump round_start_ts at most once when relaunching from Android
                        # Launcher so the 130s Launcher wait doesn't starve Unity cold boot under
                        # the 420s round_watchdog before PM-035 can fire.
                        if idle_polls == 5 and relaunch_resets_this_round < 1:
                            round_start_ts = time.monotonic()
                            relaunch_resets_this_round += 1
                    if act.startswith(
                        (
                            "ocr_tap",
                            "relic",
                            "tap_neutral",
                            "cloud_sync",
                            "select_hero",
                            "battle_log",
                            "subscreen_back",
                        )
                    ):
                        gestures += 1
                    if act.startswith("relic") and save_previews_dir is not None:
                        _save_preview(
                            frame, save_previews_dir / f"{hero.lower()}_m{match_idx}_relic.jpg"
                        )
                    if is_end:
                        tracker.save_json(
                            log_path.parent / f"{log_path.stem}_m{match_idx}_state.json"
                        )
                        joined_ocr = " ".join(t.lower() for t in ocr_texts)
                        has_real_victory = (
                            "victory!" in joined_ocr
                            or ("victory" in joined_ocr and "victory bonus" not in joined_ocr)
                            or "survival" in joined_ocr
                        )
                        if "defeat" in joined_ocr:
                            match_outcome = "LOSS"
                        elif has_real_victory and match_turns >= 15 and match_outcome != "LOSS":
                            match_outcome = "WIN"
                            if 15 not in sent_milestones:
                                sent_milestones.add(15)
                                _send_trophy_milestone_sms(
                                    frame,
                                    15,
                                    match_idx,
                                    hero,
                                    save_previews_dir,
                                    milestone_sms_to,
                                    log_path,
                                    self._append_jsonl,
                                )
                        if not match_end_seen:
                            match_end_seen = True
                            if save_previews_dir is not None:
                                _save_preview(
                                    frame,
                                    save_previews_dir / f"{hero.lower()}_m{match_idx}_summary.jpg",
                                )
                            end_dest = round_email_to or (
                                milestone_sms_to if every_round_sms else None
                            )
                            if end_dest and (match_outcome != "WIN" or end_dest != milestone_sms_to):
                                out_dir_e = save_previews_dir or log_path.parent
                                jpg_e = out_dir_e / f"{hero.lower()}_m{match_idx}_summary.jpg"
                                end_body = (
                                    f"{hero.title()} Match {match_idx} finished after "
                                    f"{match_turns} rounds ({match_outcome})."
                                )
                                if last_battle_summary:
                                    end_body = f"{end_body} | Last fight: {last_battle_summary}"
                                _send_screencap_sms(
                                    frame=frame,
                                    jpg_path=jpg_e,
                                    subject=f"{hero.title()} M{match_idx} End ({match_outcome})",
                                    body=end_body,
                                    sms_to=end_dest,
                                    log_path=log_path,
                                    append_fn=self._append_jsonl,
                                    event_name="match_end_sms",
                                    extra={"match_idx": match_idx, "outcome": match_outcome},
                                    move_to_label_id=round_email_label if round_email_to else None,
                                )
                    Path("captures").mkdir(parents=True, exist_ok=True)
                    cv2.imwrite("captures/unknown_latest.png", frame)
                    if idle_polls in (1, 5, 10, 15):
                        cv2.imwrite(f"captures/unknown_{idle_polls}.png", frame)
                    self._append_jsonl(
                        log_path,
                        {
                            "screen": "UNKNOWN",
                            "conf": round(conf, 3),
                            "idle_polls": idle_polls,
                            "action": act,
                            "is_match_end": is_end,
                            "ocr_texts": ocr_texts,
                        },
                    )
                    if poll_delay_s > 0:
                        time.sleep(poll_delay_s)
        except KeyboardInterrupt:
            self._append_jsonl(log_path, {"event": "keyboard_interrupt", "turns": turns})

        self._append_jsonl(
            log_path,
            {
                "event": "live_stop",
                "turns_executed": turns,
                "matches_completed": matches,
                "gestures_count": gestures,
                "stop_reason": stop_reason or "loop_limit",
            },
        )
        reassessment_path: Path | None = None
        if poll_delay_s > 0 or reassess_every_matches > 0 or reassess_every_turns > 0:
            reassess = build_reassessment_report(
                log_path, stop_reason=stop_reason or "loop_limit"
            )
            out_dir = save_previews_dir or log_path.parent
            reassessment_path = save_reassessment_report(
                reassess, out_dir / "reassessment_report.json"
            )
            self._append_jsonl(
                log_path,
                {
                    "event": "periodic_reassessment_stop",
                    "stop_reason": reassess.stop_reason,
                    "reassessment_path": str(reassessment_path),
                    "recommended_fixes": reassess.recommended_fixes,
                },
            )
            feed.emit(
                "REASSESS",
                f"Stopped ({reassess.stop_reason}) · {reassess.matches_completed}m/{reassess.turns_executed}t · "
                f"max_trophies={reassess.max_trophies} · {reassess.battle_wins}W-{reassess.battle_losses}L · "
                f"avg_gold={reassess.avg_end_gold:.1f}g · storage={reassess.avg_storage_left:.1f}",
                meta={"max_trophies": reassess.max_trophies, "fixes": reassess.recommended_fixes},
            )
            print(reassess.format_summary(), flush=True)
        if poll_delay_s > 0 and matches > 0:
            try:
                from backpack_brawl_bot.sim.telemetry import calibrate_from_live_runs

                calibrate_from_live_runs(
                    runs_dir=self._runs_dir,
                    hero=hero,
                    include_active=True,
                    min_bot_version="0.9.19",
                )
            except Exception as exc:  # noqa: BLE001
                self._append_jsonl(
                    log_path,
                    {"event": "calibration_refresh_error", "error": str(exc)},
                )
        if audit_every_matches > 0 and matches > 0:
            # Periodic architecture & data-integrity audit every `audit_every_matches` completed runs.
            completed_logs = len(list(self._runs_dir.glob("run_*.jsonl")))
            if matches >= audit_every_matches or (completed_logs % audit_every_matches == 0):
                try:
                    from backpack_brawl_bot.automation.architecture_audit import (
                        run_architecture_and_data_audit,
                        save_architecture_audit,
                    )

                    audit_rep = run_architecture_and_data_audit()
                    json_p, md_p = save_architecture_audit(audit_rep, self._runs_dir / "audits")
                    self._append_jsonl(
                        log_path,
                        {
                            "event": "periodic_architecture_audit",
                            "healthy": audit_rep.healthy,
                            "blocking_issues": audit_rep.blocking_issues,
                            "missing_shape_count": audit_rep.missing_shape_count,
                            "review_model": audit_rep.review_model,
                            "implementation_model": audit_rep.implementation_model,
                            "json_path": str(json_p),
                            "md_path": str(md_p),
                        },
                    )
                    feed.emit(
                        "AUDIT",
                        f"Periodic audit {'PASS' if audit_rep.healthy else 'FAIL'} · "
                        f"shapes={audit_rep.verified_shape_count}/{audit_rep.total_items} · "
                        f"cache_corrupt={audit_rep.tooltip_cache_corrupt_count} · "
                        f"blocking={len(audit_rep.blocking_issues)}",
                        level="ok" if audit_rep.healthy else "bad",
                        meta={"md_path": str(md_p), "review_model": audit_rep.review_model},
                    )
                except Exception as exc:  # noqa: BLE001
                    self._append_jsonl(
                        log_path,
                        {"event": "periodic_architecture_audit_error", "error": str(exc)},
                    )
        return RunReport(
            mode="live",
            log_path=log_path,
            turns_executed=turns,
            matches_completed=matches,
            gestures_count=gestures,
            wins=wins,
            max_win_streak=max_win_streak,
            consecutive_wins=consecutive_wins,
            stop_reason=stop_reason or "loop_limit",
            reassessment_path=reassessment_path,
        )
