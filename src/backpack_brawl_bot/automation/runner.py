"""BotRunner orchestrating dry-run and live MaaFramework execution."""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from backpack_brawl_bot import __version__
from backpack_brawl_bot.automation.actions import (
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
from backpack_brawl_bot.automation.reassessment import (
    build_reassessment_report,
    save_reassessment_report,
)
from backpack_brawl_bot.automation.revenue_ledger import DailyRevenueState
from backpack_brawl_bot.automation.rewards import collect_home_rewards
from backpack_brawl_bot.automation.storage_vision import _is_storage_drawer_open
from backpack_brawl_bot.automation.thought_feed import ThoughtFeed
from backpack_brawl_bot.models import Catalog, HeroDef, ScreenState, load_heroes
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


def _detect_android_anr_dismiss_point(
    frame: np.ndarray, ocr_fn: Any
) -> tuple[int, int, str] | None:
    """Detect a blocking Android system ANR/crash modal overlaid on any game screen.

    Fast-gated (<0.2ms) by checking for a bright neutral-white Material card across the
    center band so normal dark-UI gameplay frames pay zero OCR overhead.
    """
    if frame is None or frame.ndim != 3:
        return None
    fh, fw = int(frame.shape[0]), int(frame.shape[1])
    if fh < 100 or fw < 100:
        return None
    band = frame[int(fh * 0.42) : int(fh * 0.58), int(fw * 0.12) : int(fw * 0.88)]
    if band.size == 0:
        return None
    min_c = band.min(axis=2)
    max_c = band.max(axis=2)
    white_frac = float(((min_c >= 215) & ((max_c - min_c) <= 25)).mean())
    if white_frac < 0.55:
        return None

    detect_boxes = getattr(ocr_fn, "detect_boxes", None)
    if detect_boxes is None:
        return None
    boxes = [b for b in detect_boxes(frame) if fh * 0.34 <= b.cy <= fh * 0.68]
    if not boxes:
        return None
    joined = " ".join(b.text.strip().lower() for b in boxes)
    is_anr = (
        "isn't responding" in joined
        or "not responding" in joined
        or ("close app" in joined and "wait" in joined)
        or "keeps stopping" in joined
    )
    if not is_anr:
        return None

    prefer = ("close app", "ok") if "keeps stopping" in joined else ("wait", "close app", "ok")
    for target in prefer:
        for b in boxes:
            if b.text.strip().lower() == target or target in b.text.strip().lower():
                return int(b.cx), int(b.cy), target
    return None


def _handle_unknown_screen(
    frame: np.ndarray,
    recognizer: BoardRecognizer,
    ctrl: DeviceController,
    idle_polls: int,
    hero: str = "ronan",
    allow_extra_heart: bool = True,
) -> tuple[str, bool, list[str]]:
    """Use OCR on UNKNOWN screens to handle Loading, Cloud Sync, Extra Hearts, Relic picks, and modals.

    Returns `(action_taken, is_match_end_signal, ocr_texts)`.
    """
    detect_boxes = getattr(recognizer.ocr_fn, "detect_boxes", None)
    if detect_boxes is None:
        return "none", False, []

    boxes = detect_boxes(frame)
    texts = [b.text for b in boxes[:12]]
    if not boxes:
        if idle_polls >= 6:
            h, w = frame.shape[:2]
            ctrl.click(int(w * 0.5), int(h * 0.86))
            return "tap_neutral_bottom", False, texts
        return "no_ocr_text", False, texts

    joined = " ".join(b.text.lower() for b in boxes)

    # 0. Safety exit if left on the Fight Statistics screen.
    if "fight statistics" in joined:
        h, w = frame.shape[:2]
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
    ) and not any(k in joined for k in ("fight!", "next fight", "trophies", "defeat!", "victory!")):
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
    # and never force-relaunch on the passive "Stuck loading?" help footer before SwiftShader has had
    # ~3 minutes (idle_polls >= 35) to finish unpacking Unity assets (~165s cold boot on swiftshader).
    is_splash = ("azur" in joined and "rapidfire" in joined) or ("rapidfire" in joined and "games" in joined)
    if (is_splash or "loading" in joined or "connecting" in joined) and not any(
        kw in joined for kw in ("get from cloud", "upload to cloud", "continue", "play", "claim")
    ):
        if ("stuck loading" in joined and idle_polls >= 35) or idle_polls >= 50:
            if hasattr(ctrl, "stop_app"):
                ctrl.stop_app("com.rapidfiregames.backpackbrawl")
                time.sleep(1.0)
            ctrl.start_app("com.rapidfiregames.backpackbrawl/com.unity3d.player.UnityPlayerActivity")
            return "relaunch_app", False, texts
        return "loading_wait", False, texts

    # 2. Cloud Sync (Choose Progress) — click the button, not the column header
    if "get from cloud" in joined or "upload to cloud" in joined or (
        "choose progress" in joined and "cloud" in joined
    ):
        for btn_kw in ("upload to cloud", "get from cloud"):
            for b in boxes:
                if btn_kw in b.text.lower():
                    ctrl.click(b.cx, b.cy)
                    return f"cloud_sync:{b.text}", False, texts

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

    # 3b. Post-battle Board Review / inspection screen (non-zero timer e.g. "22.4s" + HP/stamina "/"
    # bars, NOT the "0.0s"/"0.0x" pre-battle VS splash, and no Victory/Defeat/Next fight overlay)
    # -> tap top-left Back Arrow to return to round summary.
    timer_m = re.search(r"\b(\d+\.\d+)s\b", joined)
    if (
        idle_polls >= 2
        and timer_m is not None
        and float(timer_m.group(1)) > 0.0
        and "0.0x" not in joined
        and "/" in joined
        and not any(
            kw in joined for kw in ("fight!", "gold", "next fight", "finish", "defeat", "victory")
        )
    ):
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
        device_address: str = "emulator-5554",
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
        thought_feed: ThoughtFeed | None = None,
        device_supervisor: DeviceHealthAdapter | None = None,
    ) -> RunReport:
        """Run the bot loop against a live ADB device via MaaAdbController."""
        if hero.strip().lower() == "auto":
            ledger_init = DailyRevenueState.load(self._runs_dir / "daily_revenue_state.json")
            owned = load_owned_heroes(Path("data/unlocked_heroes.json"))
            recs = recommend_ladder_hero(owned, ledger_init.active_quests, preferred_hero="ronan")
            hero = recs[0].hero if recs else "ronan"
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

        tracker = self._new_tracker(hero, live_start=True)
        shop_action = BackpackShopTurnAction(
            recognizer=self._recognizer,
            catalog=self._catalog,
            calibration=self._calibration,
            controller=ctrl,
            max_shop_steps=14,
            settle_delay_s=0.3 if poll_delay_s > 0 else 0.0,
            hero=hero,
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
        consecutive_screencap_fails = 0
        consecutive_anr = 0
        anr_timestamps: list[float] = []
        healthy_screen_streak = 0
        last_shop_unlocked = 0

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
                    except RuntimeError:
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
                    limit_s = max(300.0, 2.2 * baseline_avg)
                    eff_limit_s = limit_s
                    if screen == ScreenState.BATTLE or (
                        saw_battle_this_round
                        and screen in (ScreenState.POST_BATTLE, ScreenState.MATCH_END, ScreenState.UNKNOWN)
                    ):
                        # SwiftShader battles (~230s) + Fight Statistics capture (~60s) + post-battle
                        # transitions (~50s) can exceed 335s; grant a 420s ceiling so live post-battle
                        # progress is never aborted on Next fight / Victory! / Defeat!.
                        eff_limit_s = max(limit_s + 120.0, 420.0)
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
                                    "match_turns": match_turns,
                                    "matches_completed": matches,
                                    "wins": wins,
                                    "consecutive_wins": consecutive_wins,
                                    "max_win_streak": max_win_streak,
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
                            tracker = self._new_tracker(hero, live_start=True)
                            shop_action.set_tracker(tracker)
                    # Sweep due/badged Home revenue surfaces (Chests, Endless Riches, Quests, Yule/Advent,
                    # Store Free Gift + Coin Daily Deals, Wild Garden, Relic Mining, Events, Pass, Guilds)
                    # at session start & between matches — strictly zero real-money / zero gem spend.
                    if (
                        collect_rewards
                        and poll_delay_s > 0
                        and match_turns == 0
                        and (time.monotonic() - last_rewards_sweep_ts) >= max(0.0, rewards_cooldown_s)
                    ):
                        if daily_revenue:
                            rev_cfg = DailyRevenueConfig(
                                max_sweep_s=110.0,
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
                                max_sweep_s=75.0,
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
                    top_hs_ok = any(
                        hero.lower() in b.text.lower() for b in hs_boxes if b.cy < fh * 0.28
                    )
                    if not top_hs_ok:
                        ocr_tile = next(
                            (
                                b
                                for b in hs_boxes
                                if hero.lower() in b.text.lower() and b.cy >= fh * 0.35
                            ),
                            None,
                        )
                        if ocr_tile is not None:
                            ctrl.click(int(ocr_tile.cx), int(ocr_tile.cy))
                            gestures += 1
                        else:
                            hero_btn = _button_center(cal, f"hero_{hero.lower()}")
                            if hero_btn is not None:
                                ctrl.click(*hero_btn)
                                gestures += 1
                        if poll_delay_s > 0:
                            time.sleep(0.5)
                    play_btn = _button_center(cal, "hero_play")
                    if play_btn is not None:
                        ctrl.click(*play_btn)
                        gestures += 1
                    idle_polls = 0
                    round_start_ts = time.monotonic()
                    self._append_jsonl(
                        log_path,
                        {"screen": "HERO_SELECT", "conf": round(conf, 3), "hero": hero},
                    )
                    if poll_delay_s > 0:
                        time.sleep(poll_delay_s)

                elif screen == ScreenState.SHOP:
                    was_after_battle = saw_battle_this_round
                    if saw_battle_this_round:
                        dur = time.monotonic() - round_start_ts
                        if 3.0 <= dur <= 300.0:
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
                        ctrl.click(*close_btn)
                        gestures += 1
                        time.sleep(0.6)
                        closed_frame = ctrl.screencap()
                        if closed_frame is not None:
                            frame = closed_frame
                            fh, fw = int(frame.shape[0]), int(frame.shape[1])
                            cal = self._calibration.scale_to(fh, fw)
                    state = _recognize_game_state(self._recognizer, frame)
                    if poll_delay_s > 0 and len(state.shop_offers) < 2:
                        time.sleep(1.0)
                        retry_frame = ctrl.screencap()
                        if retry_frame is not None:
                            retry_state = _recognize_game_state(self._recognizer, retry_frame)
                            if retry_state.screen == ScreenState.SHOP and len(retry_state.shop_offers) >= len(state.shop_offers):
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
                                    state = _recognize_game_state(self._recognizer, frame)
                                    cur_shop_unlocked = confirm_unlocked
                                elif confirm_unlocked > cur_shop_unlocked:
                                    # Confirmation frame recovered from transient occlusion; adopt it so
                                    # the turn runs on the real board and last_shop_unlocked isn't poisoned.
                                    frame = confirm_frame
                                    fh, fw = int(frame.shape[0]), int(frame.shape[1])
                                    cal = self._calibration.scale_to(fh, fw)
                                    state = _recognize_game_state(self._recognizer, frame)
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
                        tracker = self._new_tracker(hero, live_start=True)
                        shop_action.set_tracker(tracker)
                    turns += 1
                    match_turns += 1
                    tracker.round_num = match_turns
                    state.round_num = match_turns
                    idle_polls = 0
                    round_dest = round_email_to or (milestone_sms_to if every_round_sms else None)
                    shop_trophies = _read_shop_trophies(frame, self._recognizer)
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
                    summary = shop_action.execute_turn(
                        state, frame_shape=(fh, fw), initial_frame=frame
                    )
                    eff_unlocked = max(cur_shop_unlocked, int(summary.get("unlocked_cells") or 0))
                    if eff_unlocked >= 8:
                        last_shop_unlocked = eff_unlocked
                    tracker.save_json(log_path.parent / f"{log_path.stem}_m{match_idx}_state.json")
                    gestures += int(summary.get("ops_count", 0))
                    self._append_jsonl(
                        log_path,
                        {"turn": turns, "mode": "live", "conf": round(conf, 3), **summary},
                    )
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

                elif screen == ScreenState.POPUP:
                    if idle_polls >= 2:
                        detect_boxes = getattr(self._recognizer.ocr_fn, "detect_boxes", None)
                        if detect_boxes is not None:
                            boxes = detect_boxes(frame)
                            joined_p = " ".join(b.text.lower() for b in boxes)
                            if "play offline" in joined_p:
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
                    if idle_polls >= 5:
                        action_tag, _ended_by_ocr, _texts = _handle_unknown_screen(
                            frame, self._recognizer, ctrl, idle_polls, hero=hero
                        )
                        self._append_jsonl(
                            log_path,
                            {
                                "screen": "POPUP_FALLBACK",
                                "conf": round(conf, 3),
                                "idle_polls": idle_polls,
                                "action": action_tag,
                            },
                        )
                        if action_tag.startswith("ocr_tap:"):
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
                            if update_box is not None:
                                btn = (int(update_box.cx), int(update_box.cy))
                            elif fight_box is not None:
                                btn = (int(fight_box.cx), int(fight_box.cy))
                            elif "gold unspent" in p_joined:
                                btn = (int(fw * 0.67), int(fh * 0.465))
                    if btn is not None:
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
                            # An accidental tooltip popup during BATTLE pauses the fight; tap safe border to dismiss it.
                            fh_b, fw_b = int(frame.shape[0]), int(frame.shape[1])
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
                    if poll_delay_s > 0:
                        time.sleep(max(1.2, poll_delay_s * 0.6))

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
                        if poll_delay_s > 0:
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
                        assessment, log_g = capture_and_assess_battle_log(
                            ctrl,
                            self._recognizer,
                            frame,
                            self._calibration,
                            outcome=pb_out,
                            capture_opponent=True,
                            save_opponent=True,
                            settle_delay_s=(0.55 if poll_delay_s > 0 else 0.0),
                            save_dir=save_previews_dir,
                            prefix=f"{hero.lower()}_m{match_idx}_r{max(1, match_turns)}",
                        )
                        assessed_battle_this_round = True
                        gestures += log_g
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
                        if assessment is not None:
                            last_battle_summary = assessment.summary_line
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
                        assessment, log_g = capture_and_assess_battle_log(
                            ctrl,
                            self._recognizer,
                            frame,
                            self._calibration,
                            outcome=me_out,
                            capture_opponent=True,
                            save_opponent=True,
                            settle_delay_s=(0.55 if poll_delay_s > 0 else 0.0),
                            save_dir=save_previews_dir,
                            prefix=f"{hero.lower()}_m{match_idx}_r{max(1, match_turns)}",
                        )
                        assessed_battle_this_round = True
                        saw_battle_this_round = True
                        gestures += log_g
                        if assessment is not None:
                            last_battle_summary = assessment.summary_line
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
                    tracker.save_json(log_path.parent / f"{log_path.stem}_m{match_idx}_state.json")
                    if save_previews_dir is not None:
                        _save_preview(
                            frame, save_previews_dir / f"{hero.lower()}_m{match_idx}_summary.jpg"
                        )
                    btn = _button_center(cal, "continue") or _button_center(cal, "claim")
                    if btn is not None:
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
                        tracker = self._new_tracker(hero, live_start=True)
                        shop_action.set_tracker(tracker)
                    if poll_delay_s > 0:
                        time.sleep(poll_delay_s)

                else:
                    # Capture post-battle Fight Statistics once per battle before dismissing overlay.
                    if not assessed_battle_this_round:
                        detect_unk = getattr(self._recognizer.ocr_fn, "detect_boxes", None)
                        pre_boxes = detect_unk(frame) if detect_unk is not None else []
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
                            if poll_delay_s > 0:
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
                            assessment, log_g = capture_and_assess_battle_log(
                                ctrl,
                                self._recognizer,
                                frame,
                                self._calibration,
                                outcome=pb_out,
                                capture_opponent=True,
                                save_opponent=True,
                                settle_delay_s=(0.55 if poll_delay_s > 0 else 0.0),
                                save_dir=save_previews_dir,
                                prefix=f"{hero.lower()}_m{match_idx}_r{max(1, match_turns)}",
                            )
                            assessed_battle_this_round = True
                            saw_battle_this_round = True
                            gestures += log_g
                            if assessment is not None:
                                last_battle_summary = assessment.summary_line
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

                    act, is_end, ocr_texts = _handle_unknown_screen(
                        frame,
                        self._recognizer,
                        ctrl,
                        idle_polls + 1,
                        hero=hero,
                        allow_extra_heart=(extra_heart_taps_this_battle < 2),
                    )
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
                    if act.lower().startswith("ocr_tap:next fight"):
                        saw_battle_this_round = True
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
