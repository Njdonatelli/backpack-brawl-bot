"""BotRunner orchestrating dry-run and live MaaFramework execution."""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np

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
from backpack_brawl_bot.models import Catalog, HeroDef, ScreenState, load_heroes
from backpack_brawl_bot.state import PersistentBoardTracker
from backpack_brawl_bot.vision import BoardRecognizer, CalibrationConfig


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


def _handle_unknown_screen(
    frame: np.ndarray,
    recognizer: BoardRecognizer,
    ctrl: DeviceController,
    idle_polls: int,
) -> tuple[str, bool, list[str]]:
    """Use OCR on UNKNOWN screens to handle Loading, Cloud Sync, Relic picks, and modals.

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
    is_match_end = "next fight" not in joined and any(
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

    # 1. Loading / Connecting (no taps)
    if ("loading" in joined or "connecting" in joined) and not any(
        kw in joined for kw in ("get from cloud", "continue", "play", "claim")
    ):
        return "loading_wait", False, texts

    # 2. Cloud Sync (Choose Progress)
    if "get from cloud" in joined or ("choose progress" in joined and "cloud" in joined):
        for b in boxes:
            if "cloud" in b.text.lower():
                ctrl.click(b.cx, b.cy)
                return f"cloud_sync:{b.text}", False, texts

    # 3. Launcher / Off-app recovery
    if idle_polls >= 4 and any(
        kw in joined
        for kw in (
            "projectivy",
            "play store",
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
    if idle_polls >= 8 and not any(
        kw in joined for kw in ("loading", "connecting", "battle", "fight", "defeat", "victory")
    ):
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

    # 5. Priority OCR buttons (never tap "survival", ads, or real-money prices)
    for kw in (
        "finish",
        "claim",
        "collect",
        "end run",
        "leave",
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
        max_len = 22 if kw == "tap to continue" else 18
        pat = re.compile(rf"\b{re.escape(kw)}\b")
        for b in boxes:
            txt = b.text.strip()
            low = txt.lower()
            if (
                len(txt) <= max_len
                and "$" not in txt
                and not any(
                    bad in low for bad in ("survival", "buy", "gems", "pass", "watch ad")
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
    ) -> None:
        self._catalog = catalog
        self._calibration = calibration
        self._recognizer = recognizer
        self._runs_dir = runs_dir
        self._resource_dir = resource_dir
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
        poll_delay_s: float = 2.5,
    ) -> RunReport:
        """Run the bot loop against a live ADB device via MaaAdbController."""
        ctrl: DeviceController = controller or MaaAdbController(address=device_address)
        if not ctrl.connect():
            raise RuntimeError(f"Failed to connect to ADB device {device_address}")
        ctrl.start_app("com.rapidfiregames.backpackbrawl/com.unity3d.player.UnityPlayerActivity")
        if poll_delay_s > 0:
            time.sleep(2.0)

        log_path = self._new_log_path()
        self._append_jsonl(
            log_path,
            {
                "event": "live_start",
                "device": device_address,
                "hero": hero,
                "max_matches": max_matches,
                "max_turns": max_turns,
            },
        )

        tracker = self._new_tracker(hero, live_start=True)
        shop_action = BackpackShopTurnAction(
            recognizer=self._recognizer,
            catalog=self._catalog,
            calibration=self._calibration,
            controller=ctrl,
            max_shop_steps=14,
            settle_delay_s=0.6 if poll_delay_s > 0 else 0.0,
            hero=hero,
            tracker=tracker,
            hero_def=self._get_hero_def(hero),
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

        try:
            while matches < max_matches and turns < max_turns and idle_polls < max_idle_polls:
                frame = None
                for _sc_try in range(3):
                    try:
                        frame = ctrl.screencap()
                        break
                    except RuntimeError:
                        time.sleep(1.5)
                if frame is None:
                    idle_polls += 1
                    continue
                fh, fw = int(frame.shape[0]), int(frame.shape[1])
                cal = self._calibration.scale_to(fh, fw)
                screen, conf = self._recognizer.classify_screen(frame)

                if screen == ScreenState.HOME:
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
                            if (
                                target_win_streak > 0 and consecutive_wins >= target_win_streak
                            ) or (target_win_streak == 0 and matches >= max_matches):
                                break
                            match_idx += 1
                            match_turns = 0
                            match_outcome = "UNKNOWN"
                            match_end_seen = False
                            tracker = self._new_tracker(hero, live_start=True)
                            shop_action.set_tracker(tracker)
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
                    self._append_jsonl(
                        log_path,
                        {"screen": "HERO_SELECT", "conf": round(conf, 3), "hero": hero},
                    )
                    if poll_delay_s > 0:
                        time.sleep(poll_delay_s)

                elif screen == ScreenState.SHOP:
                    state = _recognize_game_state(self._recognizer, frame)
                    turns += 1
                    match_turns += 1
                    tracker.round_num = match_turns
                    state.round_num = match_turns
                    idle_polls = 0
                    if save_previews_dir is not None:
                        prefix = f"{hero.lower()}_m{match_idx}"
                        if match_turns == 1:
                            _save_preview(frame, save_previews_dir / f"{prefix}_r1_shop.jpg")
                        elif match_turns == 5:
                            _save_preview(frame, save_previews_dir / f"{prefix}_mid_shop.jpg")
                        detect_boxes = getattr(self._recognizer.ocr_fn, "detect_boxes", None)
                        if detect_boxes is not None:
                            top_txt = " ".join(
                                b.text.lower() for b in detect_boxes(frame[: int(fh * 0.45), :])
                            )
                            if "boon" in top_txt:
                                _save_preview(frame, save_previews_dir / f"{prefix}_boon.jpg")
                            elif "relic" in top_txt or "unique" in top_txt:
                                _save_preview(frame, save_previews_dir / f"{prefix}_relic.jpg")
                    summary = shop_action.execute_turn(
                        state, frame_shape=(fh, fw), initial_frame=frame
                    )
                    tracker.save_json(log_path.parent / f"{log_path.stem}_m{match_idx}_state.json")
                    gestures += int(summary.get("ops_count", 0))
                    self._append_jsonl(
                        log_path,
                        {"turn": turns, "mode": "live", "conf": round(conf, 3), **summary},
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
                            frame, self._recognizer, ctrl, idle_polls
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
                    if save_previews_dir is not None:
                        _save_preview(
                            frame, save_previews_dir / f"{hero.lower()}_m{match_idx}_late_battle.jpg"
                        )
                    self._append_jsonl(log_path, {"screen": "BATTLE", "conf": round(conf, 3)})
                    if poll_delay_s > 0:
                        time.sleep(max(2.5, poll_delay_s))

                elif screen == ScreenState.POST_BATTLE:
                    btn = _button_center(cal, "next_round")
                    if btn is not None:
                        ctrl.click(*btn)
                        gestures += 1
                    idle_polls = 0
                    self._append_jsonl(
                        log_path,
                        {"screen": "POST_BATTLE", "conf": round(conf, 3), "action": "next_round"},
                    )
                    if poll_delay_s > 0:
                        time.sleep(poll_delay_s)

                elif screen == ScreenState.MATCH_END:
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
                    act, is_end, ocr_texts = _handle_unknown_screen(
                        frame, self._recognizer, ctrl, idle_polls + 1
                    )
                    if act == "loading_wait":
                        idle_polls = min(idle_polls + 1, 2)
                    else:
                        idle_polls += 1
                    if act.startswith(("ocr_tap", "relic", "tap_neutral", "cloud_sync")):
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
                        if not match_end_seen:
                            match_end_seen = True
                            if save_previews_dir is not None:
                                _save_preview(
                                    frame,
                                    save_previews_dir / f"{hero.lower()}_m{match_idx}_summary.jpg",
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
            },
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
        )
