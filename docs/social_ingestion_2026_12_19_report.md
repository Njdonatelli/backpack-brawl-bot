# Backpack Brawl Bot — Social Ingestion Report (YouTube + TikTok, 2026-12-19)

**→ Verdict: KEEP (small, no regressions).** 10 table-driven SSOT upgrades from **36 verified ranked YouTube runs across 14 NEW channels** plus 1 Tier-1 split-brain fix (`SB-01`). 150-match offline Diamond benchmark: **🏆 4.66 → 🏆 4.75** (+🏆 0.09/match), wins **21/150 → 21/150** (flat). Gains on Dorf (+🏆 0.40), Enoch (+🏆 0.34) and Buzz (+🏆 0.20). The other 7 heroes stayed flat, with 0 regressions.

**→ Fixed 2 pre-existing test failures:** both `tests/test_strategy.py` Enoch failures (Banana junk, Traveler's Hat Tier-A) now pass. All 92 targeted tests pass.

**→ TikTok gave nothing usable:** 0 verified ranked Backpack Brawl videos `>= 2026-06-19` across 7 creators. All ranked signal in June–Dec 2026 is on YouTube.

> [!WARNING]
> Offline sim only. No live tablet run was done (no `bbb.exe`, no `adb input`). The win count did not move, so the trophy lift is directional. It is not statistically significant at `n = 15` per hero.

## 1. Sources

### YouTube: 14 NEW channels, 36 ranked runs (2026-06-19 .. 2026-12-18)

**Funnel:** 115 new channels screened → 23 active → 139 date-verified uploads → 40 analyzed → **36 ranked** (4 PvE/update videos rejected). **0 overlap** with the 6 already-ingested channels or the 351 manifest video IDs (verifier #13 re-checked all 36 live with `yt-dlp`).

| Channel | Ranked runs | Heroes |
|---|---:|---|
| Backpack Brawl - Alololololol (`@backpackerbrawler`) | 11 | Buzz, Chana, Dorf, Enoch, Pepper, Ronan, Skara |
| Oyuncanavar1_the_mean (`@thew4nwa4n`) | 8 | Chana, Nymphedora, Pepper |
| TerapyST, RememberMe, Tio Phil, Владимир Букша | 3 / 2 / 2 / 2 | Nymphedora, Sage, Skara, Chana, Ronan, Maximus, Mycella |
| 8 single-run channels (Listlessh, Sanya, TATUBBER, Tezeruu, Молодой Жук, กตว., ดรีมมิ่ง เกมเมอร์, 액칼) | 8 | Nymphedora, Fern, Skara, Mycella, Enoch, Pepper |

**Hero coverage:** Pepper 6, Chana 5, Nymphedora 4, Enoch 4, Mycella 4, Skara 4, Ronan 3, Buzz 2, Dorf 1, Maximus 1, Sage 1, Fern 1. **Zahir: 0** new-channel ranked runs since the cutoff, so there are no new Zahir rules.

Full index: [yt_findings.md](file:///C:/Users/nicol/.gemini/antigravity/brain/fbf52336-e6ec-483a-8128-70e5c5dce49c/scratch/yt_findings.md).

### TikTok: access and block audit

**→ 82 handles probed** via `yt-dlp`, **7 Backpack Brawl creators** found (5 new, 2 that duplicate excluded YouTube channels: `@twofacedmanx.game` = `@twofacedx`, `@rarecroqs`). There are 135 Backpack Brawl videos all-time, and **0 since 2026-06-19** (newest new-creator upload is 2026-01-27). The tag `#backpackbrawl` has 362 posts all-time.

**→ Blocked routes stopped cleanly with zero bypass:** the tag/discover web feeds, DDG bot challenge, Brave 429, Mojeek/Ecosia/Reddit 403. Details: [tiktok_findings.md](file:///C:/Users/nicol/.gemini/antigravity/brain/fbf52336-e6ec-483a-8128-70e5c5dce49c/scratch/tiktok_findings.md).

## 2. Four Required Artifacts

**1 → Evidence Ledger:** [social_ingestion_2026_12_19_bundle.json](file:///C:/Users/nicol/GitHub/backpack-brawl-bot/docs/social_ingestion_2026_12_19_bundle.json). 12 claims (Tier 1: 1, Tier 2: 11; `VERIFIED=12`, `UNVERIFIED=0`, `CONFLICT=0`), 10 proposals, 5 safety invariants, 1,200 ground-truth entities. Hypotheses I didn't implement sit in `deferred_hypotheses_not_in_ledger`, outside the claim set.

**2 → Audit Report (`audit_evidence.py --ground-truth`):** **`READY`**. 0 schema errors, 0 ghost IDs, 0 conflicts. Output: `scratch/audit_social_2026_12_19.json`.

**3 → Drift Report (`check_policy_drift.py --target-dir src`):** **`CLEAN`**. 10 proposals, 10 implemented rules verified in live AST, 5 invariants preserved, 0 findings. Output: `scratch/drift_social_2026_12_19.json`.

**4 → Evaluation Delta (150 matches, `diamond`, `base_seed=4200`, `use_cpsat=False`):**

| Hero | Wins before → after | 🏆 before → after | Δ 🏆 |
|---|---|---|---:|
| dorf | 0/15 → 0/15 | 🏆 4.07 → 🏆 4.47 | +🏆 0.40 |
| enoch | 6/15 → 6/15 | 🏆 6.73 → 🏆 7.07 | +🏆 0.34 |
| buzz | 2/15 → 2/15 | 🏆 5.60 → 🏆 5.80 | +🏆 0.20 |
| other 7 (ronan, mycella, zahir, pepper, nymphedora, chana, skara) | unchanged | unchanged | 0.00 |
| **TOTAL** | **21/150 → 21/150** | **🏆 4.66 → 🏆 4.75** | **+🏆 0.09** |

Before/after files: `scratch/bench_before_2026_12_19.json`, `scratch/bench_after_2026_12_19.json`. The before run exactly reproduces the 2026-12-18 "after" numbers, so the baseline is stable.

## 3. Upgrades Applied (all table-driven, no new control flow)

**sp-01 → SB-01 Enoch split-brain fixed** (`hero_policy.py` + `hero_strategy.py`). `banana` added to `_ENOCH_JUNK_WORDS` with cap `0`. `traveler's hat` removed from both `_ENOCH_TIER_A` copies. Shop, board and Storage now agree with Nick's live rule ("Enoch does not need bananas"). Ronan Banana is unaffected.

**sp-02..07 → `_HERO_YOUTUBE_TIER_S` expanded:**
- Pepper +3 items: Charcuterie Shield, Spirit Biscuit, Ratomelon
- Nymphedora +2 items: Stalker's Shiv, Dragonfang
- Chana +3 items: Book of Everlasting Flame, Mana Strudel, Hungry Wand
- **New Skara entry**, 6 items: Main Event Maul, Champion's Laurels, Blooddrinker, Crowdpleaser's Crusher, Chained Twin Choppers, Performance Potion
- **New Buzz entry**, 8 items: Starwing, Buzzing Bungalow, Queen, Champion and Worker Bee, Red Widow, Brainsquasher, Stingtrap
- **New Dorf entry**, 3 items: Dark Iron Anvil, Crystal Golem, Mining Helmet. Dorf's own profile branch now reads this table too.

**sp-08 → `_HERO_RELIC_UNIQUE_BONUSES`:** new entries for Chana (Frostbite Ring, Spirit Biscuit), Skara (Champion's Laurels) and Buzz (Buzzing Bungalow). These were the heroes with zero entries. Added boosts for Pepper (Charcuterie Shield, Spirit Biscuit), Enoch (Bloodsucker's Visage), Nymphedora (Rat King's Crown) and Dorf (Dark Iron Anvil).

**sp-09 → `_TRAP_RELIC_UNIQUE_PENALTIES`:** Chana now skips Siphoning Chalice (-8.0).

**sp-10 → `_HERO_EXTRA_BOONS`:**
- Chana Snowballer: weight 10.5, which nets +5.5 after the universal `snowball` -5.0 substring penalty
- Mycella Borrowed Vigor: +5.0
- Buzz Pantry Power: +4.5

## 4. Deferred (not implemented, by design)

**→ Patch 8.1 2x craft-component shop weighting (YT-NEW-01):** only one source, a Mythic 311 commentary. Needs patch-note confirmation before a shop-planner change.

**→ R6–R11 starter and crutch sell-off timing (Pepper, Chana, Mycella, Dorf):** lives in `automation/storage_ops.py` sell paths. That is out of solver-table scope and close to spend paths.

**→ Nymphedora Rat King's Crown pivot and Skara single-Bandage R1–R5 rule:** both need conditional placement or storage logic, and each rests on a single run.

**→ Conflicts left unchanged:** Skara `dragonscale cuirass` (-9.0) and Mycella `axolotl familiar` (-8.0) trap penalties disagree with one 14–15T run each. They need more samples.

**→ Why most heroes didn't move:** the offline sim uses the shop scorer, but it doesn't appear to exercise Relic/Unique/Boon picks (not checked). That would explain flat results for Chana, Pepper, Mycella, Nymphedora and Skara despite the new tables. Their biggest sim bottleneck is stamina starvation (🫀 losses from 43.9–77.9 starved ticks), which these tables don't address.

## 5. Verification and Safety

**→ Lint:** `ruff check --no-cache` passes on `hero_strategy.py`, `hero_policy.py` and `tests/test_social_ingestion_2026_12_19.py`.

**→ Tests:** **92/92 passed** across `test_social_ingestion_2026_12_19.py` (5 new), `test_strategy.py`, `test_youtube_ingestion_2026_12.py`, `test_hero_strategy.py`, `test_board_ev.py`, `test_video_intelligence_upgrades.py`, `test_architecture_audit_and_policy.py`, `test_safety_and_policy_guards.py`, `test_compiled_catalog.py`, `test_solver.py` and `test_intelligence_upgrades.py`.

**→ Invariants:** no gem or money spend paths touched. `solver/macro_director.py` is untouched: last written 2026-12-12, and its git diff is pre-existing work from another session. No commits, no pushes, no `bbb.exe`, no `adb input`.

**→ Not checked:** a live tablet run, and whether the sim engine scores Relic/Unique/Boon choices.
