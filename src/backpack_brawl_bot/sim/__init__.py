"""Virtual testing engine: combat simulator, rank-tiered ghost boards, and match engine."""

from backpack_brawl_bot.sim.combat import (
    DEFAULT_DT,
    FATIGUE_START_SECONDS,
    MAX_COMBAT_SECONDS,
    CombatEvent,
    CombatResult,
    simulate_combat,
)
from backpack_brawl_bot.sim.engine import (
    BatchReport,
    CompareReport,
    MatchResult,
    RoundTrace,
    StrategyConfig,
    VirtualMatchEngine,
)
from backpack_brawl_bot.sim.ghosts import (
    RANK_PROFILES,
    GhostBoard,
    RankProfile,
    RankTier,
    generate_ghost_board,
    get_rank_profile,
)

__all__ = [
    "DEFAULT_DT",
    "FATIGUE_START_SECONDS",
    "MAX_COMBAT_SECONDS",
    "RANK_PROFILES",
    "BatchReport",
    "CombatEvent",
    "CombatResult",
    "CompareReport",
    "GhostBoard",
    "MatchResult",
    "RankProfile",
    "RankTier",
    "RoundTrace",
    "StrategyConfig",
    "VirtualMatchEngine",
    "generate_ghost_board",
    "get_rank_profile",
    "simulate_combat",
]
