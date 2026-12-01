"""Structured game-mechanic rules ingested from Backpack Brawl wiki.gg guides."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

DEFAULT_WIKI_GUIDES_PATH = Path(__file__).resolve().parents[3] / "data" / "wiki_guides.json"


def load_wiki_guides(path: Path = DEFAULT_WIKI_GUIDES_PATH) -> dict[str, Any]:
    """Load the ingested wiki.gg guides JSON (`Basic_Guide`, `Community's_Guide`, etc.)."""
    return json.loads(path.read_text(encoding="utf-8"))


def reroll_cost(reroll_number: int) -> int:
    """Return exact gold cost for the Nth (1-indexed) shop reroll in a round.

    Per `Basic_Guide` (oldid=9564): 1st-5th = 1g, 6th-10th = 2g, 11th+ = 3g.
    """
    if reroll_number <= 5:
        return 1
    if reroll_number <= 10:
        return 2
    return 3


def sell_refund(original_cost: int) -> int:
    """Return sell refund gold: half original price rounded up (`Basic_Guide`)."""
    if original_cost <= 0:
        return 0
    return math.ceil(original_cost / 2)


def sale_price(original_cost: int) -> int:
    """Return on-sale item price: 33% off rounded up (`Basic_Guide`)."""
    if original_cost <= 0:
        return 0
    return math.ceil(original_cost * 2 / 3)
