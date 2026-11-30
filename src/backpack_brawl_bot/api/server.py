"""Stdlib ThreadingHTTPServer + Pydantic JSON REST API for Backpack Brawl Bot."""

from __future__ import annotations

import inspect
import json
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, urlparse

from pydantic import BaseModel, Field, ValidationError

from backpack_brawl_bot.models import (
    Coord,
    GridState,
    PlacedItem,
)
from backpack_brawl_bot.sim.engine import StrategyConfig, VirtualMatchEngine
from backpack_brawl_bot.sim.optimizer import replay_tracker_snapshot
from backpack_brawl_bot.solver import PlacementSolver, compute_board_stats


class SolveRequest(BaseModel):
    """Request body for `POST /solve`."""

    grid: GridState | None = None
    items: list[str] = Field(default_factory=list)
    rows: int = 7
    cols: int = 9
    unlocked_mask: list[list[bool]] | None = None
    hero: str | None = None
    time_limit_s: float = Field(default=0.5, gt=0.0, le=10.0)
    num_search_workers: int = Field(default=1, ge=1, le=8)
    use_stamina_guard: bool = True
    stamina_overdraft_penalty: float = 18.0


class SimulateRequest(BaseModel):
    """Request body for `POST /simulate`."""

    hero: str = "enoch"
    rank: str = "heroic"
    n_matches: int = Field(default=20, ge=1, le=500)
    base_seed: int = 42
    strategy: StrategyConfig = Field(default_factory=StrategyConfig)
    include_sample_trace: bool = False


class CompareRequest(BaseModel):
    """Request body for `POST /compare`."""

    hero: str = "enoch"
    rank: str = "heroic"
    n_matches: int = Field(default=20, ge=1, le=500)
    base_seed: int = 42
    strategy_a: StrategyConfig = Field(
        default_factory=lambda: StrategyConfig(name="cpsat", use_cpsat=True)
    )
    strategy_b: StrategyConfig = Field(
        default_factory=lambda: StrategyConfig(name="greedy", use_cpsat=False)
    )


class ReplayRequest(BaseModel):
    """Request body for `POST /replay`."""

    snapshot_path: str | None = None
    snapshot: dict[str, Any] | None = None
    rank: str = "heroic"
    n_matches: int = Field(default=20, ge=1, le=200)
    seed: int = 42
    time_limit_s: float = Field(default=0.5, gt=0.0, le=10.0)


class BackpackHTTPServer(ThreadingHTTPServer):
    """ThreadingHTTPServer carrying a shared VirtualMatchEngine instance."""

    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        handler_class: type[BaseHTTPRequestHandler],
        *,
        engine: VirtualMatchEngine | None = None,
        quiet: bool = False,
    ) -> None:
        self.engine = engine if engine is not None else VirtualMatchEngine()
        self.quiet = quiet
        super().__init__(server_address, handler_class)


def _default_center_mask(rows: int, cols: int) -> list[list[bool]]:
    """Build a default centered unlocked mask (at least 4x4 when grid allows)."""
    mask = [[False for _ in range(cols)] for _ in range(rows)]
    r_start = max(0, (rows - 4) // 2)
    r_end = min(rows, r_start + 4)
    c_start = max(0, (cols - 4) // 2)
    c_end = min(cols, c_start + 4)
    for r in range(r_start, r_end):
        for c in range(c_start, c_end):
            mask[r][c] = True
    return mask


class BackpackAPIHandler(BaseHTTPRequestHandler):
    """JSON REST API handler for virtual simulation and CP-SAT solving."""

    server: BackpackHTTPServer

    def log_message(self, format: str, *args: Any) -> None:
        if not self.server.quiet:
            super().log_message(format, *args)

    def _send_json(self, payload: Any, status: int = HTTPStatus.OK) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()
        self.wfile.write(body)

    def _read_json_body(self) -> dict[str, Any]:
        length_str = self.headers.get("Content-Length", "0")
        try:
            length = int(length_str)
        except ValueError as exc:
            raise ValueError(f"Invalid Content-Length: {length_str!r}") from exc
        if length <= 0:
            return {}
        raw = self.rfile.read(length)
        data = json.loads(raw.decode("utf-8"))
        if not isinstance(data, dict):
            raise TypeError("JSON body must be an object.")
        return data

    def do_OPTIONS(self) -> None:
        self._send_json({"ok": True}, status=HTTPStatus.OK)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path.rstrip("/") or "/"
        query = parse_qs(parsed.query)
        engine = self.server.engine

        if path == "/":
            self._send_json(
                {
                    "service": "backpack-brawl-bot",
                    "version": "0.1.0",
                    "endpoints": [
                        "GET /",
                        "GET /health",
                        "GET /heroes",
                        "GET /catalog",
                        "POST /solve",
                        "POST /simulate",
                        "POST /compare",
                        "POST /replay",
                    ],
                }
            )
            return

        if path == "/health":
            self._send_json(
                {
                    "status": "ok",
                    "items": len(engine.catalog.items),
                    "recipes": len(engine.catalog.recipes),
                    "heroes": len(engine.heroes),
                }
            )
            return

        if path == "/heroes":
            heroes_list = [h.model_dump() for _, h in sorted(engine.heroes.items())]
            self._send_json({"count": len(heroes_list), "heroes": heroes_list})
            return

        if path == "/catalog":
            hero_filter = query.get("hero", [None])[0]
            tag_filter = query.get("tag", [None])[0]
            rarity_filter = query.get("rarity", [None])[0]
            q_filter = query.get("q", [None])[0]
            limit_str = query.get("limit", [None])[0]

            items = list(engine.catalog.items.values())
            if hero_filter:
                hl = hero_filter.strip().lower()
                items = [
                    it
                    for it in items
                    if str(getattr(it, "hero", "Shared")).strip().lower() in (hl, "shared")
                ]
            if tag_filter:
                tl = tag_filter.strip().lower()
                items = [it for it in items if any(t.lower() == tl for t in it.tags)]
            if rarity_filter:
                rl = rarity_filter.strip().lower()
                items = [it for it in items if it.rarity.strip().lower() == rl]
            if q_filter:
                ql = q_filter.strip().lower()
                items = [
                    it for it in items if ql in it.id.lower() or ql in it.name.lower()
                ]
            items.sort(key=lambda it: it.id)
            if limit_str:
                try:
                    limit_val = max(1, int(limit_str))
                    items = items[:limit_val]
                except ValueError:
                    self._send_json(
                        {"error": f"Invalid limit parameter: {limit_str!r}"},
                        status=HTTPStatus.BAD_REQUEST,
                    )
                    return

            self._send_json(
                {
                    "count": len(items),
                    "recipes_count": len(engine.catalog.recipes),
                    "items": [it.model_dump() for it in items],
                }
            )
            return

        self._send_json({"error": f"Not found: {path}"}, status=HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path.rstrip("/") or "/"
        engine = self.server.engine

        try:
            body = self._read_json_body()
        except (TypeError, ValueError, json.JSONDecodeError) as exc:
            self._send_json({"error": f"Invalid JSON: {exc}"}, status=HTTPStatus.BAD_REQUEST)
            return

        try:
            if path == "/solve":
                req = SolveRequest.model_validate(body)
                if req.grid is not None:
                    grid = req.grid
                else:
                    mask = req.unlocked_mask or _default_center_mask(req.rows, req.cols)
                    unknown = [iid for iid in req.items if iid not in engine.catalog.items]
                    if unknown:
                        self._send_json(
                            {"error": f"Unknown item_id(s): {unknown}"},
                            status=HTTPStatus.BAD_REQUEST,
                        )
                        return
                    placed = [
                        PlacedItem(
                            instance_id=f"req_{idx}_{iid}",
                            item_id=iid,
                            origin=Coord(row=0, col=0),
                            rotation=0,
                        )
                        for idx, iid in enumerate(req.items)
                    ]
                    grid = GridState(
                        rows=req.rows,
                        cols=req.cols,
                        unlocked_mask=mask,
                        bag_bonuses={},
                        placed_items=placed,
                        storage_items=[],
                    )

                hero_def = engine.heroes.get(req.hero.strip().lower()) if req.hero else None
                solver = PlacementSolver(
                    time_limit_s=req.time_limit_s,
                    num_search_workers=req.num_search_workers,
                )
                sig = inspect.signature(solver.solve).parameters
                if "stamina_regen" in sig and req.use_stamina_guard and hero_def is not None:
                    solution = solver.solve(
                        grid,
                        engine.catalog,
                        stamina_regen=hero_def.stamina_regen,
                        stamina_overdraft_penalty=req.stamina_overdraft_penalty,
                    )
                else:
                    solution = solver.solve(grid, engine.catalog)

                solved_grid = GridState(
                    rows=grid.rows,
                    cols=grid.cols,
                    unlocked_mask=grid.unlocked_mask,
                    bag_bonuses=grid.bag_bonuses,
                    placed_items=solution.placements,
                    storage_items=[],
                )
                cpstat = compute_board_stats(
                    solved_grid,
                    engine.catalog,
                    hero=hero_def,
                    solution=solution,
                )
                self._send_json(
                    {
                        "solution": solution.model_dump(),
                        "cpstat": cpstat.model_dump(),
                    }
                )
                return

            if path == "/simulate":
                req = SimulateRequest.model_validate(body)
                report = engine.run_batch(
                    hero=req.hero,
                    n_matches=req.n_matches,
                    rank=req.rank,
                    base_seed=req.base_seed,
                    strategy=req.strategy,
                    include_sample_trace=req.include_sample_trace,
                )
                self._send_json(report.model_dump())
                return

            if path == "/compare":
                req = CompareRequest.model_validate(body)
                report = engine.compare_strategies(
                    hero=req.hero,
                    strategy_a=req.strategy_a,
                    strategy_b=req.strategy_b,
                    n_matches=req.n_matches,
                    rank=req.rank,
                    base_seed=req.base_seed,
                )
                self._send_json(report.model_dump())
                return

            if path == "/replay":
                req = ReplayRequest.model_validate(body)
                if req.snapshot is not None:
                    target: str | dict[str, Any] = req.snapshot
                elif req.snapshot_path:
                    target = req.snapshot_path
                else:
                    self._send_json(
                        {"error": "Provide either 'snapshot_path' or 'snapshot'."},
                        status=HTTPStatus.BAD_REQUEST,
                    )
                    return
                try:
                    report = replay_tracker_snapshot(
                        target,
                        rank=req.rank,
                        n_matches=req.n_matches,
                        seed=req.seed,
                        engine=engine,
                        time_limit_s=req.time_limit_s,
                    )
                except FileNotFoundError as exc:
                    self._send_json({"error": str(exc)}, status=HTTPStatus.NOT_FOUND)
                    return
                self._send_json(report.model_dump())
                return

        except ValidationError as exc:
            self._send_json(
                {"error": "Validation failed", "details": exc.errors()},
                status=HTTPStatus.BAD_REQUEST,
            )
            return
        except ValueError as exc:
            self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
            return

        self._send_json({"error": f"Not found: {path}"}, status=HTTPStatus.NOT_FOUND)


def create_server(
    host: str = "127.0.0.1",
    port: int = 8765,
    *,
    engine: VirtualMatchEngine | None = None,
    quiet: bool = False,
) -> BackpackHTTPServer:
    """Create a configured stdlib ThreadingHTTPServer for Backpack Brawl Bot."""
    return BackpackHTTPServer(
        (host, port),
        BackpackAPIHandler,
        engine=engine,
        quiet=quiet,
    )
