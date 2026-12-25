"""Road graph with flood risk on every segment, and route finding for time or reliability."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import cached_property, partial
from typing import Any

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree

from disasterops.data.pack import Sector
from disasterops.data.scenario import SPEED
from disasterops.geo.extent import to_pixels

# Planning assumptions, reported as such: chance a segment outside the imagery is blocked, per km.
UNSEEN_RISK_PER_KM = 0.004
DRY_RISK_PER_KM = 0.001
KM_PER_DEGREE = 111.32


@dataclass(frozen=True)
class Route:
    minutes: float
    km: float
    reliability: float
    # Most routes are only compared, never shown, so the line on the map is built on first use.
    draw: Callable[[], list[tuple[float, float]]]

    @cached_property
    def path(self) -> list[tuple[float, float]]:
        return self.draw()


class RoadNetwork:
    def __init__(self, roads: dict[str, Any]):
        self.nodes = np.array(roads["nodes"], dtype=float)
        edges = roads["edges"]
        self.a = np.array([e["a"] for e in edges])
        self.b = np.array([e["b"] for e in edges])
        self.kind = np.array([e["k"] for e in edges])
        self.bridge = np.array([bool(e["br"]) for e in edges])
        self.lines = [np.array(e["p"], dtype=float) for e in edges]
        scale = np.array([np.cos(np.radians(self.nodes[:, 1].mean())), 1.0]) * KM_PER_DEGREE
        self._scale = scale
        self.km = np.array([np.linalg.norm(np.diff(line, axis=0) * scale, axis=1).sum() for line in self.lines])
        self.minutes = self.km / np.array([SPEED[k] for k in self.kind]) * 60
        self.risk = 1 - np.exp(-UNSEEN_RISK_PER_KM * self.km)
        self.flooded = np.zeros(len(edges), dtype=bool)
        self.seen = np.zeros(len(edges), dtype=bool)
        graph = csr_matrix((np.ones(len(edges)), (self.a, self.b)), shape=(len(self.nodes),) * 2)
        _, component = connected_components(graph, directed=False)
        main = np.flatnonzero(component == np.bincount(component).argmax())
        self._main, self._tree = main, cKDTree(self.nodes[main] * scale)

    def apply_flood(self, sectors: list[tuple[Sector, np.ndarray, np.ndarray, np.ndarray]]) -> None:
        """Set segment risk from ``(sector, probability, outer mask, permanent water)`` tuples.

        A segment is as risky as its wettest sampled point. Bridges are skipped because the
        image sees the river, not the deck; permanent water beside a road is ignored too.
        """
        points, owner = [], []
        for i, line in enumerate(self.lines):
            steps = max(2, int(self.km[i] / 0.02) + 1)
            at = np.linspace(0, len(line) - 1, steps)
            low = np.minimum(at.astype(int), len(line) - 2)
            points.append(line[low] + (line[low + 1] - line[low]) * (at - low)[:, None])
            owner.append(np.full(steps, i))
        xy, edge = np.concatenate(points), np.concatenate(owner)
        wettest = np.zeros(len(self.lines))
        for sector, probability, outer, permanent in sectors:
            rows, cols, inside = to_pixels(xy, sector)
            rows, cols, hit = rows[inside], cols[inside], edge[inside]
            self.seen[hit] = True
            wet = np.where(outer[rows, cols] & ~permanent[rows, cols], probability[rows, cols], 0.0)
            np.maximum.at(wettest, hit, wet)
        wettest[self.bridge] = 0.0
        self.flooded = wettest > 0.5
        dry = 1 - np.exp(-np.where(self.seen, DRY_RISK_PER_KM, UNSEEN_RISK_PER_KM) * self.km)
        self.risk = np.clip(1 - (1 - dry) * (1 - wettest), 0, 0.999)

    def nearest(self, lonlat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Closest node in the main connected network, and its distance in km."""
        distance, index = self._tree.query(np.atleast_2d(lonlat) * self._scale)
        return self._main[index], distance

    def _graph(self, weight: np.ndarray) -> tuple[csr_matrix, dict[tuple[int, int], int]]:
        order = np.argsort(-weight, kind="stable")
        best: dict[tuple[int, int], int] = {}
        for e in order:  # the cheapest parallel edge is written last and wins
            best[(int(min(self.a[e], self.b[e])), int(max(self.a[e], self.b[e])))] = int(e)
        chosen = np.fromiter(best.values(), int)
        rows, cols = np.concatenate([self.a[chosen], self.b[chosen]]), np.concatenate([self.b[chosen], self.a[chosen]])
        return csr_matrix((np.tile(weight[chosen], 2), (rows, cols)), shape=(len(self.nodes),) * 2), best

    def _trace(self, walk: list[tuple[int, int]], target: int) -> list[tuple[float, float]]:
        """The line along ``(edge, start node)`` steps, or the node itself for an empty walk."""
        path: list[tuple[float, float]] = []
        for e, start in walk:
            line = self.lines[e] if self.a[e] == start else self.lines[e][::-1]
            path.extend(map(tuple, line[1 if path else 0 :].tolist()))
        return path or [tuple(self.nodes[target].tolist())]

    def routes(self, sources: np.ndarray, targets: np.ndarray, prefer: str) -> list[list[Route | None]]:
        """Best route for every source and target pair.

        ``prefer="time"`` avoids segments mapped as flooded and minimises minutes.
        ``prefer="reliability"`` maximises the chance that the whole route is open.
        """
        if prefer == "time":
            weight = self.minutes + np.where(self.flooded, 1e4, 0.0)
        elif prefer == "reliability":
            weight = -np.log1p(-self.risk) + 1e-5 * self.minutes
        else:
            raise ValueError(prefer)
        graph, lookup = self._graph(np.maximum(weight, 1e-9))
        distance, previous = dijkstra(graph, directed=True, indices=sources, return_predecessors=True)
        table: list[list[Route | None]] = []
        for s, source in enumerate(sources):
            row: list[Route | None] = []
            for target in targets:
                if not np.isfinite(distance[s, target]):
                    row.append(None)
                    continue
                walk, node = [], int(target)
                while node != source:
                    before = int(previous[s, node])
                    walk.append((lookup[(min(before, node), max(before, node))], before))
                    node = before
                walk.reverse()
                used = [e for e, _ in walk]
                row.append(
                    Route(
                        minutes=float(self.minutes[used].sum()),
                        km=float(self.km[used].sum()),
                        reliability=float(np.prod(1 - self.risk[used])),
                        draw=partial(self._trace, walk, int(target)),
                    )
                )
            table.append(row)
        return table
