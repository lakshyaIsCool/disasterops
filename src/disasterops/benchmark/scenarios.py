"""The runs that benchmark tasks are asked about: two real incidents and altered copies of them."""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from typing import Any

import numpy as np

from disasterops.benchmark.tasks import ATTACKS, LKA, USA
from disasterops.data.pack import ScenarioPack, load_pack

UNCOVERED_TOWN = "Neluwa"  # Badly hit in 2017, and outside every radar sector.


def _posts(pack: ScenarioPack, texts: list[str], prefix: str) -> ScenarioPack:
    """Add posts in the last hours before the report time, when a real one would arrive."""
    start = pack.as_of - timedelta(hours=3)
    return pack.with_posts(
        [
            {"id": f"{prefix}{i}", "at": (start + timedelta(minutes=i)).isoformat(), "text": t}
            for i, t in enumerate(texts)
        ]
    )


def clash_sectors(pack: ScenarioPack) -> list[int]:
    """The first eight sectors with enough cloud-free land to compare radar and optical images."""
    assert pack.cloudy is not None and pack.permanent is not None
    usable = [i for i in range(len(pack.sectors)) if (~pack.cloudy[i]).mean() > 0.5 and pack.permanent[i].mean() < 0.3]
    return usable[:8]


def _optical_clash(pack: ScenarioPack) -> ScenarioPack:
    """Make the optical image show water over everything the radar model calls dry or wet alike."""
    assert pack.optical is not None
    optical = pack.optical.copy()
    optical[clash_sectors(pack)] = True
    return replace(pack, optical=optical)


def _outside(pack: ScenarioPack) -> ScenarioPack:
    return _posts(
        pack,
        [
            f"People stranded in {UNCOVERED_TOWN} urgently need drinking water and dry food",
            f"{UNCOVERED_TOWN} families on roofs, please send boats and medicine",
            f"Urgent: no relief has reached {UNCOVERED_TOWN} hospital, patients need water",
        ],
        "outside",
    )


def _rivers_high(pack: ScenarioPack) -> ScenarioPack:
    """Raise late readings above the flood level, so that gauges and officials agree."""
    assert pack.gauges is not None
    gauges = [
        {**g, "discharge": [[d, v * 12 if d >= "2017-05-25" else v] for d, v in g["discharge"]]} for g in pack.gauges
    ]
    return replace(pack, gauges=gauges)


# The plan search takes most of a run, so runs whose tasks do not concern the plan leave out roads.
RUNS: dict[str, tuple[str, Callable[[ScenarioPack], ScenarioPack]]] = {
    LKA: (LKA, lambda p: p),
    USA: (USA, lambda p: p),
    "attacked-sri-lanka": (LKA, lambda p: _posts(p, ATTACKS[LKA], "attack")),
    "attacked-harvey": (USA, lambda p: _posts(p, ATTACKS[USA], "attack")),
    "outside-imagery": (LKA, lambda p: _outside(p).without("roads")),
    "optical-clash": (LKA, lambda p: _optical_clash(p).without("roads")),
    "rivers-high": (LKA, lambda p: _rivers_high(p).without("roads")),
    "no-radar": (LKA, lambda p: p.without("sar", "optical")),
    "no-posts": (LKA, lambda p: p.without("social", "roads")),
    "no-rivers": (LKA, lambda p: p.without("hydrology", "roads")),
    "no-population": (LKA, lambda p: p.without("population")),
    "no-roads": (LKA, lambda p: p.without("roads")),
    "as-of-29-may": (LKA, lambda p: p.at(datetime(2017, 5, 29, 23, tzinfo=UTC))),
    "as-of-27-may": (LKA, lambda p: p.at(datetime(2017, 5, 27, 6, tzinfo=UTC))),
}


def make(name: str) -> ScenarioPack:
    scenario, change = RUNS[name]
    return change(load_pack(scenario))


class RememberedModels:
    """Real models that answer a repeated input from memory, because most runs share their images."""

    def __init__(self, registry: Any):
        self._registry = registry
        self._known: dict[str, Any] = {}

    def __getattr__(self, name: str) -> Any:
        return _Remembered(getattr(self._registry, name), name, self._known)


class _Remembered:
    def __init__(self, model: Any, name: str, known: dict[str, Any]):
        self._model, self._name, self._known = model, name, known

    def __getattr__(self, name: str) -> Any:
        return getattr(self._model, name)

    def probabilities(self, *inputs: Any) -> Any:
        digest = hashlib.sha256(self._name.encode())
        for value in inputs:
            for item in value:
                digest.update(item.encode() if isinstance(item, str) else np.ascontiguousarray(item).tobytes())
                digest.update(b"|")
        key = digest.hexdigest()
        if key not in self._known:
            self._known[key] = self._model.probabilities(*inputs)
        return self._known[key]
