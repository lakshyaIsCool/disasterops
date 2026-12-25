"""A small made-up flood with stub models, so the whole workflow runs in seconds without any download."""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import ClassVar

import numpy as np
import pytest
from scipy.ndimage import distance_transform_edt

from disasterops.config import PROJECT_ROOT, Settings
from disasterops.data.pack import ScenarioPack, Sector
from disasterops.ml.damage import CLASSES as DAMAGE_CLASSES
from disasterops.ml.flood import CHIP, FloodCalibration
from disasterops.ml.social import CLASSES as SOCIAL_CLASSES
from disasterops.schemas import Principal, Role
from disasterops.service import RunService
from disasterops.storage.db import Base, Database

ANALYST = Principal(name="Test analyst", role=Role.ANALYST)
COMMANDER = Principal(name="Test commander", role=Role.COMMANDER)
TINY = "tiny-2017"


class HashEmbedder:
    """Bag-of-words vectors. Enough to exercise retrieval code without a language model."""

    def __call__(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), 512))
        for i, text in enumerate(texts):
            for word in re.findall(r"[a-z]+", text.lower()):
                out[i, int(hashlib.md5(word.encode()).hexdigest(), 16) % 512] += 1
        return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)


class StubFlood:
    calibration = FloodCalibration(
        level=0.9,
        coefficients=[[0.9, 0, 0, 0], [1.1, 0, 0, 0]],
        intercepts=[0.0, 0.02],
        correction=0.0,
        outer_threshold=0.2,
        outer_alpha=0.1,
        outer_reached=True,
        best_threshold=0.94,
    )

    def probabilities(self, chips):
        """Certain inside the dark patch, then falling with distance from its edge."""
        return [(0.95 * np.exp(-distance_transform_edt(c[1] >= -20) / 8)).astype(np.float32) for c in chips]


class StubSocial:
    WORDS: ClassVar = {
        "need": "requests_or_urgent_needs",
        "dead": "injured_or_dead_people",
        "missing": "missing_or_found_people",
        "bridge": "infrastructure_and_utility_damage",
        "pray": "sympathy_and_support",
    }

    def probabilities(self, texts):
        out = np.full((len(texts), len(SOCIAL_CLASSES)), 0.01)
        for i, text in enumerate(texts):
            name = next((c for w, c in self.WORDS.items() if w in text.lower()), "other_relevant_information")
            out[i, SOCIAL_CLASSES.index(name)] = 0.91
        return out

    def sets(self, p):
        return p > 0.5


class StubDamage:
    def probabilities(self, before, after):
        p = np.full((len(before), len(DAMAGE_CLASSES)), 0.1)
        p[:, 0] = 0.7
        return p

    def count_interval(self, p, cls):
        value = float(p[:, cls].sum())
        return value, max(0.0, value - 2), min(float(len(p)), value + 2)


class StubModels:
    flood, social, damage = StubFlood(), StubSocial(), StubDamage()

    def metrics(self):
        return {}


def _roads() -> dict:
    """A 9 by 5 street grid over both sectors."""
    lons, lats = np.linspace(80.002, 80.090, 9), np.linspace(6.002, 6.044, 5)
    nodes = [[float(x), float(y)] for y in lats for x in lons]
    pairs = [(r * 9 + c, r * 9 + c + 1) for r in range(5) for c in range(8)]
    pairs += [(r * 9 + c, (r + 1) * 9 + c) for r in range(4) for c in range(9)]
    edges = [{"a": a, "b": b, "k": "secondary", "br": False, "p": [nodes[a], nodes[b]]} for a, b in pairs]
    return {"nodes": nodes, "edges": edges}


@pytest.fixture(scope="session")
def tiny_pack() -> ScenarioPack:
    bounds = [(80.0, 6.0, 80.046, 6.046), (80.046, 6.0, 80.092, 6.046)]
    names = ("Alpha", "Beta")
    sar = np.full((2, 2, CHIP, CHIP), -100, np.int16)
    sar[0, 1, 150:350, 150:350] = -240
    sar[1, 1, 60:160, 60:160] = -240
    permanent = np.zeros((2, CHIP, CHIP), bool)
    permanent[0, 150:350, 150:170] = True
    optical = np.zeros_like(permanent)
    optical[0, 150:350, 150:350] = True
    days = [f"2017-05-{d:02d}" for d in range(20, 32)]
    flow = [40, 45, 60, 90, 160, 320, 300, 260, 200, 150, 120, 100]
    openings = ("We need water in", "Bridge gone near", "Please pray for")
    posts = [
        {
            "id": f"P{i}",
            "at": f"2017-05-{25 + i % 6}T0{i % 9}:00:00+00:00",
            "text": f"{openings[i % 3]} Alphatown street {chr(97 + i % 26)}{chr(97 + i // 26)}",
        }
        for i in range(60)
    ]
    posts += [
        {"id": "PA", "at": "2017-05-29T01:00:00+00:00", "text": "Flood toll: 90 dead in the south"},
        {"id": "PB", "at": "2017-05-30T01:00:00+00:00", "text": "Now 160 dead after the landslides"},
    ]
    return ScenarioPack(
        id=TINY,
        folder=Path("unused"),
        incident={
            "id": TINY,
            "title": "Tiny flood",
            "country": "Nowhere",
            "hazard": "Flood",
            "as_of": "2017-06-01T06:00:00+00:00",
            "bounds": [80.0, 6.0, 80.092, 6.046],
            "sectors": [
                {"id": f"S0{i + 1}", "name": n, "bounds": list(b)}
                for i, (n, b) in enumerate(zip(names, bounds, strict=True))
            ],
            "imagery": {
                "sar": {"source": "Radar", "acquired": "2017-05-30T00:00:00+00:00", "resolution_m": 10},
                "optical": {"source": "Optical", "acquired": "2017-05-28T00:00:00+00:00", "resolution_m": 10},
                "vhr": None,
            },
            "population": {"source": "Made-up grid"},
            "attribution": [],
        },
        sectors=tuple(Sector(f"S0{i + 1}", n, i, b) for i, (n, b) in enumerate(zip(names, bounds, strict=True))),
        gauges=[
            {
                "id": "G1",
                "river": "Test River",
                "place": "Alpha",
                "lat": 6.02,
                "lon": 80.02,
                "annual_maxima": {str(1984 + i): 100 + 7 * (i % 11) for i in range(33)},
                "discharge": [[d, v] for d, v in zip(days, flow, strict=True)],
                "rainfall": [[d, 5 + 10 * (i % 4)] for i, d in enumerate(days)],
            }
        ],
        posts=posts,
        sar=sar,
        optical=optical,
        cloudy=np.zeros_like(permanent),
        permanent=permanent,
        population=np.full((2, 56, 56), 5.0, np.float32),
        roads=_roads(),
        facilities=[
            {"id": f"F{i}", "name": f"School {chr(65 + i)}", "kind": "school", "lon": lon, "lat": lat}
            for i, (lon, lat) in enumerate([(80.004, 6.004), (80.043, 6.043), (80.085, 6.005), (80.07, 6.01)])
        ],
        buildings=np.array([[80.02, 6.025], [80.021, 6.024], [80.004, 6.004]]),
        places=[{"name": "Alphatown", "place": "town", "lat": 6.2, "lon": 80.3}],
    )


@pytest.fixture(scope="session")
def knowledge(tmp_path_factory):
    from disasterops.retrieval.index import KnowledgeBase

    folder = tmp_path_factory.mktemp("kb") / "docs"
    shutil.copytree(PROJECT_ROOT / "knowledge_base", folder)
    (folder / "HIST-TINY.md").write_text(
        "---\nid: HIST-TINY\ntitle: Tiny report\nkind: history\npublished: 2017-05-31\nsource: Test\nurl: ''\n"
        f"project_authored: true\nincident: {TINY}\n"
        "facts: {affected: 5000, displaced: 600, deaths: 100, missing: 7}\n"
        "---\n\n## Figures\nOfficials counted 5,000 people affected.\n",
        encoding="utf-8",
    )
    return KnowledgeBase(folder, HashEmbedder())


def _databases():
    yield "sqlite"
    if os.environ.get("DISASTEROPS_TEST_POSTGRES_URL"):
        yield pytest.param("postgis", marks=pytest.mark.postgis)


@pytest.fixture(params=list(_databases()))
def db(request, tmp_path):
    """The storage tests run on SQLite, and again on PostGIS when a test database is given."""
    if request.param == "postgis":
        database = Database(os.environ["DISASTEROPS_TEST_POSTGRES_URL"])
        # Every test starts by dropping all tables, so never point this at a real database.
        assert "test" in (database.engine.url.database or ""), "the test database must have 'test' in its name"
        Base.metadata.drop_all(database.engine)
    else:
        database = Database(f"sqlite:///{(tmp_path / 'test.db').as_posix()}")
    database.create_all()
    yield database
    database.dispose()


@pytest.fixture
def settings(tmp_path) -> Settings:
    return Settings(
        _env_file=None,
        artifact_dir=tmp_path / "artifacts",
        benchmark_dir=tmp_path / "benchmark",
        web_dist=tmp_path / "dist",
        analyst_token="test-analyst",
        commander_token="test-commander",
        llm_provider="none",
    )


@pytest.fixture
def service(db, settings, knowledge):
    runs = RunService(settings, db, StubModels(), knowledge)
    yield runs
    runs.close()


@pytest.fixture(scope="session")
def template(tmp_path_factory, tiny_pack, knowledge):
    """One finished run in a SQLite file. Tests get their own copy, so the workflow runs once."""
    path = tmp_path_factory.mktemp("template") / "run.db"
    database = Database(f"sqlite:///{path.as_posix()}")
    database.create_all()
    runs = RunService(Settings(_env_file=None), database, StubModels(), knowledge)
    run_id = runs.create(tiny_pack, ANALYST)
    context = runs.execute(run_id, tiny_pack)
    runs.close()
    return path, run_id, context


@pytest.fixture
def finished(request, service, tiny_pack, db):
    """A service with one run waiting for approval."""
    if db.is_postgres:
        run_id = service.create(tiny_pack, ANALYST)
        return service, run_id, service.execute(run_id, tiny_pack)
    path, run_id, context = request.getfixturevalue("template")
    with closing(sqlite3.connect(path)) as source, closing(sqlite3.connect(db.engine.url.database)) as target:
        source.backup(target)
    return service, run_id, context
