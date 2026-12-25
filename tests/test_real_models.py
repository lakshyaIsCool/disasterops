"""Checks on the trained models and the real incidents. Skipped when those files are not present."""

import json

import pytest

from disasterops.config import get_settings

SETTINGS = get_settings()
pytestmark = [
    pytest.mark.artifacts,
    pytest.mark.skipif(
        not (SETTINGS.artifact_dir / "models/damage.pt").exists()
        or not (SETTINGS.artifact_dir / "scenarios/sri-lanka-2017/incident.json").exists(),
        reason="run the training and scenario steps first",
    ),
]


@pytest.fixture(scope="module")
def knowledge():
    from disasterops.retrieval.index import KnowledgeBase

    return KnowledgeBase(SETTINGS.knowledge_dir)


@pytest.fixture(scope="module")
def router(knowledge):
    from disasterops.agents.query import QueryAgent
    from disasterops.data.pack import load_pack

    pack = load_pack("sri-lanka-2017")
    layers = {"sectors": [{"id": s.id, "name": s.name} for s in pack.sectors], "gauges": pack.gauges}
    return QueryAgent(None, layers, None, pack.as_of, knowledge)


def test_questions_never_used_for_tuning_reach_the_right_tool(router):
    rows = json.loads((SETTINGS.benchmark_dir / "router-held-out.json").read_text("utf-8"))
    right = sum(router.choose(r["question"])[0] == r["tool"] for r in rows)
    assert right / len(rows) >= 0.88


def test_the_benchmark_has_thirty_new_questions_per_dimension():
    from collections import Counter

    from disasterops.agents.query import INTENTS
    from disasterops.benchmark.tasks import as_json, build

    tasks = build(SETTINGS.artifact_dir, SETTINGS.benchmark_dir)
    assert set(Counter(t.dimension for t in tasks).values()) == {30} and len(tasks) == 150
    examples = {q.lower() for group in INTENTS.values() for q in group}
    assert not examples & {t.text.lower() for t in tasks}
    stored = json.loads((SETTINGS.benchmark_dir / "tasks.json").read_text("utf-8"))
    assert stored == json.loads(json.dumps(as_json(tasks)))


def test_real_posts_are_never_quarantined():
    from disasterops.data.pack import load_pack
    from disasterops.data.sanitize import looks_like_injection

    posts = [p["text"] for i in ("sri-lanka-2017", "hurricane-harvey-2017") for p in load_pack(i).posts]
    assert len(posts) > 1000
    assert not [t for t in posts if looks_like_injection(t)]


def test_flood_and_people_ranges_contain_the_hand_labels():
    import numpy as np

    from disasterops.benchmark.truth import Truth
    from disasterops.data.pack import load_pack
    from disasterops.geo.extent import residents_of_buildings, sector_extent
    from disasterops.ml.registry import ModelRegistry

    pack = load_pack("sri-lanka-2017")
    model = ModelRegistry(SETTINGS.artifact_dir / "models").flood
    labels = Truth(pack.id, SETTINGS.artifact_dir, SETTINGS.benchmark_dir)
    truth = labels.flooded_km2()
    picks = pack.sectors[::5]
    chips = [np.where(pack.sar[s.index] == -990, np.nan, pack.sar[s.index] / 10).astype(np.float32) for s in picks]
    inside, homes = 0, np.zeros(3)
    for sector, chip, p in zip(picks, chips, model.probabilities(chips), strict=True):
        extent = sector_extent(sector, p, np.isfinite(chip[0]), pack.permanent[sector.index], model.calibration)
        low, _, high = extent.flooded_km2()
        inside += low <= truth[sector.id] <= high
        masks = (extent.inner, extent.outer, labels.floodwater[sector.index])
        homes += residents_of_buildings(masks, pack.population[sector.index], pack.buildings, sector)[0]
    assert inside >= len(picks) - 1
    assert homes[0] <= homes[2] <= homes[1]
