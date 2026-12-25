import numpy as np
import pytest

from disasterops.agents.allocation import (
    Problem,
    balanced,
    greedy,
    non_dominated,
    optimise,
    pick_representatives,
    site_limit,
    supplies_for,
)
from disasterops.agents.awareness import return_levels
from disasterops.data.pack import Sector
from disasterops.geo.extent import points_in, population_in, residents_of_buildings, sector_extent
from disasterops.geo.network import RoadNetwork
from disasterops.ml.flood import CHIP
from tests.conftest import StubFlood


def ladder(**changes):
    """Two ways from node 0 to node 3: a short one through node 1 and a long one through node 2."""
    nodes = [[80.0, 6.0], [80.02, 6.0], [80.02, 6.03], [80.04, 6.0]]
    edges = [(0, 1), (1, 3), (0, 2), (2, 3)]
    return RoadNetwork(
        {
            "nodes": nodes,
            "edges": [
                {"a": a, "b": b, "k": "secondary", "br": changes.get("bridge") == i, "p": [nodes[a], nodes[b]]}
                for i, (a, b) in enumerate(edges)
            ],
        }
    )


def flood_over(network: RoadNetwork, *box: float) -> None:
    """Flood a lon/lat box inside one sector that covers the whole network."""
    sector = Sector("S01", "X", 0, (79.99, 5.99, 80.05, 6.05))
    lon = 79.99 + (np.arange(CHIP) + 0.5) / CHIP * 0.06
    lat = 6.05 - (np.arange(CHIP) + 0.5) / CHIP * 0.06
    west, south, east, north = box
    wet = ((lat >= south) & (lat <= north))[:, None] & ((lon >= west) & (lon <= east))[None]
    network.apply_flood([(sector, np.where(wet, 0.9, 0.02), wet, np.zeros_like(wet))])


def test_routes_avoid_flooded_segments():
    network = ladder()
    [[before]] = network.routes(np.array([0]), np.array([3]), "time")
    flood_over(network, 80.005, 5.995, 80.012, 6.004)
    [[after]] = network.routes(np.array([0]), np.array([3]), "time")
    assert after.km > before.km
    assert network.flooded.tolist() == [True, False, False, False]
    assert after.path[0] == (80.0, 6.0)
    assert after.path[-1] == (80.04, 6.0)


def test_a_bridge_over_water_is_not_marked_flooded():
    network = ladder(bridge=0)
    flood_over(network, 80.005, 5.995, 80.012, 6.004)
    assert not network.flooded.any()


def test_the_reliable_route_is_never_less_reliable():
    network = ladder()
    flood_over(network, 80.005, 5.995, 80.012, 6.004)
    [[fast]] = network.routes(np.array([0]), np.array([3]), "time")
    [[safe]] = network.routes(np.array([0]), np.array([3]), "reliability")
    assert safe.reliability >= fast.reliability


def test_population_is_split_by_covered_area():
    grid = np.full((56, 56), 2.0)
    mask = np.zeros((CHIP, CHIP), bool)
    assert population_in(mask, grid) == 0
    mask[: CHIP // 2] = True
    assert population_in(mask, grid) == pytest.approx(56 * 56)
    assert population_in(~mask, grid) + population_in(mask, grid) == pytest.approx(2 * 56 * 56)


def test_residents_are_shared_between_the_buildings_of_a_cell():
    sector = Sector("S01", "X", 0, (80.0, 6.0, 80.1, 6.1))
    grid = np.zeros((56, 56))
    grid[0, 0], grid[55, 55], grid[10, 10] = 12.0, 7.0, 100.0  # Nobody mapped a building in the third cell.
    buildings = np.array([[80.0002, 6.0998], [80.0003, 6.0997], [80.0012, 6.0988], [80.0999, 6.0001], [79.0, 6.0]])
    corner = np.zeros((CHIP, CHIP), bool)
    corner[:3, :3] = True
    everywhere = np.ones_like(corner)
    (none, some, everyone), mapped = residents_of_buildings((~everywhere, corner, everywhere), grid, buildings, sector)
    assert (none, some, everyone) == pytest.approx((0, 8, 19))
    assert mapped == pytest.approx(19)


def test_points_use_north_up_rows():
    sector = Sector("S01", "X", 0, (80.0, 6.0, 80.1, 6.1))
    mask = np.zeros((CHIP, CHIP), bool)
    mask[0, 0] = True  # north-west corner
    assert points_in(mask, np.array([[80.00001, 6.09999]]), sector) == 1
    assert points_in(mask, np.array([[80.00001, 6.00001], [79.0, 6.0]]), sector) == 0


def test_return_levels_match_the_gumbel_distribution():
    rng = np.random.default_rng(0)
    levels = return_levels(rng.gumbel(100, 20, 20_000).tolist())
    expected = {t: 100 - 20 * np.log(-np.log(1 - 1 / t)) for t in (2, 5, 20)}
    for t, value in expected.items():
        assert levels[t] == pytest.approx(value, rel=0.02)
    with pytest.raises(ValueError, match="10 years"):
        return_levels([1.0] * 5)


@pytest.fixture(scope="module")
def problem():
    rng = np.random.default_rng(5)
    groups, sites = 14, 5
    minutes = rng.uniform(5, 50, (groups, sites * 2))
    reliability = np.clip(0.5 + minutes / 120 + rng.normal(0, 0.1, minutes.shape), 0.05, 0.99)
    shelter = np.repeat(np.tile(np.arange(sites), (groups, 1)), 2, axis=1)
    return Problem(np.full(groups, 50), shelter, minutes, reliability, np.array([200, 150, 100, 150, 100]))


def test_plans_respect_capacity_and_site_limit(problem):
    genes, _ = optimise(problem, generations=30)
    for row in genes:
        site = problem.shelter[np.arange(len(row)), row]
        used = np.bincount(site[site >= 0], weights=problem.sizes[site >= 0], minlength=5)
        assert (used <= problem.capacity).all()
    tight = Problem(
        problem.sizes, problem.shelter[:, 1:], problem.minutes[:, 1:], problem.reliability[:, 1:], problem.capacity, 2
    )
    limited = tight.repair(genes)
    assert all(len(set(problem.shelter[np.arange(14), g]) - {-1}) <= 2 for g in limited)


def test_front_is_non_dominated_and_beats_or_matches_the_greedy_plan(problem):
    _, scores = optimise(problem, generations=60)
    assert len(non_dominated(scores)) == len(scores)
    nearest = problem.objectives(greedy(problem, "minutes")[None])[0]
    assert (scores <= nearest + 1e-9).all(axis=1).any()


def test_optimiser_is_repeatable(problem):
    first, second = (optimise(problem, generations=15)[1] for _ in range(2))
    assert np.array_equal(first, second)


def test_balanced_plan_is_among_the_representatives(problem):
    _, scores = optimise(problem, generations=30)
    chosen = pick_representatives(scores)
    assert chosen[0] == balanced(scores)
    assert len(set(chosen)) == len(chosen) <= 12


def test_site_limit_grows_with_need_but_stays_staffable():
    capacity = np.array([300, 300, 400])
    assert [site_limit(n, capacity) for n in (100, 3500, 100_000)] == [4, 15, 20]


def test_supplies_follow_the_sphere_figures():
    s = supplies_for(500)
    assert (s["floor_m2"], s["water_litres"], s["toilets"], s["taps"]) == (1750, 22_500, 25, 2)


def test_shelter_sites_are_kept_out_of_any_possible_water():
    """The caution mask reaches past the area bound, into places where water is only unlikely."""
    probability = np.zeros((CHIP, CHIP), np.float32)
    probability[100:200, 100:200] = 0.99
    probability[300:320, 300:320] = 0.3
    sector = Sector("S01", "Alpha", 0, (80.0, 6.0, 80.046, 6.046))
    none = np.zeros((CHIP, CHIP), bool)
    extent = sector_extent(sector, probability, ~none, none, StubFlood.calibration)
    assert extent.caution[310, 310]
    assert (extent.caution | extent.outer == extent.caution).all()
    assert not extent.inner[310, 310]
