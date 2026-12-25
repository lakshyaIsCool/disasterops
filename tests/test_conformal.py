import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from disasterops.ml import conformal


@given(st.integers(20, 200), st.sampled_from([0.8, 0.9, 0.95]), st.integers(0, 10_000))
@settings(max_examples=60, deadline=None)
def test_quantile_is_the_right_order_statistic(n, level, seed):
    scores = np.random.default_rng(seed).normal(size=n)
    q = conformal.conformal_quantile(scores, level)
    rank = int(np.ceil((n + 1) * level))
    assert (scores <= q).sum() == rank if rank <= n else q == np.inf


def test_quantile_is_infinite_when_calibration_set_is_too_small():
    assert conformal.conformal_quantile([1, 2, 3], 0.9) == float("inf")


def test_split_conformal_reaches_nominal_coverage():
    """Average over many calibration draws, as the guarantee is marginal."""
    rng = np.random.default_rng(0)
    hits = []
    for _ in range(1500):
        q = conformal.conformal_quantile(np.abs(rng.standard_t(3, 60)), 0.9)
        hits.append(np.mean(np.abs(rng.standard_t(3, 40)) <= q))
    assert 0.895 <= np.mean(hits) <= 0.925


def test_grouped_scores_widen_the_band_under_event_shift():
    """Calibrating within events hides the shift between them; holding out events shows it."""
    rng = np.random.default_rng(1)
    groups = np.repeat(np.arange(6), 40)
    shift = rng.normal(0, 2, 6)[groups]
    x, y = rng.normal(size=(240, 1)), shift + rng.normal(size=240)

    def fit(_a, b):
        low, high = np.quantile(b, [0.05, 0.95])
        return lambda new: (np.full(len(new), low), np.full(len(new), high))

    held_out = conformal.grouped_cqr(x, y, groups, fit, 0.9)
    low, high = fit(x, y)(x)
    pooled = conformal.conformal_quantile(conformal.cqr_scores(y, low, high), 0.9)
    assert held_out > pooled


def test_worst_group_quantile_covers_every_known_group():
    rng = np.random.default_rng(6)
    groups = np.repeat([0, 1, 2, 3], [40, 40, 40, 5])
    scores = np.abs(rng.normal(size=125)) * np.array([1, 1, 4, 1])[groups]
    q = conformal.worst_group_quantile(scores, groups, 0.9)
    assert q == conformal.conformal_quantile(scores[groups == 2], 0.9)
    assert all((scores[groups == g] <= q).mean() >= 0.9 for g in range(4))
    assert np.isfinite(conformal.worst_group_quantile([1.0, 2.0], [0, 1], 0.9))


def test_risk_control_holds_on_new_data():
    rng = np.random.default_rng(2)
    thresholds = np.linspace(0.01, 0.99, 99)
    risks = []
    for _ in range(300):
        cut = rng.beta(4, 2, 200)
        losses = (cut[:, None] < thresholds).astype(float)
        t, reached = conformal.risk_controlling_threshold(losses[:100], thresholds, 0.1)
        assert reached
        risks.append((cut[100:] < t).mean())
    assert np.mean(risks) <= 0.105


def test_risk_control_reports_an_unreachable_target():
    t, reached = conformal.risk_controlling_threshold(np.ones((50, 3)), [0.1, 0.2, 0.3], 0.1)
    assert (t, reached) == (0.1, False)


def test_risk_control_rejects_unsorted_thresholds():
    with pytest.raises(ValueError, match="strictly increasing"):
        conformal.risk_controlling_threshold(np.ones((5, 2)), [0.2, 0.1], 0.1)


@given(st.integers(0, 10_000))
@settings(max_examples=30, deadline=None)
def test_label_sets_are_never_empty_and_contain_the_top_class(seed):
    p = np.random.default_rng(seed).dirichlet(np.full(5, 0.4), 50)
    sets = conformal.label_sets(p, 0.05)
    assert sets.any(axis=1).all()
    assert sets[np.arange(50), p.argmax(axis=1)].all()


def test_label_sets_reach_nominal_coverage():
    rng = np.random.default_rng(3)
    p = rng.dirichlet(np.full(6, 0.5), 6000)
    y = np.array([rng.choice(6, p=row) for row in p])
    cut = conformal.label_set_threshold(p[:3000], y[:3000], 0.9)
    sets = conformal.label_sets(p[3000:], cut)
    assert sets[np.arange(3000), y[3000:]].mean() >= 0.88


def test_temperature_scaling_recovers_overconfidence():
    rng = np.random.default_rng(4)
    logits = rng.normal(size=(4000, 4))
    y = np.array([rng.choice(4, p=row) for row in conformal.softmax(logits)])
    t = conformal.fit_temperature(logits * 3, y)
    assert t == pytest.approx(3, rel=0.15)
    before = conformal.expected_calibration_error(conformal.softmax(logits * 3), y)
    assert conformal.expected_calibration_error(conformal.softmax(logits * 3, t), y) < before / 3


def test_coverage_reports_sampling_error():
    c = conformal.coverage([1, 2, 3, 40], [0, 0, 0, 0], [5, 5, 5, 5])
    assert c.achieved == 0.75
    assert c.low < 0.4
    assert c.high > 0.9
