from datetime import UTC, datetime

import pytest
from hypothesis import given
from hypothesis import strategies as st

from disasterops.schemas import Claim, ClaimStatus, Estimate, Evidence, EvidenceKind, Trust
from disasterops.verification.verify import check_claim, check_narrative, figures

NOW = datetime(2017, 6, 1, tzinfo=UTC)


def evidence(facts, trust=Trust.DERIVED):
    return Evidence(
        id="SAR-001",
        run_id="R",
        kind=EvidenceKind.FLOOD_EXTENT,
        source_id="s",
        title="t",
        observed_at=NOW,
        confidence=1,
        trust=trust,
        payload={"facts": facts},
    )


def check(text, facts=None, estimate=None, ids=("SAR-001",), trust=Trust.DERIVED):
    store = {"SAR-001": evidence(facts or {}, trust)}
    return check_claim(Claim(id="C1", section="s", text=text, estimate=estimate, evidence_ids=list(ids)), store.get)


def test_supported_claim_passes():
    estimate = Estimate(value=1234, lower=900, upper=1600, level=0.9, unit="people", method="m")
    claim = check("About 1,230 people (range 900 to 1,600).", {"people": 1234}, estimate)
    assert claim.status is ClaimStatus.VERIFIED, claim.issues


@pytest.mark.parametrize(
    ("text", "issue"),
    [
        ("About 1,400 people live there.", "1400 is not in"),
        ("About 1,234 people live there, 77 of them children.", "77 is not in"),
    ],
)
def test_invented_figures_fail(text, issue):
    claim = check(text, {"people": 1234})
    assert claim.status is ClaimStatus.UNSUPPORTED
    assert issue in claim.issues[0]


def test_claim_without_or_with_fake_evidence_fails():
    assert "No evidence is cited" in check("Water is high.", ids=()).issues
    assert "Evidence SAR-999 does not exist" in check("Water is high.", ids=("SAR-999",)).issues


def test_estimate_must_match_evidence_and_show_its_range():
    estimate = Estimate(value=50, lower=40, upper=60, level=0.9, unit="km2", method="m")
    assert any(
        "estimate does not match" in i for i in check("About 50 (range 40 to 60).", {"km2": 10}, estimate).issues
    )
    assert "The range is missing from the text" in check("About 50.", {"km2": 50}, estimate).issues


def test_posts_must_be_called_unverified():
    assert check("12 people need water.", {"n": 12}, trust=Trust.UNTRUSTED).status is ClaimStatus.UNSUPPORTED
    assert check("12 posts ask for water.", {"n": 12}, trust=Trust.UNTRUSTED).status is ClaimStatus.VERIFIED


def test_dates_and_ids_are_not_figures():
    assert figures("On 29 May 2017, Sentinel-1 saw S04 and plan P02 [C3, C4].") == []


@given(st.integers(1, 10_000_000))
def test_a_stated_figure_is_always_read_back(n):
    assert figures(f"There are {n:,} people.") == [(float(n), 0)]


def test_narrative_needs_citations_and_known_figures():
    claims = [Claim(id="C1", section="s", text="About 50 km2 is flooded.", status=ClaimStatus.VERIFIED)]
    assert check_narrative("About 50 km2 is flooded [C1].", claims) == []
    assert check_narrative("About 50 km2 is flooded.", claims)
    assert check_narrative("About 80 km2 is flooded [C1].", claims)
    assert check_narrative("About 50 km2 is flooded [C9].", claims)


def test_unordered_estimate_is_rejected():
    with pytest.raises(ValueError, match="out of order"):
        Estimate(value=5, lower=6, upper=9, level=0.9, unit="x", method="m")
