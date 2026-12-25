"""Check every claim against the evidence it cites, before a person sees it.

A claim passes only when it cites evidence that exists, every figure in its text can be
found in that evidence or in its own interval, and it is honest about resting on public
posts. Nothing here calls a language model, so the check cannot be talked out of a finding.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Iterator
from typing import Any

from disasterops.schemas import Claim, ClaimStatus, Evidence, SituationReport, Trust

_MONTH = "January|February|March|April|May|June|July|August|September|October|November|December"
# Things that contain digits but state no quantity.
_NOT_FIGURES = re.compile(
    rf"\b\d{{1,2}}\s+(?:{_MONTH})(?:\s+\d{{4}})?\b|\b(?:{_MONTH})\s+\d{{4}}\b|\[[A-Z0-9, "
    rf"-]+\]|\b[A-Z]{{1,5}}-?\d+\b|\bSentinel-\d\b|\bNSGA-II\b"
)
_NUMBER = re.compile(r"(?<![\w.])\d{1,3}(?:,\d{3})+(?:\.\d+)?|(?<![\w.])\d+(?:\.\d+)?")
_HEDGE = re.compile(r"\b(posts?|unverified|public reports?)\b", re.I)


def figures(text: str) -> list[tuple[float, int]]:
    """Numbers stated in a sentence with their count of decimals; dates and IDs are ignored."""
    plain = _NOT_FIGURES.sub(" ", text)
    out = []
    for match in _NUMBER.finditer(plain):
        token = match.group().replace(",", "")
        out.append((float(token), len(token.partition(".")[2])))
    return out


def _numbers(value: Any) -> Iterator[float]:
    if isinstance(value, bool):
        return
    if isinstance(value, int | float):
        yield float(value)
    elif isinstance(value, dict):
        for item in value.values():
            yield from _numbers(item)


def supported(figure: float, decimals: int, known: Iterable[float]) -> bool:
    """True when some known value rounds to the stated figure (three significant digits allowed)."""
    return any(abs(figure - k) <= max(0.5 * 10**-decimals + 1e-9, 0.0051 * abs(k)) for k in known)


def check_claim(claim: Claim, lookup: Callable[[str], Evidence | None]) -> Claim:
    """Return a copy of the claim with its status and any problems found."""
    issues: list[str] = []
    cited = [(i, lookup(i)) for i in claim.evidence_ids]
    if not cited:
        issues.append("No evidence is cited")
    issues += [f"Evidence {i} does not exist" for i, e in cited if e is None]
    evidence = [e for _, e in cited if e is not None]

    known: list[float] = []
    for item in evidence:
        known.extend(_numbers(item.payload.get("facts", {})))
    if claim.estimate:
        e = claim.estimate
        if not supported(e.value, 6, known):
            issues.append("The estimate does not match the cited evidence")
        known += [e.value, e.lower, e.upper, e.level * 100]
    stated = figures(claim.text)
    for figure, decimals in stated:
        if not supported(figure, decimals, known):
            issues.append(f"The figure {figure:g} is not in the cited evidence")
    if stated and claim.estimate and claim.estimate.upper > claim.estimate.lower:
        ends = (claim.estimate.lower, claim.estimate.upper)
        if not all(any(supported(f, d, [end]) for f, d in stated) for end in ends):
            issues.append("The range is missing from the text")
    if evidence and all(e.trust is Trust.UNTRUSTED for e in evidence) and not _HEDGE.search(claim.text):
        issues.append("Rests only on public posts but does not say so")

    if claim.override_reason:
        status = ClaimStatus.OVERRIDE
    else:
        status = ClaimStatus.UNSUPPORTED if issues else ClaimStatus.VERIFIED
    return claim.model_copy(update={"status": status, "issues": issues})


_CITATION = re.compile(r"\[(C\d+(?:,\s*C\d+)*)\]")


def check_narrative(text: str, claims: list[Claim]) -> list[str]:
    """Every sentence must cite claims, and may only repeat figures those claims contain."""
    known = {c.id: c for c in claims if c.status is not ClaimStatus.UNSUPPORTED}
    problems = []
    for sentence in re.split(r"(?<=[.!?\]])\s+(?=[A-Z])", text.strip()):
        ids = [i.strip() for group in _CITATION.findall(sentence) for i in group.split(",")]
        if not ids:
            problems.append(f"No citation: {sentence[:60]}")
            continue
        if missing := [i for i in ids if i not in known]:
            problems.append(f"Cites {', '.join(missing)}, which is missing or unsupported")
            continue
        allowed = [f for i in ids for f, _ in figures(known[i].text)]
        problems += [
            f"The figure {f:g} is not in {', '.join(ids)}"
            for f, d in figures(_CITATION.sub("", sentence))
            if not supported(f, d, allowed)
        ]
    return problems


def check_report(report: SituationReport, lookup: Callable[[str], Evidence | None]) -> SituationReport:
    """Verify all claims and drop evidence links that point nowhere from the actions."""
    claims = [check_claim(c, lookup) for c in report.claims]
    actions = []
    for action in report.actions:
        kept = [i for i in action.evidence_ids if lookup(i)]
        rules = [i for i in action.policy_refs if lookup(i)]
        actions.append(action.model_copy(update={"evidence_ids": kept, "policy_refs": rules}))
    return report.model_copy(update={"claims": claims, "actions": actions})
