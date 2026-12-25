from datetime import datetime

import pytest

from disasterops.agents.allocation import SHELTER_SOURCE
from disasterops.agents.query import INTENTS, REFUSALS, QueryAgent, Refused
from disasterops.schemas import ClaimStatus
from disasterops.storage.evidence import EvidenceStore


@pytest.fixture
def agent(finished, db):
    service, run_id, _ = finished
    row = service.get(run_id)
    return QueryAgent(EvidenceStore(db, run_id), row.layers, row.plan, row.as_of, service.knowledge)


def use(agent, tool, question):
    """Run one tool through the same checks as a routed question."""
    agent.route = lambda _q: (tool, 1.0)
    return agent.ask(question)


def test_every_intent_has_a_tool_or_a_refusal(agent):
    assert set(INTENTS) == set(agent._tools) | set(REFUSALS)


@pytest.mark.parametrize(
    ("tool", "question", "part"),
    [
        ("flood.area", "How large is the flood in Alpha?", "In Alpha there are about"),
        ("people.exposed", "People exposed?", "Across all mapped sectors"),
        ("flood.rank", "Which sector is flooded most?", "Alpha has the most"),
        ("river.peak", "Highest flow of the Test River?", "peaked at 320"),
        ("river.on_date", "Flow on 24 May?", "24 May 2017 was 160"),
        ("rain.on_date", "Rain on 2017-05-23?", "23 May 2017 was 35"),
        ("river.trend", "Is it falling?", "is falling"),
        ("river.level", "Did it pass the 5-year level?", "passed its 5-year"),
        ("official.figure", "How many people are missing?", "counts 7 people missing"),
        ("social.count", "Posts about urgent needs?", "of 62 public posts"),
        ("plan.summary", "Recommended plan?", "The balanced choice is"),
        ("shelter.list", "Possible shelters?", "public buildings outside the mapped water"),
        ("shelter.list", "Shelters near Beta?", "of the centre of Beta"),
    ],
)
def test_answers_are_verified_against_evidence(agent, tool, question, part):
    answer = use(agent, tool, question)
    assert not answer.refused, answer.text
    assert part in answer.text
    assert answer.status == ClaimStatus.VERIFIED
    assert all(agent.store.get(i) for i in answer.evidence_ids)


@pytest.mark.parametrize(
    ("tool", "question", "part"),
    [
        ("flood.area", "How large is the flood in Atlantis?", "not one of the areas"),
        ("people.exposed", "People exposed in sector S77?", "not one of the areas"),
        ("river.on_date", "Flow on 15 June?", "after the report time"),
        ("river.on_date", "Flow on 31 February?", "does not exist"),
        ("river.level", "Did it pass the 100-year level?", "No 100-year level"),
        ("damage.count", "How many buildings were destroyed?", "too coarse"),
        ("official.figure", "How many people were injured officially?", "does not give that figure"),
        ("none.depth", "How deep is it?", "not how deep"),
    ],
)
def test_unanswerable_questions_are_refused_with_what_is_needed(agent, tool, question, part):
    answer = use(agent, tool, question)
    assert answer.refused
    assert part in answer.text
    assert answer.needed


def test_shelters_with_equal_or_numbered_names_keep_their_own_distance(agent, monkeypatch):
    parent = next(e for e in agent.store.all() if e.source_id == SHELTER_SOURCE)
    west, south, east, north = agent.layers["sectors"][0]["bounds"]
    lon, lat = (west + east) / 2, (south + north) / 2
    names = ["Town School", "Town School", "School 23"]
    sites = [{"name": n, "kind": "school", "lon": lon, "lat": lat + 0.01 * (i + 1)} for i, n in enumerate(names)]
    listed = parent.model_copy(update={"payload": parent.payload | {"sites": sites}})
    monkeypatch.setattr(agent, "_evidence", lambda *_: [listed])
    answer = use(agent, "shelter.list", "Shelters near Alpha?")
    assert not answer.refused, answer.needed
    assert [part in answer.text for part in ("1.1 km", "2.2 km", "School 23 (school, 3.3 km)")] == [True] * 3


def test_an_answer_that_fails_the_check_is_withheld(agent, monkeypatch):
    real = agent._tools["river.trend"]

    def wrong(question):
        answer = real(question)
        answer.text = "The river is 987,654 metres high."
        return answer

    monkeypatch.setitem(agent._tools, "river.trend", wrong)
    answer = use(agent, "river.trend", "Trend?")
    assert answer.refused
    assert "987,654" not in answer.text


def test_repeated_questions_do_not_pile_up_evidence(agent):
    use(agent, "river.peak", "Peak?")
    before = len(agent.store.ids())
    use(agent, "river.peak", "Peak?")
    assert len(agent.store.ids()) == before


def test_policy_search_respects_the_report_time(knowledge):
    early = datetime.fromisoformat("2017-05-30T00:00:00+00:00")
    late = datetime.fromisoformat("2018-01-01T00:00:00+00:00")
    assert knowledge.official_reports("sri-lanka-2017", early)[0].document == "HIST-LKA-2017-OCHA"
    assert len(knowledge.official_reports("sri-lanka-2017", late)) > 1
    documents = {h.passage.document for h in knowledge.search("people affected deaths Sri Lanka", as_of=early, k=20)}
    assert "HIST-LKA-2017-PDNA" not in documents


def test_refused_carries_its_reason():
    assert Refused("why", "what").needed == "what"


def test_naming_a_source_or_a_thing_settles_the_tool(agent):
    """The stub embedder knows only shared words, so these pass through the cues."""
    assert agent.choose("How deep is the water in Alpha?")[0] == "none.depth"
    assert agent.choose("How many posts talk about displaced people?")[0] == "social.count"
    assert agent.choose("Describe the suggested plan.")[0] == "plan.summary"
    assert agent.choose("Which plan is fastest?")[0] == "plan.fastest"
    assert not agent.choose("How much rain fell in total?")[0].endswith("on_date")
    assert agent.choose("Which schools near Alpha could take people in?")[0] == "shelter.list"


@pytest.mark.parametrize(
    ("ranked", "question", "part"),
    [
        ("people.rank", "How many people are exposed in Beta?", "In Beta there are about"),
        ("flood.rank", "Flooded area of Beta?", "In Beta there are about"),
        ("people.rank", "How many people are exposed?", "Across all mapped sectors"),
        ("people.rank", "Which sector has the most people exposed?", "has the most"),
    ],
)
def test_a_named_sector_gets_its_own_number_and_not_the_ranking(agent, ranked, question, part):
    assert part in use(agent, ranked, question).text
