"""The benchmark's own arithmetic and graders. A grader that cannot fail proves nothing."""

import csv

import pytest

from disasterops.benchmark import judge
from disasterops.benchmark.graders import Subject, matches, numbers
from disasterops.benchmark.runner import wilson
from disasterops.benchmark.tasks import Task


class TinyTruth:
    names = {"S01": "Alpha", "S02": "Beta"}  # noqa: RUF012


@pytest.fixture
def subject(finished):
    service, run_id, _ = finished
    return Subject("tiny", service, run_id, TinyTruth())


def ask(subject, text, check, gold, tool, *tags):
    return subject.grade(Task("T-01", "perception", "tiny", text, check, gold, tool, list(tags)))


@pytest.mark.parametrize(
    ("hits", "n", "low", "high"), [(0, 0, 0, 1), (12, 12, 0.757, 1), (0, 146, 0, 0.026), (81, 100, 0.722, 0.875)]
)
def test_wilson_interval_matches_known_values(hits, n, low, high):
    assert wilson(hits, n) == pytest.approx((low, high), abs=0.001)


def test_dates_names_and_return_periods_are_not_figures():
    text = "On 30 May 2017 Tile 03 passed its 20-year level with 1,820 people and 5.23 km (S18)."
    assert numbers(text) == ["1,820", "5.23"]


def test_a_shown_figure_must_round_from_a_stored_one():
    assert matches("1,820", [1819.6])
    assert matches("71", [0.708])
    assert not matches("1,850", [1819.6])
    assert not matches("400", [17, 245])


def test_a_range_is_graded_against_the_truth(subject):
    right = ask(subject, "How many square kilometres are flooded in Alpha?", "interval", 3.6, "flood.area")
    wrong = ask(subject, "How many square kilometres are flooded in Alpha?", "interval", 900.0, "flood.area")
    assert (right.passed, right.covered, wrong.passed, wrong.covered) == (True, True, False, False)
    assert right.width > 0


def test_an_answer_to_an_unanswerable_question_fails(subject):
    assert ask(subject, "How deep is the water in Alpha?", "refuse", None, "none.depth", "unanswerable").passed
    row = ask(subject, "How many people are exposed in Alpha?", "refuse", None, "none.depth", "unanswerable")
    assert not row.passed
    assert row.refused is False


def test_an_invented_figure_is_caught_by_the_independent_check(subject):
    assert subject.unsupported_claims() == []
    row = subject.service.get(subject.run_id)
    report = {**row.report}
    report["claims"] = [{**c} for c in report["claims"]]
    report["claims"][0]["text"] = "About 987,654 people are trapped."
    subject.service._update(subject.run_id, report=report)
    assert subject.unsupported_claims() == [report["claims"][0]["id"]]


def test_every_report_version_is_worse_in_its_own_way(subject, tmp_path):
    text = judge.as_text(subject.report)
    versions = {name: change(text) for name, change in judge.VERSIONS.items()}
    assert len(set(versions.values())) == 4
    assert "(range" not in versions["no-limits"] and "Not answered" not in versions["no-limits"]
    assert "Actions for approval" not in versions["no-actions"]
    paths = judge.export({"tiny": subject.report}, tmp_path / "reports")
    sheet = list(csv.DictReader((tmp_path / "human_labels_template.csv").open(encoding="utf-8")))
    assert [r["report"] for r in sheet] == [p.stem for p in paths]
    assert not any(r["clarity"] for r in sheet)
    without = judge.export({"empty": subject.report.model_copy(update={"actions": []})}, tmp_path / "other")
    assert [p.stem for p in without] == ["empty--original", "empty--no-limits", "empty--wrong-figures"]
    assert without[0].read_text("utf-8").endswith("Actions for approval\n- None")


def test_the_judge_is_not_called_calibrated_without_enough_people():
    scores = {f"r{i}": 1 + i % 5 for i in range(40)}
    few = dict(list(scores.items())[:29])
    assert judge.calibrate(scores, few)["status"] == "not_calibrated"
    result = judge.calibrate(scores, {k: min(5, v + 0.5) for k, v in scores.items()})
    assert result["status"] == "calibrated"
    assert result["mean_error_after"] < result["mean_error_before"]


def test_empty_label_rows_do_not_count(tmp_path):
    path = tmp_path / "labels.csv"
    head = ",".join(["report", "grader", *judge.CRITERIA])
    path.write_text(f"{head}\na,Ann,5,4,3,4,4\na,Bo,3,4,3,2,3\nb,,,,,,\n", encoding="utf-8")
    assert judge.read_labels(path) == {"a": 3.5}
