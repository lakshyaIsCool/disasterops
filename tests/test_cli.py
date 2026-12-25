import argparse
import re
from pathlib import Path

import pytest

from disasterops import cli


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "PROJECT_ROOT", tmp_path)
    return tmp_path / ".env"


def values(path):
    return dict(re.findall(r"^(\w+)=(.+)$", path.read_text("utf-8"), re.M))


def test_init_creates_every_secret(env):
    assert cli.init(None) == 0
    found = values(env)
    assert set(found) == set(cli.SECRETS)
    assert len(set(found.values())) == 3 and all(len(v) >= 20 for v in found.values())


def test_init_fills_a_copy_of_the_example_file(env):
    env.write_text((Path(__file__).parents[1] / ".env.example").read_text("utf-8"), "utf-8")
    cli.init(None)
    text = env.read_text("utf-8")
    assert set(cli.SECRETS) <= set(values(env))
    assert all(text.count(f"\n{name}=") == 1 for name in cli.SECRETS)


def test_init_keeps_existing_values(env, capsys):
    env.write_text("DISASTEROPS_ANALYST_TOKEN=mine\nOTHER=1", "utf-8")
    cli.init(None)
    first = env.read_text("utf-8")
    assert values(env)["DISASTEROPS_ANALYST_TOKEN"] == "mine" and values(env)["OTHER"] == "1"
    cli.init(None)
    assert env.read_text("utf-8") == first
    assert "already complete" in capsys.readouterr().out


@pytest.mark.parametrize(("known", "hint"), [([], "No drills are installed"), ([{"id": "a"}, {"id": "b"}], "a, b")])
def test_an_unknown_incident_gets_a_clear_answer(monkeypatch, capsys, known, hint):
    monkeypatch.setattr("disasterops.data.pack.list_scenarios", lambda: known)
    assert cli.run(argparse.Namespace(incident="nowhere", without=[], json=False)) == 2
    assert hint in capsys.readouterr().err
