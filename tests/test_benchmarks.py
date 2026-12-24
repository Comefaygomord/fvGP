"""The parts of benchmarks/ that everything else relies on, without any other library."""
import argparse
import io
import os
import sys
import zipfile

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "benchmarks"))
import bench  # noqa: E402
import problems  # noqa: E402
import report  # noqa: E402
import trial  # noqa: E402
from methods import METHODS  # noqa: E402


@pytest.mark.parametrize("name", [*problems.FUNCTIONS, "field3", "mix1", "mix20"])
def test_benchmark_data_are_reproducible_and_standardized(name):
    first, again = problems.draw(name, 300, .1, 1), problems.draw(name, 300, .1, 1)
    assert all(np.array_equal(a, b) for a, b in zip(first, again))
    x, y, x_test, f, observed = first
    assert x.shape == (300, problems.dimension(name)) and x_test.shape[1] == x.shape[1]
    assert abs(y.mean()) < 1e-9 and abs(y.std() - 1) < 1e-9
    assert np.std(observed - f) == pytest.approx(.1, rel=.25)       # the noise, in units of the function


@pytest.mark.parametrize("name", problems.TARGETS)
def test_benchmark_targets_have_their_maximum_at_zero(name):
    target = problems.Target(name, .1, 3)
    values = target.value(np.random.default_rng(1).random((20000, target.D)))
    assert values.max() <= 1e-6 and values.mean() == pytest.approx(-1, abs=.05)
    if target.width: assert target.value(target.optimum)[0] == pytest.approx(0, abs=1e-9)


def test_benchmark_scores_of_a_perfect_forecast():
    rng = np.random.default_rng(0)
    y = rng.standard_normal(20000)
    s = problems.score(np.zeros(20000), np.ones(20000), np.zeros(20000), y)
    assert s["rmse"] == 0 and s["cover95"] == pytest.approx(.95, abs=.01)
    assert s["nlpd"] == pytest.approx(.5 * np.log(2 * np.pi) + .5, abs=.02)
    assert s["crps"] == pytest.approx(1 / np.sqrt(np.pi), abs=.02)      # the known value for a standard normal
    with pytest.raises(ArithmeticError): problems.score(np.full(5, np.nan), None, np.zeros(5), np.zeros(5))


def test_benchmark_reads_a_table_of_kaggle(monkeypatch):
    content = io.BytesIO()
    with zipfile.ZipFile(content, "w") as f: f.writestr("t.csv", "a, y ,kind\n1,2,u\n,3,u\n4 ,5,v\n")
    monkeypatch.setattr(problems.urllib.request, "urlopen", lambda *a, **k: io.BytesIO(content.getvalue()))
    x, y = problems._kaggle("owner/name", "y", ("kind",))()
    assert x.tolist() == [[1.], [4.]] and y.tolist() == [2., 5.]


def test_benchmark_plan_trial_and_report():
    a = argparse.Namespace(profile="quick", methods=None, suites=["regression"], problems=["franke"], n=[60], noise=None,
                           seeds=1)
    trials = bench.plan(a, {"main": {"kind": "ours"}, "competitors": {"kind": "competitors"}})
    assert {t["method"] for t in trials} == \
        {m for m, v in METHODS.items() if v["suite"] == "regression" and not v["min_n"]}
    rows = []
    for t in trials:
        if t["method"] not in ("fvgp_matched", "mean"): continue
        t.update(threads=1, machine="m", code="c")
        result = trial.regression(t, METHODS[t["method"]]["run"])
        rows.append({**t, **result, "status": "ok", "mem_gb": 1., "machine_text": "test", "versions": {"fvgp": "1"},
                     "busy_before": 0., "time": "2026-01-01T00:00:00"})
    assert rows[0]["rmse"] < .2 < rows[1]["rmse"]
    rows.append({**rows[0], "seed": 1, "status": "timeout", "error": "<stopped>"})
    page = report.html(rows)
    assert "fvgp_matched" in page and "&lt;stopped&gt;" in page
