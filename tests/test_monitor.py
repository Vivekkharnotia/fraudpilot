from fraudpilot.model import evaluate, fit
from fraudpilot.monitor import run_check
from fraudpilot.simulate import FEATURES, LABEL, generate


def _setup():
    m = fit(generate(40000, 1), generate(15000, 2), {"max_iter": 120})
    ref = generate(4000, 3)
    return m, ref, evaluate(m, generate(15000, 4))


def test_normal_traffic_raises_no_alert(tmp_path):
    m, ref, rm = _setup()
    s = run_check(m, ref, generate(6000, 9)[FEATURES + [LABEL]], rm, tmp_path, html=False)
    assert s["alert"] is False


def test_data_bug_is_reported_as_data_quality_issue(tmp_path):
    m, ref, rm = _setup()
    s = run_check(m, ref, generate(6000, 9, "balance_bug")[FEATURES + [LABEL]], rm, tmp_path, html=False)
    assert s["alert"] and s["data_quality_issues"]
    assert (tmp_path / "drift.json").exists() and (tmp_path / "performance.json").exists()
