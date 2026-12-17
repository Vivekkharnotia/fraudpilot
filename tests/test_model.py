import numpy as np

from fraudpilot.model import evaluate, fit
from fraudpilot.simulate import FEATURES, LABEL, SCENARIOS, generate


def test_simulator_is_reproducible_and_has_all_columns():
    a, b = generate(2000, 5), generate(2000, 5)
    assert a.equals(b)
    assert set(FEATURES + [LABEL]) <= set(a.columns)
    assert 0.005 < a[LABEL].mean() < 0.03


def test_every_scenario_generates():
    for name in SCENARIOS:
        df = generate(1000, 1, name)
        assert len(df) == 1000 and df[FEATURES].notna().all().all()


def test_balance_bug_zeroes_balances():
    df = generate(5000, 1, "balance_bug")
    assert (df["oldbalance_orig"] == 0).mean() > 0.6


def test_model_learns_and_retraining_fixes_new_pattern():
    base = fit(generate(40000, 1), generate(15000, 2), {"max_iter": 120})
    assert evaluate(base, generate(15000, 3))["pr_auc"] > 0.7
    shifted = generate(15000, 4, "smurfing")
    before = evaluate(base, shifted)["recall"]
    import pandas as pd
    new = fit(pd.concat([generate(40000, 1), generate(15000, 5, "smurfing")]), generate(15000, 6, "smurfing"),
              {"max_iter": 120})
    after = evaluate(new, shifted)["recall"]
    assert after > before + 0.2


def test_reason_codes_add_up_to_the_model_score():
    from fraudpilot.explain import Explainer
    from fraudpilot.model import build_features

    m = fit(generate(20000, 1), generate(8000, 2), {"max_iter": 60})
    df = generate(400, 7, "merchant_fraud")
    ex = Explainer(m)
    c = ex.contributions(df)
    roots = sum(t.nodes["value"][0] for t in ex.trees)
    raw = m.clf.decision_function(build_features(df))
    assert np.abs(ex.baseline + roots + c.sum(axis=1).to_numpy() - raw).max() < 1e-6
    reasons = ex.reasons(df[m.predict_proba(df) >= m.threshold].head(5))
    assert all(isinstance(r["text"], str) for rs in reasons for r in rs)
