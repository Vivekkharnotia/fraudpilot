"""How often the live reason codes agree with SHAP.

The live service explains flags with a lightweight perturbation method (src/fraudpilot/explain.py).
This script compares it with SHAP TreeExplainer on flagged payments from every scenario.

    python eval/explain_agreement.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import shap

from fraudpilot.explain import Explainer
from fraudpilot.model import FraudModel, build_features
from fraudpilot.simulate import SCENARIOS, generate


def main() -> None:
    model = FraudModel.load("models/production/model.joblib")
    ref = pd.read_parquet("data/reference.parquet")
    ours = Explainer(model, ref)
    tree = shap.TreeExplainer(model.clf)
    rows = []
    for i, scenario in enumerate(SCENARIOS):
        if scenario == "bad_model":
            continue
        df = generate(6000, 500 + i, scenario)
        flagged = df[model.predict_proba(df) >= model.threshold].head(150)
        if flagged.empty:
            continue
        a = ours.contributions(flagged)
        sv = tree.shap_values(build_features(flagged))
        sv = pd.DataFrame(np.asarray(sv[1] if isinstance(sv, list) else sv), columns=a.columns, index=a.index)
        for idx in flagged.index:
            o, s = a.loc[idx].sort_values(ascending=False), sv.loc[idx].sort_values(ascending=False)
            rows.append({"scenario": scenario, "top1": o.index[0] == s.index[0],
                         "top1_in_shap_top3": o.index[0] in set(s.index[:3]),
                         "top3_overlap": len(set(o.index[:3]) & set(s.index[:3])) / 3})
    r = pd.DataFrame(rows)
    result = {"payments": len(r), "top_reason_matches_shap": round(r.top1.mean(), 3),
              "top_reason_in_shap_top3": round(r.top1_in_shap_top3.mean(), 3),
              "top3_overlap": round(r.top3_overlap.mean(), 3)}
    Path("eval/explain_agreement.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
