"""Helpers shared by the live demo, the monitor workflow and the agent evaluation."""
from __future__ import annotations

from .model import FraudModel, fit
from .simulate import LABEL, generate

FAULTY_VERSION = "v-hotfix-release"


def faulty_release(prod: FraudModel) -> FraudModel:
    """A deliberately weak model standing in for a bad release: a training bug dropped CASH_OUT fraud."""
    tr = generate(20000, 404)
    tr = tr[(tr["type"] != "CASH_OUT") | (tr[LABEL] == 0)]
    m = fit(tr, generate(10000, 405), {"max_iter": 40}, version=FAULTY_VERSION)
    m.threshold = prod.threshold
    return m


def faulty_history_entry(history: list[dict]) -> dict:
    return {"version": FAULTY_VERSION, "released_at": "2 hours ago",
            "holdout": history[-1]["holdout"] if history else None,
            "note": "hotfix release; holdout metrics copied from the release ticket"}
