"""PaySim-style mobile payment transaction simulator.

Generates synthetic transactions with readable features and known fraud
patterns, plus controlled "scenarios" that change the data the way real
payment traffic changes. Every scenario has a ground-truth cause and the
action an engineer should take, which is what the AI ops agent is evaluated on.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

TYPES = ["PAYMENT", "TRANSFER", "CASH_OUT", "CASH_IN", "DEBIT"]
TYPE_P = [0.38, 0.10, 0.33, 0.16, 0.03]
TYPE_SCALE = {"PAYMENT": 1500, "TRANSFER": 25000, "CASH_OUT": 18000, "CASH_IN": 15000, "DEBIT": 800}

FEATURES = [
    "type", "amount", "hour", "oldbalance_orig", "newbalance_orig",
    "oldbalance_dest", "newbalance_dest", "account_age_days",
    "txns_last_24h", "new_device",
]
NUMERIC = [f for f in FEATURES if f != "type"]
LABEL = "is_fraud"


@dataclass(frozen=True)
class Scenario:
    name: str
    description: str
    cause: str          # ground-truth primary cause
    action: str         # ground-truth correct action: retrain | fix_data_pipeline | monitor | rollback


SCENARIOS: dict[str, Scenario] = {
    "baseline": Scenario("baseline", "Normal traffic, same as training data.", "none", "monitor"),
    "smurfing": Scenario(
        "smurfing",
        "Fraudsters switch to many small, rapid CASH_OUT transactions instead of a few large transfers.",
        "fraud_pattern_shift", "retrain"),
    "merchant_fraud": Scenario(
        "merchant_fraud",
        "Fraud appears in PAYMENT transactions (fake merchants), a type that had almost no fraud before.",
        "fraud_pattern_shift", "retrain"),
    "festival_sale": Scenario(
        "festival_sale",
        "Festival sale: legitimate amounts and transaction counts rise, more new devices. Fraud behaviour unchanged.",
        "legitimate_seasonal_shift", "monitor"),
    "balance_bug": Scenario(
        "balance_bug",
        "Upstream data bug: balance columns arrive as 0 for most transactions.",
        "data_quality_issue", "fix_data_pipeline"),
    "bad_model": Scenario(
        "bad_model",
        "Inputs unchanged, but a newly deployed model performs worse than the previous version.",
        "bad_model_release", "rollback"),
}


def _base(n: int, rng: np.random.Generator, fraud_rate: float) -> pd.DataFrame:
    t = rng.choice(TYPES, size=n, p=TYPE_P)
    scale = np.array([TYPE_SCALE[x] for x in t])
    amount = rng.lognormal(mean=0.0, sigma=0.9, size=n) * scale
    hour = rng.choice(24, size=n, p=_hour_p(day=True))
    oldbal = rng.lognormal(10.3, 1.1, size=n)
    out = np.isin(t, ["PAYMENT", "TRANSFER", "CASH_OUT", "DEBIT"])
    amount = np.where(out, np.minimum(amount, oldbal * rng.uniform(0.05, 0.9, n)), amount)
    newbal = np.where(out, oldbal - amount, oldbal + amount)
    old_dest = np.where(t == "PAYMENT", 0.0, rng.lognormal(10.8, 1.3, size=n))
    new_dest = np.where(t == "PAYMENT", 0.0, old_dest + np.where(out, amount, -np.minimum(amount, old_dest)))
    df = pd.DataFrame({
        "type": t,
        "amount": amount,
        "hour": hour,
        "oldbalance_orig": oldbal,
        "newbalance_orig": newbal,
        "oldbalance_dest": old_dest,
        "newbalance_dest": new_dest,
        "account_age_days": rng.gamma(2.0, 400, size=n).astype(int) + 1,
        "txns_last_24h": rng.poisson(2.0, size=n),
        "new_device": (rng.random(n) < 0.05).astype(int),
        LABEL: 0,
    })
    look = np.flatnonzero((rng.random(n) < 0.02) & np.isin(t, ["TRANSFER", "CASH_OUT"]))
    df.loc[look, "amount"] = df.loc[look, "oldbalance_orig"] * rng.uniform(0.6, 1.0, len(look))
    df.loc[look, "newbalance_orig"] = df.loc[look, "oldbalance_orig"] - df.loc[look, "amount"]
    df.loc[look, "hour"] = rng.choice(24, size=len(look), p=_hour_p(day=False))
    df.loc[look, "new_device"] = (rng.random(len(look)) < 0.3).astype(int)
    # Classic fraud: account takeover -> large TRANSFER / CASH_OUT that empties the account,
    # often at night, from a new device, on a young account.
    k = rng.binomial(n, fraud_rate)
    idx = rng.choice(n, size=k, replace=False)
    _make_fraud(df, idx, rng, style="takeover")
    return df


def _hour_p(day: bool) -> np.ndarray:
    h = np.arange(24)
    if day:
        w = np.exp(-((h - 14) ** 2) / 30) + 0.05
    else:
        w = np.exp(-((((h + 12) % 24) - 14) ** 2) / 12) + 0.02   # peaks around 2 AM
    return w / w.sum()


def _make_fraud(df: pd.DataFrame, idx: np.ndarray, rng: np.random.Generator, style: str) -> None:
    m = len(idx)
    if m == 0:
        return
    if style == "takeover":
        types = rng.choice(["TRANSFER", "CASH_OUT"], size=m)
        oldbal = rng.lognormal(10.8, 1.0, size=m)
        amount = oldbal * rng.uniform(0.55, 1.0, size=m)
        night = rng.random(m) < 0.6
        hours = np.where(night, rng.choice(24, size=m, p=_hour_p(day=False)), rng.choice(24, size=m, p=_hour_p(day=True)))
        txns = rng.poisson(3.0, size=m)
        new_dev = (rng.random(m) < 0.55).astype(int)
        age = np.where(rng.random(m) < 0.6, rng.gamma(1.2, 120, size=m), rng.gamma(2.0, 400, size=m)).astype(int) + 1
    elif style == "smurfing":
        types = np.array(["CASH_OUT"] * m)
        oldbal = rng.lognormal(10.3, 1.0, size=m)
        amount = rng.uniform(300, 2500, size=m)
        amount = np.minimum(amount, oldbal * 0.3)
        hours = rng.choice(24, size=m, p=_hour_p(day=True))
        txns = rng.poisson(14.0, size=m)
        new_dev = (rng.random(m) < 0.15).astype(int)
        age = rng.gamma(2.0, 400, size=m).astype(int) + 1
    elif style == "merchant":
        types = np.array(["PAYMENT"] * m)
        oldbal = rng.lognormal(10.3, 1.0, size=m)
        amount = oldbal * rng.uniform(0.3, 0.7, size=m)
        hours = rng.choice(24, size=m, p=_hour_p(day=True))
        txns = rng.poisson(2.5, size=m)
        new_dev = (rng.random(m) < 0.2).astype(int)
        age = rng.gamma(2.0, 400, size=m).astype(int) + 1
    else:
        raise ValueError(style)
    df.loc[idx, "type"] = types
    df.loc[idx, "amount"] = amount
    df.loc[idx, "oldbalance_orig"] = oldbal
    df.loc[idx, "newbalance_orig"] = oldbal - amount
    old_dest = np.where(types == "PAYMENT", 0.0, rng.lognormal(10.8, 1.3, size=m))
    df.loc[idx, "oldbalance_dest"] = old_dest
    # Fraud destinations often fail to show the credited amount (mule accounts).
    df.loc[idx, "newbalance_dest"] = np.where(types == "PAYMENT", 0.0,
                                              np.where(rng.random(m) < 0.35, old_dest, old_dest + amount))
    df.loc[idx, "hour"] = hours
    df.loc[idx, "txns_last_24h"] = txns
    df.loc[idx, "new_device"] = new_dev
    df.loc[idx, "account_age_days"] = age
    df.loc[idx, LABEL] = 1


def generate(n: int, seed: int, scenario: str = "baseline", fraud_rate: float = 0.012,
             severity: float = 1.0) -> pd.DataFrame:
    """Generate n transactions for a scenario. severity in (0, 1] scales how strong the change is."""
    parts = scenario.split("+")   # "festival_sale+balance_bug" applies both changes, in order
    for p in parts:
        if p not in SCENARIOS:
            raise ValueError(f"unknown scenario {p}; choose from {list(SCENARIOS)}")
    rng = np.random.default_rng(seed)
    df = _base(n, rng, fraud_rate)
    for p in parts:
        df = _apply(df, p, rng, n, fraud_rate, severity)
    df["amount"] = df["amount"].round(2)
    return df.sample(frac=1.0, random_state=seed % 2**32).reset_index(drop=True)


def _apply(df: pd.DataFrame, scenario: str, rng: np.random.Generator, n: int, fraud_rate: float,
           severity: float) -> pd.DataFrame:
    if scenario == "smurfing":
        # Most new fraud is the small rapid cash-out pattern.
        k = rng.binomial(n, fraud_rate * 1.5 * severity)
        idx = rng.choice(np.flatnonzero(df[LABEL] == 0), size=k, replace=False)
        _make_fraud(df, idx, rng, style="smurfing")
    elif scenario == "merchant_fraud":
        k = rng.binomial(n, fraud_rate * 1.2 * severity)
        idx = rng.choice(np.flatnonzero(df[LABEL] == 0), size=k, replace=False)
        _make_fraud(df, idx, rng, style="merchant")
    elif scenario == "festival_sale":
        # Sale season: genuine customers move more money and shop in the evening.
        # Every money column scales together, so each customer's behaviour stays consistent.
        legit = (df[LABEL] == 0).to_numpy()
        bump = 1.0 + 0.3 * severity
        for c in ["amount", "oldbalance_orig", "newbalance_orig", "oldbalance_dest", "newbalance_dest"]:
            df.loc[legit, c] = df.loc[legit, c] * bump
        ev = legit & (rng.random(n) < 0.4 * severity)
        h = np.arange(24); w = np.exp(-((h - 20) ** 2) / 6); w = w / w.sum()
        df.loc[ev, "hour"] = rng.choice(24, size=int(ev.sum()), p=w)
    elif scenario == "balance_bug":
        bad = rng.random(n) < 0.8 * severity
        for c in ["oldbalance_orig", "newbalance_orig", "oldbalance_dest", "newbalance_dest"]:
            df.loc[bad, c] = 0.0
    # "bad_model" changes nothing in the data; the problem is the model release.
    return df


def main() -> None:
    p = argparse.ArgumentParser(description="Generate simulated payment transactions")
    p.add_argument("--n", type=int, default=200_000)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--scenario", default="baseline", help=f"one of {list(SCENARIOS)}, or two joined with +")
    p.add_argument("--severity", type=float, default=1.0)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    df = generate(a.n, a.seed, a.scenario, severity=a.severity)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(a.out, index=False)
    print(f"wrote {len(df)} rows to {a.out} (fraud rate {df[LABEL].mean():.4f})")


if __name__ == "__main__":
    main()
