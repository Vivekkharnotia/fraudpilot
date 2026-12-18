"""Draw the paper's figures from the saved results (paper/results/*.json, eval/results.json).

    python paper/figures.py      # writes paper/figures/fig1..fig4 as TIFF (300 dpi) and PNG

Figures are black and white with patterns, drawn at twice the final size for an 85 mm
column, as the journal asks.
"""
from __future__ import annotations

import collections
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "paper" / "results"
OUT = ROOT / "paper" / "figures"
W = 170 / 25.4                     # 170 mm = twice an 85 mm column
plt.rcParams.update({"font.family": "serif", "font.serif": ["Liberation Serif", "Times New Roman", "DejaVu Serif"],
                     "font.size": 17, "axes.linewidth": 1.2, "axes.edgecolor": "black", "axes.labelcolor": "black",
                     "xtick.color": "black", "ytick.color": "black", "legend.frameon": False,
                     "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.06})


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.tif", format="tiff", pil_kwargs={"compression": "tiff_lzw"})
    fig.savefig(OUT / f"{name}.png")
    plt.close(fig)


def fig1_architecture():
    fig, ax = plt.subplots(figsize=(W, W * 0.67))
    ax.set_xlim(0, 100); ax.set_ylim(-5, 62); ax.axis("off")

    def box(x, y, w, h, title, lines, bold=False, dashed=False):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.2",
                                    fc="white", ec="black", lw=2.4 if bold else 1.3,
                                    ls=(0, (5, 3)) if dashed else "-"))
        ax.text(x + w / 2, y + h - 2.2, title, ha="center", va="top", fontsize=12, fontweight="bold")
        ax.text(x + w / 2, y + h - 6.2, "\n".join(lines), ha="center", va="top", fontsize=10.5, linespacing=1.3)

    def arrow(p, q, text=None, off=(0, 0), style="-|>", ls="-"):
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=17, lw=1.5, color="black", ls=ls))
        if text:
            ax.text((p[0] + q[0]) / 2 + off[0], (p[1] + q[1]) / 2 + off[1], text, ha="center", va="center",
                    fontsize=10.5, style="italic")

    # top row: release path and live scoring
    box(0.5, 40, 25, 15, "Promotion gate", ["ships only if it beats", "the live model"], dashed=True)
    box(37.5, 40, 25, 15, "Scoring service", ["gradient boosting", "+ reason codes"], bold=True)
    box(74.5, 40, 25, 15, "Monitor", ["drift, data quality,", "recall and precision"])
    # middle row: diagnosis and approval
    box(0.5, 17, 25, 15, "Heal workflow", ["retrain, roll back or", "fix the data feed"])
    box(37.5, 17, 25, 15, "Human approval", ["GitHub issue with", "cause and evidence"])
    box(74.5, 17, 25, 15, "AI ops agent", ["LangGraph agent", "with MCP tools"], bold=True)
    # bottom: evidence
    box(74.5, -4, 25, 14, "Evidence files", ["drift, data quality,", "performance, releases"], dashed=True)

    ax.text(50, 60.6, "payments in", ha="center", va="center", fontsize=10.5, style="italic")
    arrow((50, 59.2), (50, 55.6))
    arrow((63.0, 47.5), (74.0, 47.5), "labels", off=(0, 2.0))
    arrow((26.0, 47.5), (37.0, 47.5), "deploy", off=(0, 2.0))
    arrow((87, 39.6), (87, 32.4), "alert", off=(4.0, 0))
    arrow((74.0, 24.5), (63.0, 24.5), "diagnosis", off=(0, 2.0))
    arrow((37.0, 24.5), (26.0, 24.5), "approved", off=(0, 2.0))
    arrow((13, 32.4), (13, 39.6), "candidate", off=(6.0, 0))
    arrow((87, 10.4), (87, 16.6), "read", off=(3.6, 0), ls=(0, (4, 3)))
    save(fig, "fig1_architecture")


def fig2_detection():
    rows = json.loads((RES / "detection.json").read_text())
    g = collections.defaultdict(list)
    for r in rows:
        g[(r["scenario"], r["severity"])].append(r["alert"])
    fig, ax = plt.subplots(figsize=(W, W * 0.6))
    styles = {"smurfing": ("Small rapid cash-outs (fraud shift)", "o", "-"),
              "merchant_fraud": ("Fake merchants (fraud shift)", "s", "--"),
              "balance_bug": ("Zero-balance feed bug (data fault)", "^", "-."),
              "festival_sale": ("Festival sale (genuine change)", "D", ":")}
    sev = [0.2, 0.4, 0.6, 0.8, 1.0]
    for sc, (label, mk, ls) in styles.items():
        y = [100 * sum(g[(sc, s)]) / len(g[(sc, s)]) for s in sev]
        ax.plot(sev, y, ls=ls, marker=mk, ms=10, color="black", mfc="white", mew=1.6, lw=1.8, label=label)
    base = 100 * sum(g[("baseline", 1.0)]) / len(g[("baseline", 1.0)])
    ax.axhline(base, color="black", lw=1, ls=(0, (1, 2)))
    ax.text(0.44, base + 3, f"normal traffic: {base:.0f}% false alerts (30 windows)", fontsize=13.5, va="bottom")
    ax.set_xlabel("Incident severity (simulator scale)")
    ax.set_ylabel("Windows raising an alert (%)")
    ax.set_xticks(sev); ax.set_ylim(-5, 108); ax.set_xlim(0.17, 1.03)
    ax.legend(loc="center right", fontsize=13.5, handlelength=2.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    save(fig, "fig2_detection")


def fig3_healing():
    h = json.loads((RES / "healing.json").read_text())
    w = [x["window"] for x in h["windows"]]
    fig, ax = plt.subplots(figsize=(W, W * 0.55))
    ax.plot(w, [100 * x["static"]["recall"] for x in h["windows"]], "-", marker="o", ms=9, mfc="white",
            color="black", lw=1.8, label="Static model (no healing)")
    ax.plot(w, [100 * x["healed"]["recall"] for x in h["windows"]], "--", marker="s", ms=9, mfc="black",
            color="black", lw=1.8, label="Retrained after approval")
    ax.axvspan(4.5, 12.5, color="0.9", lw=0)
    ax.axvline(5, color="black", lw=1, ls=":"); ax.axvline(7, color="black", lw=1, ls=":")
    ax.text(5.08, 103, "alert", fontsize=13.5, va="top"); ax.text(7.08, 103, "retrained model live", fontsize=13.5, va="top")
    ax.text(1.0, 6, "normal traffic", fontsize=13.5); ax.text(8.6, 6, "cash-out fraud shift", fontsize=13.5)
    ax.set_xlabel("Monitoring window (8,000 payments each)")
    ax.set_ylabel("Fraud recall (%)")
    ax.set_xticks(w); ax.set_ylim(0, 105); ax.set_xlim(0.5, 12.5)
    ax.legend(loc="center left", bbox_to_anchor=(0.56, 0.5), fontsize=13.5)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    save(fig, "fig3_healing")


def fig4_agent():
    d = json.loads((ROOT / "eval" / "results.json").read_text())
    groups = [("baseline", "Normal\ntraffic"), ("festival_sale", "Festival\nsale"), ("smurfing", "Cash-out\nfraud"),
              ("merchant_fraud", "Merchant\nfraud"), ("balance_bug", "Feed\nbug"), ("bad_model", "Bad\nrelease"),
              ("mixed", "Mixed\nincidents")]
    def acc(cases, key):
        out = []
        for g, _ in groups:
            sel = [c for c in cases if (c["scenario"].startswith("mixed") if g == "mixed" else c["scenario"] == g)]
            out.append(100 * sum(c[key] == c["action"] for c in sel) / len(sel) if sel else 0)
        return out
    agent = acc(d["agent_cases"], "pred_action")
    rule = acc(json.loads((ROOT / "paper" / "results" / "rule_cases.json").read_text())["naive"], "pred_action")
    fig, ax = plt.subplots(figsize=(W, W * 0.55))
    x = range(len(groups)); bw = 0.38
    ax.bar([i - bw / 2 for i in x], rule, bw, fc="white", ec="black", hatch="///", lw=1.3,
           label="Rule: retrain on any alert")
    ax.bar([i + bw / 2 for i in x], agent, bw, fc="0.25", ec="black", lw=1.3, label="Language-model agent")
    ax.set_xticks(list(x)); ax.set_xticklabels([n for _, n in groups], fontsize=13)
    ax.set_ylabel("Correct action (%)"); ax.set_ylim(0, 118)
    ax.legend(loc="upper center", ncol=2, fontsize=14, bbox_to_anchor=(0.5, 1.02))
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    save(fig, "fig4_agent")


def fig5_pr_curves():
    d = json.loads((RES / "classifier.json").read_text())["models"]
    fig, ax = plt.subplots(figsize=(W, W * 0.6))
    for key, label, ls in [("first_release", "First release", "--"), ("tuned", "Tuned (deployed)", "-")]:
        m = d[key]; c = m["pr_curve_test1"]
        ax.plot([100 * r for r in c["recall"]], [100 * p for p in c["precision"]], ls=ls, color="black", lw=1.8,
                label=f"{label}, PR-AUC {m['mean']['pr_auc']:.3f}")
    ax.axhline(90, color="black", lw=1, ls=(0, (1, 2)))
    ax.text(3, 91.2, "target precision 90%", fontsize=13.5, va="bottom")
    for key, mk in [("first_release", "o"), ("tuned", "s")]:
        r = d[key]["recall_at_precision"]["0.9"]
        ax.plot([100 * r], [90], marker=mk, ms=10, color="black", mfc="white", mew=1.6, ls="none")
    ax.set_xlabel("Recall (%)"); ax.set_ylabel("Precision (%)")
    ax.set_xlim(0, 101); ax.set_ylim(0, 103)
    ax.legend(loc="lower left", fontsize=13.5, handlelength=2.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    save(fig, "fig5_pr_curves")


if __name__ == "__main__":
    fig1_architecture(); fig2_detection(); fig3_healing()
    fig4_agent(); fig5_pr_curves()
