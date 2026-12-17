"""Format the promotion gate result as a Markdown comment."""
import json
import sys

g = json.load(open(sys.argv[1]))
lines = [f"### Promotion gate: {'passed ✅' if g['passed'] else 'failed ❌'}",
         f"Candidate `{g['candidate']}` vs production `{g['production']}`", "",
         "| Evaluation set | Model | PR-AUC | Precision | Recall |", "|---|---|---|---|---|"]
for name, r in g["sets"].items():
    for who in ("production", "candidate"):
        if who in r:
            m = r[who]
            lines.append(f"| {name} | {who} | {m['pr_auc']:.3f} | {m['precision']:.3f} | {m['recall']:.3f} |")
lines += ["", *[f"- {x}" for x in g["reasons"]]]
print("\n".join(lines))
