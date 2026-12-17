# Paper: reproducing every number and figure

Target journal: Journal of Scientific & Industrial Research (CSIR-NIScPR).

```bash
pip install -r requirements-dev.txt && pip install -e .
dvc repro                                  # data and the baseline model
python paper/experiments.py                # paper/results/*.json (fixed seeds)
python eval/build_cases.py --out eval/cases
python paper/rule_baselines.py             # paper/results/rule_cases.json
python eval/run_eval.py --cases eval/cases # agent evaluation (needs GROQ_API_KEY) -> eval/results.json
python eval/compare_models.py              # eval/model_comparison.json (Table 2)
python paper/figures.py                    # paper/figures/*.tif and *.png
# (manuscript files are kept out of the public repository until the review is complete)
```

Figures are drawn only by `figures.py` from the result files; nothing is drawn or edited by hand
or by a generative tool.
