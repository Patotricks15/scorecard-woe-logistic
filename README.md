# scorecard-woe-logistic

Classic credit scorecard on the German Credit dataset: WOE binning, logistic regression, points table, and holdout evaluation.

## Results (holdout, 30% stratified, seed 42)

| Metric | Train | Holdout |
|---|---|---|
| AUC | 0.726 | 0.668 |
| Gini | 0.451 | 0.337 |
| KS | 0.337 | 0.310 |

The 5-fold CV search over `C` (0.01 to 10) picked `C = 1.0`, so the tuned model equals the default baseline.

Notebook: [notebooks/01_scorecard_woe_logistic.ipynb](notebooks/01_scorecard_woe_logistic.ipynb). Figures in [reports/figures/](reports/figures/).

## Key charts

![Holdout ROC, KS and score distribution](reports/figures/cr01_holdout.png)

*Holdout discrimination (30% split, C = 1.0): ROC, KS and score distribution by outcome.* The holdout AUC of 0.668 and KS of 0.310 show a useful ranking, but the good and bad score distributions overlap a lot, so the scorecard separates risk only moderately.

![Information value by feature](reports/figures/cr01_iv.png)

*Information value on the training split, with the 0.02 and 0.5 cut-offs.* Checking account (IV 0.63) is the strongest feature but is dropped by the 0.5 ceiling, so the model's performance comes from the remaining features; Job (IV 0.009) is dropped by the 0.02 floor.

![Outcome balance and credit amount](reports/figures/cr01_eda.png)

*Class balance and the distribution of Credit amount (1,000 rows).* About 70% of applicants are good, so AUC and KS should be read against that base rate; the long right tail of Credit amount is why the numeric features use quantile bins.

## Method

- `Sex` is a protected attribute. It is not a model feature. It is audited in `calibration-and-fairness` (CR03).
- Numeric features: Age, Credit amount, Duration (quantile bins). Categorical: Job, Housing, Saving accounts, Checking account, Purpose (rare levels grouped as `other`).
- WOE and IV are fitted on the training split only. Features with IV outside 0.02 to 0.5 are dropped.
- Points: 20 PDO, 600 points at 50:1 good odds.

## Limitations

- German Credit has 1,000 rows and no date column, so the split is random, not time-based.
- The `uciml/german-credit` copy has no target, so this project uses the `kabure/german-credit-data-with-risk` copy (target `Risk`).

## Run

```bash
pip install -e ".[dev]"
make test
make notebook
```

Data is read from `CREDIT_DATA_DIR` (default `~/.local/share/credit-data`). See [data/README.md](data/README.md).
