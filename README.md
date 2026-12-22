# Credit Default Prediction — Logika UI 2026 (29th place)

My end-to-end solution for the **Logika UI 2026** data science competition: predict the probability that a
12-month consumer loan reaches **90+ days past due within 12 months**, using six tables of customer history.
The metric is the **Kolmogorov–Smirnov (KS)** statistic, so only the *ranking* of risk matters.

| | KS |
|:--|--:|
| Public LB, baseline LightGBM | 0.53306 |
| Public LB, best submission (v24) | **0.56511** |
| Public LB, final pick (v45) | 0.56386 |
| 5-fold CV, final pick (v45) | 0.5308 (AUC 0.84766) |
| Final leaderboard rank | **29th** |

> Notebook text and code comments are in **Indonesian**. The README is in English.

## Approach

1. **Point-in-time features only.** Every feature uses data available before `decision_datetime`.
   Repayment records are rebuilt to their status at decision time, not their latest status.
2. **Feature engineering (345 columns).** Bureau, repayment, account, e-commerce and previous-application
   summaries, plus four engineered groups:
   - `pi_` **price index**: what a customer paid for an item compared with the normal price of items in the same
     category. Future defaulters pay about 25% more for the same kind of item. This one idea gave **+0.02 KS**.
   - `z_` spending bursts just before applying.
   - `q_` clean repayment-behaviour summaries.
   - `mk_` **delinquency chain**: a Markov view of repayment that separates "starts missing payments"
     from "never catches up" (+0.0036 KS).
3. **Models.** LightGBM (including Optuna-tuned settings), XGBoost, CatBoost, MLPs, and a hybrid neural net that
   reads raw purchase, installment and account sequences. Each runs 5 folds × 2–6 seeds. Two LightGBM models also
   train on **81,745 past loans**, each with features rebuilt as of that loan's own decision time.
4. **Blend.** Turn each prediction into a rank, average within six model groups with fixed weights, then apply an
   honest per-fold **month correction** (logistic regression on `z + z² + month`).
5. **Submission choice.** The public LB scores only ~9,000 rows. Its random noise is about
   ±0.001–0.007, which is larger than the gaps between the final blends. So the final pick followed 5-fold CV on
   70,000 rows, not public-LB moves.

## Score journey

| Version | Main change | Public LB |
|:--|:--|--:|
| v1 | baseline LightGBM, 134 features | 0.53306 |
| v11 | + price index and spending bursts, 5 models | 0.55838 |
| v13 | + repayment summaries, 12 models | 0.56081 |
| v15 | + pseudo-labels | 0.56285 |
| v17 | + delinquency chain | 0.56314 |
| v20 | + hybrid NN on v17 features | 0.56341 |
| v24 | + Optuna LightGBM and CatBoost | **0.56511** |
| v37 | v24 + month correction (backup pick) | 0.56451 |
| **v45** | past-loan models, 6 seeds (final pick) | 0.56386 |

Most of the gain came between v1 and v11, when the price index and spending-burst features were added. After v24, later blends
(extra seeds, month correction, past-loan models) raised CV from 0.5287 to 0.5308 but did not move the public LB.

## Lessons learned

- **New signal beats model complexity.** The price index alone gave about +0.02 KS, while the late
  ensemble work raised CV by about 0.002.
- **Compare like with like.** Totals hid the price signal. Compare each value with its category, the customer's own
  history, similar customers and the same time period, and do it for every table early.
- **Check time effects on day one.** Seasonality only surfaced late because dates were left out from the start.
- **Trust CV and measure leaderboard noise** before reacting to small public-LB changes.
- **Re-tune when features change a lot**, and screen ideas cheaply (one model, two seeds) before building around
  them.

## Files

| File | What it is |
|:--|:--|
| `final_pipeline.ipynb` | the whole chain from raw CSVs to submission, in 12 stages, with the output of the final blend |
| `requirements.txt` | package versions used during the competition (Python 3.12) |

The notebook contains the code of every stage script inline. Its notes mention a `src/` folder with the same
scripts as separate files; that folder is not in this repo. `data/` and `output/` are created locally.

## How to run

The competition data is **not included**: it belongs to the organizers. Put these files in `data/`:
`train_applications.csv`, `test_applications.csv`, `sample_submission.csv`, `customer_profiles.csv`,
`bureau_observations.csv`, `previous_applications.csv`, `repayment_history.csv`, `account_behavior.csv`,
`ecommerce_transactions.csv`.

```bash
pip install -r requirements.txt
```

Open `final_pipeline.ipynb` with the repo root as the working directory and run all cells. Features, out-of-fold
and test predictions, and the submissions are written to `output/`. Each stage is skipped when its output files
already exist there, so a second run only does the final blend (stage 12, about a minute). A full run from raw
data is estimated at 10–15 hours.
