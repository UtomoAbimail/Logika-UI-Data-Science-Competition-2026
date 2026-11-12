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

![Pipeline](docs/pipeline.png)

1. **Point-in-time features only.** Every feature uses data available before `decision_datetime`.
   Repayment records are rebuilt to their status at decision time, not their latest status.
2. **Feature engineering (345 columns).** Bureau, repayment, account, e-commerce and previous-application
   summaries, plus four engineered groups:
   - `pi_` **price index**: what a customer paid for an item compared with the normal price of items in the same
     category. Future defaulters pay about 25% more for the same kind of item. This one idea gave **+0.02 KS**.
   - `z_` spending bursts just before applying.
   - `q_` clean repayment-behaviour summaries.
   - `mk_` **delinquency chain**: a Markov view of repayment that separates "starts missing payments"
     from "never catches up" (+0.004 KS).
3. **Models.** LightGBM (including Optuna-tuned settings), XGBoost, CatBoost, MLPs, and a hybrid neural net that
   reads raw purchase, installment and account sequences. Each runs 5 folds × 2–6 seeds. Two LightGBM models also
   train on **81,745 past loans**, each with features rebuilt as of that loan's own decision time.
4. **Blend.** Turn each prediction into a rank, average within six model groups with fixed weights, then apply an
   honest per-fold **month correction** (logistic regression on `z + z² + month`).
5. **Submission choice.** The public LB scores only ~9,000 rows. Bootstrap simulation put its noise at about
   ±0.007, which is larger than the gaps between the final blends. So the final pick followed 5-fold CV on
   70,000 rows, not public-LB moves.

## Score journey

![Public leaderboard by version](docs/lb_journey.png)

About 80% of the total gain came from a single feature idea, the price index (v1 → v11). After v24, around 45 more
experiments (extra seeds, blends, monotone constraints, past-loan models) raised CV by +0.002 but did not move the
public LB.

## Lessons learned

- **New signal beats model complexity.** The ensemble added the last ~0.002. The ~0.01 gap to the top was most
  likely a signal we never found, not blending.
- **Compare like with like.** Totals hid the price signal. Compare each value with its category, the customer's own
  history, similar customers and the same time period, and do it for every table early.
- **Check time effects on day one.** Seasonality only surfaced late because dates were left out from the start.
- **Trust CV and measure leaderboard noise** before reacting to small public-LB changes.
- **Re-tune when features change a lot**, and screen ideas cheaply (one model, two seeds) before building around
  them.

A full retrospective with diagrams, in Indonesian, is in [docs/Belajar_Logika_UI_2026.pdf](docs/Belajar_Logika_UI_2026.pdf).

## Repository layout

```text
final_pipeline.ipynb    the whole chain from raw CSVs to submission, in 12 stages (with outputs from the final run)
src/                    the per-stage scripts the notebook is built from
tools/build_notebook.py regenerates final_pipeline.ipynb from src/
docs/                   figures and the Indonesian retrospective PDF
data/                   put the competition CSVs here (not included)
output/                 features, out-of-fold/test predictions and submissions are written here
```

## How to run

The competition data is **not included**: it belongs to the organizers. Put these files in `data/`:
`train_applications.csv`, `test_applications.csv`, `sample_submission.csv`, `customer_profiles.csv`,
`bureau_observations.csv`, `previous_applications.csv`, `repayment_history.csv`, `account_behavior.csv`,
`ecommerce_transactions.csv`.

```bash
pip install -r requirements.txt
```

**Option 1: the notebook.** Open `final_pipeline.ipynb` with the repo root as the working directory and run all cells.
Each stage is skipped when its output files already exist in `output/`. A full run from raw data is estimated at
10–15 hours on a 28-thread CPU; the neural nets run on CPU.

**Option 2: the scripts**, from the repo root, in this order:

```bash
python src/model_src.py
python src/model_v3_src.py
python src/features_v8_burst_src.py
python src/features_v9_price_src.py
python src/features_v14_repay_src.py
python src/features_v17_markov_src.py
python src/features_v12_anchor_src.py
python src/features_v43_q_anchor_src.py
python src/features_v43_mk_anchor_src.py
python src/seq_build_src.py
python src/model_v11_src.py
python src/model_v13_src.py
python src/model_v15_src.py
python src/seq_model_src.py hybrid all
python src/model_v17_src.py
python src/seq_model_v17_src.py hybrid all
python src/model_v24_src.py opt117 opt115
python src/model_v24_cat_src.py cat_d4 cat_d5 cat_lg
python src/model_v44_hist_src.py opt117
python src/model_v44_hist_src.py d2opt
SEEDS=1,2,3 python src/model_v44_hist_src.py opt117
SEEDS=1,2,3 python src/model_v44_hist_src.py d2opt
```

The final blend (stage 12) lives in the last code cell of the notebook. With all stage outputs in `output/`, the
notebook skips every stage and only runs the blend, in about a minute.

**Reproducibility check.** Running the notebook on the saved stage outputs reproduces both final submissions
exactly, and re-running a feature script from raw data reproduces its saved feature file.
