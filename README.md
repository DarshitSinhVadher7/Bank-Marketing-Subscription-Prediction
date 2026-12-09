# Bank Marketing – Term-Deposit Subscription Propensity (pre-call model)

## 1. Overview and framing

This project estimates **P(customer subscribes to a term deposit)** using only what the bank knows **when it is planning a marketing call** (a *pre-call propensity model*). The output is a score used to **rank** customers so that limited call capacity goes to the most likely subscribers.

Anything only known **after** the call – above all `duration` – is excluded (see §5 and §9).

**Dataset:** UCI *Bank Marketing* (Portuguese bank, 2008–2010). Only **`bank-additional.csv`** (the 10 % subset: 4,119 rows × 21 columns: 20 inputs + `y`, `;`-separated) is used. `bank-additional-full.csv` (41,188 rows) is **not** used; the code asserts the 4,119 × 21 shape.

> Moro, S., Cortez, P., & Rita, P. (2014). *A data-driven approach to predict the success of bank telemarketing.* Decision Support Systems, 62, 22–31. UCI ML Repository: <https://archive.ics.uci.edu/dataset/222/bank+marketing>

**Download:** the UCI download is a zip that contains a **nested** `bank-additional.zip`; inside it use `bank-additional/bank-additional.csv`. `python download_data.py` automates this (and copies from a local `BankDataset/` folder if present); manual steps are in [data/README.md](data/README.md).

## 2. System requirements
* Python 3.10+ (developed and tested on **Python 3.13**; the pinned versions in `requirements.txt` – e.g. pandas 3.x – need 3.11+; on 3.10 install the same packages without the pins).
* CPU only, no GPU. `python train.py` takes **≈ 1–1.5 minutes** on a laptop; `python -m pytest` ≈ 5 s.

## 3. Setup
```bash
# Linux / macOS
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```
```powershell
# Windows (PowerShell)
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## 4. Commands
```bash
python download_data.py                                   # puts data/bank-additional.csv in place
python train.py                                           # EDA -> CV -> final fit -> test eval -> saves model + reports
python predict.py --json examples/example_customer.json   # score one customer
python predict.py --json-string '{"age":41, ...19 fields...}' [--threshold 0.5] [--model models/model.joblib]
python -m pytest                                        # 11 tests (10 for predict.py + 1 API test)
python -m uvicorn api:app --reload                       # bonus REST API  (docs at http://127.0.0.1:8000/docs)
```

```bash
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d '{
  "age": 31, "job": "admin.", "marital": "single", "education": "university.degree",
  "default": "no", "housing": "no", "loan": "yes", "contact": "cellular", "month": "nov",
  "day_of_week": "wed", "campaign": 2, "pdays": 3, "previous": 6, "poutcome": "success",
  "emp.var.rate": -1.1, "cons.price.idx": 94.767, "cons.conf.idx": -50.8,
  "euribor3m": 1.048, "nr.employed": 4963.6}'
# -> {"prediction":"yes","probability_yes":0.9603,"threshold":0.65,"recommend_contact":true,"warnings":[]}
```

### Inference works without `duration`
`predict.py` needs exactly the **19** pre-call fields. If `duration` is supplied it is **ignored with a warning**:
```text
$ python predict.py --json examples/example_customer_with_duration.json
WARNING: 'duration' was supplied but is post-call information and is not used.
WARNING: Ignoring unknown field(s): ['foo']
Prediction        : yes
P(subscribe=yes)  : 0.9603
Threshold used    : 0.65
Recommend contact : true
```
Unseen categories do not crash (`job="astronaut"` → warning, all-zero one-hot). A missing field, a non-numeric `age`, malformed JSON or a missing model file each give a clear message (exit code 2). All of this is covered in [tests/test_predict.py](tests/test_predict.py).

### Project layout
```
data/ (raw file, gitignored)     src/{config,data,features}.py     train.py  predict.py  api.py  download_data.py
tests/test_predict.py            models/model.joblib               reports/ (json, csv, figures/)
examples/ (5 JSON customers)     INTERVIEW_NOTES.md
```

## 5. EDA findings (full log: `reports/train_log.txt`, numbers: `reports/eda_summary.json`)

* **Shape** 4,119 × 21. **Target:** 3,668 `no` (89.05 %) / 451 `yes` (**10.95 %**); mapping no→0, yes→1. Strongly imbalanced.
* **True NaNs: 0.** **Exact duplicate rows: 0** (policy if any: drop before splitting, keep first, so a row can't be in both train and test).
* **`"unknown"`** (string) counts: job 39 (0.95 %), marital 11 (0.27 %), education 167 (4.05 %), **default 803 (19.5 %)**, housing 105 and loan 105 (2.55 %). `default` has 3,315 `no`, 803 `unknown` and **1** `yes`.
  **Decision – keep `"unknown"` as its own category**: (a) it can carry signal – the subscription rate among `default=unknown` is 6.1 % vs 10.95 % overall, and 15.6 % for `education=unknown`; (b) the bank's real records contain it, so it is how data arrives at inference; (c) imputing a guessed value would invent information, and dropping the rows would lose data in a small set.
* **`pdays == 999`** = sentinel "not previously contacted" – **96.1 %** of rows; the other 160 rows have real values (0–21 days). Handling: engineer `previously_contacted = (pdays != 999)` and set the 999 to NaN, then median-impute inside the pipeline ([src/features.py](src/features.py)). This matters: 62.5 % of previously-contacted customers subscribed vs 8.9 % of never-contacted ones.
* **Skew / outliers:** `campaign` skew 4.0 (median 2, p99 13, max 35); `previous` skew 4.0 (median 0, max 6). Kept (genuine values); scaled for LR; trees are insensitive.
* **Macro indicators** are period-level, not customer-level (`emp.var.rate` −3.4…1.4 with only 10 distinct values, `cons.price.idx` 92.2–94.8, `cons.conf.idx` −50.8…−26.9, `euribor3m` 0.635–5.045, `nr.employed` 4,964–5,228 with 11 distinct values).
* **Subscription rate (n in brackets – small groups are noisy)**: `poutcome` success 65 % (142) vs nonexistent 8 % (3,523) vs failure 15 % (454); `contact` cellular 14 % (2,652) vs telephone 5 % (1,467); `month` mar 58 % (48), dec 55 % (22), sep 41 % (64), oct 36 % (69) vs may 7 % (1,378); `job` student 23 %, retired 23 %, … blue-collar 7 %, entrepreneur 5 %. Low `euribor3m` / `nr.employed` periods convert much more. Figures: `reports/figures/eda_*.png`.
* EDA was done on the whole file for *description only*; no model/threshold decision depends on it.

### Leakage: availability at call-planning time

| Column(s) | Known when planning a call? | Decision |
|---|---|---|
| **duration** | **No** – only after the call ends; strongly predicts `y` (median 458 s for yes vs 165 s for no; a 0-second call is always "no") | **EXCLUDED** (post-event leakage) |
| campaign | Borderline – contacts in *this* campaign **including the current one** | Kept. **Assumption:** the question is "should I make contact #k?", and k is known when planning it |
| month, day_of_week, contact | Yes, if the call is being scheduled (they describe the contact being planned) | Kept. **Assumption:** the planner knows/chooses these |
| pdays, previous, poutcome | Yes – previous campaigns | Kept |
| age, job, marital, education, default, housing, loan | Yes – customer records | Kept |
| emp.var.rate, cons.price.idx, cons.conf.idx, euribor3m, nr.employed | Yes – published monthly/quarterly (note a reporting lag: the latest *published* value) | Kept |

![duration boxplot](reports/figures/eda_duration_boxplot_leakage.png)

## 6. Preprocessing, CV and model selection

* `duration` dropped with an assertion; 19 features remain (9 numeric + 10 categorical, plus the engineered `previously_contacted`).
* Split: `train_test_split(test_size=0.2, stratify=y, random_state=42)` → train 3,295 (10.96 % yes), test 824 (10.92 % yes). The test set is scored **once**, at the end.
* One `Pipeline`: pdays engineering → `ColumnTransformer` (numeric: median impute → StandardScaler; categorical: most-frequent impute → `OneHotEncoder(handle_unknown="ignore")`) → classifier. **Everything learned is fitted inside the Pipeline**, so in cross-validation no fold's imputer/scaler/encoder ever sees its own validation rows, and the same fitted Pipeline is used at inference.
* `StratifiedKFold(5, shuffle=True, random_state=42)` on **training data only**. A small `GridSearchCV` (LR `C`; RF `max_depth`, `min_samples_leaf`; scoring = average precision, same folds) picked LR C = 0.01 and RF max_depth = 8, min_samples_leaf = 10.

**5-fold CV on the training set (mean ± std; "yes" is the positive class)** – `reports/cv_results.csv`

| Model | Accuracy | Precision (yes) | Recall (yes) | F1 (yes) | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|
| Dummy (most_frequent) | 0.890 ± 0.001 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.500 ± 0.000 | 0.110 ± 0.001 |
| Dummy (stratified) | 0.797 ± 0.010 | 0.119 ± 0.042 | 0.133 ± 0.047 | 0.125 ± 0.044 | 0.506 ± 0.026 | 0.113 ± 0.007 |
| LR (unweighted) | 0.899 ± 0.006 | 0.594 ± 0.066 | 0.236 ± 0.064 | 0.333 ± 0.072 | 0.770 ± 0.034 | 0.435 ± 0.059 |
| LR (balanced) | 0.815 ± 0.010 | 0.321 ± 0.016 | 0.615 ± 0.057 | 0.421 ± 0.023 | 0.766 ± 0.032 | 0.430 ± 0.060 |
| RF (balanced) | 0.873 ± 0.013 | 0.441 ± 0.041 | 0.563 ± 0.067 | 0.493 ± 0.044 | 0.766 ± 0.030 | 0.442 ± 0.064 |
| **LR (balanced, tuned C=0.01)** | 0.801 ± 0.020 | 0.306 ± 0.033 | 0.635 ± 0.057 | 0.412 ± 0.040 | 0.775 ± 0.035 | 0.441 ± 0.061 |
| RF (balanced, tuned) | 0.860 ± 0.015 | 0.407 ± 0.042 | 0.590 ± 0.063 | 0.481 ± 0.046 | 0.778 ± 0.033 | 0.448 ± 0.065 |

(The "tuned" rows reuse the folds that chose the hyper-parameters, so they are very slightly optimistic.)

**Class imbalance.** The majority-class dummy scores 89 % accuracy with **0 recall** – accuracy is meaningless here. Class weighting (`balanced`) moves LR from recall 0.24 / precision 0.59 to recall 0.62 / precision 0.32 – it trades precision for recall without improving ranking (ROC/PR-AUC are almost unchanged). **PR-AUC is the headline metric** because its random baseline equals the positive rate (≈ 0.11), so 0.44 is a real, visible improvement, whereas ROC-AUC's baseline is 0.5 regardless of imbalance and looks flattering.

**Selection (CV only, rule fixed before looking at the test set):** highest mean PR-AUC, but prefer the simpler, interpretable LR if within 0.01. RF (tuned) is best at 0.448, the LR gap is 0.007 (far inside the fold std of ≈ 0.06) → **final model: Logistic Regression, `class_weight="balanced"`, C = 0.01.**

![CV comparison](reports/figures/cv_model_comparison.png)

## 7. Final test results (scored once)

PR-AUC (average precision) **0.419** (random baseline 0.109) · ROC-AUC **0.789**. Test set: 824 customers, 90 subscribers.

**Operating threshold = 0.65**, chosen from **out-of-fold probabilities on the training set** (`cross_val_predict`) by maximising F1; stored in the model metadata. Rationale: with no explicit cost figures, F1 balances wasted calls (precision) against missed subscribers (recall); it flags 13 % of customers with a hit rate of 43 % (vs 11 % for random calling).

| Test metric (yes class) | threshold 0.50 | threshold 0.65 (operating) | all-"no" baseline |
|---|---|---|---|
| Accuracy | 0.812 | 0.886 | 0.891 |
| Precision | 0.312 | 0.477 | – |
| Recall | 0.600 | 0.456 | **0.000** |
| F1 | 0.411 | 0.466 | 0.000 |
| % of customers called | 21.0 % | 10.4 % | 0 % |
| Confusion matrix (TN / FP / FN / TP) | 615 / 119 / 36 / 54 | 689 / 45 / 49 / 41 | 734 / 0 / 90 / 0 |
| PR-AUC | 0.419 | 0.419 | 0.109 |

![confusion matrices](reports/figures/confusion_matrix.png)
![PR curve](reports/figures/pr_curve.png) ![ROC curve](reports/figures/roc_curve.png)

**Threshold / workload trade-off** (out-of-fold on train; `reports/threshold_tradeoff.csv`, figure `threshold_tradeoff.png`):

| Threshold | % customers called | Hit rate (precision) | Recall | F1 |
|---|---|---|---|---|
| 0.10 | 99.9 % | 0.110 | 1.000 | 0.198 |
| 0.20 | 97.2 % | 0.112 | 0.997 | 0.202 |
| 0.30 | 62.5 % | 0.151 | 0.859 | 0.256 |
| 0.40 | 33.1 % | 0.232 | 0.701 | 0.348 |
| 0.50 | 22.8 % | 0.305 | 0.634 | 0.412 |
| 0.60 | 14.4 % | 0.413 | 0.543 | 0.469 |
| **0.65** | **13.1 %** | **0.434** | **0.518** | **0.472** |
| 0.70 | 11.5 % | 0.439 | 0.460 | 0.449 |
| 0.80 | 6.5 % | 0.535 | 0.319 | 0.399 |
| 0.90 | 2.8 % | 0.699 | 0.180 | 0.286 |

(all 17 thresholds are in the CSV). Raising the threshold means fewer calls, a higher hit rate, but fewer subscribers reached.

**Lift / gain on test** (rank all customers by score and call the top X %): top 10 % → 44 % of subscribers (lift 4.4×); **top 20 % → 59 % of subscribers (lift 2.9×)**; top 30 % → 70 %; top 50 % → 80 %. (`reports/gain_table_test.csv`, `gain_curve_test.png`.)

**Business interpretation.** The all-"no" model is 89 % "accurate" yet finds **zero** subscribers, i.e. zero revenue; accuracy rewards ignoring the minority class. What the bank needs is a *ranking*: calling the top 20 % reaches ~59 % of subscribers, i.e. ~3× the yield per call of random calling. The threshold is then a business dial set by call capacity and the value of a subscription vs the cost of a call.

> **Uncertainty:** the test set has only 90 positives, so every test metric has a wide margin (recall 0.456 = 41/90; a 95 % interval is roughly ±10 points). CV std on PR-AUC is ≈ 0.06. Differences of ~0.01 between LR and RF are noise.

## 8. Error analysis and feature importance

`reports/misclassified.csv` lists every test error at threshold 0.65 (**45 false positives, 49 false negatives**) with `P(yes)` and the key features.

* **False positives** (said yes, customer said no): 100 % are in the low-euribor regime (train yes-rate 23.6 % there vs 4.8 % in the high regime) and 78 % are cellular, so the model scores them high. Example (row 2122): 31-year-old admin, `poutcome=success`, cellular, November, euribor3m 1.05 (low-rate regime) → P(yes) = 0.96, but he declined. Whether *this* person says yes isn't in the recorded features – irreducible noise, plus `poutcome=success` customers still decline ~35 % of the time.
* **False negatives** (said no, customer said yes): 90 % had no prior campaign (`poutcome=nonexistent`, 8 % base rate), and 55 % were in the high-euribor regime (4.8 % base rate). Example (row 997): 33-year-old blue-collar, never contacted, telephone, May, euribor 4.855 → P(yes) = 0.20. Nothing in his recorded profile signals interest.
* **Importance.** Largest LR coefficients (standardised inputs; C = 0.01 shrinks them): `nr.employed` −0.35, `month=may` −0.31, `emp.var.rate` −0.25, `previously_contacted` +0.22, `euribor3m` −0.22, `cons.price.idx` +0.19, `month=jun` +0.18, `campaign` −0.16. Permutation importance on test (drop in PR-AUC; descriptive only, computed after all decisions were final): `pdays` 0.081 (it also drives `previously_contacted`), `nr.employed` 0.057, `emp.var.rate` 0.025, `euribor3m` 0.019, `contact` 0.015, `poutcome` 0.014. Macro conditions and prior-contact history dominate. Macro features correlate strongly with each other, so individual coefficients should not be over-interpreted. Figures: `feature_importance.png`, `permutation_importance.png`.

## 9. Special reasoning question

**What is the difference between a feature that is correlated with the target and a feature that is unavailable at the time of prediction?**

*Correlation* is a **statistical** property of a feature: how its values co-vary with the target in historical data. *Availability* is a **temporal/operational** property: whether the value exists at the moment the decision is made. They are independent questions. A feature can be highly correlated and still unusable. `duration` is the textbook case: it is measured only when the call ends, and it is partly **caused by** the outcome (interested customers talk longer; a 0-second call is always "no"). Training on it gives excellent offline metrics, but in production the value does not exist when the bank decides whom to call, so performance collapses (or the feature must be faked). Legitimate predictors are **both available at decision time and informative**, e.g. `poutcome`, `previously_contacted`, `euribor3m`. The test is therefore *"could I know this value at the moment I make the prediction?"*, **not** *"does it correlate?"*.

## 10. Design decisions and known limitations
* **Small data:** 4,119 rows / 451 positives → noisy estimates (see the uncertainty note). The full 41k file would be a natural next step but was excluded by the brief.
* **Old, local data:** 2008–2010, one Portuguese bank. Behaviour, rates and the macro environment drift; the model would need retraining and monitoring. Macro features mostly encode *which campaign period* a row belongs to (few distinct values), so they may not generalise to a new period.
* **Assumptions** about `campaign`, `month`, `day_of_week`, `contact` being known at planning time (§5).
* **Macro indicators are period-level, not customer-level**, and are partly collinear.
* **Probabilities are not calibrated.** `class_weight="balanced"` inflates `P(yes)` (at 0.5 the model calls 21 % of customers although only 11 % subscribe), so treat the output as a *score for ranking* and use the threshold, not "62 % chance", as the interpretation. Calibration (Platt/isotonic) was not done.
* **Threshold** chosen by F1 because no cost figures exist; a real deployment should use expected profit (value of subscription vs cost of call) or a call-capacity budget.
* **Propensity ≠ uplift.** The model finds who is likely to subscribe, not who is *persuaded by* the call; that needs causal/uplift modelling with randomised data.
* `"unknown"` kept as a category; duplicates policy defined but none exist; no personal identifiers are in the data and none are printed beyond dataset fields.
* The API test is skipped automatically if FastAPI is not installed. The API was verified with `python -m pytest` and a live `uvicorn` + `curl` run (`/health` 200, `/predict` 200, invalid input 422).

## 11. Reproducibility
Seed 42 everywhere (split, CV folds, models, permutation importance). `requirements.txt` pins exact versions (scikit-learn 1.9.1, pandas 3.1.0, numpy 2.5.4, …). The saved model records the sklearn version and training time; `predict.py` warns on a version mismatch. Re-running `python train.py` reproduced all numbers in this README exactly.

## 12. AI assistance disclosure
An AI coding assistant (Claude) was used to help scaffold the code and documentation. I reviewed, ran and can explain all of it, and every number in this README comes from running the code in this repository.

## 13. References
* Moro, S., Cortez, P., & Rita, P. (2014). A data-driven approach to predict the success of bank telemarketing. *Decision Support Systems*, 62, 22–31.
* UCI Machine Learning Repository – Bank Marketing dataset: <https://archive.ics.uci.edu/dataset/222/bank+marketing>
* scikit-learn documentation: Pipeline, ColumnTransformer, OneHotEncoder(`handle_unknown`), StratifiedKFold, average_precision_score.
