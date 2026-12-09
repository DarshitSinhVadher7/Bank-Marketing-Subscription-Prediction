"""Single entry point:  EDA -> split -> CV -> final fit -> ONE test evaluation -> save.

Run:  python train.py
Everything is seeded (SEED=42) and runs headless (no plt.show()).

Framing: PRE-CALL propensity model. We estimate P(customer subscribes) using only information
known when a call is being PLANNED. `duration` (call length) is only known after the call, so it
is excluded.
"""
import json
import math
import sys
import textwrap
import time
import warnings
from datetime import datetime, timezone

import matplotlib

matplotlib.use("Agg")                      # headless: write PNGs, never open a window
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import sklearn
from sklearn.base import clone
from sklearn.inspection import permutation_importance
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, average_precision_score,
                             classification_report, confusion_matrix, f1_score, make_scorer,
                             precision_recall_curve, precision_score, recall_score,
                             roc_auc_score, roc_curve)
from sklearn.model_selection import (GridSearchCV, StratifiedKFold, cross_val_predict,
                                     cross_validate, train_test_split)

from src import config as C
from src.data import basic_clean, drop_duplicate_rows, encode_target, load_data
from src.features import get_feature_names, make_dummy, make_logreg, make_rf

sns.set_theme(style="whitegrid", context="notebook")
BLUE, ORANGE, GREY = "#2b6cb0", "#dd6b20", "#8a8f98"


# =============================================================================== helpers
class Tee:
    """Send console output to the terminal AND reports/train_log.txt."""

    def __init__(self, *streams):
        self.streams = streams

    def write(self, s):
        for st in self.streams:
            st.write(s)

    def flush(self):
        for st in self.streams:
            st.flush()


STEPS = 7


def section(title: str, step: int | None = None) -> None:
    """Big banner that starts a new pipeline step."""
    tag = f"STEP {step}/{STEPS}  " if step else ""
    print("\n" + "=" * 78 + f"\n {tag}{title}\n" + "=" * 78)


def sub(title: str) -> None:
    """Small heading inside a step."""
    print(f"\n-- {title} " + "-" * max(0, 74 - len(title)))


def note(text: str) -> None:
    """A wrapped one-paragraph remark, marked with '>'."""
    print(textwrap.fill(text, width=78, initial_indent="  > ", subsequent_indent="    "))


def kv(label: str, value, width: int = 28) -> None:
    """Aligned 'label   value' line."""
    print(f"  {label:<{width}}{value}")


def show(df: pd.DataFrame, decimals: int = 3) -> None:
    """Print a table, indented, with a fixed number of decimals."""
    print(textwrap.indent(df.to_string(index=False, float_format=lambda v: f"{v:.{decimals}f}"), "  "))


def gain_for_print(g: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "Call top": g.top_pct_called.map("{:.0f}%".format),
        "Customers called": g.n_called,
        "Subscribers found": g.subscribers_captured,
        "% of all subscribers": g.pct_of_subscribers_captured.map("{:.1f}%".format),
        "Hit rate": g.hit_rate_pct.map("{:.1f}%".format),
        "Lift vs random": g.lift_vs_random.map("{:.2f}x".format)})


def to_py(obj):
    """Make numpy / pandas values JSON serialisable."""
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return None if np.isnan(obj) else float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (pd.Timestamp,)):
        return str(obj)
    raise TypeError(f"not serialisable: {type(obj)}")


def save_json(obj, path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=to_py)


def save_fig(fig, name: str) -> None:
    fig.tight_layout()
    fig.savefig(C.FIGURES_DIR / name, dpi=130)
    plt.close(fig)


def metrics_at(y_true, proba, thr: float) -> dict:
    """Classification metrics for the 'yes' class at a probability threshold."""
    pred = (proba >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "threshold": float(thr),
        "accuracy": float(accuracy_score(y_true, pred)),
        "precision_yes": float(precision_score(y_true, pred, zero_division=0)),
        "recall_yes": float(recall_score(y_true, pred, zero_division=0)),
        "f1_yes": float(f1_score(y_true, pred, zero_division=0)),
        "pct_flagged_to_call": float(pred.mean() * 100),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def gain_table(y_true, proba, fractions=(0.05, 0.10, 0.20, 0.30, 0.40, 0.50)) -> pd.DataFrame:
    """'If we call the top X% of customers ranked by score, what share of subscribers do we reach?'"""
    order = np.argsort(-proba, kind="stable")
    y_sorted = np.asarray(y_true)[order]
    n, total_pos = len(y_sorted), y_sorted.sum()
    rows = []
    for f in fractions:
        k = math.ceil(f * n)
        captured = y_sorted[:k].sum()
        rows.append({"top_pct_called": f * 100, "n_called": k,
                     "subscribers_captured": int(captured),
                     "pct_of_subscribers_captured": captured / total_pos * 100,
                     "hit_rate_pct": captured / k * 100,
                     "lift_vs_random": (captured / total_pos) / f})
    return pd.DataFrame(rows)


def gain_curve(y_true, proba):
    order = np.argsort(-proba, kind="stable")
    cum = np.cumsum(np.asarray(y_true)[order]) / np.sum(y_true)
    frac = np.arange(1, len(cum) + 1) / len(cum)
    return np.r_[0, frac], np.r_[0, cum]


# =============================================================================== TASK 1: EDA
def plot_rate(ax, df, col, order=None, horizontal=False, title=None):
    """Subscription rate per category, with n printed on every bar (small groups are noisy)."""
    g = df.groupby(col, observed=True)["y_bin"].agg(["mean", "count"])
    g.index = g.index.astype(str)
    if order is not None:
        g = g.reindex([o for o in order if o in g.index])
    else:
        g = g.sort_values("mean")
    rates = g["mean"] * 100
    if horizontal:
        ax.barh(g.index, rates, color=BLUE)
        for i, (r, n) in enumerate(zip(rates, g["count"])):
            ax.text(r + 0.5, i, f"{r:.1f}% (n={n})", va="center", fontsize=8)
        ax.set_xlabel("subscription rate (%)")
        ax.set_xlim(0, rates.max() * 1.35)
    else:
        ax.bar(g.index, rates, color=BLUE)
        for i, (r, n) in enumerate(zip(rates, g["count"])):
            ax.text(i, r + 0.5, f"{r:.0f}%\nn={n}", ha="center", fontsize=8)
        ax.set_ylabel("subscription rate (%)")
        ax.set_ylim(0, rates.max() * 1.3)
        ax.tick_params(axis="x", rotation=30)
    overall = df["y_bin"].mean() * 100
    (ax.axvline if horizontal else ax.axhline)(overall, color=ORANGE, ls="--", lw=1,
                                               label=f"overall {overall:.1f}%")
    ax.legend(fontsize=8, loc="best")
    ax.set_title(title or f"Subscription rate by {col}")


LEAKAGE_TABLE = [
    # feature, available when planning a call?, decision, note
    ("duration", "NO - known only after the call ends", "EXCLUDED",
     "Post-event leakage: strongest predictor of y, partly CAUSED by the outcome (a 0-second call is always 'no')."),
    ("campaign", "Borderline - contacts in THIS campaign incl. the current one",
     "KEPT (assumption)", "Framed as 'should I make contact #k?': the count up to and including this attempt is known when planning it."),
    ("month, day_of_week, contact", "YES - describe the contact being scheduled", "KEPT (assumption)",
     "Known once the call is scheduled; we assume the planner chooses/knows month, weekday and channel."),
    ("pdays, previous, poutcome", "YES - from previous campaigns", "KEPT", "Historical CRM data."),
    ("age, job, marital, education, default, housing, loan", "YES - customer profile", "KEPT", "Stored in the bank's records."),
    ("emp.var.rate, cons.price.idx, cons.conf.idx, euribor3m, nr.employed", "YES - published monthly/quarterly",
     "KEPT", "Period-level macro indicators; note a reporting lag (latest published value, not the day's value)."),
]


def run_eda(df: pd.DataFrame, n_dupes_dropped: int) -> dict:
    section("EDA - understanding the data  (Task 1)", 1)
    eda: dict = {}
    df = df.copy()
    df["y_bin"] = encode_target(df[C.TARGET])

    eda["shape"] = list(df.drop(columns="y_bin").shape)
    eda["dtypes"] = {c: str(t) for c, t in df.drop(columns="y_bin").dtypes.items()}
    n_numeric = sum(pd.api.types.is_numeric_dtype(t) for t in df.drop(columns="y_bin").dtypes)
    sub("Dataset")
    kv("Rows x columns", f"{eda['shape'][0]} x {eda['shape'][1]}  (20 input columns + target y)")
    kv("Column types", f"{n_numeric} numeric, {eda['shape'][1] - n_numeric} text (including y)")

    # ---- target
    counts = df[C.TARGET].value_counts()
    pct = df[C.TARGET].value_counts(normalize=True) * 100
    eda["target_counts"] = counts.to_dict()
    eda["target_pct"] = pct.round(2).to_dict()
    eda["label_mapping"] = C.LABEL_MAP
    sub("Target y   (mapping: no -> 0, yes -> 1)")
    kv("no  (0)", f"{counts['no']:>5}   {pct['no']:.2f}%")
    kv("yes (1)", f"{counts['yes']:>5}   {pct['yes']:.2f}%")
    note(f"Imbalanced: only about 1 customer in {1 / df['y_bin'].mean():.0f} subscribes, so accuracy alone is misleading.")

    # ---- missing values / 'unknown'
    nans = df.drop(columns="y_bin").isna().sum()
    eda["true_nan_total"] = int(nans.sum())
    unk = {c: int((df[c] == "unknown").sum()) for c in C.UNKNOWN_COLUMNS}
    eda["unknown_counts"] = unk
    eda["unknown_pct"] = {c: round(v / len(df) * 100, 2) for c, v in unk.items()}
    unk_rate = {c: round(float(df.loc[df[c] == "unknown", "y_bin"].mean() * 100), 2) for c in C.UNKNOWN_COLUMNS if unk[c] > 0}
    eda["subscription_rate_pct_when_unknown"] = unk_rate
    sub("Missing values")
    kv("True NaNs in the file", f"{int(nans.sum())}  (expected 0)")
    print("  The text value 'unknown', per column:")
    show(pd.DataFrame({"column": C.UNKNOWN_COLUMNS,
                       "unknown rows": [unk[c] for c in C.UNKNOWN_COLUMNS],
                       "% of rows": [f"{eda['unknown_pct'][c]:.1f}%" for c in C.UNKNOWN_COLUMNS],
                       "yes-rate when unknown": [f"{unk_rate[c]:.1f}%" for c in C.UNKNOWN_COLUMNS]}))
    dv = df["default"].value_counts()
    note(f"'default' is almost never 'yes' ({dv.get('no', 0)} no / {dv.get('unknown', 0)} unknown / {dv.get('yes', 0)} yes). "
         f"The overall yes-rate is {df['y_bin'].mean():.1%}, so 'unknown' groups differ from average.")
    note("DECISION: keep 'unknown' as its own category. It can carry signal and it is how real data arrives at inference.")

    # ---- duplicates
    n_dup = int(df.drop(columns="y_bin").duplicated().sum())
    eda["exact_duplicate_rows"] = n_dup
    eda["duplicate_policy"] = "drop exact duplicates (keep first) BEFORE splitting"
    sub("Duplicates")
    kv("Exact duplicate rows", f"{n_dup}   (policy: drop before splitting, keep first; dropped {n_dupes_dropped})")

    # ---- unusual numeric values
    p999 = float((df["pdays"] == C.PDAYS_SENTINEL).mean())
    eda["pdays_999_share"] = p999
    real = df.loc[df.pdays != 999, "pdays"]
    eda["subscription_rate_pct_by_previously_contacted"] = (
        df.groupby(df["pdays"] != 999)["y_bin"].mean().mul(100).round(2).rename({False: "never_contacted", True: "contacted_before"}).to_dict())
    rates = eda["subscription_rate_pct_by_previously_contacted"]
    sub("Unusual numeric values: pdays")
    kv("pdays == 999", f"{p999:.1%} of rows = 'never contacted before' (a sentinel, NOT 999 days)")
    kv("Real pdays values", f"{len(real)} rows, range {real.min():.0f}-{real.max():.0f} days, median {real.median():.0f}")
    kv("Yes-rate: contacted before", f"{rates['contacted_before']:.1f}%")
    kv("Yes-rate: never contacted", f"{rates['never_contacted']:.1f}%")
    note("Handling: previously_contacted = (pdays != 999); then 999 -> NaN, median-imputed inside the pipeline.")

    skew = {}
    for c in ["campaign", "previous", "age"]:
        q1, q3 = df[c].quantile([0.25, 0.75])
        upper = q3 + 1.5 * (q3 - q1)
        skew[c] = {"skew": float(df[c].skew()), "median": float(df[c].median()), "max": float(df[c].max()),
                   "p99": float(df[c].quantile(0.99)), "n_above_iqr_fence": int((df[c] > upper).sum())}
    eda["skew_outliers"] = skew
    sub("Skew / outliers")
    show(pd.DataFrame({"feature": list(skew), "skew": [v["skew"] for v in skew.values()],
                       "median": [v["median"] for v in skew.values()], "p99": [v["p99"] for v in skew.values()],
                       "max": [v["max"] for v in skew.values()],
                       "rows above 1.5*IQR": [v["n_above_iqr_fence"] for v in skew.values()]}), 2)
    note("campaign and previous are right-skewed. We keep them (they are real values), scale them for LR; trees ignore scale.")

    macro = ["emp.var.rate", "cons.price.idx", "cons.conf.idx", "euribor3m", "nr.employed"]
    rng = df[macro].agg(["min", "max", "mean", "nunique"]).T
    eda["macro_ranges"] = rng.round(3).to_dict(orient="index")
    sub("Macro indicators (period-level, not customer-level)")
    rng_show = rng.rename(columns={"nunique": "distinct values"}).reset_index(names="indicator")
    rng_show["distinct values"] = rng_show["distinct values"].astype(int)
    show(rng_show)

    dur0 = int((df["duration"] == 0).sum())
    dur_med = df.groupby(C.TARGET)["duration"].median().to_dict()
    eda["duration"] = {"median_by_y": dur_med, "n_zero_duration": dur0,
                       "rate_yes_when_zero": float(df.loc[df.duration == 0, "y_bin"].mean()) if dur0 else None}
    sub("Why duration leaks")
    kv("Median call length (s)", f"no = {dur_med['no']:.0f},  yes = {dur_med['yes']:.0f}")
    kv("Calls lasting 0 seconds", f"{dur0}  (yes-rate {eda['duration']['rate_yes_when_zero'] or 0:.0%})")

    # ---- feature lists
    eda["numeric_features"] = C.RAW_NUMERIC
    eda["engineered_features"] = C.ENGINEERED_NUMERIC
    eda["categorical_features"] = C.CATEGORICAL
    eda["excluded_features"] = C.EXCLUDED_FEATURES
    sub("Feature lists")
    for label, items in [(f"Numeric ({len(C.RAW_NUMERIC)} raw + 1 engineered: previously_contacted):", C.RAW_NUMERIC),
                         (f"Categorical ({len(C.CATEGORICAL)}):", C.CATEGORICAL),
                         ("Excluded:", C.EXCLUDED_FEATURES)]:
        print(f"  {label}")
        print(textwrap.fill(", ".join(items), width=78, initial_indent="      ", subsequent_indent="      "))

    # ---- leakage discussion
    sub("Leakage check: is each column known when a call is being PLANNED?")
    tags = {"EXCLUDED": "[DROP]", "KEPT": "[KEEP]", "KEPT (assumption)": "[KEEP*]"}
    for feat, avail, decision, why in LEAKAGE_TABLE:
        print(f"  {tags[decision]:<7} {feat}")
        print(textwrap.fill(why, width=78, initial_indent="          ", subsequent_indent="          "))
    print("  [DROP] excluded   [KEEP] available   [KEEP*] kept under a stated assumption (see README)")
    eda["feature_availability"] = [dict(feature=a, available=b, decision=c_, note=d) for a, b, c_, d in LEAKAGE_TABLE]

    # ---- plots
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.bar(["no (0)", "yes (1)"], counts[["no", "yes"]].values, color=[GREY, BLUE])
    for i, k in enumerate(["no", "yes"]):
        ax.text(i, counts[k] + 40, f"{counts[k]}\n({pct[k]:.1f}%)", ha="center")
    ax.set_ylim(0, counts.max() * 1.2)
    ax.set_title("Class distribution of y")
    ax.set_ylabel("customers")
    save_fig(fig, "eda_class_distribution.png")

    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    plot_rate(axes[0, 0], df, "poutcome", order=["failure", "nonexistent", "success"])
    plot_rate(axes[0, 1], df, "contact", order=["cellular", "telephone"])
    plot_rate(axes[1, 0], df, "month", order=["mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"])
    plot_rate(axes[1, 1], df, "job", horizontal=True)
    save_fig(fig, "eda_rate_by_category.png")

    df["age_bin"] = pd.cut(df["age"], [16, 25, 35, 45, 55, 65, 100]).astype(str)
    df["euribor_bin"] = pd.qcut(df["euribor3m"], 5, duplicates="drop").astype(str)
    df["employed_bin"] = pd.qcut(df["nr.employed"], 3, duplicates="drop").astype(str)
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))
    plot_rate(axes[0], df, "age_bin", order=sorted(df["age_bin"].unique(), key=lambda s: float(s.split(",")[0].strip("("))),
              title="Subscription rate by age band")
    plot_rate(axes[1], df, "euribor_bin", order=sorted(df["euribor_bin"].unique(), key=lambda s: float(s.split(",")[0].strip("([ "))),
              title="Subscription rate by euribor3m quintile")
    plot_rate(axes[2], df, "employed_bin", order=sorted(df["employed_bin"].unique(), key=lambda s: float(s.split(",")[0].strip("([ "))),
              title="Subscription rate by nr.employed tercile")
    for ax in axes:
        ax.tick_params(axis="x", rotation=20)
    save_fig(fig, "eda_rate_by_age_macro.png")

    fig, ax = plt.subplots(figsize=(6, 4.5))
    sns.boxplot(data=df, x=C.TARGET, y="duration", order=["no", "yes"], palette=[GREY, BLUE], hue=C.TARGET, legend=False, ax=ax)
    ax.set_title("duration by y - shows WHY it leaks (not used for modelling)")
    ax.set_ylabel("call duration (seconds)")
    save_fig(fig, "eda_duration_boxplot_leakage.png")
    sub("Output")
    kv("EDA figures", "reports/figures/eda_*.png")
    kv("EDA summary", "reports/eda_summary.json")
    save_json(eda, C.REPORTS_DIR / "eda_summary.json")
    return eda


# =============================================================================== main
def main() -> None:
    t0 = time.time()
    np.random.seed(C.SEED)
    for d in (C.FIGURES_DIR, C.MODELS_DIR, C.REPORTS_DIR):
        d.mkdir(parents=True, exist_ok=True)
    log_file = open(C.REPORTS_DIR / "train_log.txt", "w", encoding="utf-8")
    sys.stdout = Tee(sys.__stdout__, log_file)
    warnings.filterwarnings("ignore", category=UserWarning)   # keep console readable

    # ------------------------------------------------------------------ load + EDA
    df = basic_clean(load_data())
    df, n_dropped = drop_duplicate_rows(df)
    eda = run_eda(df, n_dropped)       # descriptive only: nothing here selects a model or threshold

    # ------------------------------------------------------------------ TASK 2: features + split
    section("Preprocessing and train/test split  (Task 2)", 2)
    y = encode_target(df[C.TARGET])
    X = df.drop(columns=[C.TARGET] + C.EXCLUDED_FEATURES)[C.ALL_FEATURES]
    assert "duration" not in X.columns, "duration must NOT be in the feature matrix (post-call leakage)"
    assert X.shape[1] == 19

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=C.TEST_SIZE, stratify=y, random_state=C.SEED)
    kv("Feature matrix", f"{X.shape[0]} rows x {X.shape[1]} features  ('duration' dropped: post-call leakage)")
    kv("Train", f"{len(X_train)} rows, {y_train.mean():.2%} yes")
    kv("Test", f"{len(X_test)} rows, {y_test.mean():.2%} yes   (stratified -> same class ratio)")
    note("The test set stays LOCKED until step 5. Models, hyper-parameters and the threshold are chosen from training data only.")
    cv = StratifiedKFold(n_splits=C.N_SPLITS, shuffle=True, random_state=C.SEED)

    # ------------------------------------------------------------------ TASK 3: CV
    section("Models and 5-fold stratified cross-validation  (Task 3)", 3)
    scoring = {
        "accuracy": "accuracy",
        "precision_yes": make_scorer(precision_score, zero_division=0),
        "recall_yes": make_scorer(recall_score, zero_division=0),
        "f1_yes": make_scorer(f1_score, zero_division=0),
        "roc_auc": "roc_auc",
        "pr_auc": "average_precision",
    }

    sub("Hyper-parameter search (small grid, same 5 folds, scored by PR-AUC)")
    gs_lr = GridSearchCV(make_logreg(), {"model__C": [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1, 3, 10]},
                         scoring="average_precision", cv=cv, refit=False).fit(X_train, y_train)
    gs_rf = GridSearchCV(make_rf(), {"model__max_depth": [4, 8, None], "model__min_samples_leaf": [3, 5, 10]},
                         scoring="average_precision", cv=cv, refit=False, n_jobs=1).fit(X_train, y_train)
    best_C = gs_lr.best_params_["model__C"]
    best_rf = gs_rf.best_params_
    kv("Logistic Regression", f"best C = {best_C}   (CV PR-AUC {gs_lr.best_score_:.3f})")
    kv("Random Forest", f"best max_depth = {best_rf['model__max_depth']}, min_samples_leaf = {best_rf['model__min_samples_leaf']}   "
                        f"(CV PR-AUC {gs_rf.best_score_:.3f})")

    models = {
        "Dummy (most_frequent)": make_dummy("most_frequent"),
        "Dummy (stratified)": make_dummy("stratified"),
        "LR (unweighted)": make_logreg(class_weight=None),
        "LR (balanced)": make_logreg(),
        "RF (balanced)": make_rf(),
        "LR (balanced, tuned C)": make_logreg(C=best_C),
        "RF (balanced, tuned)": make_rf(max_depth=best_rf["model__max_depth"],
                                        min_samples_leaf=best_rf["model__min_samples_leaf"]),
    }
    rows, pretty = [], []
    for name, pipe in models.items():
        res = cross_validate(pipe, X_train, y_train, cv=cv, scoring=scoring, n_jobs=1)
        row = {"model": name}
        prow = {"model": name}
        for m in scoring:
            vals = res[f"test_{m}"]
            row[f"{m}_mean"], row[f"{m}_std"] = vals.mean(), vals.std()
            prow[m] = f"{vals.mean():.3f} +/- {vals.std():.3f}"
        rows.append(row)
        pretty.append(prow)
    cv_df = pd.DataFrame(rows)
    cv_df.to_csv(C.REPORTS_DIR / "cv_results.csv", index=False)
    sub("CV results, training set (mean of 5 folds; positive class = yes)")
    show(pd.DataFrame({
        "Model": cv_df["model"], "Accuracy": cv_df["accuracy_mean"], "Precision": cv_df["precision_yes_mean"],
        "Recall": cv_df["recall_yes_mean"], "F1": cv_df["f1_yes_mean"], "ROC-AUC": cv_df["roc_auc_mean"],
        "PR-AUC": cv_df["pr_auc_mean"], "PR-AUC std": cv_df["pr_auc_std"]}))
    note("Mean +/- std for every metric: reports/cv_results.csv. 'Tuned' rows reuse the folds that chose the "
         "hyper-parameters, so they are very slightly optimistic.")
    sub("How to read it")
    note(f"Always-'no' dummy: {cv_df.loc[0, 'accuracy_mean']:.0%} accuracy but recall 0, so accuracy is meaningless here.")
    note("class_weight='balanced' trades precision for recall (compare LR unweighted vs balanced) "
         "while ranking quality (ROC/PR-AUC) barely changes.")
    note(f"PR-AUC is the headline metric: a random model scores {y_train.mean():.2f} (the positive rate), "
         "whereas ROC-AUC's baseline is always 0.50 and flatters imbalanced data.")

    fig, axes = plt.subplots(1, 3, figsize=(17, 5))
    for ax, m, t in zip(axes, ["pr_auc", "recall_yes", "f1_yes"],
                        ["PR-AUC (average precision)", "Recall (yes)", "F1 (yes)"]):
        ax.barh(cv_df["model"], cv_df[f"{m}_mean"], xerr=cv_df[f"{m}_std"], color=BLUE, capsize=3)
        ax.invert_yaxis()
        ax.set_title(t)
        if m != "pr_auc":
            ax.set_yticklabels([])
    axes[0].axvline(y_train.mean(), color=ORANGE, ls="--", label=f"random baseline {y_train.mean():.2f}")
    axes[0].legend(fontsize=8)
    save_fig(fig, "cv_model_comparison.png")

    # ---- model selection from CV only. Rule fixed BEFORE looking at the test set:
    # highest mean PR-AUC; but prefer the simpler/interpretable LR if it is within 0.01 PR-AUC of the best.
    cand = cv_df.set_index("model").loc[["LR (balanced, tuned C)", "RF (balanced, tuned)"]]
    best_name = cand["pr_auc_mean"].idxmax()
    lr_gap = cand.loc[best_name, "pr_auc_mean"] - cand.loc["LR (balanced, tuned C)", "pr_auc_mean"]
    chosen_name = "LR (balanced, tuned C)" if lr_gap <= 0.01 else best_name
    sub("Model selection (cross-validation only)")
    kv("Best CV PR-AUC", f"{best_name}  ({cand.loc[best_name, 'pr_auc_mean']:.3f})")
    kv("Gap of LR to the best", f"{lr_gap:.3f}   (rule: prefer the simpler LR if the gap is <= 0.01)")
    kv("CHOSEN MODEL", chosen_name)
    final_pipe = clone(models[chosen_name])

    # ------------------------------------------------------------------ TASK 4a: threshold from OUT-OF-FOLD train probs
    section("Choosing the call threshold  (Task 4; train data only)", 4)
    oof = cross_val_predict(clone(final_pipe), X_train, y_train, cv=cv, method="predict_proba")[:, 1]
    thresholds = np.round(np.arange(0.10, 0.901, 0.05), 2)
    tradeoff = pd.DataFrame([
        {"threshold": t, "pct_customers_flagged_to_call": m["pct_flagged_to_call"],
         "precision_hit_rate": m["precision_yes"], "recall_share_of_subscribers": m["recall_yes"],
         "f1": m["f1_yes"], "n_flagged": m["tp"] + m["fp"]}
        for t in thresholds for m in [metrics_at(y_train, oof, t)]])
    tradeoff.to_csv(C.REPORTS_DIR / "threshold_tradeoff.csv", index=False)
    best_row = tradeoff.loc[tradeoff["f1"].idxmax()]
    op_thr = float(best_row["threshold"])
    sub("What each threshold means for outreach")
    show(pd.DataFrame({
        "Threshold": tradeoff["threshold"].map("{:.2f}".format),
        "Customers called": tradeoff["pct_customers_flagged_to_call"].map("{:.1f}%".format),
        "Hit rate": tradeoff["precision_hit_rate"].map("{:.3f}".format),
        "Subscribers reached": tradeoff["recall_share_of_subscribers"].map("{:.3f}".format),
        "F1": tradeoff["f1"].map("{:.3f}".format),
        "": np.where(tradeoff["threshold"] == op_thr, "<-- chosen", "")}))
    note("Hit rate = precision (share of called customers who subscribe). Subscribers reached = recall. "
         "Higher threshold -> fewer calls, better hit rate, fewer subscribers reached.")
    sub("Chosen operating threshold")
    kv("Threshold", f"{op_thr:.2f}   (maximises F1 on out-of-fold train predictions)")
    kv("Customers called", f"{best_row['pct_customers_flagged_to_call']:.1f}%")
    kv("Hit rate", f"{best_row['precision_hit_rate']:.1%}   (random calling: {y_train.mean():.1%})")
    kv("Subscribers reached", f"{best_row['recall_share_of_subscribers']:.1%}")
    note("Rationale: with no cost figures, F1 balances wasted calls (precision) against missed subscribers (recall).")
    gains_oof = gain_table(y_train, oof)
    sub("Gain / lift, out-of-fold on train: call the top X% by score")
    show(gain_for_print(gains_oof))
    gains_oof.to_csv(C.REPORTS_DIR / "gain_table_oof_train.csv", index=False)

    fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))
    ax[0].plot(tradeoff["threshold"], tradeoff["precision_hit_rate"], "o-", label="precision (hit rate per call)", color=BLUE)
    ax[0].plot(tradeoff["threshold"], tradeoff["recall_share_of_subscribers"], "s-", label="recall (share of subscribers reached)", color=ORANGE)
    ax[0].plot(tradeoff["threshold"], tradeoff["f1"], "^-", label="F1", color="#2f855a")
    ax[0].plot(tradeoff["threshold"], tradeoff["pct_customers_flagged_to_call"] / 100, "--", label="workload (fraction flagged to call)", color=GREY)
    ax[0].axvline(op_thr, color="k", ls=":", label=f"chosen threshold {op_thr:.2f}")
    ax[0].set_xlabel("probability threshold")
    ax[0].set_title("Threshold trade-off (out-of-fold, train)")
    ax[0].legend(fontsize=8)
    fx, fy = gain_curve(y_train, oof)
    ax[1].plot(fx, fy, color=BLUE, label="model (out-of-fold, train)")
    ax[1].plot([0, 1], [0, 1], "--", color=GREY, label="random calling")
    ax[1].set_xlabel("fraction of customers called (ranked by score)")
    ax[1].set_ylabel("fraction of subscribers reached")
    ax[1].set_title("Cumulative gain")
    ax[1].legend()
    save_fig(fig, "threshold_tradeoff.png")

    # ------------------------------------------------------------------ TASK 4b: final fit + ONE test evaluation
    section("Final fit and the single test-set evaluation  (Task 4)", 5)
    final_pipe.fit(X_train, y_train)
    p_test = final_pipe.predict_proba(X_test)[:, 1]          # the ONLY time the test set is scored
    ap, auc = average_precision_score(y_test, p_test), roc_auc_score(y_test, p_test)
    m05, mop = metrics_at(y_test, p_test, 0.5), metrics_at(y_test, p_test, op_thr)
    base_pred = np.zeros_like(y_test)                         # the "predict no for everyone" model
    mbase = metrics_at(y_test, np.zeros(len(y_test)), 0.5)
    baseline = {"accuracy": accuracy_score(y_test, base_pred), "recall_yes": recall_score(y_test, base_pred, zero_division=0),
                "pr_auc": average_precision_score(y_test, np.zeros(len(y_test))), "subscribers_found": 0}
    sub("Headline")
    kv("Chosen model", chosen_name)
    kv("PR-AUC (average precision)", f"{ap:.3f}   (random baseline {y_test.mean():.3f})")
    kv("ROC-AUC", f"{auc:.3f}")

    def col(m):
        return [f"{m['accuracy']:.3f}", f"{m['precision_yes']:.3f}", f"{m['recall_yes']:.3f}", f"{m['f1_yes']:.3f}",
                f"{m['pct_flagged_to_call']:.1f}%", m["tp"], m["fn"], m["fp"], m["tn"]]
    sub("Test metrics for the 'yes' class")
    show(pd.DataFrame({
        "": ["Accuracy", "Precision", "Recall", "F1", "Customers called",
             "Subscribers found (TP)", "Subscribers missed (FN)", "Wasted calls (FP)", "Correct 'no' (TN)"],
        "threshold 0.50": col(m05), f"threshold {op_thr:.2f}": col(mop), "all-'no' model": col(mbase)}))
    sub(f"classification_report at the chosen threshold {op_thr:.2f}")
    print(textwrap.indent(classification_report(y_test, (p_test >= op_thr).astype(int), target_names=["no", "yes"], zero_division=0), "  "))
    sub("Why accuracy is not the goal")
    note(f"The all-'no' model gets {baseline['accuracy']:.1%} accuracy but finds 0 of {int(y_test.sum())} subscribers (zero revenue). "
         f"The chosen model gets {mop['accuracy']:.1%} and finds {mop['tp']}. Accuracy rewards ignoring the minority class; "
         "the bank's real task is RANKING customers so scarce call capacity goes to likely buyers.")

    gains_test = gain_table(y_test, p_test)
    gains_test.to_csv(C.REPORTS_DIR / "gain_table_test.csv", index=False)
    sub("Gain / lift on the test set: call the top X% by score")
    show(gain_for_print(gains_test))
    g20 = gains_test.loc[gains_test.top_pct_called == 20].iloc[0]
    note(f"Calling the top 20% by score reaches {g20.pct_of_subscribers_captured:.1f}% of subscribers (lift {g20.lift_vs_random:.2f}x vs random).")

    test_metrics = {
        "model": chosen_name, "n_test": len(y_test), "test_positive_rate": float(y_test.mean()),
        "average_precision": ap, "roc_auc": auc, "operating_threshold": op_thr,
        "metrics_at_0.5": m05, "metrics_at_operating_threshold": mop,
        "all_no_baseline": baseline, "gain_table_test": gains_test.to_dict(orient="records"),
        "classification_report_at_operating_threshold": classification_report(
            y_test, (p_test >= op_thr).astype(int), target_names=["no", "yes"], zero_division=0, output_dict=True),
    }
    save_json(test_metrics, C.REPORTS_DIR / "test_metrics.json")

    # figures
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    for ax, m in zip(axes, [m05, mop]):
        cm = confusion_matrix(y_test, (p_test >= m["threshold"]).astype(int), labels=[0, 1])
        ConfusionMatrixDisplay(cm, display_labels=["no", "yes"]).plot(ax=ax, cmap="Blues", colorbar=False)
        ax.set_title(f"Test confusion matrix @ threshold {m['threshold']:.2f}")
        ax.set_xlabel("predicted")
        ax.set_ylabel("actual")
        ax.grid(False)
    save_fig(fig, "confusion_matrix.png")

    prec, rec, _ = precision_recall_curve(y_test, p_test)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(rec, prec, color=BLUE, label=f"{chosen_name} (AP={ap:.3f})")
    ax.axhline(y_test.mean(), color=GREY, ls="--", label=f"random baseline = {y_test.mean():.3f}")
    ax.scatter([mop["recall_yes"]], [mop["precision_yes"]], color=ORANGE, zorder=5, label=f"threshold {op_thr:.2f}")
    ax.scatter([m05["recall_yes"]], [m05["precision_yes"]], color="k", marker="x", zorder=5, label="threshold 0.50")
    ax.set_xlabel("recall (yes)")
    ax.set_ylabel("precision (yes)")
    ax.set_title("Precision-recall curve (test)")
    ax.legend(fontsize=8)
    save_fig(fig, "pr_curve.png")

    fpr, tpr, _ = roc_curve(y_test, p_test)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, color=BLUE, label=f"ROC-AUC={auc:.3f}")
    ax.plot([0, 1], [0, 1], "--", color=GREY, label="random (0.5)")
    ax.set_xlabel("false positive rate")
    ax.set_ylabel("true positive rate")
    ax.set_title("ROC curve (test)")
    ax.legend()
    save_fig(fig, "roc_curve.png")

    fx, fy = gain_curve(y_test, p_test)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fx, fy, color=BLUE, label="model (test)")
    ax.plot([0, 1], [0, 1], "--", color=GREY, label="random calling")
    ax.set_xlabel("fraction of customers called")
    ax.set_ylabel("fraction of subscribers reached")
    ax.set_title("Cumulative gain (test)")
    ax.legend()
    save_fig(fig, "gain_curve_test.png")

    # ------------------------------------------------------------------ TASK 4c: error analysis
    section("Error analysis and feature importance  (Task 4)", 6)
    err = X_test.copy()
    err.insert(0, "prob_yes", p_test)
    err.insert(0, "predicted", np.where(p_test >= op_thr, "yes", "no"))
    err.insert(0, "actual", y_test.map(C.INV_LABEL_MAP))
    wrong = err[err["actual"] != err["predicted"]].copy()
    wrong.insert(0, "error_type", np.where(wrong["predicted"] == "yes", "false_positive", "false_negative"))
    wrong.index.name = "row_id"
    key = [c for c in C.KEY_FEATURES_FOR_ERRORS]
    rest = [c for c in C.ALL_FEATURES if c not in key]
    wrong = wrong[["error_type", "actual", "predicted", "prob_yes"] + key + rest]
    wrong = pd.concat([wrong[wrong.error_type == "false_positive"].sort_values("prob_yes", ascending=False),
                       wrong[wrong.error_type == "false_negative"].sort_values("prob_yes")])
    wrong.round(4).to_csv(C.REPORTS_DIR / "misclassified.csv")
    n_fp, n_fn = int(mop["fp"]), int(mop["fn"])
    kv(f"Errors at threshold {op_thr:.2f}", f"{len(wrong)} = {n_fp} false positives + {n_fn} false negatives")
    kv("Saved to", "reports/misclassified.csv")

    tr = X_train.assign(y=y_train)
    base = {"poutcome": tr.groupby("poutcome")["y"].mean().mul(100).round(1).to_dict(),
            "contact": tr.groupby("contact")["y"].mean().mul(100).round(1).to_dict(),
            "prev_contacted": tr.groupby(tr.pdays != 999)["y"].mean().mul(100).round(1).to_dict()}
    # euribor3m is bimodal (~0.6-1.5 vs ~4.8-5.0), so a fixed cut at 3 separates the two rate regimes
    # (a median split would put values like 4.855 on the "low" side - misleading).
    hi_rate = tr.loc[tr.euribor3m > 3, "y"].mean() * 100
    lo_rate = tr.loc[tr.euribor3m <= 3, "y"].mean() * 100

    def explain(r) -> str:
        regime = (f"HIGH-rate regime, train yes-rate {hi_rate:.1f}%" if r.euribor3m > 3
                  else f"low-rate regime, train yes-rate {lo_rate:.1f}%")
        return "; ".join([f"poutcome={r.poutcome} (train yes-rate {base['poutcome'][r.poutcome]}%)",
                          f"contact={r.contact} ({base['contact'][r.contact]}%)",
                          "previously contacted" if r.pdays != 999 else "never contacted before",
                          f"euribor3m={r.euribor3m} ({regime})"])

    for et, title in [("false_positive", "False positives: model said YES, customer said no  (3 most confident)"),
                      ("false_negative", "False negatives: model said NO, customer said yes  (3 most confident)")]:
        sub(title)
        for rid, r in wrong[wrong.error_type == et].head(3).iterrows():
            print(f"  row {rid}:  P(yes) = {r.prob_yes:.2f}   {r.age}-year-old {r.job}, called in {r.month}")
            print(textwrap.fill(explain(r), width=78, initial_indent="      ", subsequent_indent="      "))
    fn_df, fp_df = wrong[wrong.error_type == "false_negative"], wrong[wrong.error_type == "false_positive"]
    sub("Patterns across ALL errors (computed)")
    print(f"  False negatives ({len(fn_df)}) - the model missed these subscribers:")
    print(f"      {(fn_df.poutcome == 'nonexistent').mean():.0%} had no earlier campaign (poutcome = nonexistent)")
    print(f"      {(fn_df['euribor3m'] > 3).mean():.0%} were contacted in the high-euribor regime;  {(fn_df.contact == 'telephone').mean():.0%} by telephone")
    print(f"  False positives ({len(fp_df)}) - wasted calls:")
    print(f"      {(fp_df['euribor3m'] <= 3).mean():.0%} were in the low-euribor regime;  {(fp_df.contact == 'cellular').mean():.0%} were cellular")
    print(f"      {(fp_df.poutcome == 'success').mean():.0%} had poutcome = success;  {(fp_df.pdays != 999).mean():.0%} were contacted before")
    note("Reading: false positives sit in the low-euribor regime (higher base rate) so they score high, but the individual's "
         "decision is not in the data (irreducible noise). False negatives are mostly customers with no prior-campaign "
         "history: no strong positive signal in the recorded features.")

    # ------------------------------------------------------------------ feature importance
    names = get_feature_names(final_pipe)
    est = final_pipe.named_steps["model"]
    if hasattr(est, "coef_"):
        imp = pd.Series(est.coef_[0], index=names).sort_values()
        top = pd.concat([imp.head(12), imp.tail(12)])
        title, fname = "Logistic regression coefficients (standardised/one-hot; + raises P(yes))", "feature_importance.png"
    else:
        imp = pd.Series(est.feature_importances_, index=names).sort_values()
        top, title, fname = imp.tail(20), "Random forest impurity importance", "feature_importance.png"
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.barh(top.index, top.values, color=[BLUE if v > 0 else ORANGE for v in top.values])
    ax.set_title(title, fontsize=10)
    save_fig(fig, fname)
    sub("Top 10 model weights (+ raises P(yes), - lowers it)")
    print(textwrap.indent(imp.reindex(imp.abs().sort_values(ascending=False).index).head(10).round(3).to_string(), "  "))

    # Permutation importance on RAW features (descriptive, done AFTER every decision is final; nothing is tuned from it)
    perm = permutation_importance(final_pipe, X_test, y_test, scoring="average_precision",
                                  n_repeats=10, random_state=C.SEED, n_jobs=1)
    perm_s = pd.Series(perm.importances_mean, index=X_test.columns).sort_values()
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.barh(perm_s.index, perm_s.values, xerr=pd.Series(perm.importances_std, index=X_test.columns)[perm_s.index].values, color=BLUE)
    ax.set_title("Permutation importance on test (drop in PR-AUC)")
    save_fig(fig, "permutation_importance.png")
    sub("Permutation importance: PR-AUC drop when shuffled (top 8)")
    print(textwrap.indent(perm_s.sort_values(ascending=False).head(8).round(4).to_string(), "  "))

    # ------------------------------------------------------------------ TASK 5: save
    section("Saving the model  (Task 5)", 7)
    metadata = {
        "model_name": chosen_name,
        "feature_list": C.ALL_FEATURES, "numeric_features": C.RAW_NUMERIC, "categorical_features": C.CATEGORICAL,
        "excluded_features": C.EXCLUDED_FEATURES, "allowed_categories": C.ALLOWED_CATEGORIES,
        "threshold": op_thr, "default_threshold": 0.5,
        "label_mapping": C.LABEL_MAP,
        "sklearn_version": sklearn.__version__,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "cv_results": cv_df.set_index("model").loc[chosen_name].to_dict(),
        "test_metrics": {k: test_metrics[k] for k in ["average_precision", "roc_auc", "metrics_at_0.5", "metrics_at_operating_threshold"]},
        "seed": C.SEED,
    }
    joblib.dump({"pipeline": final_pipe, "metadata": metadata}, C.MODEL_PATH)
    kv("Model file", f"{C.MODEL_PATH.relative_to(C.ROOT)}   (full Pipeline + metadata)")
    kv("Reports", "reports/*.json, reports/*.csv, reports/train_log.txt")
    kv("Figures", "reports/figures/*.png")

    section("RESULT SUMMARY")
    kv("Chosen model", chosen_name)
    kv("CV PR-AUC (train)", f"{cv_df.set_index('model').loc[chosen_name, 'pr_auc_mean']:.3f}")
    kv("Test PR-AUC", f"{ap:.3f}   (random {y_test.mean():.3f})")
    kv("Test ROC-AUC", f"{auc:.3f}")
    kv(f"At threshold {op_thr:.2f}", f"calls {mop['pct_flagged_to_call']:.1f}% of customers, hit rate {mop['precision_yes']:.1%}, "
                                    f"finds {mop['recall_yes']:.1%} of subscribers")
    kv("Top 20% by score", f"reaches {g20.pct_of_subscribers_captured:.1f}% of subscribers")
    kv("Runtime", f"{time.time() - t0:.0f} s")
    print("\nNext:  python predict.py --json examples/example_customer.json")
    sys.stdout = sys.__stdout__
    log_file.close()


if __name__ == "__main__":
    main()
