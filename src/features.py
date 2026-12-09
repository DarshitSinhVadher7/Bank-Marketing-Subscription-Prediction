"""Feature engineering + the sklearn Pipeline builders.

Why everything is inside a Pipeline
-----------------------------------
Imputers, scalers and encoders LEARN numbers from data (medians, means, category lists).
If we fitted them on the whole dataset before cross-validation, each validation fold would
have influenced those numbers ("data leakage"), making CV scores look better than reality.
Inside a Pipeline, cross_validate re-fits every step on the training part of each fold only,
and the validation part is merely transformed. The same fitted Pipeline is what we save and
use at inference, so predict.py applies exactly the training-time preprocessing.
"""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from .config import CATEGORICAL, MODEL_NUMERIC, PDAYS_SENTINEL, SEED


def add_pdays_features(X: pd.DataFrame) -> pd.DataFrame:
    """pdays == 999 is a sentinel meaning 'never contacted before', NOT 999 days.

    * previously_contacted = 1 if pdays != 999 else 0   (keeps the real information)
    * pdays: 999 -> NaN, so the median imputer in the pipeline fills it with a typical
      real value instead of a misleading huge number. The flag tells the model which
      rows were imputed.
    Stateless (learns nothing), so it is safe to run on any row, including a single
    customer at inference time.
    """
    X = X.copy()
    X["previously_contacted"] = (X["pdays"] != PDAYS_SENTINEL).astype(int)
    X["pdays"] = X["pdays"].replace(PDAYS_SENTINEL, np.nan)
    return X


def build_preprocessor() -> ColumnTransformer:
    """Numeric: median impute -> standardise.  Categorical: most-frequent impute -> one-hot."""
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),          # helps Logistic Regression; harmless for RF
    ])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        # handle_unknown="ignore": a category never seen in training becomes all-zeros
        # instead of raising an error at inference.
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer([
        ("num", numeric, MODEL_NUMERIC),
        ("cat", categorical, CATEGORICAL),
    ])


def build_pipeline(classifier) -> Pipeline:
    """pdays engineering -> ColumnTransformer -> classifier."""
    return Pipeline([
        ("pdays_fe", FunctionTransformer(add_pdays_features)),
        ("preprocess", build_preprocessor()),
        ("model", classifier),
    ])


# ----------------------------------------------------------------------------- classifiers
def make_dummy(strategy: str) -> Pipeline:
    return build_pipeline(DummyClassifier(strategy=strategy, random_state=SEED))


def make_logreg(class_weight="balanced", C: float = 1.0) -> Pipeline:
    return build_pipeline(LogisticRegression(
        max_iter=2000, class_weight=class_weight, C=C, random_state=SEED))


def make_rf(max_depth=None, min_samples_leaf: int = 5) -> Pipeline:
    return build_pipeline(RandomForestClassifier(
        n_estimators=300, class_weight="balanced_subsample", min_samples_leaf=min_samples_leaf,
        max_depth=max_depth, random_state=SEED, n_jobs=-1))


def get_feature_names(pipeline: Pipeline) -> list[str]:
    """One-hot expanded feature names of a FITTED pipeline (for coefficients / importance)."""
    return list(pipeline.named_steps["preprocess"].get_feature_names_out())
