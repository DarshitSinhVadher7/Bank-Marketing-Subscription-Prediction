"""Score ONE customer with the saved pre-call propensity model.

Usage:
    python predict.py --json examples/example_customer.json
    python predict.py --json-string '{"age": 41, "job": "admin.", ...}'
    python predict.py --json examples/example_customer.json --threshold 0.5 --model models/model.joblib

Importable API (used by api.py and the tests):
    load_model(path=None)                       -> bundle {"pipeline", "metadata"}
    predict_customer(record, bundle=None, threshold=None) -> dict
"""
import argparse
import json
import math
import sys
from functools import lru_cache
from pathlib import Path

import pandas as pd
import sklearn

from src.config import (ALL_FEATURES, ALLOWED_CATEGORIES, CATEGORICAL, EXCLUDED_FEATURES,
                        INV_LABEL_MAP, MODEL_PATH, RAW_NUMERIC)


class InputValidationError(ValueError):
    """The customer record is unusable (missing field, bad type, ...). Message is user-friendly."""


class ModelNotFoundError(FileNotFoundError):
    """models/model.joblib does not exist yet."""


# ----------------------------------------------------------------------------- model loading
@lru_cache(maxsize=4)
def _load_cached(path_str: str):
    import joblib
    return joblib.load(path_str)


def load_model(path=None) -> dict:
    """Load the saved bundle: {"pipeline": fitted sklearn Pipeline, "metadata": dict}."""
    path = Path(path) if path else MODEL_PATH
    if not path.exists():
        raise ModelNotFoundError(f"Model file not found: {path}\nTrain it first with:  python train.py")
    return _load_cached(str(path.resolve()))


# ----------------------------------------------------------------------------- validation
def _validate_record(record: dict) -> tuple[pd.DataFrame, list[str]]:
    """Check the record and turn it into a 1-row DataFrame with the 19 training columns.
    Returns (frame, warnings). Raises InputValidationError on anything that cannot be scored."""
    if not isinstance(record, dict):
        raise InputValidationError("The customer record must be a JSON object (key: value pairs).")
    warns: list[str] = []

    # duration is post-call information -> ignore it, never use it
    for col in EXCLUDED_FEATURES:
        if col in record:
            warns.append(f"'{col}' was supplied but is post-call information and is not used.")
    extra = sorted(set(record) - set(ALL_FEATURES) - set(EXCLUDED_FEATURES))
    if extra:
        warns.append(f"Ignoring unknown field(s): {extra}")

    missing = [c for c in ALL_FEATURES if c not in record or record[c] is None]
    if missing:
        raise InputValidationError(
            f"Missing required feature(s): {missing}. Required (19): {ALL_FEATURES}")

    row: dict = {}
    problems: list[str] = []
    for col in RAW_NUMERIC:
        val = record[col]
        try:
            if isinstance(val, bool):
                raise ValueError
            num = float(val)
            if math.isnan(num) or math.isinf(num):
                raise ValueError
            row[col] = num
        except (TypeError, ValueError):
            problems.append(f"'{col}' must be a number, got {val!r}")
    for col in CATEGORICAL:
        val = record[col]
        if not isinstance(val, str):
            problems.append(f"'{col}' must be a string, got {val!r}")
            continue
        val = val.strip()
        row[col] = val
        if val not in ALLOWED_CATEGORIES[col]:
            warns.append(f"Unseen category {col}={val!r} (known: {ALLOWED_CATEGORIES[col]}). "
                         "It will be encoded as all-zeros (OneHotEncoder handle_unknown='ignore'), "
                         "so the prediction relies on the other features.")
    if problems:
        raise InputValidationError("Invalid value(s): " + "; ".join(problems))

    return pd.DataFrame([row], columns=ALL_FEATURES), warns


# ----------------------------------------------------------------------------- prediction
def predict_customer(record: dict, bundle: dict | None = None, threshold: float | None = None) -> dict:
    """Return {"prediction": "yes"/"no", "probability_yes", "threshold", "recommend_contact", "warnings"}."""
    bundle = bundle or load_model()
    meta = bundle["metadata"]
    thr = meta["threshold"] if threshold is None else float(threshold)
    if not 0.0 < thr < 1.0:
        raise InputValidationError(f"threshold must be strictly between 0 and 1, got {thr}")

    frame, warns = _validate_record(record)
    if meta.get("sklearn_version") != sklearn.__version__:
        warns.append(f"Model trained with scikit-learn {meta.get('sklearn_version')} but running {sklearn.__version__}.")
    proba = float(bundle["pipeline"].predict_proba(frame)[0, 1])
    is_yes = proba >= thr
    return {"prediction": INV_LABEL_MAP[int(is_yes)], "probability_yes": round(proba, 4),
            "threshold": thr, "recommend_contact": bool(is_yes), "warnings": warns}


# ----------------------------------------------------------------------------- CLI
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Predict whether a customer will subscribe (pre-call model).")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--json", help="path to a JSON file with ONE customer record")
    src.add_argument("--json-string", help="the customer record as a JSON string")
    ap.add_argument("--model", help=f"path to model file (default {MODEL_PATH})")
    ap.add_argument("--threshold", type=float, help="override the saved decision threshold (0-1)")
    args = ap.parse_args(argv)

    try:
        if args.json:
            path = Path(args.json)
            if not path.exists():
                raise InputValidationError(f"JSON file not found: {path}")
            text = path.read_text(encoding="utf-8")
        else:
            text = args.json_string
        try:
            record = json.loads(text)
        except json.JSONDecodeError as exc:
            raise InputValidationError(f"Malformed JSON: {exc}") from exc
        result = predict_customer(record, load_model(args.model), args.threshold)
    except (InputValidationError, ModelNotFoundError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    for w in result["warnings"]:
        print(f"WARNING: {w}", file=sys.stderr)
    print(f"Prediction        : {result['prediction']}")
    print(f"P(subscribe=yes)  : {result['probability_yes']:.4f}")
    print(f"Threshold used    : {result['threshold']}")
    print(f"Recommend contact : {str(result['recommend_contact']).lower()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
