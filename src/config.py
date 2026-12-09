"""Central configuration: paths, seed, feature lists, allowed categories.

Everything that train.py, predict.py, api.py and the tests must agree on lives here,
so there is exactly one place to change it.
"""
from pathlib import Path

# ----------------------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_CSV = DATA_DIR / "bank-additional.csv"          # the 4,119-row 10% subset ONLY
MODELS_DIR = ROOT / "models"
MODEL_PATH = MODELS_DIR / "model.joblib"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

# ----------------------------------------------------------------------------- reproducibility / protocol
SEED = 42
TEST_SIZE = 0.2
N_SPLITS = 5
EXPECTED_ROWS = 4119
EXPECTED_COLS = 21          # 20 inputs + y

# ----------------------------------------------------------------------------- target
TARGET = "y"
LABEL_MAP = {"no": 0, "yes": 1}
INV_LABEL_MAP = {0: "no", 1: "yes"}

# ----------------------------------------------------------------------------- features
# duration = call length in seconds. Only known AFTER the call -> post-event leakage.
EXCLUDED_FEATURES = ["duration"]

# Raw numeric inputs (as they appear in the CSV / at inference time)
RAW_NUMERIC = [
    "age", "campaign", "pdays", "previous",
    "emp.var.rate", "cons.price.idx", "cons.conf.idx", "euribor3m", "nr.employed",
]
CATEGORICAL = [
    "job", "marital", "education", "default", "housing", "loan",
    "contact", "month", "day_of_week", "poutcome",
]
# The 19 columns a caller must supply (order = training column order)
ALL_FEATURES = RAW_NUMERIC + CATEGORICAL

# After feature engineering (src/features.py) the numeric block also contains this flag.
ENGINEERED_NUMERIC = ["previously_contacted"]
MODEL_NUMERIC = RAW_NUMERIC + ENGINEERED_NUMERIC

PDAYS_SENTINEL = 999        # "client was not previously contacted"

# ----------------------------------------------------------------------------- categories seen in the data
# "unknown" is kept as its own category (see README). Used by predict.py to warn about unseen values.
ALLOWED_CATEGORIES = {
    "job": ["admin.", "blue-collar", "entrepreneur", "housemaid", "management", "retired",
            "self-employed", "services", "student", "technician", "unemployed", "unknown"],
    "marital": ["divorced", "married", "single", "unknown"],
    "education": ["basic.4y", "basic.6y", "basic.9y", "high.school", "illiterate",
                  "professional.course", "university.degree", "unknown"],
    "default": ["no", "unknown", "yes"],
    "housing": ["no", "unknown", "yes"],
    "loan": ["no", "unknown", "yes"],
    "contact": ["cellular", "telephone"],
    "month": ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"],
    "day_of_week": ["mon", "tue", "wed", "thu", "fri"],
    "poutcome": ["failure", "nonexistent", "success"],
}

# Columns that contain the literal string "unknown" for missing information
UNKNOWN_COLUMNS = ["job", "marital", "education", "default", "housing", "loan"]

# Columns shown in misclassified.csv besides probability / labels
KEY_FEATURES_FOR_ERRORS = ["age", "job", "contact", "month", "poutcome", "previous",
                           "pdays", "campaign", "euribor3m", "nr.employed"]
