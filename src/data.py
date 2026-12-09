"""Loading, schema validation and basic cleaning of bank-additional.csv."""
import pandas as pd

from .config import (ALL_FEATURES, ALLOWED_CATEGORIES, CATEGORICAL, EXCLUDED_FEATURES,
                     EXPECTED_COLS, EXPECTED_ROWS, LABEL_MAP, RAW_CSV, TARGET)


def load_data(path=RAW_CSV) -> pd.DataFrame:
    """Read the semicolon-delimited CSV and check it is the expected 10% subset."""
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run `python download_data.py` or see data/README.md.")
    df = pd.read_csv(path, sep=";")          # NOTE: sep=";" - the file is NOT comma separated
    validate_schema(df)
    return df


def validate_schema(df: pd.DataFrame) -> None:
    """Fail loudly if we accidentally loaded the wrong file (e.g. the 41,188-row full set)."""
    assert df.shape == (EXPECTED_ROWS, EXPECTED_COLS), (
        f"Expected {(EXPECTED_ROWS, EXPECTED_COLS)} (rows, cols) but got {df.shape}. "
        "Use bank-additional.csv (4,119 rows), NOT bank-additional-full.csv.")
    expected = set(ALL_FEATURES) | set(EXCLUDED_FEATURES) | {TARGET}
    assert set(df.columns) == expected, f"Unexpected columns: {set(df.columns) ^ expected}"
    assert set(df[TARGET].unique()) <= set(LABEL_MAP), "y must only contain 'no'/'yes'"
    # every category in the file must be one we listed in config (keeps predict.py warnings honest)
    for col in CATEGORICAL:
        extra = set(df[col].unique()) - set(ALLOWED_CATEGORIES[col])
        assert not extra, f"Column {col} has categories missing from config: {extra}"


def basic_clean(df: pd.DataFrame) -> pd.DataFrame:
    """Light cleaning only. We strip stray whitespace in text columns.

    We deliberately do NOT impute here: any learned statistic must be fitted inside the
    Pipeline (on training folds only). 'unknown' stays as its own category.
    """
    df = df.copy()
    for col in CATEGORICAL + [TARGET]:
        df[col] = df[col].astype(str).str.strip()
    return df


def drop_duplicate_rows(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Policy: drop exact duplicate rows BEFORE splitting (keep first) so a row cannot sit
    in both train and test. Returns (clean_df, number_dropped)."""
    n_before = len(df)
    df = df.drop_duplicates(keep="first")
    return df, n_before - len(df)


def encode_target(y: pd.Series) -> pd.Series:
    """no -> 0, yes -> 1."""
    return y.map(LABEL_MAP).astype(int)
