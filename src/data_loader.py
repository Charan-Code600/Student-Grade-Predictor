

import pandas as pd

from src.config import CSV_SEP, DATA_DIR, DATA_FILE, EXPECTED_COLUMNS


def load_data():
    """Read the student CSV file and return it as a DataFrame."""
    path = DATA_DIR / DATA_FILE
    if not path.exists():
        raise FileNotFoundError(f"Data file not found: {path}")
    return pd.read_csv(path, sep=CSV_SEP)


def check_columns(df):
    """Check that the DataFrame has exactly the expected columns."""
    missing = [col for col in EXPECTED_COLUMNS if col not in df.columns]
    extra = [col for col in df.columns if col not in EXPECTED_COLUMNS]
    if missing or extra:
        raise ValueError(f"Column mismatch. Missing: {missing}. Unexpected: {extra}")
    return True

