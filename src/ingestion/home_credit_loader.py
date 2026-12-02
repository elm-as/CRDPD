"""Home Credit Default Risk CSV ingestion with column pruning and schema validation."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.core.crdpd_config import (
    APPLICATION_COLUMNS,
    BUREAU_COLUMNS,
    INSTALLMENT_COLUMNS,
    PREVIOUS_COLUMNS,
    CrdpdPathConfig,
)
from src.core.crdpd_contracts import CrdpdDataError, HomeCreditTables

DOWNLOAD_HINT = "kaggle competitions download -c home-credit-default-risk -f <file> (then unzip into data/raw/)"


def _read_table(path: Path, columns: tuple[str, ...]) -> pd.DataFrame:
    """Read only the required columns, downcasting floats to save memory on the 13.6M installment rows."""
    if not path.exists():
        raise CrdpdDataError(f"Missing {path.name}. Download with: {DOWNLOAD_HINT}")
    header = pd.read_csv(path, nrows=0).columns
    missing = [c for c in columns if c not in header]
    if missing:
        raise CrdpdDataError(f"{path.name} lacks columns {missing}")
    frame = pd.read_csv(path, usecols=list(columns))
    float_cols = frame.select_dtypes("float64").columns
    frame[float_cols] = frame[float_cols].astype("float32")
    return frame


def load_home_credit_tables(paths: CrdpdPathConfig) -> HomeCreditTables:
    """Load the four Home Credit tables used by the scorecard and IFRS 9 engine."""
    application = _read_table(paths.application_csv_path, APPLICATION_COLUMNS)
    if application["SK_ID_CURR"].duplicated().any():
        raise CrdpdDataError("application_train.csv must hold one row per SK_ID_CURR.")
    if not set(application["TARGET"].unique()) <= {0, 1}:
        raise CrdpdDataError("TARGET must be binary.")
    return HomeCreditTables(
        application_df=application,
        bureau_df=_read_table(paths.bureau_csv_path, BUREAU_COLUMNS),
        previous_df=_read_table(paths.previous_csv_path, PREVIOUS_COLUMNS),
        installments_df=_read_table(paths.installments_csv_path, INSTALLMENT_COLUMNS),
    )
