"""Frozen configuration dataclasses and credit-risk / IFRS 9 constants for CRDPD."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

APPLICATION_COLUMNS: tuple[str, ...] = (
    "SK_ID_CURR",
    "TARGET",
    "NAME_CONTRACT_TYPE",
    "CODE_GENDER",
    "FLAG_OWN_CAR",
    "FLAG_OWN_REALTY",
    "CNT_CHILDREN",
    "AMT_INCOME_TOTAL",
    "AMT_CREDIT",
    "AMT_ANNUITY",
    "AMT_GOODS_PRICE",
    "NAME_INCOME_TYPE",
    "NAME_EDUCATION_TYPE",
    "NAME_FAMILY_STATUS",
    "NAME_HOUSING_TYPE",
    "REGION_POPULATION_RELATIVE",
    "DAYS_BIRTH",
    "DAYS_EMPLOYED",
    "DAYS_REGISTRATION",
    "DAYS_ID_PUBLISH",
    "OWN_CAR_AGE",
    "OCCUPATION_TYPE",
    "REGION_RATING_CLIENT_W_CITY",
    "EXT_SOURCE_1",
    "EXT_SOURCE_2",
    "EXT_SOURCE_3",
    "DAYS_LAST_PHONE_CHANGE",
    "AMT_REQ_CREDIT_BUREAU_YEAR",
)

BUREAU_COLUMNS: tuple[str, ...] = (
    "SK_ID_CURR",
    "CREDIT_ACTIVE",
    "DAYS_CREDIT",
    "CREDIT_DAY_OVERDUE",
    "AMT_CREDIT_MAX_OVERDUE",
    "CNT_CREDIT_PROLONG",
    "AMT_CREDIT_SUM",
    "AMT_CREDIT_SUM_DEBT",
    "AMT_CREDIT_SUM_OVERDUE",
)

PREVIOUS_COLUMNS: tuple[str, ...] = ("SK_ID_CURR", "NAME_CONTRACT_STATUS", "AMT_APPLICATION", "AMT_CREDIT", "DAYS_DECISION")

INSTALLMENT_COLUMNS: tuple[str, ...] = (
    "SK_ID_CURR",
    "DAYS_INSTALMENT",
    "DAYS_ENTRY_PAYMENT",
    "AMT_INSTALMENT",
    "AMT_PAYMENT",
)


@dataclass(frozen=True)
class CrdpdPathConfig:
    """Filesystem paths for the four Home Credit tables, artifacts, and figures."""

    project_root: Path
    raw_dir: Path
    artifacts_dir: Path
    images_dir: Path
    application_csv_path: Path
    bureau_csv_path: Path
    previous_csv_path: Path
    installments_csv_path: Path
    results_json_path: Path
    dashboard_html_path: Path


@dataclass(frozen=True)
class CrdpdModelConfig:
    """Scorecard, challenger, and IFRS 9 / Basel IRB parameters."""

    test_size: float = 0.20
    calibration_size: float = 0.20
    seed: int = 42
    min_information_value: float = 0.02
    scorecard_base_points: float = 600.0
    scorecard_base_odds: float = 50.0
    scorecard_pdo: float = 20.0
    logistic_c: float = 0.5
    lgbm_learning_rate: float = 0.03
    lgbm_num_leaves: int = 31
    lgbm_max_rounds: int = 3000
    sicr_relative_multiple: float = 2.0
    sicr_absolute_floor: float = 0.05
    dpd_backstop_days: int = 30
    lgd_unsecured: float = 0.45
    max_lifetime_years: float = 10.0
    irb_confidence: float = 0.999


@dataclass(frozen=True)
class PlotThemeConfig:
    """Institutional credit-risk palette."""

    page_bg: str = "#F7F8FA"
    surface_bg: str = "#FFFFFF"
    navy: str = "#0F2942"
    teal: str = "#0F766E"
    amber: str = "#B45309"
    crimson: str = "#B91C1C"
    slate: str = "#475569"
    dpi: int = 300


@dataclass(frozen=True)
class CrdpdPipelineConfig:
    """Master immutable configuration for CRDPD."""

    paths: CrdpdPathConfig
    model: CrdpdModelConfig
    theme: PlotThemeConfig

    @classmethod
    def create_default(cls, root_dir: Path) -> CrdpdPipelineConfig:
        """Build default frozen configuration anchored at project root."""
        root = root_dir.resolve()
        raw = root / "data" / "raw"
        artifacts = root / "artifacts"
        paths = CrdpdPathConfig(
            project_root=root,
            raw_dir=raw,
            artifacts_dir=artifacts,
            images_dir=root / "images",
            application_csv_path=raw / "application_train.csv",
            bureau_csv_path=raw / "bureau.csv",
            previous_csv_path=raw / "previous_application.csv",
            installments_csv_path=raw / "installments_payments.csv",
            results_json_path=artifacts / "results.json",
            dashboard_html_path=artifacts / "dashboard.html",
        )
        return cls(paths=paths, model=CrdpdModelConfig(), theme=PlotThemeConfig())
