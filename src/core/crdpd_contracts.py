"""Immutable domain contracts and custom exception for CRDPD."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


class CrdpdDataError(ValueError):
    """Raised when Home Credit tables are missing or fail schema checks."""


@dataclass(frozen=True)
class HomeCreditTables:
    """Raw Home Credit application, bureau, previous-application, and installment tables."""

    application_df: pd.DataFrame
    bureau_df: pd.DataFrame
    previous_df: pd.DataFrame
    installments_df: pd.DataFrame


@dataclass(frozen=True)
class BorrowerDatasetBundle:
    """One row per applicant with origination-only and behavioural feature sets, split three ways.

    `origination_features` are known when the loan is granted (application form, external scores);
    `behavioural_features` add bureau and repayment history and play the reporting-date role.
    """

    frame: pd.DataFrame
    origination_features: tuple[str, ...]
    behavioural_features: tuple[str, ...]
    train_idx: np.ndarray
    calib_idx: np.ndarray
    test_idx: np.ndarray
    default_rate: float


@dataclass(frozen=True)
class WoeVariable:
    """Quantile (continuous) or per-value (discrete) Weight-of-Evidence binning of one variable."""

    name: str
    edges: tuple[float, ...]
    woe_by_bin: tuple[float, ...]
    missing_woe: float
    information_value: float


@dataclass(frozen=True)
class ScorecardModel:
    """WoE logistic scorecard with points scaling."""

    variables: tuple[WoeVariable, ...]
    coefficients: tuple[float, ...]
    intercept: float
    factor: float
    offset: float


@dataclass(frozen=True)
class PdModelScores:
    """Calibrated test-set PDs of every model, plus the origination-proxy PD used for SICR."""

    test_target: np.ndarray
    pd_by_model: dict[str, np.ndarray]
    scorecard_points: np.ndarray
    train_scorecard_points: np.ndarray
    origination_pd: np.ndarray
    feature_importance: pd.DataFrame


@dataclass(frozen=True)
class DiscriminationRow:
    """Rank-ordering and calibration quality of one PD model on the held-out test set."""

    model_name: str
    roc_auc: float
    gini: float
    ks_statistic: float
    brier_score: float
    expected_calibration_error: float
    mean_pd: float


@dataclass(frozen=True)
class StageRow:
    """IFRS 9 stage population, observed default rate, and expected credit loss (millions of local currency)."""

    stage: str
    n_loans: int
    share_pct: float
    observed_default_rate_pct: float
    mean_pd_12m_pct: float
    exposure_m: float
    ecl_m: float
    coverage_pct: float


@dataclass(frozen=True)
class CrdpdEvaluationReport:
    """Aggregated discrimination, stability, IFRS 9 staging, and Basel IRB capital evidence."""

    discrimination_rows: tuple[DiscriminationRow, ...]
    stage_rows: tuple[StageRow, ...]
    information_values: pd.DataFrame
    calibration_df: pd.DataFrame
    score_bands_df: pd.DataFrame
    psi_train_test: float
    irb_rwa_m: float
    irb_capital_m: float
    ecl_one_stage_m: float
    ecl_staged_m: float


@dataclass(frozen=True)
class CrdpdVisualizationPayload:
    """Read-only bundle consumed by static PNG figures and the Plotly dashboard."""

    dataset: BorrowerDatasetBundle
    scores: PdModelScores
    evaluation: CrdpdEvaluationReport
