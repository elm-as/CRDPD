"""Weight-of-Evidence binning, Information Value screening, and points-scaled logistic scorecard."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from src.core.crdpd_config import CrdpdModelConfig
from src.core.crdpd_contracts import ScorecardModel, WoeVariable

DISCRETE_MAX_LEVELS = 25
SMOOTHING = 0.5
QUANTILE_BINS = 10


def _bin_edges(values: np.ndarray, n_bins: int) -> np.ndarray:
    """Inner bin edges: midpoints between levels for discrete variables, quantiles otherwise."""
    levels = np.unique(values)
    if len(levels) <= DISCRETE_MAX_LEVELS:
        return (levels[:-1] + levels[1:]) / 2.0
    quantiles = np.quantile(values, np.linspace(0, 1, n_bins + 1)[1:-1])
    return np.unique(quantiles)


def _woe_and_iv(bad: np.ndarray, good: np.ndarray) -> tuple[np.ndarray, float]:
    """WoE = ln(%good / %bad) per bin with additive smoothing; IV = sum((%good - %bad) * WoE)."""
    dist_good = (good + SMOOTHING) / (good.sum() + SMOOTHING * len(good))
    dist_bad = (bad + SMOOTHING) / (bad.sum() + SMOOTHING * len(bad))
    woe = np.log(dist_good / dist_bad)
    return woe, float(np.sum((dist_good - dist_bad) * woe))


def fit_woe_variable(name: str, values: np.ndarray, target: np.ndarray) -> WoeVariable:
    """Fit WoE bins of one variable; missing values form their own bin.

    Args:
        name: feature name.
        values: raw feature values (NaN allowed).
        target: binary default flag (1 = default / bad).

    Returns:
        WoeVariable whose positive WoE means lower-than-average default risk.
    """
    missing = np.isnan(values)
    present = values[~missing]
    edges = _bin_edges(present, QUANTILE_BINS) if len(present) else np.array([])
    bins = np.digitize(values, edges)
    bins = np.where(missing, len(edges) + 1, bins)
    n_slots = len(edges) + 2
    bad = np.bincount(bins, weights=target, minlength=n_slots)
    total = np.bincount(bins, minlength=n_slots).astype(float)
    good = total - bad
    occupied = total > 0
    woe, iv = _woe_and_iv(bad[occupied], good[occupied])
    full_woe = np.zeros(n_slots)
    full_woe[occupied] = woe
    return WoeVariable(
        name=name,
        edges=tuple(edges.tolist()),
        woe_by_bin=tuple(full_woe[: len(edges) + 1].tolist()),
        missing_woe=float(full_woe[-1]),
        information_value=iv,
    )


def transform_to_woe(frame: pd.DataFrame, variables: tuple[WoeVariable, ...]) -> np.ndarray:
    """Replace raw values by their fitted WoE; returns an (n_rows, n_variables) matrix."""
    columns = []
    for var in variables:
        values = frame[var.name].to_numpy(dtype=float)
        bins = np.digitize(values, np.asarray(var.edges))
        woe = np.asarray(var.woe_by_bin)[bins]
        columns.append(np.where(np.isnan(values), var.missing_woe, woe))
    return np.column_stack(columns)


def compute_information_values(frame: pd.DataFrame, features: tuple[str, ...]) -> pd.DataFrame:
    """Information Value of every candidate feature on the given (training) frame, sorted descending."""
    target = frame["TARGET"].to_numpy(dtype=float)
    rows = [(f, fit_woe_variable(f, frame[f].to_numpy(dtype=float), target).information_value) for f in features]
    return pd.DataFrame(rows, columns=["feature", "information_value"]).sort_values("information_value", ascending=False)


def fit_woe_scorecard(train: pd.DataFrame, features: tuple[str, ...], model: CrdpdModelConfig) -> ScorecardModel:
    """Screen by IV, fit L2 logistic regression on WoE, and derive points scaling.

    Points follow the industry convention: `base_points` at good:bad odds of `base_odds`, and
    every `pdo` points doubles the odds, so a higher score always means a safer applicant.
    """
    target = train["TARGET"].to_numpy(dtype=float)
    fitted = [fit_woe_variable(f, train[f].to_numpy(dtype=float), target) for f in features]
    kept = tuple(v for v in fitted if v.information_value >= model.min_information_value)
    x_woe = transform_to_woe(train, kept)
    logit = LogisticRegression(C=model.logistic_c, max_iter=2000).fit(x_woe, target.astype(int))
    factor = model.scorecard_pdo / np.log(2)
    offset = model.scorecard_base_points - factor * np.log(model.scorecard_base_odds)
    return ScorecardModel(
        variables=kept,
        coefficients=tuple(logit.coef_[0].tolist()),
        intercept=float(logit.intercept_[0]),
        factor=float(factor),
        offset=float(offset),
    )


def predict_scorecard_pd(scorecard: ScorecardModel, frame: pd.DataFrame) -> np.ndarray:
    """Probability of default from the WoE logistic scorecard."""
    linear = transform_to_woe(frame, scorecard.variables) @ np.asarray(scorecard.coefficients) + scorecard.intercept
    return 1.0 / (1.0 + np.exp(-linear))


def compute_scorecard_points(scorecard: ScorecardModel, pd_values: np.ndarray) -> np.ndarray:
    """Convert PD into scorecard points: offset + factor * ln(good/bad odds)."""
    clipped = np.clip(pd_values, 1e-6, 1 - 1e-6)
    return scorecard.offset + scorecard.factor * np.log((1 - clipped) / clipped)
