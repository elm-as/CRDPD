"""PD validation (Gini, KS, ECE, PSI), IFRS 9 SICR staging with lifetime ECL, and Basel IRB retail capital."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import brier_score_loss, roc_auc_score

from src.core.crdpd_config import CrdpdModelConfig
from src.core.crdpd_contracts import (
    BorrowerDatasetBundle,
    CrdpdEvaluationReport,
    DiscriminationRow,
    PdModelScores,
    StageRow,
)
from src.modeling.pd_model_suite import LGBM_CHALLENGER
from src.modeling.woe_scorecard import compute_information_values

N_CALIBRATION_BINS = 10
IRB_RETAIL_PD_FLOOR = 0.0005
STAGE3_DPD_DAYS = 90


def compute_ks_statistic(target: np.ndarray, pd_values: np.ndarray) -> float:
    """Kolmogorov-Smirnov distance between PD distributions of defaulters and non-defaulters."""
    return float(stats.ks_2samp(pd_values[target == 1], pd_values[target == 0]).statistic)


def assign_pd_deciles(pd_values: np.ndarray) -> np.ndarray:
    """Equal-population PD deciles; ranking first keeps deciles equal even when isotonic PDs are tied."""
    return pd.qcut(stats.rankdata(pd_values, method="ordinal"), N_CALIBRATION_BINS, labels=False)


def compute_expected_calibration_error(target: np.ndarray, pd_values: np.ndarray) -> float:
    """Population-weighted mean |observed - predicted| default rate over PD deciles."""
    bins = assign_pd_deciles(pd_values)
    frame = pd.DataFrame({"bin": bins, "y": target, "p": pd_values}).groupby("bin").agg(y=("y", "mean"), p=("p", "mean"), n=("y", "size"))
    return float(np.sum(frame["n"] * (frame["y"] - frame["p"]).abs()) / frame["n"].sum())


def compute_population_stability_index(expected: np.ndarray, actual: np.ndarray) -> float:
    """PSI of `actual` against the decile grid of `expected`; < 0.10 is the usual 'stable' threshold."""
    edges = np.unique(np.quantile(expected, np.linspace(0, 1, 11)[1:-1]))
    exp_share = np.bincount(np.digitize(expected, edges), minlength=len(edges) + 1) / len(expected)
    act_share = np.bincount(np.digitize(actual, edges), minlength=len(edges) + 1) / len(actual)
    exp_share, act_share = np.clip(exp_share, 1e-6, None), np.clip(act_share, 1e-6, None)
    return float(np.sum((act_share - exp_share) * np.log(act_share / exp_share)))


def compute_lifetime_pd(pd_12m: np.ndarray, term_years: np.ndarray) -> np.ndarray:
    """Lifetime PD under a flat annual hazard: 1 - (1 - PD12m)^T, with T floored at one year."""
    return 1.0 - (1.0 - pd_12m) ** np.maximum(term_years, 1.0)


def compute_irb_retail_capital(pd_values: np.ndarray, exposure: np.ndarray, model: CrdpdModelConfig) -> np.ndarray:
    """Basel 'other retail' IRB capital requirement K x EAD (no maturity adjustment)."""
    pd_floored = np.clip(pd_values, IRB_RETAIL_PD_FLOOR, 0.999)
    weight = (1 - np.exp(-35 * pd_floored)) / (1 - np.exp(-35))
    correlation = 0.03 * weight + 0.16 * (1 - weight)
    tail = stats.norm.ppf(model.irb_confidence)
    conditional_pd = stats.norm.cdf((stats.norm.ppf(pd_floored) + np.sqrt(correlation) * tail) / np.sqrt(1 - correlation))
    return model.lgd_unsecured * (conditional_pd - pd_floored) * exposure


def assign_ifrs9_stages(test: pd.DataFrame, pd_pair: tuple[np.ndarray, np.ndarray], model: CrdpdModelConfig) -> np.ndarray:
    """Stage 3 if > 90 DPD at the bureau; Stage 2 on relative PD deterioration or the 30-DPD backstop; else Stage 1.

    SICR requires both a relative jump (PD now >= 2x origination PD) and an absolute floor
    (PD now >= 5%), which prevents low-risk loans from migrating on tiny PD moves.
    `pd_pair` is (reporting-date PD, origination PD).
    """
    pd_now, pd_origination = pd_pair
    sicr = (pd_now >= model.sicr_relative_multiple * pd_origination) & (pd_now >= model.sicr_absolute_floor)
    backstop = test["is_dpd_backstop"].to_numpy() == 1
    impaired = test["bureau_current_dpd_max"].fillna(0).to_numpy() > STAGE3_DPD_DAYS
    return np.where(impaired, 3, np.where(sicr | backstop, 2, 1))


def _discrimination_row(name: str, target: np.ndarray, pd_values: np.ndarray) -> DiscriminationRow:
    """All rank-ordering and calibration metrics of one model."""
    auc = roc_auc_score(target, pd_values)
    return DiscriminationRow(
        model_name=name,
        roc_auc=round(float(auc), 4),
        gini=round(float(2 * auc - 1), 4),
        ks_statistic=round(compute_ks_statistic(target, pd_values), 4),
        brier_score=round(float(brier_score_loss(target, pd_values)), 5),
        expected_calibration_error=round(compute_expected_calibration_error(target, pd_values), 5),
        mean_pd=round(float(pd_values.mean()), 5),
    )


def _calibration_table(scores: PdModelScores) -> pd.DataFrame:
    """Observed vs predicted default rate per PD decile for every model."""
    frames = []
    for name, pd_values in scores.pd_by_model.items():
        bins = assign_pd_deciles(pd_values)
        grouped = pd.DataFrame({"decile": bins, "observed": scores.test_target, "predicted": pd_values}).groupby("decile").mean()
        frames.append(grouped.assign(model_name=name).reset_index())
    return pd.concat(frames, ignore_index=True)


def _score_band_table(scores: PdModelScores) -> pd.DataFrame:
    """Default rate per behavioural-scorecard points band (ten equal-population bands)."""
    bands = pd.qcut(scores.scorecard_points, 10, duplicates="drop")
    table = pd.DataFrame({"band": bands, "default": scores.test_target}).groupby("band", observed=True)["default"].agg(["size", "mean"])
    table = table.reset_index().rename(columns={"size": "n_loans", "mean": "default_rate"})
    table["band"] = [f"{iv.left:.0f}-{iv.right:.0f}" for iv in table["band"]]
    return table


def _stage_rows(test: pd.DataFrame, scores: PdModelScores, model: CrdpdModelConfig) -> tuple[tuple[StageRow, ...], float, float]:
    """Stage table plus portfolio ECL under single-stage (12m) and staged IFRS 9 measurement."""
    pd_now = scores.pd_by_model[LGBM_CHALLENGER]
    stages = assign_ifrs9_stages(test, (pd_now, scores.origination_pd), model)
    exposure = test["credit_amount"].to_numpy()
    term_years = np.minimum(test["term_months"].fillna(12).to_numpy() / 12.0, model.max_lifetime_years)
    lifetime_pd = compute_lifetime_pd(pd_now, term_years)
    stage_pd = np.select([stages == 1, stages == 2], [pd_now, lifetime_pd], default=1.0)
    ecl = stage_pd * model.lgd_unsecured * exposure
    rows = []
    for stage in (1, 2, 3):
        mask = stages == stage
        rows.append(
            StageRow(
                stage=f"Stage {stage}",
                n_loans=int(mask.sum()),
                share_pct=round(100 * float(mask.mean()), 2),
                observed_default_rate_pct=round(100 * float(scores.test_target[mask].mean()) if mask.any() else 0.0, 2),
                mean_pd_12m_pct=round(100 * float(pd_now[mask].mean()) if mask.any() else 0.0, 2),
                exposure_m=round(float(exposure[mask].sum()) / 1e6, 1),
                ecl_m=round(float(ecl[mask].sum()) / 1e6, 1),
                coverage_pct=round(100 * float(ecl[mask].sum() / max(exposure[mask].sum(), 1)), 2),
            )
        )
    one_stage = float(np.sum(pd_now * model.lgd_unsecured * exposure)) / 1e6
    return tuple(rows), round(one_stage, 1), round(float(ecl.sum()) / 1e6, 1)


def build_crdpd_evaluation_report(
    dataset: BorrowerDatasetBundle, scores: PdModelScores, model: CrdpdModelConfig
) -> CrdpdEvaluationReport:
    """Validate every PD model, stage the test portfolio under IFRS 9, and compute IRB capital."""
    test = dataset.frame.iloc[dataset.test_idx]
    train = dataset.frame.iloc[dataset.train_idx]
    discrimination = tuple(_discrimination_row(n, scores.test_target, p) for n, p in scores.pd_by_model.items())
    stage_rows, ecl_one_stage, ecl_staged = _stage_rows(test, scores, model)
    performing = test["bureau_current_dpd_max"].fillna(0).to_numpy() <= STAGE3_DPD_DAYS
    capital = compute_irb_retail_capital(scores.pd_by_model[LGBM_CHALLENGER], test["credit_amount"].to_numpy(), model)
    capital_m = float(capital[performing].sum()) / 1e6
    return CrdpdEvaluationReport(
        discrimination_rows=discrimination,
        stage_rows=stage_rows,
        information_values=compute_information_values(train, dataset.behavioural_features),
        calibration_df=_calibration_table(scores),
        score_bands_df=_score_band_table(scores),
        psi_train_test=round(compute_population_stability_index(scores.train_scorecard_points, scores.scorecard_points), 5),
        irb_rwa_m=round(capital_m * 12.5, 1),
        irb_capital_m=round(capital_m, 1),
        ecl_one_stage_m=ecl_one_stage,
        ecl_staged_m=ecl_staged,
    )
