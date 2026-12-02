"""Tests for CRDPD WoE scorecard maths, behavioural aggregation, IFRS 9 staging, and IRB capital."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.core.crdpd_config import CrdpdModelConfig
from src.evaluation.ifrs9_staging_ecl import (
    assign_ifrs9_stages,
    compute_irb_retail_capital,
    compute_lifetime_pd,
    compute_population_stability_index,
)
from src.features.borrower_risk_features import aggregate_repayment_behaviour, build_origination_features
from src.modeling.woe_scorecard import (
    compute_scorecard_points,
    fit_woe_scorecard,
    fit_woe_variable,
    predict_scorecard_pd,
    transform_to_woe,
)

MODEL = CrdpdModelConfig()


def _synthetic_borrowers(n: int = 20_000) -> pd.DataFrame:
    """Applicants whose default odds fall with a score and rise with leverage; a pure-noise column is added."""
    rng = np.random.default_rng(11)
    score = rng.uniform(0, 1, n)
    leverage = rng.gamma(2.0, 1.5, n)
    logit = -2.5 - 3.0 * (score - 0.5) + 0.25 * (leverage - 3.0)
    target = (rng.uniform(size=n) < 1 / (1 + np.exp(-logit))).astype(int)
    score[rng.uniform(size=n) < 0.05] = np.nan
    return pd.DataFrame({"TARGET": target, "score": score, "leverage": leverage, "noise": rng.normal(size=n)})


def test_woe_sign_and_missing_bin() -> None:
    """High-score bins carry positive WoE (safer) and missing values receive their own WoE."""
    frame = _synthetic_borrowers()
    var = fit_woe_variable("score", frame["score"].to_numpy(), frame["TARGET"].to_numpy(dtype=float))
    assert var.woe_by_bin[-1] > 0 > var.woe_by_bin[0]
    assert var.information_value > 0.1
    woe = transform_to_woe(frame, (var,))[:, 0]
    assert np.allclose(woe[frame["score"].isna().to_numpy()], var.missing_woe)


def test_scorecard_drops_noise_and_ranks_risk() -> None:
    """IV screening removes the noise column; PD rises as points fall."""
    frame = _synthetic_borrowers()
    card = fit_woe_scorecard(frame, ("score", "leverage", "noise"), MODEL)
    assert "noise" not in {v.name for v in card.variables}
    pd_values = predict_scorecard_pd(card, frame)
    points = compute_scorecard_points(card, pd_values)
    assert np.corrcoef(points, pd_values)[0, 1] < -0.9
    assert compute_scorecard_points(card, np.array([1 / 51]))[0] == pytest.approx(600.0, abs=1e-6)


def test_pensioner_sentinel_is_not_employment() -> None:
    """DAYS_EMPLOYED = 365243 becomes NaN with an explicit flag."""
    app = pd.DataFrame(
        {
            "SK_ID_CURR": [1, 2], "TARGET": [0, 1], "EXT_SOURCE_1": [0.5, np.nan], "EXT_SOURCE_2": [0.4, 0.2],
            "EXT_SOURCE_3": [0.6, 0.1], "AMT_CREDIT": [1e5, 2e5], "AMT_INCOME_TOTAL": [5e4, 4e4], "AMT_ANNUITY": [1e4, 1e4],
            "AMT_GOODS_PRICE": [9e4, 2e5], "DAYS_BIRTH": [-12000, -20000], "DAYS_EMPLOYED": [-1000, 365243],
            "DAYS_REGISTRATION": [-100, -200], "DAYS_ID_PUBLISH": [-300, -400], "DAYS_LAST_PHONE_CHANGE": [-10, -20],
            "OWN_CAR_AGE": [np.nan, 5], "CNT_CHILDREN": [0, 2], "REGION_RATING_CLIENT_W_CITY": [2, 3],
            "REGION_POPULATION_RELATIVE": [0.01, 0.02], "AMT_REQ_CREDIT_BUREAU_YEAR": [1, 0],
            "NAME_CONTRACT_TYPE": ["Cash loans"] * 2, "CODE_GENDER": ["F", "M"], "FLAG_OWN_CAR": ["N", "Y"],
            "FLAG_OWN_REALTY": ["Y", "N"], "NAME_INCOME_TYPE": ["Working", "Pensioner"], "NAME_EDUCATION_TYPE": ["Higher", "Secondary"],
            "NAME_FAMILY_STATUS": ["Married", "Single"], "NAME_HOUSING_TYPE": ["House", "House"], "OCCUPATION_TYPE": ["Managers", None],
        }
    )
    feats = build_origination_features(app)
    assert np.isnan(feats.loc[1, "employed_years"])
    assert feats["is_pensioner_sentinel"].tolist() == [0, 1]
    assert feats.loc[0, "term_months"] == pytest.approx(10.0)


def test_repayment_behaviour_counts_recent_30dpd_only() -> None:
    """Only instalments in the last year paid more than 30 days late trigger the backstop count."""
    inst = pd.DataFrame(
        {
            "SK_ID_CURR": [1, 1, 1, 2],
            "DAYS_INSTALMENT": [-100.0, -800.0, -50.0, -30.0],
            "DAYS_ENTRY_PAYMENT": [-60.0, -700.0, -55.0, -30.0],
            "AMT_INSTALMENT": [100.0, 100.0, 100.0, 100.0],
            "AMT_PAYMENT": [100.0, 100.0, 50.0, 100.0],
        }
    )
    agg = aggregate_repayment_behaviour(inst, MODEL)
    assert agg.loc[1, "inst_dpd30_last_year"] == 1
    assert agg.loc[1, "inst_dpd_max"] == 100
    assert agg.loc[2, "inst_late_rate"] == 0
    assert agg.loc[1, "inst_underpaid_rate"] == pytest.approx(1 / 3)


def test_ifrs9_staging_rules() -> None:
    """Relative-plus-absolute SICR, 30-DPD backstop, and 90-DPD Stage 3 are applied in priority order."""
    test = pd.DataFrame({"is_dpd_backstop": [0, 0, 1, 0, 0], "bureau_current_dpd_max": [0, 0, 0, 120, np.nan]})
    pd_now = np.array([0.02, 0.12, 0.01, 0.30, 0.06])
    pd_orig = np.array([0.01, 0.04, 0.01, 0.30, 0.05])
    assert assign_ifrs9_stages(test, (pd_now, pd_orig), MODEL).tolist() == [1, 2, 2, 3, 1]


def test_lifetime_pd_and_irb_capital_properties() -> None:
    """Lifetime PD grows with term; IRB capital is positive and below LGD x EAD."""
    assert compute_lifetime_pd(np.array([0.05]), np.array([0.5]))[0] == pytest.approx(0.05)
    assert compute_lifetime_pd(np.array([0.05]), np.array([3.0]))[0] == pytest.approx(1 - 0.95**3)
    capital = compute_irb_retail_capital(np.array([0.01, 0.10]), np.array([1000.0, 1000.0]), MODEL)
    assert np.all(capital > 0) and np.all(capital < MODEL.lgd_unsecured * 1000)


def test_population_stability_index() -> None:
    """Identical distributions give PSI ~ 0; a shifted one exceeds the 0.10 alert level."""
    rng = np.random.default_rng(0)
    base = rng.normal(size=50_000)
    assert compute_population_stability_index(base, rng.normal(size=50_000)) < 0.01
    assert compute_population_stability_index(base, rng.normal(0.6, 1, 50_000)) > 0.10
