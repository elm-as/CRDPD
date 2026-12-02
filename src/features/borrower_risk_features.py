"""Applicant-level origination ratios plus bureau, prior-application, and repayment-behaviour aggregates."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.core.crdpd_config import CrdpdModelConfig
from src.core.crdpd_contracts import BorrowerDatasetBundle, CrdpdDataError, HomeCreditTables

CATEGORICAL_COLUMNS: tuple[str, ...] = (
    "NAME_CONTRACT_TYPE",
    "CODE_GENDER",
    "FLAG_OWN_CAR",
    "FLAG_OWN_REALTY",
    "NAME_INCOME_TYPE",
    "NAME_EDUCATION_TYPE",
    "NAME_FAMILY_STATUS",
    "NAME_HOUSING_TYPE",
    "OCCUPATION_TYPE",
)
DAYS_EMPLOYED_SENTINEL = 365243


def build_origination_features(application: pd.DataFrame) -> pd.DataFrame:
    """Affordability, stability, and external-score features known at loan origination.

    DAYS_EMPLOYED = 365243 is Home Credit's pensioner sentinel; it is mapped to NaN plus an
    explicit flag so the 18% of pensioners are not read as 1,000 years of employment.
    """
    app = application
    employed = app["DAYS_EMPLOYED"].where(app["DAYS_EMPLOYED"] != DAYS_EMPLOYED_SENTINEL)
    out = pd.DataFrame(
        {
            "SK_ID_CURR": app["SK_ID_CURR"],
            "TARGET": app["TARGET"],
            "ext_source_1": app["EXT_SOURCE_1"],
            "ext_source_2": app["EXT_SOURCE_2"],
            "ext_source_3": app["EXT_SOURCE_3"],
            "ext_source_mean": app[["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]].mean(axis=1),
            "credit_to_income": app["AMT_CREDIT"] / app["AMT_INCOME_TOTAL"],
            "annuity_to_income": app["AMT_ANNUITY"] / app["AMT_INCOME_TOTAL"],
            "credit_to_goods": app["AMT_CREDIT"] / app["AMT_GOODS_PRICE"],
            "term_months": app["AMT_CREDIT"] / app["AMT_ANNUITY"],
            "age_years": -app["DAYS_BIRTH"] / 365.25,
            "employed_years": -employed / 365.25,
            "is_pensioner_sentinel": (app["DAYS_EMPLOYED"] == DAYS_EMPLOYED_SENTINEL).astype(int),
            "registration_years": -app["DAYS_REGISTRATION"] / 365.25,
            "id_publish_years": -app["DAYS_ID_PUBLISH"] / 365.25,
            "phone_change_years": -app["DAYS_LAST_PHONE_CHANGE"] / 365.25,
            "own_car_age": app["OWN_CAR_AGE"],
            "children_count": app["CNT_CHILDREN"],
            "region_rating": app["REGION_RATING_CLIENT_W_CITY"],
            "region_population": app["REGION_POPULATION_RELATIVE"],
            "bureau_enquiries_year": app["AMT_REQ_CREDIT_BUREAU_YEAR"],
            "income_total": app["AMT_INCOME_TOTAL"],
            "credit_amount": app["AMT_CREDIT"],
        }
    )
    for col in CATEGORICAL_COLUMNS:
        out[col.lower()] = app[col].astype("category").cat.codes.astype(int)
    return out.replace([np.inf, -np.inf], np.nan)


def aggregate_bureau_history(bureau: pd.DataFrame) -> pd.DataFrame:
    """External credit-bureau exposure, leverage, and current delinquency per applicant."""
    active = bureau["CREDIT_ACTIVE"] == "Active"
    frame = bureau.assign(
        active_credit=bureau["AMT_CREDIT_SUM"].where(active),
        active_debt=bureau["AMT_CREDIT_SUM_DEBT"].where(active),
        is_active=active.astype(int),
    )
    agg = frame.groupby("SK_ID_CURR").agg(
        bureau_loan_count=("DAYS_CREDIT", "size"),
        bureau_active_count=("is_active", "sum"),
        bureau_days_since_last=("DAYS_CREDIT", "max"),
        bureau_current_dpd_max=("CREDIT_DAY_OVERDUE", "max"),
        bureau_max_overdue_amount=("AMT_CREDIT_MAX_OVERDUE", "max"),
        bureau_overdue_sum=("AMT_CREDIT_SUM_OVERDUE", "sum"),
        bureau_prolong_count=("CNT_CREDIT_PROLONG", "sum"),
        bureau_active_credit=("active_credit", "sum"),
        bureau_active_debt=("active_debt", "sum"),
    )
    agg["bureau_days_since_last"] = -agg["bureau_days_since_last"]
    agg["bureau_debt_to_credit"] = agg["bureau_active_debt"] / agg["bureau_active_credit"].replace(0, np.nan)
    return agg.drop(columns=["bureau_active_credit", "bureau_active_debt"])


def aggregate_previous_applications(previous: pd.DataFrame) -> pd.DataFrame:
    """Prior Home Credit application volume, refusal rate, and recency."""
    frame = previous.assign(
        is_refused=(previous["NAME_CONTRACT_STATUS"] == "Refused").astype(int),
        granted_ratio=previous["AMT_CREDIT"] / previous["AMT_APPLICATION"].replace(0, np.nan),
    )
    agg = frame.groupby("SK_ID_CURR").agg(
        prev_application_count=("is_refused", "size"),
        prev_refused_rate=("is_refused", "mean"),
        prev_days_since_last=("DAYS_DECISION", "max"),
        prev_granted_ratio_mean=("granted_ratio", "mean"),
    )
    agg["prev_days_since_last"] = -agg["prev_days_since_last"]
    return agg


def aggregate_repayment_behaviour(installments: pd.DataFrame, model: CrdpdModelConfig) -> pd.DataFrame:
    """Days-past-due profile and under-payment on previous Home Credit instalments."""
    days_late = (installments["DAYS_ENTRY_PAYMENT"] - installments["DAYS_INSTALMENT"]).clip(lower=0)
    recent = installments["DAYS_INSTALMENT"] > -365
    frame = pd.DataFrame(
        {
            "SK_ID_CURR": installments["SK_ID_CURR"],
            "days_late": days_late,
            "is_late": (days_late > 0).astype(int),
            "is_dpd_backstop_last_year": ((days_late > model.dpd_backstop_days) & recent).astype(int),
            "is_underpaid": (installments["AMT_PAYMENT"] < 0.99 * installments["AMT_INSTALMENT"]).astype(int),
        }
    )
    return frame.groupby("SK_ID_CURR").agg(
        inst_payment_count=("is_late", "size"),
        inst_late_rate=("is_late", "mean"),
        inst_dpd_max=("days_late", "max"),
        inst_dpd_mean=("days_late", "mean"),
        inst_dpd30_last_year=("is_dpd_backstop_last_year", "sum"),
        inst_underpaid_rate=("is_underpaid", "mean"),
    )


def _split_indices(target: np.ndarray, model: CrdpdModelConfig) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Stratified train / calibration / test split (Home Credit carries no application date)."""
    all_idx = np.arange(len(target))
    dev_idx, test_idx = train_test_split(all_idx, test_size=model.test_size, stratify=target, random_state=model.seed)
    train_idx, calib_idx = train_test_split(
        dev_idx, test_size=model.calibration_size, stratify=target[dev_idx], random_state=model.seed
    )
    return np.sort(train_idx), np.sort(calib_idx), np.sort(test_idx)


def build_borrower_dataset(tables: HomeCreditTables, model: CrdpdModelConfig) -> BorrowerDatasetBundle:
    """Join origination features with behavioural aggregates and derive the 30-DPD backstop flag."""
    origination = build_origination_features(tables.application_df)
    behaviour = (
        aggregate_bureau_history(tables.bureau_df)
        .join(aggregate_previous_applications(tables.previous_df), how="outer")
        .join(aggregate_repayment_behaviour(tables.installments_df, model), how="outer")
    )
    frame = origination.merge(behaviour, left_on="SK_ID_CURR", right_index=True, how="left")
    frame["is_dpd_backstop"] = (
        (frame["bureau_current_dpd_max"].fillna(0) > model.dpd_backstop_days) | (frame["inst_dpd30_last_year"].fillna(0) > 0)
    ).astype(int)
    if frame["SK_ID_CURR"].duplicated().any():
        raise CrdpdDataError("Behavioural joins duplicated applicants.")
    origination_features = tuple(c for c in origination.columns if c not in ("SK_ID_CURR", "TARGET"))
    behavioural_features = origination_features + tuple(behaviour.columns)
    train_idx, calib_idx, test_idx = _split_indices(frame["TARGET"].to_numpy(), model)
    return BorrowerDatasetBundle(
        frame=frame.reset_index(drop=True),
        origination_features=origination_features,
        behavioural_features=behavioural_features,
        train_idx=train_idx,
        calib_idx=calib_idx,
        test_idx=test_idx,
        default_rate=float(frame["TARGET"].mean()),
    )
