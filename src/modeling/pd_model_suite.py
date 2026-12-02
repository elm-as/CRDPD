"""PD model suite: origination scorecard, behavioural scorecard, and isotonic-calibrated LightGBM challenger."""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.model_selection import train_test_split

from src.core.crdpd_config import CrdpdModelConfig
from src.core.crdpd_contracts import BorrowerDatasetBundle, PdModelScores
from src.modeling.woe_scorecard import compute_scorecard_points, fit_woe_scorecard, predict_scorecard_pd

ORIGINATION_SCORECARD = "WoE Scorecard (origination)"
BEHAVIOURAL_SCORECARD = "WoE Scorecard (behavioural)"
LGBM_CHALLENGER = "LightGBM + Isotonic (behavioural)"


def fit_lightgbm_challenger(train: pd.DataFrame, features: tuple[str, ...], model: CrdpdModelConfig) -> lgb.Booster:
    """Gradient-boosted PD with early stopping on an inner 10% stratified slice of the training set."""
    target = train["TARGET"].to_numpy()
    fit_idx, stop_idx = train_test_split(np.arange(len(train)), test_size=0.10, stratify=target, random_state=model.seed)
    params = {
        "objective": "binary",
        "learning_rate": model.lgbm_learning_rate,
        "num_leaves": model.lgbm_num_leaves,
        "min_child_samples": 200,
        "feature_fraction": 0.7,
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "lambda_l2": 5.0,
        "seed": model.seed,
        "verbose": -1,
    }
    x = train[list(features)]
    fit_set = lgb.Dataset(x.iloc[fit_idx], target[fit_idx])
    stop_set = lgb.Dataset(x.iloc[stop_idx], target[stop_idx], reference=fit_set)
    return lgb.train(
        params,
        fit_set,
        num_boost_round=model.lgbm_max_rounds,
        valid_sets=[stop_set],
        callbacks=[lgb.early_stopping(100, verbose=False)],
    )


def build_pd_model_scores(dataset: BorrowerDatasetBundle, model: CrdpdModelConfig) -> PdModelScores:
    """Fit all three PD models on train, calibrate the challenger on the calibration slice, score the test set.

    The calibration slice is never seen by the booster, so the isotonic map corrects its
    over-confidence without leaking test information.
    """
    frame = dataset.frame
    train, calib, test = (frame.iloc[idx] for idx in (dataset.train_idx, dataset.calib_idx, dataset.test_idx))
    origination_card = fit_woe_scorecard(train, dataset.origination_features, model)
    behavioural_card = fit_woe_scorecard(train, dataset.behavioural_features, model)
    booster = fit_lightgbm_challenger(train, dataset.behavioural_features, model)

    features = list(dataset.behavioural_features)
    raw_calib = booster.predict(calib[features], num_iteration=booster.best_iteration)
    isotonic = IsotonicRegression(out_of_bounds="clip", y_min=1e-4, y_max=0.999).fit(raw_calib, calib["TARGET"])
    lgbm_pd = isotonic.predict(booster.predict(test[features], num_iteration=booster.best_iteration))

    behavioural_pd = predict_scorecard_pd(behavioural_card, test)
    importance = pd.DataFrame(
        {"feature": booster.feature_name(), "gain": booster.feature_importance(importance_type="gain")}
    ).sort_values("gain", ascending=False)
    return PdModelScores(
        test_target=test["TARGET"].to_numpy(),
        pd_by_model={
            ORIGINATION_SCORECARD: predict_scorecard_pd(origination_card, test),
            BEHAVIOURAL_SCORECARD: behavioural_pd,
            LGBM_CHALLENGER: lgbm_pd,
        },
        scorecard_points=compute_scorecard_points(behavioural_card, behavioural_pd),
        train_scorecard_points=compute_scorecard_points(behavioural_card, predict_scorecard_pd(behavioural_card, train)),
        origination_pd=predict_scorecard_pd(origination_card, test),
        feature_importance=importance.reset_index(drop=True),
    )
