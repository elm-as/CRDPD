"""End-to-end CLI orchestrator for CRDPD: PD Scorecard & IFRS 9 Staging (Home Credit)."""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path

from src.core.crdpd_config import CrdpdPipelineConfig
from src.core.crdpd_contracts import CrdpdVisualizationPayload
from src.evaluation.ifrs9_staging_ecl import build_crdpd_evaluation_report
from src.features.borrower_risk_features import build_borrower_dataset
from src.ingestion.home_credit_loader import load_home_credit_tables
from src.modeling.pd_model_suite import LGBM_CHALLENGER, build_pd_model_scores
from src.visualization.crdpd_plotly_dashboard import generate_crdpd_dashboard
from src.visualization.crdpd_static_figures import FIGURE_FILES, render_crdpd_figures


def _serialize_results(payload: CrdpdVisualizationPayload, config: CrdpdPipelineConfig) -> dict:
    """Serialize data audit, discrimination, IFRS 9 staging, ECL, and IRB capital KPIs."""
    ds, ev = payload.dataset, payload.evaluation
    by_name = {r.model_name: r for r in ev.discrimination_rows}
    n_test_defaults = int(payload.scores.test_target.sum())
    staged_defaults = sum(round(r.n_loans * r.observed_default_rate_pct / 100) for r in ev.stage_rows[1:])
    return {
        "project": "CRDPD",
        "dataset": {
            "source": "Home Credit Default Risk (Kaggle): application_train, bureau, previous_application, installments_payments",
            "applicants": int(len(ds.frame)),
            "default_rate_pct": round(100 * ds.default_rate, 3),
            "train_rows": int(len(ds.train_idx)),
            "calibration_rows": int(len(ds.calib_idx)),
            "test_rows": int(len(ds.test_idx)),
            "origination_features": len(ds.origination_features),
            "behavioural_features": len(ds.behavioural_features),
        },
        "primary_kpis": {
            "best_model": LGBM_CHALLENGER,
            "best_gini": by_name[LGBM_CHALLENGER].gini,
            "best_ks": by_name[LGBM_CHALLENGER].ks_statistic,
            "behavioural_scorecard_gini": by_name["WoE Scorecard (behavioural)"].gini,
            "scorecard_psi_train_test": ev.psi_train_test,
            "stage2_share_pct": ev.stage_rows[1].share_pct,
            "stage2_default_lift_vs_stage1": round(ev.stage_rows[1].observed_default_rate_pct / ev.stage_rows[0].observed_default_rate_pct, 2),
            "defaults_flagged_stage2_or_3_pct": round(100 * staged_defaults / n_test_defaults, 2),
            "ecl_12m_only_m": ev.ecl_one_stage_m,
            "ecl_staged_m": ev.ecl_staged_m,
            "ecl_staging_uplift_pct": round(100 * (ev.ecl_staged_m / ev.ecl_one_stage_m - 1), 2),
            "irb_capital_m": ev.irb_capital_m,
            "irb_rwa_m": ev.irb_rwa_m,
        },
        "discrimination": [asdict(r) for r in ev.discrimination_rows],
        "ifrs9_stages": [asdict(r) for r in ev.stage_rows],
        "information_values_top15": ev.information_values.head(15).round(4).to_dict(orient="records"),
        "score_bands": ev.score_bands_df.round(4).to_dict(orient="records"),
        "lgbm_top10_gain": payload.scores.feature_importance.head(10).round(1).to_dict(orient="records"),
        "hyperparameters": asdict(config.model),
        "figures": list(FIGURE_FILES),
    }


def execute_crdpd_pipeline(config: CrdpdPipelineConfig) -> dict:
    """Run all six CRDPD stages and export JSON, PNG, and HTML artifacts."""
    print("[1/6] Loading Home Credit application, bureau, previous-application & installment tables...")
    tables = load_home_credit_tables(config.paths)

    print("[2/6] Building origination ratios, bureau / repayment aggregates & 30-DPD backstop...")
    dataset = build_borrower_dataset(tables, config.model)

    print("[3/6] Fitting WoE scorecards (origination, behavioural) & isotonic LightGBM challenger...")
    scores = build_pd_model_scores(dataset, config.model)

    print("[4/6] Gini / KS / ECE / PSI validation, IFRS 9 SICR staging, lifetime ECL & IRB capital...")
    evaluation = build_crdpd_evaluation_report(dataset, scores, config.model)

    print("[5/6] Rendering 300 DPI static PNGs & interactive Plotly dashboard...")
    payload = CrdpdVisualizationPayload(dataset=dataset, scores=scores, evaluation=evaluation)
    render_crdpd_figures(payload, config.theme, config.paths.images_dir)
    generate_crdpd_dashboard(payload, config.theme, config.paths.dashboard_html_path)

    print("[6/6] Serializing artifacts/results.json...")
    results = _serialize_results(payload, config)
    config.paths.artifacts_dir.mkdir(parents=True, exist_ok=True)
    config.paths.results_json_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


def main() -> None:
    """CLI entrypoint for CRDPD."""
    config = CrdpdPipelineConfig.create_default(Path(__file__).resolve().parent)
    kpis = execute_crdpd_pipeline(config)["primary_kpis"]
    print(
        f"Completed CRDPD | {kpis['best_model']} Gini={kpis['best_gini']:.4f} KS={kpis['best_ks']:.4f} "
        f"| Stage 2 lift x{kpis['stage2_default_lift_vs_stage1']} | ECL uplift +{kpis['ecl_staging_uplift_pct']:.1f}%"
    )


if __name__ == "__main__":
    main()
