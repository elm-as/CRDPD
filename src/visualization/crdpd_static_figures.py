"""300 DPI static Matplotlib figures for CRDPD discrimination, scorecard bands, and IFRS 9 staging."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_curve

from src.core.crdpd_config import PlotThemeConfig
from src.core.crdpd_contracts import CrdpdVisualizationPayload

FIGURE_FILES: tuple[str, ...] = (
    "crdpd_roc_calibration.png",
    "crdpd_scorecard_bands_iv.png",
    "crdpd_ifrs9_staging_ecl.png",
)


def _style_axis(ax: plt.Axes, theme: PlotThemeConfig) -> None:
    """Apply clean credit-risk report styling."""
    ax.set_facecolor(theme.surface_bg)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.45, color="#CBD5E1")


def _plot_roc_and_calibration(payload: CrdpdVisualizationPayload, theme: PlotThemeConfig, out_path: Path) -> None:
    """ROC curves with Gini and decile reliability diagram on the 61,503-loan test set."""
    scores = payload.scores
    colors = (theme.slate, theme.teal, theme.navy)
    gini = {r.model_name: r.gini for r in payload.evaluation.discrimination_rows}
    calib = payload.evaluation.calibration_df
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), facecolor=theme.page_bg)
    for (name, pd_values), color in zip(scores.pd_by_model.items(), colors):
        fpr, tpr, _ = roc_curve(scores.test_target, pd_values)
        axes[0].plot(fpr, tpr, color=color, linewidth=2.0, label=f"{name} (Gini {gini[name]:.3f})")
        sub = calib[calib["model_name"] == name]
        axes[1].plot(100 * sub["predicted"], 100 * sub["observed"], marker="o", color=color, linewidth=1.8, label=name)
    axes[0].plot([0, 1], [0, 1], color="#CBD5E1", linestyle=":")
    axes[0].set_xlabel("False positive rate")
    axes[0].set_ylabel("True positive rate")
    axes[0].set_title("Held-Out ROC (61,503 applicants)", fontweight="bold", color=theme.navy)
    upper = 100 * float(calib[["predicted", "observed"]].max().max()) * 1.05
    axes[1].plot([0, upper], [0, upper], color="#CBD5E1", linestyle=":")
    axes[1].set_xlabel("Mean predicted PD per decile (%)")
    axes[1].set_ylabel("Observed default rate (%)")
    axes[1].set_title("Decile Calibration (reliability diagram)", fontweight="bold", color=theme.navy)
    for ax in axes:
        ax.legend(frameon=False, fontsize=8, loc="lower right" if ax is axes[0] else "upper left")
        _style_axis(ax, theme)
    fig.tight_layout()
    fig.savefig(out_path, dpi=theme.dpi, bbox_inches="tight")
    plt.close(fig)


def _plot_bands_and_iv(payload: CrdpdVisualizationPayload, theme: PlotThemeConfig, out_path: Path) -> None:
    """Default rate per scorecard points band and the 15 strongest Information Values."""
    bands = payload.evaluation.score_bands_df
    iv = payload.evaluation.information_values.head(15).iloc[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.4), facecolor=theme.page_bg)
    x_pos = np.arange(len(bands))
    rates = 100 * bands["default_rate"].to_numpy()
    axes[0].bar(x_pos, rates, color=theme.crimson, width=0.6)
    for idx, rate in enumerate(rates):
        axes[0].text(idx, rate + 0.4, f"{rate:.1f}%", ha="center", fontsize=8, color=theme.navy)
    axes[0].set_xticks(x_pos)
    axes[0].set_xticklabels(list(bands["band"]), fontsize=7.5)
    axes[0].set_xlabel("Behavioural scorecard points band (600 pts = 50:1 good:bad, PDO 20)")
    axes[0].set_ylabel("Observed default rate (%)")
    axes[0].set_title("Scorecard Rank-Ordering by Points Decile", fontweight="bold", color=theme.navy)
    colors = [theme.teal if v >= 0.1 else theme.slate for v in iv["information_value"]]
    axes[1].barh(iv["feature"], iv["information_value"], color=colors)
    axes[1].axvline(0.1, color=theme.amber, linestyle="--", linewidth=1.0, label="IV 0.10 (medium predictive power)")
    axes[1].set_xlabel("Information Value (training set)")
    axes[1].set_title("Top 15 Characteristics by Information Value", fontweight="bold", color=theme.navy)
    axes[1].legend(frameon=False, fontsize=8)
    for ax in axes:
        _style_axis(ax, theme)
    fig.tight_layout()
    fig.savefig(out_path, dpi=theme.dpi, bbox_inches="tight")
    plt.close(fig)


def _plot_ifrs9_staging(payload: CrdpdVisualizationPayload, theme: PlotThemeConfig, out_path: Path) -> None:
    """Observed default rate, ECL coverage per stage, and 12-month vs staged portfolio ECL."""
    ev = payload.evaluation
    stages = [r.stage for r in ev.stage_rows]
    x_pos = np.arange(len(stages))
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.8), facecolor=theme.page_bg)
    axes[0].bar(x_pos, [r.share_pct for r in ev.stage_rows], color=[theme.teal, theme.amber, theme.crimson], width=0.55)
    axes[0].set_yscale("log")
    axes[0].set_title("Portfolio Share per Stage (%, log)", fontweight="bold", color=theme.navy)
    axes[1].bar(x_pos - 0.18, [r.observed_default_rate_pct for r in ev.stage_rows], width=0.36, color=theme.navy, label="Observed default rate")
    axes[1].bar(x_pos + 0.18, [r.coverage_pct for r in ev.stage_rows], width=0.36, color=theme.amber, label="ECL coverage")
    axes[1].set_title("Observed Default Rate vs ECL Coverage (%)", fontweight="bold", color=theme.navy)
    axes[1].legend(frameon=False, fontsize=8)
    for ax in axes[:2]:
        ax.set_xticks(x_pos)
        ax.set_xticklabels(stages)
    values = [ev.ecl_one_stage_m, ev.ecl_staged_m]
    axes[2].bar([0, 1], values, color=[theme.slate, theme.crimson], width=0.5)
    for idx, val in enumerate(values):
        axes[2].text(idx, val * 1.01, f"{val:,.0f}M", ha="center", fontweight="bold", color=theme.navy)
    axes[2].set_xticks([0, 1])
    axes[2].set_xticklabels(["All loans 12-month ECL", "IFRS 9 staged ECL"])
    axes[2].set_title("Portfolio ECL (local currency, millions)", fontweight="bold", color=theme.navy)
    for ax in axes:
        _style_axis(ax, theme)
    fig.tight_layout()
    fig.savefig(out_path, dpi=theme.dpi, bbox_inches="tight")
    plt.close(fig)


def render_crdpd_figures(payload: CrdpdVisualizationPayload, theme: PlotThemeConfig, images_dir: Path) -> tuple[Path, ...]:
    """Render all three static CRDPD figures and return their paths."""
    images_dir.mkdir(parents=True, exist_ok=True)
    plotters = (_plot_roc_and_calibration, _plot_bands_and_iv, _plot_ifrs9_staging)
    paths = tuple(images_dir / name for name in FIGURE_FILES)
    for plotter, path in zip(plotters, paths):
        plotter(payload, theme, path)
    return paths
