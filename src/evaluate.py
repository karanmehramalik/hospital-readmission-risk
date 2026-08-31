"""Scoring, uncertainty estimates and the figures that go in the README."""

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from sklearn.calibration import calibration_curve  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    average_precision_score, brier_score_loss, log_loss,
    precision_recall_curve, roc_auc_score, roc_curve,
)

FIG_DIR = Path(__file__).resolve().parents[1] / "reports" / "figures"


def score(y, p):
    return {
        "roc_auc": roc_auc_score(y, p),
        "pr_auc": average_precision_score(y, p),
        "brier": brier_score_loss(y, p),
        "log_loss": log_loss(y, p),
    }


def _group_index(groups):
    """Map each patient id to the row positions belonging to that patient."""
    order = np.argsort(groups, kind="stable")
    sorted_groups = np.asarray(groups)[order]
    boundaries = np.flatnonzero(np.diff(sorted_groups)) + 1
    return np.split(order, boundaries)


def _resample(blocks, rng):
    picks = rng.integers(0, len(blocks), size=len(blocks))
    return np.concatenate([blocks[i] for i in picks])


def bootstrap_ci(y, p, groups, n_boot=500, seed=7):
    """Patient-level (cluster) bootstrap.

    Encounters from the same patient are correlated, so resampling individual
    rows would give confidence intervals that are too narrow.
    """
    y, p = np.asarray(y), np.asarray(p)
    blocks = _group_index(groups)
    rng = np.random.default_rng(seed)
    draws = {"roc_auc": [], "pr_auc": []}
    for _ in range(n_boot):
        idx = _resample(blocks, rng)
        if y[idx].sum() == 0:
            continue
        draws["roc_auc"].append(roc_auc_score(y[idx], p[idx]))
        draws["pr_auc"].append(average_precision_score(y[idx], p[idx]))
    return {k: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)))
            for k, v in draws.items()}


def paired_bootstrap(y, p_a, p_b, groups, n_boot=500, seed=11):
    """Two-sided test for AUC(a) - AUC(b) using the same resampled patients."""
    y, p_a, p_b = np.asarray(y), np.asarray(p_a), np.asarray(p_b)
    blocks = _group_index(groups)
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_boot):
        idx = _resample(blocks, rng)
        if y[idx].sum() == 0:
            continue
        diffs.append(roc_auc_score(y[idx], p_a[idx]) - roc_auc_score(y[idx], p_b[idx]))
    diffs = np.array(diffs)
    tail = min((diffs <= 0).mean(), (diffs >= 0).mean())
    return {
        "delta_auc": float(roc_auc_score(y, p_a) - roc_auc_score(y, p_b)),
        "ci": (float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))),
        "p_value": float(min(1.0, 2 * tail)),
    }


def capacity_table(y, p, fractions=(0.05, 0.10, 0.20, 0.30)):
    """If the follow-up team can only call back k% of discharges, who do we catch?"""
    y = np.asarray(y)
    order = np.argsort(-np.asarray(p))
    prevalence = y.mean()
    rows = []
    for frac in fractions:
        k = int(round(frac * len(y)))
        flagged = y[order[:k]]
        rows.append({
            "reviewed": f"{frac:.0%}",
            "n_flagged": k,
            "recall": flagged.mean() * k / y.sum(),
            "precision": flagged.mean(),
            "lift": flagged.mean() / prevalence,
        })
    return pd.DataFrame(rows)


def plot_curves(results, y, path=FIG_DIR / "roc_pr.png"):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for name, p in results.items():
        fpr, tpr, _ = roc_curve(y, p)
        axes[0].plot(fpr, tpr, label=f"{name} ({roc_auc_score(y, p):.3f})")
        precision, recall, _ = precision_recall_curve(y, p)
        axes[1].plot(recall, precision, label=f"{name} ({average_precision_score(y, p):.3f})")
    axes[0].plot([0, 1], [0, 1], "k--", lw=0.8)
    axes[0].set(xlabel="false positive rate", ylabel="true positive rate", title="ROC")
    axes[1].axhline(np.mean(y), color="k", ls="--", lw=0.8)
    axes[1].set(xlabel="recall", ylabel="precision", title="precision-recall")
    for ax in axes:
        ax.legend(loc="best", fontsize=8)
        ax.grid(alpha=0.3)
    fig.tight_layout()
    _save(fig, path)


def plot_calibration(results, y, path=FIG_DIR / "calibration.png"):
    fig, ax = plt.subplots(figsize=(5.5, 5))
    for name, p in results.items():
        true, pred = calibration_curve(y, p, n_bins=10, strategy="quantile")
        ax.plot(pred, true, "o-", ms=4, label=f"{name} (Brier {brier_score_loss(y, p):.4f})")
    ax.plot([0, 0.45], [0, 0.45], "k--", lw=0.8)
    ax.set(xlabel="predicted probability", ylabel="observed rate",
           title="calibration on held-out patients")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    _save(fig, path)


def plot_importance(names, values, path=FIG_DIR / "importance.png", top=20):
    order = np.argsort(values)[-top:]
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.barh([names[i] for i in order], values[order], color="#4c72b0")
    ax.set(xlabel="drop in average precision when shuffled",
           title=f"top {top} features (permutation importance)")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    _save(fig, path)


def plot_capacity(table, path=FIG_DIR / "capacity.png"):
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(table["reviewed"], table["recall"], color="#55a868")
    for x, (recall, lift) in enumerate(zip(table["recall"], table["lift"])):
        ax.text(x, recall + 0.01, f"{recall:.0%}\n{lift:.1f}x", ha="center", fontsize=9)
    ax.set(xlabel="share of discharges reviewed",
           ylabel="share of 30-day readmissions caught",
           ylim=(0, max(table["recall"]) * 1.25),
           title="what a capacity-limited follow-up programme would catch")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    _save(fig, path)


def _save(fig, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=140)
    plt.close(fig)
