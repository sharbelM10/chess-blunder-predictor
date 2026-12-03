import json
import sys
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")  # Non-interactive backend for clean file saving
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.metrics import average_precision_score, precision_recall_curve

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.features import load_or_build_features
from src.train import (
    FEATURES_CACHE_PATH,
    METADATA_PATH,
    MODEL_PATH,
    RAW_DATA_PATH,
    compute_ece,
    split_train_test_by_game,
)

FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"
SHAP_SAMPLE_SIZE = 5000
RANDOM_STATE = 42


def plot_calibration_curve(y_true: np.ndarray, y_prob: np.ndarray, save_path: Path) -> None:
    """Plot and save Reliability Curve (Predicted vs. Actual Blunder Rate) on locked Test."""
    bucket_edges = [0.00, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 1.01]
    pred_means, actual_rates = [], []

    for low, high in zip(bucket_edges[:-1], bucket_edges[1:]):
        mask = (y_prob >= low) & (y_prob < high)
        if np.sum(mask) > 0:
            pred_means.append(float(np.mean(y_prob[mask])) * 100.0)
            actual_rates.append(float(np.mean(y_true[mask])) * 100.0)

    ece = compute_ece(y_true, y_prob, n_bins=10)

    fig, ax = plt.subplots(figsize=(7, 5.5), dpi=150)
    ax.plot([0, 60], [0, 60], linestyle="--", color="#888888", label="Perfect Calibration (y = x)")
    ax.plot(
        pred_means,
        actual_rates,
        marker="o",
        linewidth=2.2,
        markersize=7,
        color="#1f77b4",
        label=f"LightGBM T4 (Test ECE = {ece:.5f})",
    )
    ax.set_xlim(0, 60)
    ax.set_ylim(0, 60)
    ax.set_xlabel("Mean Predicted Blunder Probability (%)", fontsize=11)
    ax.set_ylabel("Observed Blunder Rate (%)", fontsize=11)
    ax.set_title("Probability Calibration on Locked Test Set (1,000 Unseen Games)", fontsize=12)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left", frameon=True)
    fig.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)


def plot_pr_curve(y_true: np.ndarray, y_prob: np.ndarray, save_path: Path) -> None:
    """Plot and save Precision-Recall Curve on locked Test vs. Dummy prior."""
    precision, recall, _ = precision_recall_curve(y_true, y_prob)
    pr_auc = average_precision_score(y_true, y_prob)
    prior = float(np.mean(y_true))

    fig, ax = plt.subplots(figsize=(7, 5.5), dpi=150)
    ax.plot(
        recall,
        precision,
        linewidth=2.2,
        color="#2ca02c",
        label=f"LightGBM T4 (PR-AUC = {pr_auc:.4f}, {pr_auc / prior:.2f}x Lift)",
    )
    ax.axhline(
        y=prior,
        linestyle="--",
        color="#d62728",
        label=f"Dummy Baseline (Prior = {prior:.4f})",
    )
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 0.70)
    ax.set_xlabel("Recall (Share of Actual Blunders Caught)", fontsize=11)
    ax.set_ylabel("Precision (Share of Alerts That Are Blunders)", fontsize=11)
    ax.set_title("Precision-Recall Curve on Locked Test Set", fontsize=12)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right", frameon=True)
    fig.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)


def plot_shap_summary(
    model,
    X_sample: pd.DataFrame,
    save_path: Path,
) -> pd.DataFrame:
    """Compute TreeExplainer SHAP values, save beeswarm summary plot, and return mean |SHAP|."""
    explainer = shap.TreeExplainer(model)
    raw_shap = explainer.shap_values(X_sample)

    # Handle both newer SHAP (2D array) and older SHAP (list of [class0, class1])
    if isinstance(raw_shap, list):
        shap_values = raw_shap[1]
    else:
        shap_values = raw_shap

    plt.figure(figsize=(9, 7), dpi=150)
    shap.summary_plot(
        shap_values,
        X_sample,
        max_display=15,
        show=False,
    )
    plt.title("SHAP Summary (Top 15 Features — Log-Odds Impact on Blunder Risk)", fontsize=11)
    plt.tight_layout()
    plt.savefig(save_path, bbox_inches="tight")
    plt.close()

    mean_abs = np.abs(shap_values).mean(axis=0)
    return (
        pd.DataFrame({"feature": X_sample.columns, "mean_abs_shap": mean_abs})
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    model = joblib.load(MODEL_PATH)
    with METADATA_PATH.open("r", encoding="utf-8") as f:
        metadata = json.load(f)
    features: list[str] = metadata["features"]

    df = load_or_build_features(RAW_DATA_PATH, FEATURES_CACHE_PATH)
    _, test_df = split_train_test_by_game(df)

    X_test = test_df[features]
    y_test = test_df["is_blunder"].to_numpy()
    test_probs = model.predict_proba(X_test)[:, 1]

    cal_path = FIGURES_DIR / "calibration_curve.png"
    pr_path = FIGURES_DIR / "pr_curve.png"
    shap_path = FIGURES_DIR / "shap_summary.png"

    print("Generating Calibration Curve...")
    plot_calibration_curve(y_test, test_probs, cal_path)

    print("Generating Precision-Recall Curve...")
    plot_pr_curve(y_test, test_probs, pr_path)

    sample_n = min(SHAP_SAMPLE_SIZE, len(X_test))
    X_sample = X_test.sample(n=sample_n, random_state=RANDOM_STATE)
    print(f"Computing SHAP values on {sample_n:,} random Test moves...")
    shap_df = plot_shap_summary(model, X_sample, shap_path)

    print("\n=== Top 12 Features by Mean |SHAP| (Log-Odds Impact) ===")
    for _, row in shap_df.head(12).iterrows():
        print(f"  {row['feature']:<26} | {row['mean_abs_shap']:.4f}")

    print(f"\nSaved 3 figures to: {FIGURES_DIR}")


if __name__ == "__main__":
    main()