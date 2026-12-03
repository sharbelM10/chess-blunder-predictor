import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, early_stopping
from sklearn.base import BaseEstimator, clone
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold, GroupShuffleSplit

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.features import (
    BASELINE_FEATURES,
    BOARD_FEATURES,
    MOMENTUM_PSYCH_FEATURES,
    TIME_ELO_FEATURES,
    load_or_build_features,
)

RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw_moves.parquet"
FEATURES_CACHE_PATH = PROJECT_ROOT / "data" / "features.parquet"
MODELS_DIR = PROJECT_ROOT / "models"
MODEL_PATH = MODELS_DIR / "lgbm_blunder_v1.joblib"
METADATA_PATH = MODELS_DIR / "metadata.json"

TEST_SIZE = 0.20
N_FOLDS = 5
RANDOM_STATE = 42

ALL_FEATURES = (
    BASELINE_FEATURES
    + TIME_ELO_FEATURES
    + MOMENTUM_PSYCH_FEATURES
    + BOARD_FEATURES
)

DROPPED_FEATURES = {
    "is_check",
    "pinned_pieces",
    "increment_sec",
    "base_time_sec",
}

SELECTED_FEATURES = [c for c in ALL_FEATURES if c not in DROPPED_FEATURES]

# Locked T4 configuration from Day 3 tuning (avg Early Stopping trees ~540)
FINAL_LGBM_PARAMS: dict[str, Any] = {
    "n_estimators": 540,
    "learning_rate": 0.03,
    "num_leaves": 23,
    "min_child_samples": 200,
    "colsample_bytree": 0.75,
    "subsample": 0.8,
    "subsample_freq": 1,
    "reg_alpha": 1.0,
    "reg_lambda": 5.0,
}

# Data-driven risk tiers derived from Train 5-Fold OOF threshold analysis
RISK_TIERS: dict[str, float] = {
    "low_max": 0.10,
    "elevated_max": 0.25,
    "high_max": 0.40,
}


def split_train_test_by_game(
    df: pd.DataFrame,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split moves into Train and locked Test sets with zero game_id overlap."""
    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    train_idx, test_idx = next(gss.split(df, df["is_blunder"], groups=df["game_id"]))

    train_df = df.iloc[train_idx].reset_index(drop=True)
    test_df = df.iloc[test_idx].reset_index(drop=True)

    overlap = set(train_df["game_id"]).intersection(set(test_df["game_id"]))
    assert len(overlap) == 0, f"Data leakage detected: {len(overlap)} shared games!"

    return train_df, test_df


def get_cv_folds(
    train_df: pd.DataFrame,
    n_splits: int = N_FOLDS,
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Yield (train_idx, val_idx) using GroupKFold grouped by game_id."""
    gkf = GroupKFold(n_splits=n_splits)
    return gkf.split(train_df, train_df["is_blunder"], groups=train_df["game_id"])


def _compute_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> dict[str, float]:
    """Compute all 4 evaluation metrics for a single prediction vector."""
    return {
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "log_loss": float(log_loss(y_true, y_prob)),
        "brier": float(brier_score_loss(y_true, y_prob)),
    }


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Compute weighted Expected Calibration Error (ECE) over equal-width bins."""
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    n = len(y_true)
    ece = 0.0

    for i in range(n_bins):
        low, high = bin_edges[i], bin_edges[i + 1]
        if i == n_bins - 1:
            mask = (y_prob >= low) & (y_prob <= high)
        else:
            mask = (y_prob >= low) & (y_prob < high)
        count = int(np.sum(mask))
        if count == 0:
            continue
        ece += (count / n) * abs(float(np.mean(y_prob[mask])) - float(np.mean(y_true[mask])))

    return float(ece)


def evaluate_cv(
    estimator: BaseEstimator,
    train_df: pd.DataFrame,
    feature_cols: list[str],
    n_splits: int = N_FOLDS,
) -> dict[str, tuple[float, float]]:
    """Run GroupKFold CV and return {metric: (mean, std)} on validation folds."""
    X = train_df[feature_cols]
    y = train_df["is_blunder"].to_numpy()

    fold_metrics: dict[str, list[float]] = {
        "pr_auc": [],
        "roc_auc": [],
        "log_loss": [],
        "brier": [],
    }

    for tr_idx, val_idx in get_cv_folds(train_df, n_splits=n_splits):
        model = clone(estimator)
        model.fit(X.iloc[tr_idx], y[tr_idx])

        y_prob = model.predict_proba(X.iloc[val_idx])[:, 1]
        scores = _compute_metrics(y[val_idx], y_prob)
        for k, v in scores.items():
            fold_metrics[k].append(v)

    return {
        metric: (float(np.mean(vals)), float(np.std(vals)))
        for metric, vals in fold_metrics.items()
    }


def evaluate_lgbm_cv(
    params: dict[str, Any],
    train_df: pd.DataFrame,
    feature_cols: list[str],
    use_early_stopping: bool = True,
    stopping_rounds: int = 50,
    n_splits: int = N_FOLDS,
) -> dict[str, Any]:
    """Run GroupKFold CV for LightGBM with optional Early Stopping on binary_logloss."""
    X = train_df[feature_cols]
    y = train_df["is_blunder"].to_numpy()

    tr_metrics: dict[str, list[float]] = {k: [] for k in ("pr_auc", "roc_auc", "log_loss", "brier")}
    val_metrics: dict[str, list[float]] = {k: [] for k in ("pr_auc", "roc_auc", "log_loss", "brier")}
    best_iters: list[int] = []

    for tr_idx, val_idx in get_cv_folds(train_df, n_splits=n_splits):
        model = LGBMClassifier(
            random_state=RANDOM_STATE,
            n_jobs=-1,
            verbose=-1,
            **params,
        )

        X_tr, y_tr = X.iloc[tr_idx], y[tr_idx]
        X_val, y_val = X.iloc[val_idx], y[val_idx]

        if use_early_stopping:
            model.fit(
                X_tr,
                y_tr,
                eval_X=X_val,
                eval_y=y_val,
                eval_metric="binary_logloss",
                callbacks=[early_stopping(stopping_rounds=stopping_rounds, verbose=False)],
            )
            best_iters.append(int(model.best_iteration_))
        else:
            model.fit(X_tr, y_tr)
            best_iters.append(int(params.get("n_estimators", 100)))

        tr_prob = model.predict_proba(X_tr)[:, 1]
        val_prob = model.predict_proba(X_val)[:, 1]

        for k, v in _compute_metrics(y_tr, tr_prob).items():
            tr_metrics[k].append(v)
        for k, v in _compute_metrics(y_val, val_prob).items():
            val_metrics[k].append(v)

    return {
        "train": {k: (float(np.mean(v)), float(np.std(v))) for k, v in tr_metrics.items()},
        "val": {k: (float(np.mean(v)), float(np.std(v))) for k, v in val_metrics.items()},
        "avg_trees": float(np.mean(best_iters)),
    }


def _print_calibration_buckets(y_true: np.ndarray, y_prob: np.ndarray, title: str) -> None:
    """Print reliability breakdown across 8 risk buckets."""
    print(f"\n=== {title} ===")
    buckets = [
        (0.00, 0.05, " 0% -  5%"),
        (0.05, 0.10, " 5% - 10%"),
        (0.10, 0.15, "10% - 15%"),
        (0.15, 0.20, "15% - 20%"),
        (0.20, 0.30, "20% - 30%"),
        (0.30, 0.40, "30% - 40%"),
        (0.40, 0.50, "40% - 50%"),
        (0.50, 1.01, "50% -100%"),
    ]
    header = (
        f"{'Risk Bucket':<12} | {'Moves':>8} | {'Share':>6} | "
        f"{'Pred Mean':>9} | {'Actual':>8} | {'Gap (P-A)':>9}"
    )
    print(header)
    print("-" * len(header))
    for low, high, label in buckets:
        mask = (y_prob >= low) & (y_prob < high)
        cnt = int(np.sum(mask))
        if cnt == 0:
            continue
        pred_mean = float(np.mean(y_prob[mask]))
        actual = float(np.mean(y_true[mask]))
        gap = pred_mean - actual
        print(
            f"{label:<12} | {cnt:>8,} | {100.0 * cnt / len(y_true):>5.1f}% | "
            f"{100.0 * pred_mean:>8.2f}% | {100.0 * actual:>7.2f}% | {100.0 * gap:>+8.2f}%"
        )


def _print_slice_error_analysis(
    eval_df: pd.DataFrame,
    slice_col: str,
    ordered_labels: list[str],
    title: str,
) -> None:
    """Print performance and calibration metrics across domain-specific slices."""
    print(f"\n=== Error Analysis: {title} (Locked Test) ===")
    header = (
        f"{'Slice':<22} | {'Moves':>7} | {'Blunder%':>8} | {'Pred%':>7} | "
        f"{'PR-AUC':>7} | {'Lift':>5} | {'ROC-AUC':>7} | {'LogLoss':>7} | {'ECE':>7}"
    )
    print(header)
    print("-" * len(header))

    for label in ordered_labels:
        sub = eval_df[eval_df[slice_col] == label]
        n = len(sub)
        if n < 50:
            continue
        y_sub = sub["is_blunder"].to_numpy()
        p_sub = sub["pred_prob"].to_numpy()
        if len(np.unique(y_sub)) < 2:
            continue

        m = _compute_metrics(y_sub, p_sub)
        ece = compute_ece(y_sub, p_sub, n_bins=10)
        rate = float(np.mean(y_sub))
        pred_mean = float(np.mean(p_sub))
        lift = m["pr_auc"] / rate if rate > 0 else 0.0

        print(
            f"{label:<22} | {n:>7,} | {100.0 * rate:>7.2f}% | {100.0 * pred_mean:>6.2f}% | "
            f"{m['pr_auc']:>7.4f} | {lift:>4.2f}x | {m['roc_auc']:>7.4f} | "
            f"{m['log_loss']:>7.4f} | {ece:>7.4f}"
        )


def train_save_and_evaluate_final(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> None:
    """Fit final T4 model on 100% of Train, serialize artifacts, and run single-pass Test eval."""
    X_train = train_df[SELECTED_FEATURES]
    y_train = train_df["is_blunder"].to_numpy()
    X_test = test_df[SELECTED_FEATURES]
    y_test = test_df["is_blunder"].to_numpy()

    # 1. Fit final locked model on 100% of Train (4,000 games)
    print(
        f"Training final LightGBM T4 on 100% of Train "
        f"({len(train_df):,} moves, {len(SELECTED_FEATURES)} features, "
        f"{FINAL_LGBM_PARAMS['n_estimators']} trees)..."
    )
    final_model = LGBMClassifier(
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbose=-1,
        **FINAL_LGBM_PARAMS,
    )
    final_model.fit(X_train, y_train)

    # Fit Dummy on Train only for apples-to-apples Test comparison
    dummy = DummyClassifier(strategy="prior")
    dummy.fit(X_train, y_train)

    # 2. Single-pass evaluation on the locked Test set (1,000 unseen games)
    dummy_test_probs = dummy.predict_proba(X_test)[:, 1]
    test_probs = final_model.predict_proba(X_test)[:, 1]

    dummy_metrics = _compute_metrics(y_test, dummy_test_probs)
    dummy_ece = compute_ece(y_test, dummy_test_probs, n_bins=10)

    test_metrics = _compute_metrics(y_test, test_probs)
    test_ece = compute_ece(y_test, test_probs, n_bins=10)
    test_prior = float(np.mean(y_test))
    test_bss = 1.0 - (test_metrics["brier"] / dummy_metrics["brier"])

    # Save model artifact and metadata
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_model, MODEL_PATH)

    metadata = {
        "model_version": "lgbm_blunder_v1",
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "features": SELECTED_FEATURES,
        "dropped_features": sorted(DROPPED_FEATURES),
        "lgbm_params": FINAL_LGBM_PARAMS,
        "calibration_method": "none (raw LightGBM well-calibrated, Train OOF ECE=0.00071)",
        "risk_tiers": RISK_TIERS,
        "train_summary": {
            "games": int(train_df["game_id"].nunique()),
            "moves": int(len(train_df)),
            "blunder_rate": float(np.mean(y_train)),
        },
        "test_summary": {
            "games": int(test_df["game_id"].nunique()),
            "moves": int(len(test_df)),
            "blunder_rate": test_prior,
            "metrics": {**test_metrics, "ece_10b": test_ece, "brier_skill_score": test_bss},
            "dummy_metrics": {**dummy_metrics, "ece_10b": dummy_ece},
        },
    }
    with METADATA_PATH.open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print(f"Saved model artifact -> {MODEL_PATH} ({MODEL_PATH.stat().st_size / 1e6:.2f} MB)")
    print(f"Saved model metadata -> {METADATA_PATH}")

    # 3. Print locked Test evaluation vs. Train OOF reference
    oof_lift_str = f"{0.2670 / 0.0653:.2f}x"
    test_lift_str = f"{test_metrics['pr_auc'] / test_prior:.2f}x"

    print("\n=== Final Single-Pass Evaluation on Locked Test (1,000 Unseen Games) ===")
    header = (
        f"{'Split / Model':<28} | {'PR-AUC':<8} | {'Lift':<6} | {'ROC-AUC':<8} | "
        f"{'Log-Loss':<9} | {'Brier':<8} | {'ECE (10b)':<9}"
    )
    print(header)
    print("-" * len(header))
    print(
        f"{'Dummy (Test, Train prior)':<28} | {dummy_metrics['pr_auc']:<8.4f} | "
        f"{'1.00x':<6} | {dummy_metrics['roc_auc']:<8.4f} | "
        f"{dummy_metrics['log_loss']:<9.4f} | {dummy_metrics['brier']:<8.4f} | {dummy_ece:<9.5f}"
    )
    print(
        f"{'LGBM T4 (Train 5-Fold OOF)':<28} | {0.2670:<8.4f} | "
        f"{oof_lift_str:<6} | {0.8341:<8.4f} | "
        f"{0.1921:<9.4f} | {0.0535:<8.4f} | {0.00071:<9.5f}"
    )
    print(
        f"{'LGBM T4 (LOCKED TEST)':<28} | {test_metrics['pr_auc']:<8.4f} | "
        f"{test_lift_str:<6} | {test_metrics['roc_auc']:<8.4f} | "
        f"{test_metrics['log_loss']:<9.4f} | {test_metrics['brier']:<8.4f} | {test_ece:<9.5f}"
    )
    print(
        f"\nTest Blunder Rate: {100.0 * test_prior:.2f}% | "
        f"Test Mean Predicted Risk: {100.0 * float(np.mean(test_probs)):.2f}% | "
        f"Brier Skill Score: {100.0 * test_bss:.2f}%"
    )

    # 4. Out-of-sample calibration buckets on Test
    _print_calibration_buckets(
        y_test,
        test_probs,
        title="Reliability Breakdown by Risk Bucket (Locked Test)",
    )

    # 5. Error Analysis across Chess Domains
    eval_df = test_df.copy()
    eval_df["pred_prob"] = test_probs

    # Slice A: Player ELO brackets
    elo_bins = [0, 1200, 1500, 1800, 2100, 4000]
    elo_labels = ["< 1200", "1200 - 1499", "1500 - 1799", "1800 - 2099", "2100+"]
    eval_df["elo_bucket"] = pd.cut(
        eval_df["player_elo"], bins=elo_bins, labels=elo_labels, right=False
    )
    _print_slice_error_analysis(eval_df, "elo_bucket", elo_labels, "By Player ELO")

    # Slice B: Lichess Time Control (estimated duration = base + 40 * increment)
    est_dur = eval_df["base_time_sec"] + 40 * eval_df["increment_sec"]
    tc_conditions = [
        est_dur < 180,
        (est_dur >= 180) & (est_dur < 480),
        (est_dur >= 480) & (est_dur < 1500),
        est_dur >= 1500,
    ]
    tc_labels = ["Bullet (<3m)", "Blitz (3-8m)", "Rapid (8-25m)", "Classical (25m+)"]
    eval_df["time_control"] = np.select(tc_conditions, tc_labels, default="Other")
    _print_slice_error_analysis(eval_df, "time_control", tc_labels, "By Time Control")

    # Slice C: Game Phase (Opening / Middlegame / Endgame)
    phase_conditions = [
        eval_df["ply"] <= 16,
        (eval_df["ply"] > 16) & (eval_df["piece_count"] > 12),
        eval_df["piece_count"] <= 12,
    ]
    phase_labels = [
        "Opening (ply<=16)",
        "Middlegame (>12 pcs)",
        "Endgame (<=12 pcs)",
    ]
    eval_df["game_phase"] = np.select(phase_conditions, phase_labels, default="Other")
    _print_slice_error_analysis(eval_df, "game_phase", phase_labels, "By Game Phase")


def main() -> None:
    df = load_or_build_features(RAW_DATA_PATH, FEATURES_CACHE_PATH)
    train_df, test_df = split_train_test_by_game(df)

    print(
        f"Loaded {len(train_df):,} Train moves ({train_df['game_id'].nunique():,} games) | "
        f"Test locked: {len(test_df):,} moves ({test_df['game_id'].nunique():,} games)"
    )

    train_save_and_evaluate_final(train_df, test_df)


if __name__ == "__main__":
    main()