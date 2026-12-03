import json
import sys
import time
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    median_absolute_error,
    r2_score,
)
from sklearn.model_selection import GroupKFold

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.build_elo_dataset import ELO_TEST_V3_PATH, ELO_TRAIN_V3_PATH
from src.elo_features import get_elo_feature_columns

MODEL_DIR = PROJECT_ROOT / "models"
ELO_V2_METADATA_PATH = MODEL_DIR / "elo_metadata_v2.json"
ELO_MODEL_PATH = MODEL_DIR / "lgbm_elo_v3.joblib"
ELO_METADATA_PATH = MODEL_DIR / "elo_metadata_v3.json"

RANDOM_STATE = 42
N_CV_FOLDS = 5


def _assign_tc_pool(base_time_sec: np.ndarray) -> np.ndarray:
    """Group games into 4 time-control pools for 2D (ELO x TimeControl) balancing."""
    pools = np.full(len(base_time_sec), "Rapid (10m+)", dtype=object)
    pools[base_time_sec < 180.0] = "Bullet (<3m)"
    pools[(base_time_sec >= 180.0) & (base_time_sec < 300.0)] = "Fast Blitz (3m)"
    pools[(base_time_sec >= 300.0) & (base_time_sec < 600.0)] = "Slow Blitz (5m)"
    return pools


def compute_2d_balanced_weights(train_df: pd.DataFrame) -> tuple[np.ndarray, pd.DataFrame]:
    """
    Compute 2D balanced sample weights across (6 ELO buckets x 4 Time-Control pools)
    so that P(ELO | TC) is identical across Bullet, Fast Blitz, Slow Blitz, and Rapid:
      - Macro ELO shares inside EVERY time control: 20% each (<1200 split 10% <950 + 10% 950-1199)
      - Eliminates Lichess lobby prior shortcuts while keeping TC available for valid
        interactions (e.g., ACPL=60 in Bullet is stronger than ACPL=60 in Rapid).
    """
    game_avg = train_df.groupby("game_id")["player_elo"].transform("mean").to_numpy(dtype=np.float64)
    base_sec = train_df["g_base_time_sec"].to_numpy(dtype=np.float64)
    tc_pools = _assign_tc_pool(base_sec)

    elo_buckets = [
        ("<950", game_avg < 950.0, 0.10),
        ("950-1199", (game_avg >= 950.0) & (game_avg < 1200.0), 0.10),
        ("1200-1499", (game_avg >= 1200.0) & (game_avg < 1500.0), 0.20),
        ("1500-1799", (game_avg >= 1500.0) & (game_avg < 1800.0), 0.20),
        ("1800-2099", (game_avg >= 1800.0) & (game_avg < 2100.0), 0.20),
        ("2100+", game_avg >= 2100.0, 0.20),
    ]

    tc_names = ["Bullet (<3m)", "Fast Blitz (3m)", "Slow Blitz (5m)", "Rapid (10m+)"]
    n_total = float(len(train_df))
    weights = np.ones(len(train_df), dtype=np.float64)

    for tc in tc_names:
        tc_mask = tc_pools == tc
        tc_count = int(np.sum(tc_mask))
        if tc_count == 0:
            continue
        tc_share = tc_count / n_total

        for _, elo_mask, elo_share in elo_buckets:
            cell_mask = tc_mask & elo_mask
            cell_count = int(np.sum(cell_mask))
            if cell_count > 0:
                target_mass = n_total * tc_share * elo_share
                weights[cell_mask] = target_mass / float(cell_count)

    weights = np.clip(weights, 0.15, 6.0)
    weights = weights / float(np.mean(weights))

    y_elo = train_df["player_elo"].to_numpy(dtype=np.float64)
    diag_rows = []
    for tc in tc_names:
        m = tc_pools == tc
        if not np.any(m):
            continue
        diag_rows.append(
            {
                "tc_pool": tc,
                "n_rows": int(np.sum(m)),
                "raw_mean_elo": float(np.mean(y_elo[m])),
                "weighted_mean_elo": float(np.average(y_elo[m], weights=weights[m])),
            }
        )
    return weights, pd.DataFrame(diag_rows)


def compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute core ELO regression metrics including interpretable accuracy bands."""
    abs_err = np.abs(y_true - y_pred)
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "medae": float(median_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
        "within_150": float(np.mean(abs_err <= 150.0)),
        "within_200": float(np.mean(abs_err <= 200.0)),
        "within_300": float(np.mean(abs_err <= 300.0)),
    }


def evaluate_lgbm_cv(
    params: dict[str, Any],
    X: pd.DataFrame,
    y: np.ndarray,
    groups: np.ndarray,
    sample_weight: np.ndarray,
) -> tuple[dict[str, float], int, np.ndarray]:
    """Run GroupKFold CV with 2D balanced sample weights and per-fold early stopping."""
    gkf = GroupKFold(n_splits=N_CV_FOLDS)
    oof = np.empty(len(y), dtype=np.float64)
    best_iters: list[int] = []

    for tr_idx, val_idx in gkf.split(X, y, groups):
        model = lgb.LGBMRegressor(**params)
        model.fit(
            X.iloc[tr_idx],
            y[tr_idx],
            sample_weight=sample_weight[tr_idx],
            eval_X=X.iloc[val_idx],
            eval_y=y[val_idx],
            eval_sample_weight=[sample_weight[val_idx]],
            eval_metric="l1",
            callbacks=[lgb.early_stopping(60, verbose=False)],
        )
        oof[val_idx] = model.predict(X.iloc[val_idx])
        best_iters.append(int(model.best_iteration_ or params.get("n_estimators", 500)))

    metrics = compute_regression_metrics(y, oof)
    mean_best_iter = int(round(float(np.mean(best_iters))))
    return metrics, mean_best_iter, oof


def print_metric_row(label: str, m: dict[str, float], extra: str = "") -> None:
    suffix = f" | {extra}" if extra else ""
    print(
        f"  {label:<44} MAE={m['mae']:6.1f} | RMSE={m['rmse']:6.1f} | "
        f"MedAE={m['medae']:5.1f} | R²={m['r2']:+.3f} | ±200={m['within_200']*100:4.1f}%{suffix}"
    )


def summarize_buckets(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    bins: list[int] | None = None,
    labels: list[str] | None = None,
) -> dict[str, dict[str, float]]:
    """Compute per-ELO-bucket MAE, Bias, and ±200 accuracy."""
    if bins is None:
        bins = [0, 1200, 1500, 1800, 2100, 4000]
    if labels is None:
        labels = ["<1200", "1200-1499", "1500-1799", "1800-2099", "2100+"]
    bucket_series = pd.cut(y_true, bins=bins, labels=labels, right=False)

    out: dict[str, dict[str, float]] = {}
    for bucket in labels:
        mask = bucket_series == bucket
        if not np.any(mask):
            continue
        yt = y_true[mask]
        yp = y_pred[mask]
        out[bucket] = {
            "n": int(np.sum(mask)),
            "mae": float(mean_absolute_error(yt, yp)),
            "bias": float(np.mean(yp - yt)),
            "within_200": float(np.mean(np.abs(yp - yt) <= 200.0)),
        }
    return out


def summarize_by_tc_pool(
    base_time_sec: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, dict[str, float]]:
    """Compute MAE and Bias per time-control pool."""
    pools = _assign_tc_pool(base_time_sec)
    out: dict[str, dict[str, float]] = {}
    for name in ("Bullet (<3m)", "Fast Blitz (3m)", "Slow Blitz (5m)", "Rapid (10m+)"):
        m = pools == name
        if not np.any(m):
            continue
        yt, yp = y_true[m], y_pred[m]
        out[name] = {
            "n": int(np.sum(m)),
            "actual_mean": float(np.mean(yt)),
            "mae": float(mean_absolute_error(yt, yp)),
            "bias": float(np.mean(yp - yt)),
        }
    return out


def main() -> None:
    t_start = time.perf_counter()
    if not ELO_TRAIN_V3_PATH.exists() or not ELO_TEST_V3_PATH.exists():
        raise FileNotFoundError(
            "Missing v3 ELO parquet files. Run src/build_elo_dataset.py first."
        )

    train_df = pd.read_parquet(ELO_TRAIN_V3_PATH)
    test_df = pd.read_parquet(ELO_TEST_V3_PATH)

    all_features = get_elo_feature_columns(train_df)
    assert set(all_features) == set(get_elo_feature_columns(test_df)), (
        "Feature mismatch between train_v3 and test_v3!"
    )
    overlap = set(train_df["game_id"]).intersection(set(test_df["game_id"]))
    assert len(overlap) == 0, f"Leakage detected: {len(overlap)} games in both splits!"

    X_train = train_df[all_features]
    y_train = train_df["player_elo"].to_numpy(dtype=np.float64)
    g_train = train_df["game_id"].to_numpy()
    w_train, tc_diag = compute_2d_balanced_weights(train_df)

    X_test = test_df[all_features]
    y_test = test_df["player_elo"].to_numpy(dtype=np.float64)
    test_base_sec = test_df["g_base_time_sec"].to_numpy(dtype=np.float64)

    print(
        f"Dataset v3 (2D ELO x TC Balanced, Full 115 Features): "
        f"Train={len(train_df):,} rows | Locked Test={len(test_df):,} rows"
    )
    print("\n=== 1. Time-Control Prior Alignment (Before vs. After 2D Reweighting) ===")
    for _, r in tc_diag.iterrows():
        print(
            f"  {r['tc_pool']:<18} (n={int(r['n_rows']):5,}) | "
            f"Raw Mean ELO={r['raw_mean_elo']:6.1f} -> 2D-Weighted Mean ELO={r['weighted_mean_elo']:6.1f}"
        )

    # === 2. 5-FOLD GROUP CV WITH 2D BALANCED WEIGHTS ===
    print("\n=== 2. 5-Fold GroupKFold CV (Huber alpha=200, 2D Balanced, 115 Features) ===")
    base_params: dict[str, Any] = {
        "objective": "huber",
        "alpha": 200.0,
        "n_estimators": 3200,
        "learning_rate": 0.02,
        "num_leaves": 63,
        "min_child_samples": 90,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.55,
        "reg_lambda": 30.0,
        "reg_alpha": 2.0,
        "random_state": RANDOM_STATE,
        "n_jobs": -1,
        "verbose": -1,
    }

    cv_metrics, best_trees, oof_preds = evaluate_lgbm_cv(
        base_params, X_train, y_train, g_train, w_train
    )
    print_metric_row("v3-2D-Balanced · Full 115 feats (CV OOF)", cv_metrics, extra=f"trees={best_trees}")

    # Weighted CV OOF bias per TC pool (should be near zero across all 4 pools)
    tr_pools = _assign_tc_pool(train_df["g_base_time_sec"].to_numpy(dtype=np.float64))
    print("\n  Weighted CV OOF Bias by Time-Control Pool:")
    for pname in ("Bullet (<3m)", "Fast Blitz (3m)", "Slow Blitz (5m)", "Rapid (10m+)"):
        pm = tr_pools == pname
        if not np.any(pm):
            continue
        wb = float(np.average(oof_preds[pm] - y_train[pm], weights=w_train[pm]))
        print(f"    {pname:<18} | Weighted OOF Bias = {wb:+6.1f}")

    # === 3. FINAL FIT ON FULL 53K TRAIN & EVAL ON LOCKED TEST ===
    final_n_estimators = max(int(round(best_trees * 1.1)), 100)
    final_params = {**base_params, "n_estimators": final_n_estimators}

    final_model = lgb.LGBMRegressor(**final_params)
    final_model.fit(X_train, y_train, sample_weight=w_train)

    train_preds = final_model.predict(X_train)
    test_preds = final_model.predict(X_test)

    train_metrics = compute_regression_metrics(y_train, train_preds)
    test_metrics = compute_regression_metrics(y_test, test_preds)

    test_eval_df = test_df[["game_id", "turn", "player_elo"]].copy()
    test_eval_df["pred_elo"] = test_preds
    game_level = test_eval_df.groupby("game_id", sort=False).agg(
        actual_avg_elo=("player_elo", "mean"),
        pred_avg_elo=("pred_elo", "mean"),
    )
    game_avg_metrics = compute_regression_metrics(
        game_level["actual_avg_elo"].to_numpy(),
        game_level["pred_avg_elo"].to_numpy(),
    )

    print("\n=== 3. Final Evaluation on Locked Test Set (1,000 Unseen Games) ===")
    print_metric_row("v3-2D-Balanced — TRAIN (fit check)", train_metrics)
    print_metric_row("v3-2D-Balanced — CV OOF (53K)", cv_metrics)
    print_metric_row("v3-2D-Balanced — LOCKED TEST (Player)", test_metrics)
    print_metric_row("v3-2D-Balanced — LOCKED TEST (Game Avg)", game_avg_metrics)

    # === 4. BUCKET & TIME-CONTROL BREAKDOWNS ===
    v3_buckets = summarize_buckets(y_test, test_preds)
    v3_low_split = summarize_buckets(
        y_test,
        test_preds,
        bins=[0, 950, 1200],
        labels=["<950", "950-1199"],
    )
    v3_tc_breakdown = summarize_by_tc_pool(test_base_sec, y_test, test_preds)

    v2_meta: dict[str, Any] | None = None
    if ELO_V2_METADATA_PATH.exists():
        with ELO_V2_METADATA_PATH.open("r", encoding="utf-8") as f:
            v2_meta = json.load(f)

    print("\n=== 4. Locked Test Error Breakdown by Actual ELO Bucket (v3-2D vs v2) ===")
    v2_buckets = v2_meta.get("test_bucket_breakdown", {}) if v2_meta else {}
    for bucket, stats in v3_buckets.items():
        v2_str = ""
        if bucket in v2_buckets:
            b2 = v2_buckets[bucket]
            v2_str = f"  [v2: MAE={b2['mae']:5.1f}, Bias={b2['bias']:+6.1f}]"
        print(
            f"  {bucket:<10} (n={stats['n']:4d}) | MAE={stats['mae']:5.1f} | "
            f"Bias={stats['bias']:+6.1f} | ±200={stats['within_200']*100:4.1f}%{v2_str}"
        )

    print("\n  Low-ELO Sub-Split (<950 vs 950-1199):")
    for bucket, stats in v3_low_split.items():
        print(
            f"    {bucket:<10} (n={stats['n']:4d}) | MAE={stats['mae']:5.1f} | "
            f"Bias={stats['bias']:+6.1f} | ±200={stats['within_200']*100:4.1f}%"
        )

    print("\n=== 5. Locked Test Error Breakdown by Time-Control Pool ===")
    for pname, stats in v3_tc_breakdown.items():
        print(
            f"  {pname:<18} (n={stats['n']:4d}, Avg Actual={stats['actual_mean']:6.0f}) | "
            f"MAE={stats['mae']:5.1f} | Bias={stats['bias']:+6.1f}"
        )

    # === 6. TOP FEATURE IMPORTANCES (GAIN) ===
    importances = final_model.booster_.feature_importance(importance_type="gain")
    imp_df = pd.DataFrame({"feature": all_features, "gain": importances}).sort_values(
        "gain", ascending=False
    )
    total_gain = float(imp_df["gain"].sum()) or 1.0
    imp_df["gain_pct"] = imp_df["gain"] / total_gain * 100.0

    print("\n=== 6. Top 15 Features by LightGBM Gain (2D Balanced) ===")
    for _, r in imp_df.head(15).iterrows():
        print(f"  {r['feature']:<34} {r['gain_pct']:5.2f}%")

    # === 7. SAVE ARTIFACTS ===
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_model, ELO_MODEL_PATH)

    metadata = {
        "model_version": "lgbm_elo_v3_2d_balanced",
        "target": "player_elo",
        "features": all_features,
        "best_config_name": "Smooth-63-Slow (Huber alpha=200, 2D ELO x TC Balanced)",
        "best_params": final_params,
        "train_summary": {
            "n_rows": int(len(train_df)),
            "n_games": int(train_df["game_id"].nunique()),
            "sampling": "stratified_6_buckets_2d_elo_x_tc_balanced_weights",
            "raw_elo_mean": float(np.mean(y_train)),
            "weighted_elo_mean": float(np.average(y_train, weights=w_train)),
            "tc_prior_diagnostic": tc_diag.to_dict(orient="records"),
        },
        "cv_best": cv_metrics,
        "test_metrics_player": test_metrics,
        "test_metrics_game_avg": game_avg_metrics,
        "test_bucket_breakdown": v3_buckets,
        "test_low_elo_subsplit": v3_low_split,
        "test_tc_breakdown": v3_tc_breakdown,
        "top_features_gain": imp_df.head(25).to_dict(orient="records"),
    }
    with ELO_METADATA_PATH.open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    elapsed = time.perf_counter() - t_start
    print(f"\nSaved 2D-balanced ELO v3 model ({len(all_features)} features) to {ELO_MODEL_PATH} ({elapsed:.1f}s).")


if __name__ == "__main__":
    main()