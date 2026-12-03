import json
import sys
import time
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable

import joblib
import numpy as np
import pandas as pd
import shap

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.elo_features import extract_elo_features_for_game, load_opening_book_prefixes

ELO_MODEL_PATH = PROJECT_ROOT / "models" / "lgbm_elo_v3.joblib"
ELO_METADATA_PATH = PROJECT_ROOT / "models" / "elo_metadata_v3.json"
PLAYER_CALIBRATOR_PATH = PROJECT_ROOT / "models" / "player_calibrator_v3.json"

MIN_PLIES_FOR_ELO = 10

# Pure time-control metadata excluded from gameplay scouting strengths/weaknesses
NON_GAMEPLAY_FEATURES = frozenset({"g_base_time_sec", "g_increment_sec"})

BASE_FEATURE_LABELS: dict[str, str] = {
    "mean_win_loss": "Avg Win% loss per move",
    "median_win_loss": "Median Win% loss",
    "p75_win_loss": "75th-percentile Win% loss",
    "p90_win_loss": "Worst-10% move Win% loss",
    "max_win_loss": "Single worst blunder",
    "win_loss_competitive": "Win% loss in live positions",
    "acpl_capped": "Capped ACPL",
    "acpl_all_moves": "All-moves ACPL",
    "acpl_out_of_book": "Out-of-book ACPL",
    "lichess_acc_mean": "Move accuracy (arithmetic)",
    "lichess_acc_game": "Lichess game accuracy",
    "lichess_acc_vol_weighted": "Volatility-weighted accuracy",
    "lichess_acc_harmonic": "Harmonic accuracy",
    "lichess_acc_out_of_book": "Out-of-book accuracy",
    "lichess_acc_competitive": "Accuracy in live positions",
    "lichess_acc_opening": "Opening accuracy",
    "lichess_acc_middlegame": "Middlegame accuracy",
    "lichess_acc_endgame": "Endgame accuracy",
    "top1_proxy_rate": "Top-engine move rate",
    "top2_proxy_rate": "Strong second-choice move rate",
    "zero_loss_rate": "Near-zero-loss move rate",
    "inaccuracy_rate": "Inaccuracy rate",
    "mistake_rate": "Mistake rate",
    "blunder_rate": "Blunder rate",
    "blunder_count": "Blunder count",
    "lost_pos_rate": "Moves played in lost position",
    "lost_pos_moves": "Count of moves in lost position",
    "mean_abs_momentum": "Move-to-move swing",
    "mean_volatility": "Position volatility",
    "left_book_first": "Left opening book first",
    "opening_win_loss": "Opening Win% loss",
    "middlegame_win_loss": "Middlegame Win% loss",
    "endgame_win_loss": "Endgame Win% loss",
    "endgame_blunder_rate": "Endgame blunder rate",
    "did_castle": "Castled",
    "castling_move_num": "Castling move #",
    "developed_minors_m10": "Minor pieces developed by move 10",
    "early_queen_move": "Early queen move",
    "punish_opp_mistake_rate": "Punished opponent mistakes",
    "complex_pos_win_loss": "Win% loss in sharp positions",
    "missed_mate_1_3_count": "Missed forced mate (1–3)",
    "missed_free_capture_rate": "Missed free captures rate",
    "missed_free_capture_count": "Missed free captures",
    "avg_hanging_pieces": "Avg hanging pieces",
    "left_hanging_rate": "Left piece hanging rate",
    "check_rate": "Check frequency",
    "capture_rate": "Capture frequency",
    "center_control_ratio": "Center control share",
    "avg_active_pieces_mobility": "Active piece mobility",
    "pawn_weakness": "Doubled/isolated pawns",
    "rook_open_file_rate": "Rooks on open files",
    "king_pawn_shield": "Castled king pawn shield",
    "avg_think_time_norm": "Avg think pace (vs clock)",
    "std_think_time_norm": "Think-time variation",
    "opening_think_norm": "Opening think pace",
    "middlegame_think_norm": "Middlegame think pace",
    "mid_to_open_think_ratio": "Middlegame vs opening think ratio",
    "fast_move_rate": "Fast-move rate",
    "long_think_rate": "Deep-think move rate",
    "clock_end_ratio": "Clock remaining at end",
    "time_trouble_rate": "Time-trouble rate",
    "flagged_or_crit_clock": "Reached critical clock (≤2s)",
    "think_complexity_corr": "Slowed down in sharp positions",
    "player_won_eval": "Game outcome",
    "resign_eval_deficit": "Eval deficit at resignation",
}

GAME_FEATURE_LABELS: dict[str, str] = {
    "g_base_time_sec": "Time control (base time)",
    "g_increment_sec": "Time control (increment)",
    "g_total_plies": "Game length",
    "g_book_plies": "Opening book depth",
    "g_lead_changes": "Lead changes",
    "g_lead_changes_per_move": "Lead changes per move",
    "g_ended_in_checkmate": "Ended in checkmate",
    "g_final_abs_material_diff": "Final material gap",
    "g_final_abs_win_margin": "Final advantage margin",
    "g_avg_acpl_capped": "Both players' avg ACPL",
    "g_max_acpl_capped": "Weaker side's ACPL",
    "g_avg_acpl_all_moves": "Both players' all-moves ACPL",
    "g_max_acpl_all_moves": "Weaker side's all-moves ACPL",
    "g_avg_opening_loss": "Both players' opening Win% loss",
    "g_avg_lichess_acc": "Game avg move accuracy",
    "g_avg_lichess_acc_game": "Both players' Lichess accuracy",
    "g_min_lichess_acc_game": "Weaker side's Lichess accuracy",
    "g_avg_lichess_acc_oob": "Game out-of-book accuracy",
    "g_avg_blunder_rate": "Game average blunder rate",
    "g_min_blunder_rate": "Cleaner side's blunder rate",
    "g_avg_missed_free_capture_rate": "Both players' missed free captures",
    "g_max_lost_pos_rate": "Playing on in lost position",
    "g_avg_think_norm": "Game average think pace",
}


def format_elo_feature_name(feat: str, perspective: str = "player") -> str:
    """Convert raw feature key (p_*, o_*, g_*) to a readable label for the UI."""
    if feat in GAME_FEATURE_LABELS:
        return GAME_FEATURE_LABELS[feat]
    if feat.startswith("p_"):
        base = BASE_FEATURE_LABELS.get(feat[2:], feat[2:].replace("_", " ").capitalize())
        return base if perspective == "player" else f"Player — {base}"
    if feat.startswith("o_"):
        base = BASE_FEATURE_LABELS.get(feat[2:], feat[2:].replace("_", " ").capitalize())
        return f"Opponent {base[0].lower()}{base[1:]}"
    return feat.replace("_", " ").capitalize()


def format_elo_feature_value(feat: str, val: float) -> str:
    """Format feature numeric value compactly for SHAP tooltip / bar labels."""
    if pd.isna(val):
        return "N/A"
    if feat == "g_base_time_sec":
        return f"{int(round(val // 60))}m" if val >= 60 else f"{int(round(val))}s"
    if feat == "g_increment_sec":
        return f"+{int(round(val))}s"
    if feat in ("g_book_plies", "g_total_plies"):
        return f"{int(round(val))} plies"
    if feat.endswith("lost_pos_moves"):
        return f"{int(round(val))} moves"
    if feat.endswith(("count", "lead_changes")):
        return f"{val:.1f}".rstrip("0").rstrip(".")
    if "acpl" in feat or "material_diff" in feat or "eval_deficit" in feat:
        return f"{val:.0f} cp"
    if ("rate" in feat or "ratio" in feat) and "mid_to_open" not in feat:
        return f"{val * 100:.0f}%"
    if "acc" in feat or "win_loss" in feat or "opening_loss" in feat:
        return f"{val:.1f}%"
    if "think_norm" in feat:
        return f"{val * 100:.1f}% clk"
    if feat.endswith(("did_castle", "early_queen_move", "checkmate", "crit_clock", "left_book_first")):
        return "Yes" if val >= 0.5 else "No"
    return f"{val:.2f}"


def _safe_col_nanmean(matrix_2d: np.ndarray) -> np.ndarray:
    """Column-wise nanmean without emitting RuntimeWarning on all-NaN columns."""
    out = np.full(matrix_2d.shape[1], np.nan, dtype=np.float64)
    for j in range(matrix_2d.shape[1]):
        col = matrix_2d[:, j]
        valid = col[~np.isnan(col)]
        if len(valid) > 0:
            out[j] = float(np.mean(valid))
    return out


@lru_cache(maxsize=1)
def load_elo_artifacts() -> tuple[Any, dict[str, Any], shap.TreeExplainer]:
    """Load the trained ELO LightGBM regressor, metadata, and cached TreeExplainer."""
    if not ELO_MODEL_PATH.exists() or not ELO_METADATA_PATH.exists():
        raise FileNotFoundError(
            f"ELO model artifacts not found at {ELO_MODEL_PATH}. Run src/train_elo.py first."
        )
    model = joblib.load(ELO_MODEL_PATH)
    with ELO_METADATA_PATH.open("r", encoding="utf-8") as f:
        metadata = json.load(f)
    explainer = shap.TreeExplainer(model)
    return model, metadata, explainer


@lru_cache(maxsize=1)
def load_player_calibrator() -> dict[str, Any] | None:
    """Load the ScaleInv-5 Ridge multi-game de-shrinking calibrator if available."""
    if not PLAYER_CALIBRATOR_PATH.exists():
        return None
    with PLAYER_CALIBRATOR_PATH.open("r", encoding="utf-8") as f:
        return json.load(f)


def _top_shap_drivers(
    feature_names: list[str],
    feature_values: np.ndarray,
    shap_values: np.ndarray,
    top_k: int = 6,
    exclude_features: frozenset[str] = frozenset(),
) -> list[dict[str, Any]]:
    """Extract the top-k absolute SHAP contributors (in ELO points) for a prediction."""
    indices = [i for i, f in enumerate(feature_names) if f not in exclude_features]
    order = sorted(indices, key=lambda i: abs(float(shap_values[i])), reverse=True)[:top_k]
    drivers: list[dict[str, Any]] = []
    for idx in order:
        fname = feature_names[idx]
        fval = float(feature_values[idx])
        sval = float(shap_values[idx])
        drivers.append(
            {
                "feature": fname,
                "label": format_elo_feature_name(fname),
                "value": fval,
                "value_str": format_elo_feature_value(fname, fval),
                "shap_elo": sval,
            }
        )
    return drivers


def predict_elo_for_game(
    raw_game_df: pd.DataFrame,
    scale_converter: Callable[[float], float] | None = None,
    scale_label: str = "Lichess",
    top_k_drivers: int = 6,
) -> dict[str, Any]:
    """
    Predict White, Black, and Game-Average ELO ratings from a single move-level game DataFrame,
    along with SHAP feature drivers explaining the estimate.
    """
    if raw_game_df is None or len(raw_game_df) < MIN_PLIES_FOR_ELO:
        return {
            "available": False,
            "reason": f"Game needs at least {MIN_PLIES_FOR_ELO} half-moves for an ELO estimate.",
        }

    df_in = raw_game_df.copy()
    if "game_id" not in df_in.columns:
        df_in["game_id"] = "live_game"

    book_prefixes = load_opening_book_prefixes()
    rows = extract_elo_features_for_game(df_in, book_prefixes=book_prefixes, include_target=False)
    if len(rows) != 2:
        return {
            "available": False,
            "reason": "Could not extract features for both White and Black.",
        }

    model, metadata, explainer = load_elo_artifacts()
    feature_cols: list[str] = metadata["features"]

    feat_df = pd.DataFrame(rows)
    for col in feature_cols:
        if col not in feat_df.columns:
            feat_df[col] = np.nan
    X = feat_df[feature_cols].astype(np.float64)
    X_np = X.to_numpy(dtype=np.float64)

    raw_preds = np.clip(model.predict(X), 400.0, 3200.0)
    turn_to_idx = {str(r["turn"]): i for i, r in enumerate(rows)}
    w_idx = turn_to_idx["white"]
    b_idx = turn_to_idx["black"]

    white_lichess = float(raw_preds[w_idx])
    black_lichess = float(raw_preds[b_idx])
    avg_lichess = 0.5 * (white_lichess + black_lichess)

    def _to_display(elo_val: float) -> int:
        converted = float(scale_converter(elo_val)) if scale_converter is not None else elo_val
        return int(round(converted))

    shap_vals = np.asarray(explainer.shap_values(X), dtype=np.float64)
    base_value = float(np.ravel(explainer.expected_value)[0])

    avg_shap = 0.5 * (shap_vals[w_idx] + shap_vals[b_idx])
    avg_vals = _safe_col_nanmean(X_np)

    w_acc_disp = float(feat_df.loc[w_idx, "p_lichess_acc_game"])
    b_acc_disp = float(feat_df.loc[b_idx, "p_lichess_acc_game"])

    return {
        "available": True,
        "model_version": metadata.get("model_version", "lgbm_elo_v3"),
        "scale_label": scale_label,
        "white_elo_lichess": white_lichess,
        "black_elo_lichess": black_lichess,
        "game_avg_elo_lichess": avg_lichess,
        "white_elo": _to_display(white_lichess),
        "black_elo": _to_display(black_lichess),
        "game_avg_elo": _to_display(avg_lichess),
        "base_elo_lichess": base_value,
        "feature_cols": feature_cols,
        "white_shap": shap_vals[w_idx],
        "black_shap": shap_vals[b_idx],
        "white_feature_vals": X_np[w_idx],
        "black_feature_vals": X_np[b_idx],
        "summary_stats": {
            "total_plies": int(len(df_in)),
            "book_plies": int(round(float(feat_df["g_book_plies"].iloc[0]))),
            "white_acc": w_acc_disp,
            "black_acc": b_acc_disp,
            "white_acpl": float(feat_df.loc[w_idx, "p_acpl_capped"]),
            "black_acpl": float(feat_df.loc[b_idx, "p_acpl_capped"]),
        },
        "white_drivers": _top_shap_drivers(
            feature_cols, X_np[w_idx], shap_vals[w_idx], top_k=top_k_drivers
        ),
        "black_drivers": _top_shap_drivers(
            feature_cols, X_np[b_idx], shap_vals[b_idx], top_k=top_k_drivers
        ),
        "game_drivers": _top_shap_drivers(
            feature_cols, avg_vals, avg_shap, top_k=top_k_drivers
        ),
    }


def aggregate_player_elo_analysis(
    game_entries: list[dict[str, Any]],
    username: str,
    platform_label: str = "Lichess",
    scale_converter: Callable[[float], float] | None = None,
    top_k_drivers: int = 8,
) -> dict[str, Any]:
    """
    Aggregate multi-game ELO predictions for a single player:
      1. Collect per-game v3 predictions in native Lichess scale (Game-Avg & Player-Side)
      2. Apply the ScaleInv-5 Ridge de-shrinking calibrator (when >=2 games & calibrator present)
         to undo single-game regression-to-the-mean bias at rating extremes
      3. Convert the final calibrated rating to the target platform scale (e.g. Chess.com)
      4. Average player-side SHAP values across games for recurring strengths/weaknesses.
    """
    valid_entries = [g for g in game_entries if g.get("elo_res", {}).get("available", False)]
    if not valid_entries:
        return {
            "available": False,
            "reason": "No valid games (≥10 half-moves) were available to estimate ELO.",
        }

    game_avg_disp: list[float] = []
    player_side_disp: list[float] = []
    game_avg_lichess: list[float] = []
    player_side_lichess: list[float] = []
    actual_elos: list[float] = []
    accs: list[float] = []
    acpls: list[float] = []
    books: list[int] = []
    shap_rows: list[np.ndarray] = []
    val_rows: list[np.ndarray] = []
    per_game_rows: list[dict[str, Any]] = []

    feature_cols: list[str] = valid_entries[0]["elo_res"]["feature_cols"]

    for idx, entry in enumerate(valid_entries, start=1):
        res = entry["elo_res"]
        side = str(entry["user_side"])
        stats = res["summary_stats"]

        g_est = float(res["game_avg_elo"])
        p_est = float(res["white_elo"] if side == "white" else res["black_elo"])
        g_est_li = float(res["game_avg_elo_lichess"])
        p_est_li = float(res["white_elo_lichess"] if side == "white" else res["black_elo_lichess"])
        p_acc = float(stats["white_acc"] if side == "white" else stats["black_acc"])
        p_acpl = float(stats["white_acpl"] if side == "white" else stats["black_acpl"])

        game_avg_disp.append(g_est)
        player_side_disp.append(p_est)
        game_avg_lichess.append(g_est_li)
        player_side_lichess.append(p_est_li)

        if entry.get("actual_elo") is not None:
            actual_elos.append(float(entry["actual_elo"]))
        if not np.isnan(p_acc):
            accs.append(p_acc)
        if not np.isnan(p_acpl):
            acpls.append(p_acpl)
        books.append(int(stats["book_plies"]))

        shap_rows.append(res["white_shap"] if side == "white" else res["black_shap"])
        val_rows.append(res["white_feature_vals"] if side == "white" else res["black_feature_vals"])

        per_game_rows.append(
            {
                "game_num": idx,
                "game_id": entry.get("game_id", f"G{idx}"),
                "color": "White" if side == "white" else "Black",
                "opponent": entry.get("opponent_name", "Opponent"),
                "opponent_elo": entry.get("opponent_elo"),
                "time_control": entry.get("time_control", "—"),
                "result": entry.get("result", "*"),
                "full_moves": (int(stats["total_plies"]) + 1) // 2,
                "book_plies": int(stats["book_plies"]),
                "accuracy": round(p_acc, 1) if not np.isnan(p_acc) else np.nan,
                "acpl": round(p_acpl, 0) if not np.isnan(p_acpl) else np.nan,
                "est_elo": int(round(g_est)),
                "est_side_elo": int(round(p_est)),
                "actual_elo": entry.get("actual_elo"),
                "eval_source": entry.get("eval_source", ""),
            }
        )

    g_arr = np.asarray(game_avg_disp, dtype=np.float64)
    p_arr = np.asarray(player_side_disp, dtype=np.float64)
    g_mean = float(np.mean(g_arr))
    g_median = float(np.median(g_arr))
    raw_blend = 0.5 * (g_mean + g_median)

    # Apply ScaleInv-5 Ridge Calibration in native Lichess scale, then convert to platform scale
    calibrator = load_player_calibrator()
    g_li_arr = np.asarray(game_avg_lichess, dtype=np.float64)
    p_li_arr = np.asarray(player_side_lichess, dtype=np.float64)

    if calibrator is not None and len(valid_entries) >= int(calibrator.get("min_games", 2)):
        meta_feats = {
            "v3_gavg_mean": float(np.mean(g_li_arr)),
            "v3_gavg_median": float(np.median(g_li_arr)),
            "v3_side_mean": float(np.mean(p_li_arr)),
            "v3_side_median": float(np.median(p_li_arr)),
            "v3_gavg_std": float(np.std(g_li_arr, ddof=1)),
        }
        coefs: dict[str, float] = calibrator["coefficients"]
        cal_lichess = float(calibrator["intercept"]) + sum(
            float(coefs[k]) * meta_feats[k] for k in calibrator["features"]
        )
        cal_lichess = float(
            np.clip(
                cal_lichess,
                float(calibrator.get("clip_min", 400.0)),
                float(calibrator.get("clip_max", 3200.0)),
            )
        )
        final_est = float(scale_converter(cal_lichess)) if scale_converter is not None else cal_lichess
        aggregator_label = "Ridge-Calibrated Stack"
        is_calibrated = True
    else:
        cal_lichess = float(0.5 * (np.mean(g_li_arr) + np.median(g_li_arr)))
        final_est = raw_blend
        aggregator_label = "50/50 Mean + Median"
        is_calibrated = False

    mean_shap = np.mean(np.vstack(shap_rows), axis=0)
    mean_vals = _safe_col_nanmean(np.vstack(val_rows))

    gameplay_drivers = _top_shap_drivers(
        feature_cols,
        mean_vals,
        mean_shap,
        top_k=top_k_drivers,
        exclude_features=NON_GAMEPLAY_FEATURES,
    )
    all_drivers = _top_shap_drivers(
        feature_cols,
        mean_vals,
        mean_shap,
        top_k=top_k_drivers,
    )

    return {
        "available": True,
        "username": username,
        "platform_label": platform_label,
        "n_games": len(valid_entries),
        "calibrated": is_calibrated,
        "aggregator_label": aggregator_label,
        "estimated_elo": int(round(final_est)),
        "estimated_elo_lichess": round(cal_lichess, 1),
        "raw_blend_elo": int(round(raw_blend)),
        "mean_elo": int(round(g_mean)),
        "median_elo": int(round(g_median)),
        "median_player_side_elo": int(round(float(np.median(p_arr)))),
        "min_elo": int(round(float(np.min(g_arr)))),
        "max_elo": int(round(float(np.max(g_arr)))),
        "actual_avg_elo": int(round(float(np.mean(actual_elos)))) if actual_elos else None,
        "avg_accuracy": float(np.mean(accs)) if accs else np.nan,
        "avg_acpl": float(np.mean(acpls)) if acpls else np.nan,
        "avg_book_plies": float(np.mean(books)) if books else np.nan,
        "per_game": per_game_rows,
        "gameplay_drivers": gameplay_drivers,
        "all_drivers": all_drivers,
    }


if __name__ == "__main__":
    from src.train import RAW_DATA_PATH

    test_v3_path = PROJECT_ROOT / "data" / "elo_test_v3.parquet"
    raw_df = pd.read_parquet(RAW_DATA_PATH)
    test_ids = (
        pd.read_parquet(test_v3_path)["game_id"].unique()[:2]
        if test_v3_path.exists()
        else raw_df["game_id"].unique()[:2]
    )

    load_elo_artifacts()
    load_opening_book_prefixes()

    for gid in test_ids:
        gdf = raw_df[raw_df["game_id"] == gid]
        t0 = time.perf_counter()
        res = predict_elo_for_game(gdf)
        ms = (time.perf_counter() - t0) * 1000.0
        st_s = res["summary_stats"]
        print(
            f"Game {gid} ({len(gdf)} plies, {ms:.1f} ms) -> "
            f"White={res['white_elo']} (Acc {st_s['white_acc']:.1f}%), "
            f"Black={res['black_elo']} (Acc {st_s['black_acc']:.1f}%), Avg={res['game_avg_elo']}"
        )