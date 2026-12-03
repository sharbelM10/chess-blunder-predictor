import io
import json
import sys
from pathlib import Path
from typing import Any, Callable

import chess
import chess.pgn
import joblib
import numpy as np
import pandas as pd
import shap

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.elo_predict import ELO_MODEL_PATH, predict_elo_for_game
from src.engine import evaluate_raw_game_df
from src.features import (
    BLUNDER_WIN_LOSS_THRESHOLD,
    _add_board_features,
    _add_momentum_and_psych_features,
    _add_time_and_elo_features,
    add_target_columns,
)
from src.train import (
    FEATURES_CACHE_PATH,
    METADATA_PATH,
    MODEL_PATH,
    RAW_DATA_PATH,
    split_train_test_by_game,
)

MATE_CP = 10_000.0
INITIAL_EVAL_WHITE_CP = 20.0

# Empirical piecewise-linear Chess.com <-> Lichess conversion anchors by time control
# (accounts for non-linear scale compression & ~2200 crossover across platforms)
_CHESSCOM_TO_LICHESS_ANCHORS: dict[str, tuple[list[float], list[float]]] = {
    "bullet": (
        [550, 760, 920, 1100, 1385, 1590, 1900, 2110, 2425, 2725, 2915],
        [1060, 1240, 1375, 1515, 1735, 1890, 2135, 2300, 2550, 2800, 2970],
    ),
    "blitz": (
        [500, 700, 900, 1100, 1300, 1500, 1700, 1900, 2100, 2200, 2400, 2700, 3000],
        [1090, 1225, 1360, 1490, 1620, 1755, 1885, 2015, 2145, 2210, 2340, 2540, 2745],
    ),
    "rapid": (
        [500, 700, 900, 1100, 1300, 1500, 1600, 1700, 1800, 2000, 2200, 2500, 3000],
        [1030, 1167, 1323, 1455, 1601, 1735, 1791, 1843, 1919, 2042, 2171, 2360, 2650],
    ),
}

FEATURE_LABELS: dict[str, str] = {
    "player_elo": "Player ELO",
    "opponent_elo": "Opponent ELO",
    "clock_before_sec": "Clock Remaining (sec)",
    "ply": "Move Number (Ply)",
    "win_before": "Win% Before Move",
    "opponent_clock_sec": "Opponent Clock (sec)",
    "clock_ratio": "Relative Clock Remaining",
    "clock_diff": "Clock Advantage (sec)",
    "elo_diff": "ELO Difference",
    "prev_think_time": "Prev Move Think Time (sec)",
    "avg_think_time_ratio": "Avg Think Time Ratio",
    "eval_momentum_2": "Win% Momentum (last turn)",
    "eval_volatility_4": "Eval Volatility (last 4 plies)",
    "opponent_prev_loss": "Opponent's Prev Mistake (Win%)",
    "player_prev_loss": "Player's Prev Mistake (Win%)",
    "player_recent_blunders_6": "Recent Blunders (last 3 moves)",
    "piece_count": "Pieces on Board",
    "material_balance": "Material Balance (cp)",
    "queens_on_board": "Queens on Board",
    "eval_material_gap": "Eval vs. Material Gap (cp)",
    "num_legal_moves": "Legal Moves Available",
    "num_legal_captures": "Legal Captures Available",
    "attacked_pieces": "Attacked Pieces",
    "hanging_pieces": "Hanging / Undefended Pieces",
}


def _time_control_pool(base_time_sec: int) -> str:
    if base_time_sec < 180:
        return "bullet"
    if base_time_sec < 600:
        return "blitz"
    return "rapid"


def convert_chesscom_to_lichess_elo(elo: int, base_time_sec: int) -> int:
    """Map a Chess.com rating to its empirical Lichess equivalent for model inference."""
    xs, ys = _CHESSCOM_TO_LICHESS_ANCHORS[_time_control_pool(base_time_sec)]
    mapped = float(np.interp(float(elo), xs, ys))
    return int(round(mapped))


def convert_lichess_to_chesscom_elo(elo: float, base_time_sec: int) -> int:
    """Inverse empirical mapping: Lichess ELO -> Chess.com rating scale by time control."""
    cc_xs, li_ys = _CHESSCOM_TO_LICHESS_ANCHORS[_time_control_pool(base_time_sec)]
    val = float(elo)
    if val < li_ys[0]:
        slope = (cc_xs[1] - cc_xs[0]) / (li_ys[1] - li_ys[0])
        mapped = cc_xs[0] + slope * (val - li_ys[0])
    elif val > li_ys[-1]:
        slope = (cc_xs[-1] - cc_xs[-2]) / (li_ys[-1] - li_ys[-2])
        mapped = cc_xs[-1] + slope * (val - li_ys[-1])
    else:
        mapped = float(np.interp(val, li_ys, cc_xs))
    return int(round(float(np.clip(mapped, 250.0, 3200.0))))


def load_artifacts(
    model_path: Path = MODEL_PATH,
    metadata_path: Path = METADATA_PATH,
) -> tuple[Any, dict[str, Any], shap.TreeExplainer]:
    """Load trained LightGBM model, metadata JSON, and TreeExplainer."""
    model = joblib.load(model_path)
    with metadata_path.open("r", encoding="utf-8") as f:
        metadata = json.load(f)
    explainer = shap.TreeExplainer(model)
    return model, metadata, explainer


def _extract_shap_matrix(explainer: shap.TreeExplainer, X: pd.DataFrame) -> tuple[np.ndarray, float]:
    """Return (shap_values_2d, base_value) for the positive class across SHAP versions."""
    raw_shap = explainer.shap_values(X)
    if isinstance(raw_shap, list):
        shap_vals = np.asarray(raw_shap[1], dtype=np.float64)
    else:
        arr = np.asarray(raw_shap, dtype=np.float64)
        shap_vals = arr[:, :, 1] if arr.ndim == 3 else arr

    ev = explainer.expected_value
    if isinstance(ev, (list, np.ndarray)):
        base_val = float(ev[1] if len(ev) > 1 else ev[0])
    else:
        base_val = float(ev)

    return shap_vals, base_val


def _parse_time_control(tc_header: str) -> tuple[int, int]:
    """Parse Lichess/Chess.com TimeControl headers ('180+2', '600', '1/86400') into (base, inc)."""
    if not tc_header or tc_header == "-" or "/" in tc_header:
        return 300, 0
    parts = tc_header.split("+")
    try:
        base = int(parts[0])
        inc = int(parts[1]) if len(parts) > 1 else 0
        return max(base, 1), max(inc, 0)
    except ValueError:
        return 300, 0


def _safe_int(val: str | None, default: int = 1500) -> int:
    try:
        return int(val) if val is not None else default
    except ValueError:
        return default


def parse_pgn_to_raw_df(pgn_text: str) -> tuple[dict[str, Any], pd.DataFrame]:
    """Parse any Lichess/Chess.com PGN string into (game_info, raw_moves_df)."""
    game = chess.pgn.read_game(io.StringIO(pgn_text.strip()))
    if game is None:
        raise ValueError("Could not parse PGN text. Please check the PGN format.")

    headers = game.headers
    white_name = headers.get("White", "White")
    black_name = headers.get("Black", "Black")
    raw_white_elo = _safe_int(headers.get("WhiteElo"), 1500)
    raw_black_elo = _safe_int(headers.get("BlackElo"), 1500)
    tc_raw = headers.get("TimeControl", "300+0")
    base_time_sec, increment_sec = _parse_time_control(tc_raw)
    site_header = headers.get("Site", "custom_pgn")
    game_id = site_header.rstrip("/").split("/")[-1] or "custom_pgn"

    # Domain adaptation: convert Chess.com ratings to Lichess scale for LightGBM features
    is_chesscom = "chess.com" in site_header.lower()
    if is_chesscom:
        model_white_elo = convert_chesscom_to_lichess_elo(raw_white_elo, base_time_sec)
        model_black_elo = convert_chesscom_to_lichess_elo(raw_black_elo, base_time_sec)
    else:
        model_white_elo = raw_white_elo
        model_black_elo = raw_black_elo

    board = game.board()
    clocks: dict[str, float] = {
        "white": float(base_time_sec),
        "black": float(base_time_sec),
    }
    prev_eval_white_cp = INITIAL_EVAL_WHITE_CP

    rows: list[dict[str, Any]] = []
    missing_eval = False
    has_any_clk = False

    node = game
    ply = 0
    while node.variations:
        next_node = node.variation(0)
        move = next_node.move
        ply += 1

        turn_str = "white" if board.turn == chess.WHITE else "black"
        opp_str = "black" if turn_str == "white" else "white"

        fen_before = board.fen()
        move_san = board.san(move)
        move_uci = move.uci()
        clock_before = clocks[turn_str]
        opp_clock = clocks[opp_str]

        board.push(move)

        eval_obj = next_node.eval()
        if eval_obj is not None:
            eval_after_white_cp = float(eval_obj.white().score(mate_score=int(MATE_CP)))
        elif board.is_checkmate():
            eval_after_white_cp = MATE_CP if turn_str == "white" else -MATE_CP
        elif board.is_game_over():
            eval_after_white_cp = 0.0
        else:
            missing_eval = True
            eval_after_white_cp = np.nan

        clk_val = next_node.clock()
        if clk_val is not None:
            has_any_clk = True
            clock_after = float(clk_val)
        else:
            clock_after = clock_before

        if turn_str == "white":
            eval_before_cp = prev_eval_white_cp
            eval_after_cp = eval_after_white_cp
            p_elo, o_elo = model_white_elo, model_black_elo
        else:
            eval_before_cp = -prev_eval_white_cp if not np.isnan(prev_eval_white_cp) else np.nan
            eval_after_cp = -eval_after_white_cp if not np.isnan(eval_after_white_cp) else np.nan
            p_elo, o_elo = model_black_elo, model_white_elo

        rows.append(
            {
                "game_id": game_id,
                "ply": ply,
                "turn": turn_str,
                "player_elo": p_elo,
                "opponent_elo": o_elo,
                "base_time_sec": base_time_sec,
                "increment_sec": increment_sec,
                "clock_before_sec": clock_before,
                "clock_after_sec": clock_after,
                "opponent_clock_sec": opp_clock,
                "eval_before_cp": eval_before_cp,
                "eval_after_cp": eval_after_cp,
                "fen_before": fen_before,
                "move_san": move_san,
                "move_uci": move_uci,
            }
        )

        clocks[turn_str] = clock_after
        prev_eval_white_cp = eval_after_white_cp
        node = next_node

    if not rows:
        raise ValueError("This PGN contains no playable moves.")

    df = pd.DataFrame(rows)

    # Neutral no-time-pressure fallback when PGN lacks [%clk] annotations
    if not has_any_clk:
        neutral_clock = float(base_time_sec) * 0.75
        df["clock_before_sec"] = neutral_clock
        df["opponent_clock_sec"] = neutral_clock
        df["clock_after_sec"] = np.nan

    game_info = {
        "game_id": game_id,
        "white": white_name,
        "black": black_name,
        "white_elo": model_white_elo,
        "black_elo": model_black_elo,
        "display_white_elo": raw_white_elo,
        "display_black_elo": raw_black_elo,
        "elo_calibrated": is_chesscom,
        "base_time_sec": base_time_sec,
        "time_control": tc_raw,
        "result": headers.get("Result", "*"),
        "opening": headers.get("Opening", ""),
        "needs_engine": missing_eval,
        "has_clocks": has_any_clk,
        "eval_source": "PGN annotations" if not missing_eval else "Pending Stockfish",
    }
    return game_info, df


def classify_risk_tier(
    prob: float | None,
    risk_tiers: dict[str, float],
    prior: float = 0.0653,
) -> dict[str, Any]:
    """Map a calibrated blunder probability to its data-driven risk tier."""
    if prob is None or np.isnan(prob):
        return {
            "tier": "Outside Domain",
            "emoji": "⚪",
            "color": "#8c96a0",
            "lift": np.nan,
        }

    lift = float(prob / prior) if prior > 0 else np.nan
    if prob < risk_tiers["low_max"]:
        return {"tier": "Low Risk", "emoji": "🟢", "color": "#2ca02c", "lift": lift}
    if prob < risk_tiers["elevated_max"]:
        return {"tier": "Elevated Risk", "emoji": "🟡", "color": "#e6b800", "lift": lift}
    if prob < risk_tiers["high_max"]:
        return {"tier": "High Risk", "emoji": "🟠", "color": "#ff7f0e", "lift": lift}
    return {"tier": "Critical Risk", "emoji": "🔴", "color": "#d62728", "lift": lift}


def get_move_shap_breakdown(
    shap_row: np.ndarray,
    feature_row: pd.Series,
    feature_names: list[str],
    top_k: int = 8,
) -> pd.DataFrame:
    """Build a sorted DataFrame of the top local SHAP drivers for a single move."""
    df = pd.DataFrame(
        {
            "feature": feature_names,
            "label": [FEATURE_LABELS.get(f, f) for f in feature_names],
            "value": [feature_row[f] for f in feature_names],
            "shap_value": shap_row,
            "abs_shap": np.abs(shap_row),
        }
    )
    return (
        df.sort_values("abs_shap", ascending=False)
        .head(top_k)
        .drop(columns=["abs_shap"])
        .reset_index(drop=True)
    )


def predict_raw_game_df(
    raw_df: pd.DataFrame,
    game_info: dict[str, Any] | None = None,
    model: Any = None,
    metadata: dict[str, Any] | None = None,
    explainer: shap.TreeExplainer | None = None,
) -> dict[str, Any]:
    """Engineer exact training features, predict blunder risk, SHAP, and Guess-the-ELO."""
    if model is None or metadata is None or explainer is None:
        model, metadata, explainer = load_artifacts()

    features: list[str] = metadata["features"]
    risk_tiers: dict[str, float] = metadata["risk_tiers"]
    prior: float = float(metadata["train_summary"]["blunder_rate"])

    df = raw_df.sort_values("ply").reset_index(drop=True)
    df = add_target_columns(df)
    df = _add_time_and_elo_features(df)
    df = _add_momentum_and_psych_features(df)
    df = _add_board_features(df)

    df["is_eligible"] = df["win_before"] >= BLUNDER_WIN_LOSS_THRESHOLD
    df["move_num"] = (df["ply"] + 1) // 2
    df["move_label"] = [
        f"{m}. {san}" if t == "white" else f"{m}... {san}"
        for m, t, san in zip(df["move_num"], df["turn"], df["move_san"])
    ]

    X = df[features]
    raw_probs = model.predict_proba(X)[:, 1]
    shap_vals, base_value = _extract_shap_matrix(explainer, X)

    df["blunder_prob"] = np.where(df["is_eligible"], raw_probs, np.nan)

    tiers = [classify_risk_tier(p, risk_tiers, prior=prior) for p in df["blunder_prob"]]
    df["risk_tier"] = [t["tier"] for t in tiers]
    df["risk_emoji"] = [t["emoji"] for t in tiers]
    df["risk_color"] = [t["color"] for t in tiers]
    df["risk_lift"] = [t["lift"] for t in tiers]

    if game_info is None:
        white_rows = df[df["turn"] == "white"]
        black_rows = df[df["turn"] == "black"]
        w_elo = int(white_rows["player_elo"].iloc[0]) if len(white_rows) else 1500
        b_elo = int(black_rows["player_elo"].iloc[0]) if len(black_rows) else 1500
        base_t = int(df["base_time_sec"].iloc[0])
        inc_t = int(df["increment_sec"].iloc[0])
        game_info = {
            "game_id": str(df["game_id"].iloc[0]),
            "white": f"White ({w_elo})",
            "black": f"Black ({b_elo})",
            "white_elo": w_elo,
            "black_elo": b_elo,
            "display_white_elo": w_elo,
            "display_black_elo": b_elo,
            "elo_calibrated": False,
            "base_time_sec": base_t,
            "time_control": f"{base_t}+{inc_t}",
            "result": "*",
            "opening": "",
            "needs_engine": False,
            "has_clocks": bool(df["clock_before_sec"].notna().any()),
            "eval_source": "Lichess Dataset",
        }

    # Guess the ELO prediction (strictly ELO-blind features, converted to platform scale)
    elo_prediction: dict[str, Any] = {"available": False, "reason": "ELO model not found."}
    if ELO_MODEL_PATH.exists():
        base_t_elo = int(game_info.get("base_time_sec", int(df["base_time_sec"].iloc[0])))
        is_cc = bool(game_info.get("elo_calibrated", False))
        converter = (
            (lambda val: convert_lichess_to_chesscom_elo(val, base_t_elo)) if is_cc else None
        )
        scale_lbl = "Chess.com" if is_cc else "Lichess"
        try:
            elo_prediction = predict_elo_for_game(
                raw_game_df=raw_df,
                scale_converter=converter,
                scale_label=scale_lbl,
                top_k_drivers=6,
            )
        except Exception as exc:
            elo_prediction = {"available": False, "reason": str(exc)}

    return {
        "game_info": game_info,
        "moves_df": df,
        "shap_values": shap_vals,
        "base_value": base_value,
        "features": features,
        "metadata": metadata,
        "elo_prediction": elo_prediction,
    }


def predict_pgn(
    pgn_text: str,
    model: Any = None,
    metadata: dict[str, Any] | None = None,
    explainer: shap.TreeExplainer | None = None,
    engine_depth: int = 18,
    progress_callback: Callable[[int, int], None] | None = None,
) -> dict[str, Any]:
    """End-to-end inference from any PGN string (auto-runs Stockfish if [%eval] is missing)."""
    game_info, raw_df = parse_pgn_to_raw_df(pgn_text)

    if game_info["needs_engine"]:
        raw_df = evaluate_raw_game_df(
            raw_df,
            depth=engine_depth,
            progress_callback=progress_callback,
        )
        game_info["eval_source"] = f"Stockfish 19 (depth {engine_depth})"

    return predict_raw_game_df(
        raw_df=raw_df,
        game_info=game_info,
        model=model,
        metadata=metadata,
        explainer=explainer,
    )


def _run_smoke_test() -> None:
    """Verify Training-Serving Parity on an unseen Test game + ELO prediction output."""
    model, metadata, explainer = load_artifacts()
    features = metadata["features"]

    feat_df = pd.read_parquet(FEATURES_CACHE_PATH)
    _, test_df = split_train_test_by_game(feat_df)
    blunders_per_game = test_df.groupby("game_id")["is_blunder"].sum()
    sample_gid = blunders_per_game[blunders_per_game >= 2].index[0]

    raw_all = pd.read_parquet(RAW_DATA_PATH)
    sample_raw = raw_all[raw_all["game_id"] == sample_gid].copy()

    result = predict_raw_game_df(
        raw_df=sample_raw,
        model=model,
        metadata=metadata,
        explainer=explainer,
    )
    moves_df = result["moves_df"]

    served = moves_df[moves_df["is_eligible"]].sort_values("ply").reset_index(drop=True)
    cached = test_df[test_df["game_id"] == sample_gid].sort_values("ply").reset_index(drop=True)
    assert len(served) == len(cached), "Row count mismatch between served and cached!"
    for col in features:
        s_arr = served[col].to_numpy(dtype=np.float64)
        c_arr = cached[col].to_numpy(dtype=np.float64)
        assert np.allclose(s_arr, c_arr, atol=1e-5, equal_nan=True), f"Parity failed on {col}!"
    print(f"[PASS] Exact Training-Serving Parity verified across all {len(features)} features!")

    ep = result["elo_prediction"]
    assert ep["available"], f"ELO prediction unavailable: {ep}"
    print(
        f"[PASS] Guess the ELO attached: White={ep['white_elo']} (actual {result['game_info']['white_elo']}), "
        f"Black={ep['black_elo']} (actual {result['game_info']['black_elo']}), Avg={ep['game_avg_elo']}"
    )
    cc_back = convert_lichess_to_chesscom_elo(convert_chesscom_to_lichess_elo(1500, 180), 180)
    assert abs(cc_back - 1500) <= 5, f"Round-trip conversion mismatch: {cc_back}"
    print(f"[PASS] Chess.com <-> Lichess round-trip check: 1500 -> {cc_back}")


if __name__ == "__main__":
    _run_smoke_test()