import base64
import hashlib
import html
import re
import sys
from pathlib import Path
from typing import Any

import chess
import chess.svg
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.elo_predict import (
    aggregate_player_elo_analysis,
    predict_elo_for_game,
)
from src.engine import evaluate_raw_game_df, find_stockfish_binary
from src.predict import (
    convert_lichess_to_chesscom_elo,
    get_move_shap_breakdown,
    load_artifacts,
    parse_pgn_to_raw_df,
    predict_pgn,
    predict_raw_game_df,
)
from src.sources import (
    fetch_chesscom_user_games,
    fetch_lichess_game_by_url,
    fetch_lichess_user_games,
    fetch_lichess_user_games_for_elo,
)
from src.train import (
    FEATURES_CACHE_PATH,
    RAW_DATA_PATH,
    split_train_test_by_game,
)

st.set_page_config(
    page_title="Chess Blunder Predictor & ELO Scout",
    page_icon="♟️",
    layout="wide",
)

# User-friendly labels for the move-level factor breakdown chart (no ML jargon or "ply")
USER_FEATURE_LABELS: dict[str, str] = {
    "player_elo": "Player Rating",
    "opponent_elo": "Opponent Rating",
    "clock_before_sec": "Time Remaining (sec)",
    "ply": "Game Stage (Move #)",
    "win_before": "Position Win%",
    "opponent_clock_sec": "Opponent Time (sec)",
    "clock_ratio": "Share of Clock Left",
    "clock_diff": "Clock Advantage (sec)",
    "elo_diff": "Rating Difference",
    "prev_think_time": "Previous Think Time (sec)",
    "avg_think_time_ratio": "Average Pace",
    "eval_momentum_2": "Recent Momentum",
    "eval_volatility_4": "Recent Position Swings",
    "opponent_prev_loss": "Opponent's Last Mistake",
    "player_prev_loss": "Player's Last Mistake",
    "player_recent_blunders_6": "Recent Blunders",
    "piece_count": "Pieces on Board",
    "material_balance": "Material Balance",
    "queens_on_board": "Queens on Board",
    "eval_material_gap": "Tactical Tension (Eval vs. Material)",
    "num_legal_moves": "Legal Moves Available",
    "num_legal_captures": "Captures Available",
    "attacked_pieces": "Pieces Under Attack",
    "hanging_pieces": "Undefended Pieces",
}

SCOUT_GAME_COUNT_MAP: dict[str, int] = {
    "5 games (Balanced)": 5,
    "10 games (Most Accurate)": 10,
    "3 games (Fastest)": 3,
}

SCOUT_DEPTH_MAP: dict[str, int] = {
    "Depth 12 (Fast · Recommended)": 12,
    "Depth 14 (Balanced)": 14,
    "Depth 16 (Deep)": 16,
}


@st.cache_resource
def get_model_bundle():
    """Load LightGBM blunder model, metadata, and SHAP TreeExplainer once per session."""
    return load_artifacts()


@st.cache_data
def load_sample_games(n_games: int = 8) -> dict[str, pd.DataFrame]:
    """Select diverse unseen test games (2-5 blunders, 20-50 full moves) for instant exploration."""
    if not (RAW_DATA_PATH.exists() and FEATURES_CACHE_PATH.exists()):
        return {}

    feat_df = pd.read_parquet(FEATURES_CACHE_PATH)
    _, test_df = split_train_test_by_game(feat_df)

    stats = (
        test_df.groupby("game_id", sort=False)
        .agg(
            blunders=("is_blunder", "sum"),
            plies=("ply", "max"),
            avg_elo=("player_elo", "mean"),
            base_time=("base_time_sec", "first"),
            inc=("increment_sec", "first"),
        )
        .reset_index()
    )
    candidates = stats[
        (stats["blunders"].between(2, 5)) & (stats["plies"].between(40, 100))
    ].sort_values("avg_elo")

    if candidates.empty:
        return {}

    pick_idx = np.linspace(0, len(candidates) - 1, min(n_games, len(candidates)), dtype=int)
    chosen = candidates.iloc[pick_idx]
    chosen_ids = chosen["game_id"].tolist()

    raw_all = pd.read_parquet(RAW_DATA_PATH)
    raw_sub = raw_all[raw_all["game_id"].isin(chosen_ids)]

    samples: dict[str, pd.DataFrame] = {}
    for _, row in chosen.iterrows():
        gid = row["game_id"]
        gdf = raw_sub[raw_sub["game_id"] == gid].sort_values("ply").reset_index(drop=True)
        full_moves = (int(row["plies"]) + 1) // 2
        base_sec = int(row["base_time"])
        inc_sec = int(row["inc"])
        tc_str = f"{base_sec // 60}+{inc_sec}" if base_sec % 60 == 0 else f"{base_sec}s+{inc_sec}"
        label = f"~{int(row['avg_elo'])} ELO | {tc_str} | {full_moves} moves"
        samples[label] = gdf

    return samples


@st.cache_data
def run_cached_raw_prediction(
    game_key: str,
    raw_df: pd.DataFrame,
    _cache_ver: str = "v3_elo",
) -> dict[str, Any]:
    """Run and cache full game prediction + SHAP + Guess-the-ELO (v3) for a sample game."""
    model, metadata, explainer = get_model_bundle()
    return predict_raw_game_df(
        raw_df=raw_df,
        model=model,
        metadata=metadata,
        explainer=explainer,
    )


def run_pgn_prediction_with_progress(
    pgn_text: str,
    engine_depth: int,
    progress_slot: Any = None,
) -> dict[str, Any]:
    """Run PGN prediction (with full-width Stockfish progress bar if needed) and cache in session."""
    pgn_digest = hashlib.md5(pgn_text.strip().encode("utf-8")).hexdigest()[:12]
    cache_key = f"{pgn_digest}::d{engine_depth}::v3"

    cache: dict[str, dict[str, Any]] = st.session_state.setdefault("pgn_analysis_cache", {})
    if cache_key in cache:
        return cache[cache_key]

    model, metadata, explainer = get_model_bundle()
    slot = progress_slot if progress_slot is not None else st.empty()

    def on_progress(done: int, total: int) -> None:
        cur_move = (done + 1) // 2
        tot_moves = (total + 1) // 2
        slot.progress(
            done / max(total, 1),
            text=f"Analyzing with Stockfish 19 (Depth {engine_depth})... Move {cur_move} of {tot_moves}",
        )

    try:
        result = predict_pgn(
            pgn_text=pgn_text,
            model=model,
            metadata=metadata,
            explainer=explainer,
            engine_depth=engine_depth,
            progress_callback=on_progress,
        )
    finally:
        slot.empty()

    if len(cache) >= 15:
        oldest_key = next(iter(cache))
        del cache[oldest_key]
    cache[cache_key] = result
    return result


def format_clock(sec: float) -> str:
    """Format seconds as M:SS."""
    if pd.isna(sec):
        return "—"
    sec_int = max(int(round(sec)), 0)
    return f"{sec_int // 60}:{sec_int % 60:02d}"


def _clean_player_name(raw_name: str, fallback: str) -> str:
    """Strip duplicated '(ELO)' suffix when using default sample game names."""
    if raw_name.startswith(f"{fallback} (") and raw_name.endswith(")"):
        return fallback
    return raw_name or fallback


def _extract_pgn_card_meta(game_item: dict[str, Any]) -> dict[str, str]:
    """Extract clean display fields (players, result, date, tc, moves) for game cards."""
    pgn = str(game_item.get("pgn", ""))

    def _hdr(tag: str, default: str = "") -> str:
        m = re.search(rf'^\[{tag}\s+"([^"]+)"\]', pgn, re.MULTILINE)
        return m.group(1) if m else default

    label_parts = [p.strip() for p in str(game_item.get("label", "")).split("|")]
    matchup = label_parts[0] if len(label_parts) >= 1 else f"{_hdr('White', 'White')} vs {_hdr('Black', 'Black')}"
    tc_str = label_parts[1] if len(label_parts) >= 2 else _hdr("TimeControl", "—")
    moves_raw = label_parts[2] if len(label_parts) >= 3 else ""
    moves_clean = moves_raw.replace("⚡", "").replace("🔧", "").strip()
    if moves_clean.endswith("m"):
        moves_clean = f"{moves_clean[:-1]} moves"

    date_str = _hdr("UTCDate") or _hdr("Date")
    date_str = date_str.replace(".", "-") if date_str and "?" not in date_str else ""
    result_str = _hdr("Result", "*")

    return {
        "matchup": matchup,
        "tc": tc_str,
        "moves": moves_clean,
        "date": date_str,
        "result": result_str,
    }


def _render_player_bar_html(
    name: str,
    elo: int | None,
    clock_str: str,
    color: str,
    is_active: bool,
) -> str:
    """Build a Chess.com-style player header/footer bar with optional rating and live clock."""
    safe_name = html.escape(name)
    elo_text = f"({elo})" if elo is not None else "(?)"
    square_bg = "#ffffff" if color == "white" else "#1f2937"
    clock_bg = "#1f2937" if is_active else "#f3f4f6"
    clock_fg = "#ffffff" if is_active else "#4b5563"
    bar_border = "2px solid #1f77b4" if is_active else "1px solid #e5e7eb"
    turn_badge = (
        '<span style="color:#1f77b4; font-size:0.82rem; font-weight:600; margin-left:6px;">● To move</span>'
        if is_active
        else ""
    )

    parts = [
        f'<div style="display:flex; justify-content:space-between; align-items:center; width:100%; '
        f'padding:8px 12px; margin:6px 0; border-radius:8px; background:#fafafa; border:{bar_border}; '
        f"font-family:-apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; box-sizing:border-box;\">",
        '<div style="display:flex; align-items:center; gap:8px; font-size:0.98rem;">',
        f'<span style="display:inline-block; width:14px; height:14px; border-radius:3px; '
        f'background:{square_bg}; border:1px solid #9ca3af;"></span>',
        f'<strong style="color:#111827;">{safe_name}</strong>',
        f'<span style="color:#6b7280; font-weight:500;">{elo_text}</span>',
        turn_badge,
        "</div>",
        f'<div style="background:{clock_bg}; color:{clock_fg}; padding:4px 11px; border-radius:6px; '
        f'font-family:ui-monospace, SFMono-Regular, Menlo, monospace; font-size:1.02rem; '
        f'font-weight:700; letter-spacing:0.3px;">⏱ {clock_str}</div>',
        "</div>",
    ]
    return "".join(parts)


def render_board_with_players_html(
    fen_before: str,
    move_san: str,
    reveal_move: bool,
    is_blunder: bool,
    flip_to_turn: bool,
    white_name: str,
    white_elo: int | None,
    white_clock: float,
    black_name: str,
    black_elo: int | None,
    black_clock: float,
) -> str:
    """Render a large chess board framed by top and bottom player+clock bars."""
    board = chess.Board(fen_before)
    white_to_move = board.turn == chess.WHITE
    orientation = board.turn if flip_to_turn else chess.WHITE

    arrows = []
    if reveal_move and move_san:
        try:
            move = board.parse_san(move_san)
            arrow_color = "#d62728cc" if is_blunder else "#1f77b4cc"
            arrows = [chess.svg.Arrow(move.from_square, move.to_square, color=arrow_color)]
        except ValueError:
            arrows = []

    svg = chess.svg.board(
        board=board,
        orientation=orientation,
        arrows=arrows,
        coordinates=True,
        size=560,
    )
    b64 = base64.b64encode(svg.encode("utf-8")).decode("utf-8")

    white_bar = _render_player_bar_html(
        name=white_name,
        elo=white_elo,
        clock_str=format_clock(white_clock),
        color="white",
        is_active=white_to_move,
    )
    black_bar = _render_player_bar_html(
        name=black_name,
        elo=black_elo,
        clock_str=format_clock(black_clock),
        color="black",
        is_active=(not white_to_move),
    )

    top_bar = black_bar if orientation == chess.WHITE else white_bar
    bottom_bar = white_bar if orientation == chess.WHITE else black_bar

    return (
        '<div style="width:100%; max-width:560px; margin:0 auto;">'
        f"{top_bar}"
        f'<img src="data:image/svg+xml;base64,{b64}" style="width:100%; display:block; border-radius:4px;" />'
        f"{bottom_bar}"
        "</div>"
    )


def plot_local_factors(breakdown_df: pd.DataFrame, move_header: str) -> plt.Figure:
    """Horizontal bar chart explaining what pushed blunder risk up or down."""
    df_plot = breakdown_df.iloc[::-1].copy()

    labels = []
    for _, r in df_plot.iterrows():
        feat = str(r["feature"])
        friendly = USER_FEATURE_LABELS.get(feat, str(r["label"]))
        if feat == "ply" and not pd.isna(r["value"]):
            val_str = f"Move {(int(r['value']) + 1) // 2}"
        elif pd.isna(r["value"]):
            val_str = "N/A"
        else:
            val_str = f"{r['value']:.2f}".rstrip("0").rstrip(".")
        labels.append(f"{friendly} ({val_str})")

    values = df_plot["shap_value"].to_numpy()
    colors = ["#d62728" if v > 0 else "#1f77b4" for v in values]

    fig, ax = plt.subplots(figsize=(6.8, 4.2), dpi=130)
    ax.barh(labels, values, color=colors, height=0.62, alpha=0.88)
    ax.axvline(0.0, color="#444444", linewidth=1.0)

    max_abs = max(float(np.max(np.abs(values))), 0.15)
    ax.set_xlim(-max_abs * 1.48, max_abs * 1.48)
    for idx, v in enumerate(values):
        offset = max_abs * 0.05
        ha = "left" if v >= 0 else "right"
        x_pos = v + offset if v >= 0 else v - offset
        ax.text(x_pos, idx, f"{v:+.2f}", va="center", ha=ha, fontsize=8.5, fontweight="bold")

    ax.set_xlabel("Impact on Blunder Risk (Red = Higher Risk, Blue = Lower Risk)", fontsize=9)
    ax.set_title(f"Why This Risk Score? — {move_header}", fontsize=10.5)
    ax.grid(True, axis="x", alpha=0.25)
    fig.tight_layout()
    return fig


def plot_elo_shap_drivers(
    drivers: list[dict[str, Any]],
    title: str,
    figsize: tuple[float, float] = (6.8, 3.8),
) -> plt.Figure:
    """Horizontal bar chart of SHAP ELO contributions (Green = +ELO, Red = -ELO)."""
    rev = list(reversed(drivers))
    labels = [f"{d['label']} ({d['value_str']})" for d in rev]
    values = np.array([float(d["shap_elo"]) for d in rev], dtype=np.float64)
    colors = ["#2ca02c" if v >= 0 else "#d62728" for v in values]

    fig, ax = plt.subplots(figsize=figsize, dpi=130)
    ax.barh(labels, values, color=colors, height=0.60, alpha=0.88)
    ax.axvline(0.0, color="#444444", linewidth=1.0)

    max_abs = max(float(np.max(np.abs(values))) if len(values) > 0 else 50.0, 25.0)
    ax.set_xlim(-max_abs * 1.45, max_abs * 1.45)
    for idx, v in enumerate(values):
        offset = max_abs * 0.05
        ha = "left" if v >= 0 else "right"
        x_pos = v + offset if v >= 0 else v - offset
        ax.text(x_pos, idx, f"{v:+.0f}", va="center", ha=ha, fontsize=8.5, fontweight="bold")

    ax.set_xlabel("SHAP Impact (Lichess ELO pts · Green = +ELO, Red = -ELO)", fontsize=8.2)
    ax.set_title(title, fontsize=10.2)
    ax.grid(True, axis="x", alpha=0.25)
    fig.tight_layout(pad=1.2)
    return fig


def plot_scouting_trend(
    per_game: list[dict[str, Any]],
    scouting_est: int,
    actual_avg: int | None,
    reveal_actual: bool,
    platform_label: str,
    calibrated: bool = True,
) -> plt.Figure:
    """Plot game-by-game estimated vs. actual ELO chronologically (adapts cleanly for 3, 5, or 10 games)."""
    chrono = list(reversed(per_game))
    n = len(chrono)
    is_dense = n > 6
    xs = np.arange(1, n + 1, dtype=np.float64)
    est_vals = np.array([float(g["est_elo"]) for g in chrono], dtype=np.float64)
    actual_vals = np.array(
        [float(g["actual_elo"]) if g.get("actual_elo") is not None else np.nan for g in chrono],
        dtype=np.float64,
    )
    has_actual_series = reveal_actual and bool(np.any(~np.isnan(actual_vals)))

    if is_dense:
        x_labels = [
            f"G{i}\n{g['color'][0]}" + ("\nNew" if i == n else "")
            for i, g in enumerate(chrono, start=1)
        ]
    else:
        x_labels = [
            f"G{i}\n({g['color'][0]}, {g['time_control']})"
            + ("\nLatest" if i == n else "")
            for i, g in enumerate(chrono, start=1)
        ]

    fig, ax = plt.subplots(figsize=(7.6 if is_dense else 7.2, 4.1), dpi=130)

    if has_actual_series:
        valid_m = ~np.isnan(actual_vals)
        ax.fill_between(
            xs[valid_m],
            est_vals[valid_m],
            actual_vals[valid_m],
            color="#94a3b8",
            alpha=0.14,
        )
        ax.plot(
            xs,
            actual_vals,
            color="#111827",
            linewidth=1.9,
            linestyle="-.",
            marker="s",
            markersize=4.8 if is_dense else 5.5,
            zorder=4,
            label=f"Actual Rating (Avg: {actual_avg})" if actual_avg is not None else "Actual Rating",
        )

    per_game_lbl = "Single-Game Est. (uncalibrated)" if calibrated else "Per-Game Estimate (Game-Avg)"
    scouting_lbl = (
        f"Calibrated Player Est. ({scouting_est})"
        if calibrated
        else f"Scouting Estimate ({scouting_est})"
    )

    ax.plot(
        xs,
        est_vals,
        color="#1f77b4",
        linewidth=2.2,
        marker="o",
        markersize=5.8 if is_dense else 7.0,
        zorder=5,
        label=per_game_lbl,
    )
    ax.axhline(
        scouting_est,
        color="#16a34a",
        linestyle="--",
        linewidth=1.7,
        alpha=0.92,
        label=scouting_lbl,
    )

    if reveal_actual and actual_avg is not None:
        ax.axhline(
            actual_avg,
            color="#111827",
            linestyle=":",
            linewidth=1.4,
            alpha=0.75,
        )

    est_font = 7.4 if is_dense else 8.4
    act_font = 7.0 if is_dense else 8.0
    for idx, (x, y_est) in enumerate(zip(xs, est_vals)):
        y_act = actual_vals[idx] if has_actual_series else np.nan
        est_offset = 9 if (np.isnan(y_act) or y_est >= y_act) else -14
        ax.annotate(
            f"{int(round(y_est))}",
            (x, y_est),
            textcoords="offset points",
            xytext=(0, est_offset),
            ha="center",
            fontsize=est_font,
            fontweight="bold",
            color="#1f77b4",
        )
        show_act_lbl = (not is_dense) or (idx in (0, n - 1)) or (idx % 2 == 0)
        if not np.isnan(y_act) and show_act_lbl:
            act_offset = -14 if y_est >= y_act else 9
            if abs(y_est - y_act) < 60:
                act_offset = -17 if est_offset > 0 else 12
            ax.annotate(
                f"{int(round(y_act))}",
                (x, y_act),
                textcoords="offset points",
                xytext=(0, act_offset),
                ha="center",
                fontsize=act_font,
                fontweight="bold",
                color="#374151",
            )

    all_y = list(est_vals) + [float(scouting_est)]
    if has_actual_series:
        all_y.extend(actual_vals[~np.isnan(actual_vals)].tolist())
    if reveal_actual and actual_avg is not None:
        all_y.append(float(actual_avg))

    y_span = max(max(all_y) - min(all_y), 180.0)
    y_min = max(200.0, min(all_y) - y_span * 0.24)
    y_max = max(all_y) + y_span * 0.28
    ax.set_ylim(y_min, y_max)

    right_pad = max(1.15, n * 0.22)
    ax.set_xlim(0.55 if is_dense else 0.65, n + right_pad)

    badge_x = n + (0.24 if is_dense else 0.18)
    est_badge_y = float(scouting_est)
    act_badge_y = float(actual_avg) if (reveal_actual and actual_avg is not None) else None

    if act_badge_y is not None and abs(est_badge_y - act_badge_y) < y_span * 0.13:
        shift = y_span * 0.08
        if est_badge_y >= act_badge_y:
            est_badge_y += shift
            act_badge_y -= shift
        else:
            est_badge_y -= shift
            act_badge_y += shift

    ax.text(
        badge_x,
        est_badge_y,
        f"Est: {scouting_est}",
        va="center",
        ha="left",
        fontsize=8.2 if is_dense else 8.5,
        fontweight="bold",
        color="#ffffff",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#16a34a", edgecolor="none"),
    )
    if act_badge_y is not None and actual_avg is not None:
        ax.text(
            badge_x,
            act_badge_y,
            f"Actual: {actual_avg}",
            va="center",
            ha="left",
            fontsize=8.2 if is_dense else 8.5,
            fontweight="bold",
            color="#ffffff",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#111827", edgecolor="none"),
        )

    ax.set_xticks(xs)
    ax.set_xticklabels(x_labels, fontsize=7.6 if is_dense else 8.4)
    ax.set_ylabel(f"Rating ({platform_label} scale)", fontsize=9.2)
    ax.set_title("Single-Game Estimates vs. Calibrated Player Rating (Oldest → Latest)", fontsize=9.8)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper left", fontsize=7.8, frameon=True)
    fig.tight_layout(pad=1.2)
    return fig


def plot_game_timeline(
    moves_df: pd.DataFrame,
    selected_ply: int,
    risk_tiers: dict[str, float],
    reveal_actual: bool,
) -> plt.Figure:
    """Plot pre-move Blunder Risk % and White Win% across chess move numbers."""
    fig, (ax1, ax2) = plt.subplots(
        2,
        1,
        figsize=(11.5, 5.2),
        dpi=130,
        sharex=True,
        gridspec_kw={"height_ratios": [2.2, 1.0]},
    )

    move_axis = (moves_df["ply"].to_numpy(dtype=np.float64) + 1.0) / 2.0
    selected_x = (selected_ply + 1.0) / 2.0

    probs_pct = moves_df["blunder_prob"].to_numpy() * 100.0
    max_y = max(55.0, float(np.nanmax(probs_pct)) + 8.0 if np.any(~np.isnan(probs_pct)) else 55.0)

    ax1.axhspan(0, risk_tiers["low_max"] * 100, color="#2ca02c", alpha=0.07)
    ax1.axhspan(
        risk_tiers["low_max"] * 100,
        risk_tiers["elevated_max"] * 100,
        color="#e6b800",
        alpha=0.08,
    )
    ax1.axhspan(
        risk_tiers["elevated_max"] * 100,
        risk_tiers["high_max"] * 100,
        color="#ff7f0e",
        alpha=0.09,
    )
    ax1.axhspan(risk_tiers["high_max"] * 100, max_y, color="#d62728", alpha=0.09)

    ax1.plot(
        move_axis,
        probs_pct,
        color="#1f77b4",
        linewidth=2.0,
        marker="o",
        markersize=3.5,
        label="Predicted Blunder Risk (Pre-Move)",
    )

    if reveal_actual:
        blunder_mask = (moves_df["is_blunder"] == 1) & (moves_df["is_eligible"])
        if blunder_mask.any():
            ax1.scatter(
                move_axis[blunder_mask],
                probs_pct[blunder_mask],
                color="#d62728",
                marker="*",
                s=160,
                zorder=5,
                label="Actual Blunder (≥20% Win% drop)",
            )

    ax1.axvline(selected_x, color="#111111", linestyle="--", linewidth=1.3, alpha=0.8)
    ax1.set_ylim(0, max_y)
    ax1.set_ylabel("Blunder Risk (%)", fontsize=10)
    ax1.set_title("Game Summary — Pre-Move Blunder Risk & Win Probability", fontsize=11.5)
    ax1.grid(True, alpha=0.25)
    ax1.legend(loc="upper left", fontsize=8.5, frameon=True)

    white_win = np.where(
        moves_df["turn"] == "white",
        moves_df["win_before"],
        100.0 - moves_df["win_before"],
    )
    ax2.axhline(50.0, color="#888888", linestyle=":", linewidth=1.0)
    ax2.fill_between(move_axis, 50.0, white_win, where=(white_win >= 50.0), color="#d9d9d9", alpha=0.6)
    ax2.fill_between(move_axis, 50.0, white_win, where=(white_win < 50.0), color="#4a4a4a", alpha=0.35)
    ax2.plot(move_axis, white_win, color="#333333", linewidth=1.4)
    ax2.axvline(selected_x, color="#111111", linestyle="--", linewidth=1.3, alpha=0.8)
    ax2.set_ylim(0, 100)
    ax2.set_ylabel("White Win%", fontsize=9.5)
    ax2.set_xlabel("Move Number", fontsize=10)
    ax2.grid(True, alpha=0.25)

    fig.tight_layout()
    return fig


def _render_depth_picker(key_suffix: str, has_stockfish: bool) -> int:
    """Render a spacious Stockfish 19 depth selector inside the single-game picker views."""
    options = [
        "Deep — Depth 18 (Recommended · ~8–12s)",
        "Fast — Depth 14 (~2–4s)",
    ]
    current_depth = int(st.session_state.get("pref_engine_depth", 18))
    default_idx = 0 if current_depth == 18 else 1

    choice = st.selectbox(
        "Stockfish 19 analysis depth (for unanalyzed games):",
        options,
        index=default_idx,
        key=f"depth_picker_{key_suffix}",
        filter_mode=None,
    )
    depth = 18 if "18" in choice else 14
    st.session_state["pref_engine_depth"] = depth

    if not has_stockfish:
        st.warning(
            "Stockfish executable not found in `engines/`. Only pre-analyzed PGNs can run without it."
        )
    return depth


def _render_game_cards(
    games: list[dict[str, Any]],
    mode_name: str,
    engine_depth: int,
    source_prefix: str,
) -> None:
    """Display fetched games as spacious cards with an explicit Analyze button per game."""
    progress_slot = st.empty()
    error_slot = st.empty()

    st.caption(
        f"Found **{len(games)}** recent games. Pick any game below to run blunder risk & ELO analysis:"
    )

    for idx, g in enumerate(games):
        meta = _extract_pgn_card_meta(g)
        status_badge = (
            "⚡ Instant (already analyzed)"
            if g.get("has_evals")
            else f"🔧 Stockfish 19 · Depth {engine_depth}"
        )

        with st.container(border=True):
            info_col, badge_col, btn_col = st.columns([3.4, 1.8, 1.0], vertical_alignment="center")

            with info_col:
                st.markdown(f"**{meta['matchup']}**")
                sub_items = [
                    x
                    for x in [
                        f"⏱ {meta['tc']}",
                        meta["moves"],
                        f"Result: {meta['result']}",
                        meta["date"],
                    ]
                    if x
                ]
                st.caption(" · ".join(sub_items))

            with badge_col:
                st.caption(status_badge)

            with btn_col:
                if st.button(
                    "Analyze",
                    key=f"analyze_{source_prefix}_{idx}_{g['id']}",
                    type="primary",
                ):
                    try:
                        res = run_pgn_prediction_with_progress(
                            g["pgn"],
                            engine_depth=engine_depth,
                            progress_slot=progress_slot,
                        )
                        st.session_state["loaded_by_mode"][mode_name] = {
                            "key": f"{source_prefix}::{g['id']}::d{engine_depth}",
                            "result": res,
                        }
                        st.rerun()
                    except (ValueError, FileNotFoundError) as exc:
                        error_slot.error(str(exc))


def render_lichess_picker(has_stockfish: bool) -> None:
    """Full-width Lichess game browser (uses fixed widget keys so inputs submit on first click)."""
    st.markdown("### Load a Game from Lichess")
    st.caption(
        "Paste any Lichess game link or search a player's recent games. "
        "Already-analyzed games load instantly; unanalyzed games are evaluated with Stockfish 19."
    )

    depth_col, _ = st.columns([1.4, 2.0])
    with depth_col:
        engine_depth = _render_depth_picker("lichess", has_stockfish)

    mode_options = ["🔗 By Game Link", "👤 By Username"]
    st.session_state.setdefault(
        "lichess_search_mode_widget",
        st.session_state.get("lichess_search_mode", mode_options[0]),
    )
    search_mode = st.radio(
        "Search method",
        mode_options,
        horizontal=True,
        key="lichess_search_mode_widget",
        label_visibility="collapsed",
    )
    st.session_state["lichess_search_mode"] = search_mode

    if search_mode == "🔗 By Game Link":
        st.session_state.setdefault("lichess_url_input", "")
        with st.form("lichess_url_main_form", border=True):
            c_in, c_btn = st.columns([4.0, 1.2], vertical_alignment="bottom")
            url_input = c_in.text_input(
                "Lichess Game URL or ID",
                placeholder="https://lichess.org/1VNzqXDD",
                key="lichess_url_input",
            )
            submitted = c_btn.form_submit_button("Analyze Game", type="primary")

        progress_slot = st.empty()
        if submitted:
            if not url_input.strip():
                st.warning("Please paste a Lichess game link or 8-character ID.")
            else:
                try:
                    with st.spinner("Fetching game from Lichess..."):
                        li_game = fetch_lichess_game_by_url(url_input)
                    res = run_pgn_prediction_with_progress(
                        li_game["pgn"],
                        engine_depth=engine_depth,
                        progress_slot=progress_slot,
                    )
                    st.session_state["loaded_by_mode"]["Lichess"] = {
                        "key": f"lichess_url::{li_game['id']}::d{engine_depth}",
                        "result": res,
                    }
                    st.rerun()
                except (ValueError, FileNotFoundError) as exc:
                    st.error(str(exc))
    else:
        st.session_state.setdefault(
            "lichess_user_input",
            st.session_state.get("lichess_last_user", ""),
        )
        with st.form("lichess_user_main_form", border=True):
            c_in, c_btn = st.columns([4.0, 1.2], vertical_alignment="bottom")
            li_user = c_in.text_input(
                "Lichess Username",
                placeholder="e.g. DrNykterstein",
                key="lichess_user_input",
            )
            submitted = c_btn.form_submit_button("Find Games", type="primary")

        if submitted:
            try:
                with st.spinner(f"Fetching recent Lichess games for '{li_user.strip()}'..."):
                    games = fetch_lichess_user_games(li_user)
                st.session_state["lichess_last_user"] = li_user.strip()
                st.session_state["lichess_user_games"] = games
            except ValueError as exc:
                st.error(str(exc))

        li_games = st.session_state.get("lichess_user_games", [])
        if li_games:
            _render_game_cards(li_games, "Lichess", engine_depth, "lichess_user")


def render_chesscom_picker(has_stockfish: bool) -> None:
    """Full-width Chess.com game browser (fixed widget key so username submits on first click)."""
    st.markdown("### Load a Game from Chess.com")
    st.caption(
        "Search any Chess.com username to browse recent Bullet, Blitz, and Rapid games, "
        "then pick the exact game you want Stockfish 19 to analyze."
    )

    depth_col, _ = st.columns([1.4, 2.0])
    with depth_col:
        engine_depth = _render_depth_picker("chesscom", has_stockfish)

    st.session_state.setdefault(
        "chesscom_user_input",
        st.session_state.get("chesscom_last_user", ""),
    )
    with st.form("chesscom_main_form", border=True):
        c_user, c_btn = st.columns([4.0, 1.2], vertical_alignment="bottom")
        cc_user = c_user.text_input(
            "Chess.com Username",
            placeholder="e.g. Hikaru",
            key="chesscom_user_input",
        )
        submitted = c_btn.form_submit_button("Find Games", type="primary")

    if submitted:
        try:
            with st.spinner(f"Fetching recent Chess.com games for '{cc_user.strip()}'..."):
                games = fetch_chesscom_user_games(cc_user)
            st.session_state["chesscom_last_user"] = cc_user.strip()
            st.session_state["chesscom_user_games"] = games
        except ValueError as exc:
            st.error(str(exc))

    cc_games = st.session_state.get("chesscom_user_games", [])
    if cc_games:
        _render_game_cards(cc_games, "Chess.com", engine_depth, "chesscom")


def render_pgn_picker(has_stockfish: bool) -> None:
    """Full-width PGN input workspace."""
    st.markdown("### Paste a Chess Game (PGN)")
    st.caption(
        "Paste any standard PGN from Lichess, Chess.com, or another platform. "
        "If engine evaluations are missing, Stockfish 19 will analyze the game automatically."
    )

    st.session_state.setdefault(
        "pasted_pgn_input",
        st.session_state.get("pasted_pgn_draft", ""),
    )
    with st.container(border=True):
        c_depth, _ = st.columns([1.6, 2.4])
        with c_depth:
            engine_depth = _render_depth_picker("pgn", has_stockfish)

        pgn_text = st.text_area(
            "PGN Text",
            height=260,
            key="pasted_pgn_input",
            placeholder='[Event "Rated Blitz game"]\n[White "Player1"]\n[Black "Player2"]\n[WhiteElo "1650"]\n[BlackElo "1640"]\n[TimeControl "180+2"]\n\n1. e4 e5 2. Nf3 Nc6 ...',
        )
        st.session_state["pasted_pgn_draft"] = pgn_text

        c_btn, _ = st.columns([1.2, 3.0])
        analyze_clicked = c_btn.button("Analyze PGN", type="primary")

    progress_slot = st.empty()
    if analyze_clicked:
        if not pgn_text.strip():
            st.warning("Please paste a PGN above before clicking Analyze.")
        else:
            try:
                pgn_digest = hashlib.md5(pgn_text.strip().encode("utf-8")).hexdigest()[:12]
                res = run_pgn_prediction_with_progress(
                    pgn_text,
                    engine_depth=engine_depth,
                    progress_slot=progress_slot,
                )
                st.session_state["loaded_by_mode"]["Paste PGN"] = {
                    "key": f"pgn::{pgn_digest}::d{engine_depth}",
                    "result": res,
                }
                st.rerun()
            except (ValueError, FileNotFoundError) as exc:
                st.error(str(exc))


def _render_guess_the_elo_section(
    elo_pred: dict[str, Any],
    info: dict[str, Any],
    reveal_actual: bool,
    white_name: str,
    black_name: str,
    key_hash: str,
) -> None:
    """Render the dedicated Guess the ELO panel with SHAP explanation for a single game."""
    st.divider()
    st.markdown("#### 🎯 Guess the ELO — Game-Level Rating Estimate")

    if not elo_pred or not elo_pred.get("available", False):
        reason = elo_pred.get("reason", "Rating estimate unavailable for this game.") if elo_pred else ""
        st.info(reason or "Rating estimate unavailable for this game.")
        return

    scale_lbl = str(elo_pred.get("scale_label", "Lichess"))
    stats = elo_pred.get("summary_stats", {})

    actual_w = int(info.get("display_white_elo", info["white_elo"]))
    actual_b = int(info.get("display_black_elo", info["black_elo"]))
    actual_avg = int(round(0.5 * (actual_w + actual_b)))

    est_w = int(elo_pred["white_elo"])
    est_b = int(elo_pred["black_elo"])
    est_avg = int(elo_pred["game_avg_elo"])

    st.caption(
        f"Predicted strictly from gameplay, opening book depth, positional markers, and clock discipline "
        f"(zero rating inputs · **{scale_lbl} scale**)."
    )

    left_col, right_col = st.columns([1.0, 1.25], gap="large")

    with left_col:
        with st.container(border=True):
            c1, c2, c3 = st.columns(3)
            if reveal_actual:
                c1.metric(
                    "Game Avg Est.",
                    f"{est_avg}",
                    f"Actual {actual_avg} ({est_avg - actual_avg:+d})",
                    delta_color="off",
                )
                c2.metric(
                    f"⬜ {white_name[:12]}",
                    f"{est_w}",
                    f"Actual {actual_w} ({est_w - actual_w:+d})",
                    delta_color="off",
                )
                c3.metric(
                    f"⬛ {black_name[:12]}",
                    f"{est_b}",
                    f"Actual {actual_b} ({est_b - actual_b:+d})",
                    delta_color="off",
                )
            else:
                c1.metric("Game Avg Est.", f"{est_avg}", "Actual hidden", delta_color="off")
                c2.metric(f"⬜ {white_name[:12]}", f"{est_w}", "?", delta_color="off")
                c3.metric(f"⬛ {black_name[:12]}", f"{est_b}", "?", delta_color="off")

            st.divider()
            book_plies = int(stats.get("book_plies", 0))
            w_acc = stats.get("white_acc", np.nan)
            b_acc = stats.get("black_acc", np.nan)
            w_acpl = stats.get("white_acpl", np.nan)
            b_acpl = stats.get("black_acpl", np.nan)

            s1, s2 = st.columns(2)
            s1.markdown(
                f"**White Gameplay**  \n"
                f"Accuracy: `{w_acc:.1f}%` · ACPL: `{w_acpl:.0f}`"
                if not (pd.isna(w_acc) or pd.isna(w_acpl))
                else "**White Gameplay**  \nN/A"
            )
            s2.markdown(
                f"**Black Gameplay**  \n"
                f"Accuracy: `{b_acc:.1f}%` · ACPL: `{b_acpl:.0f}`"
                if not (pd.isna(b_acc) or pd.isna(b_acpl))
                else "**Black Gameplay**  \nN/A"
            )
            st.caption(
                f"📖 ECO Opening Book Depth: **{book_plies} half-moves** ({(book_plies + 1) // 2} moves)"
                + (
                    " · Converted from Lichess model scale to Chess.com scale."
                    if scale_lbl == "Chess.com"
                    else ""
                )
            )
            if not reveal_actual:
                st.caption("Tip: Enable **Reveal** in the sidebar to compare against actual ratings.")

    with right_col:
        persp = st.radio(
            "SHAP rating explanation perspective:",
            ["Game Average", f"White ({white_name[:14]})", f"Black ({black_name[:14]})"],
            horizontal=True,
            key=f"elo_shap_persp_{key_hash}",
            label_visibility="collapsed",
        )
        if persp == "Game Average":
            drivers = elo_pred.get("game_drivers", [])
            chart_title = "Why This Rating Estimate? — Game Average"
        elif persp.startswith("White"):
            drivers = elo_pred.get("white_drivers", [])
            chart_title = f"Why This Rating Estimate? — {white_name} (White)"
        else:
            drivers = elo_pred.get("black_drivers", [])
            chart_title = f"Why This Rating Estimate? — {black_name} (Black)"

        if drivers:
            elo_fig = plot_elo_shap_drivers(drivers, chart_title)
            st.pyplot(elo_fig)
            plt.close(elo_fig)


def render_analysis_view(
    result: dict[str, Any],
    active_game_key: str,
    risk_tiers: dict[str, float],
    reveal_actual: bool,
    flip_to_turn: bool,
) -> None:
    """Render the full single-game analysis UI (board, risk panel, factors, Guess the ELO, timeline)."""
    moves_df: pd.DataFrame = result["moves_df"]
    shap_vals: np.ndarray = result["shap_values"]
    features: list[str] = result["features"]
    info: dict[str, Any] = result["game_info"]
    elo_pred: dict[str, Any] = result.get("elo_prediction", {})

    ply_options = moves_df["ply"].astype(int).tolist()
    eligible_df = moves_df[moves_df["is_eligible"]]

    riskiest_ply = (
        int(eligible_df.loc[eligible_df["blunder_prob"].idxmax(), "ply"])
        if not eligible_df.empty
        else ply_options[0]
    )
    blunder_plies = moves_df.loc[
        (moves_df["is_blunder"] == 1) & (moves_df["is_eligible"]), "ply"
    ].astype(int).tolist()

    key_hash = hashlib.md5(active_game_key.encode("utf-8")).hexdigest()[:12]
    slider_key = f"move_slider_{key_hash}"

    if st.session_state.get("active_game_key") != active_game_key:
        old_slider_key = st.session_state.get("active_slider_key")
        if old_slider_key and old_slider_key in st.session_state:
            del st.session_state[old_slider_key]
        st.session_state["active_game_key"] = active_game_key
        st.session_state["active_slider_key"] = slider_key
        st.session_state[slider_key] = ply_options[0]
    elif slider_key not in st.session_state:
        st.session_state[slider_key] = ply_options[0]

    slider_label_map: dict[int, str] = {
        int(r["ply"]): f"Move {int(r['move_num'])} ({'White' if r['turn'] == 'white' else 'Black'})"
        for _, r in moves_df.iterrows()
    }
    move_display_map: dict[int, str] = {
        int(r["ply"]): (str(r["move_label"]) if reveal_actual else slider_label_map[int(r["ply"])])
        for _, r in moves_df.iterrows()
    }

    def step_move(delta: int) -> None:
        cur = int(st.session_state[slider_key])
        idx = ply_options.index(cur) if cur in ply_options else 0
        next_idx = int(np.clip(idx + delta, 0, len(ply_options) - 1))
        st.session_state[slider_key] = ply_options[next_idx]

    def jump_to_move(target_ply: int) -> None:
        st.session_state[slider_key] = int(target_ply)

    def jump_next_blunder() -> None:
        if not blunder_plies:
            return
        cur = int(st.session_state[slider_key])
        later = [p for p in blunder_plies if p > cur]
        st.session_state[slider_key] = int(later[0] if later else blunder_plies[0])

    # === SECTION 1: HERO — LARGE BOARD + COMPACT CONTROLS (LEFT) & RISK PANEL (RIGHT) ===
    board_col, risk_col = st.columns([1.25, 1.0], gap="large")

    with board_col:
        b1, b2, b3, b4 = st.columns(4)
        b1.button("⬅️ Prev", on_click=step_move, args=(-1,))
        b2.button("Next ➡️", on_click=step_move, args=(1,))
        b3.button("🔥 Riskiest", on_click=jump_to_move, args=(riskiest_ply,))
        b4.button(
            "💥 Next Blunder",
            on_click=jump_next_blunder,
            disabled=(not reveal_actual or len(blunder_plies) == 0),
        )

        if len(ply_options) >= 2:
            selected_ply = int(
                st.select_slider(
                    "Select Move",
                    options=ply_options,
                    format_func=lambda p: slider_label_map[p],
                    key=slider_key,
                    label_visibility="collapsed",
                )
            )
        else:
            selected_ply = ply_options[0]

        row_idx = int(moves_df.index[moves_df["ply"] == selected_ply][0])
        row = moves_df.loc[row_idx]
        turn_title = "White" if row["turn"] == "white" else "Black"
        move_num = int(row["move_num"])
        move_header = (
            f"Move {move_num} ({turn_title} to move)"
            if not reveal_actual
            else f"{row['move_label']} ({turn_title})"
        )

        has_clocks = bool(info.get("has_clocks", True))
        if not has_clocks:
            white_clock = np.nan
            black_clock = np.nan
        elif row["turn"] == "white":
            white_clock = float(row["clock_before_sec"])
            black_clock = float(row["opponent_clock_sec"])
        else:
            black_clock = float(row["clock_before_sec"])
            white_clock = float(row["opponent_clock_sec"])

        white_name = _clean_player_name(str(info.get("white", "White")), "White")
        black_name = _clean_player_name(str(info.get("black", "Black")), "Black")
        display_w_elo: int | None = (
            int(info.get("display_white_elo", info["white_elo"])) if reveal_actual else None
        )
        display_b_elo: int | None = (
            int(info.get("display_black_elo", info["black_elo"])) if reveal_actual else None
        )

        board_html = render_board_with_players_html(
            fen_before=str(row["fen_before"]),
            move_san=str(row["move_san"]),
            reveal_move=reveal_actual,
            is_blunder=bool(row["is_blunder"] == 1),
            flip_to_turn=flip_to_turn,
            white_name=white_name,
            white_elo=display_w_elo,
            white_clock=white_clock,
            black_name=black_name,
            black_elo=display_b_elo,
            black_clock=black_clock,
        )
        st.markdown(board_html, unsafe_allow_html=True)

    with risk_col:
        st.markdown(f"#### Pre-Move Risk — {move_header}")

        if row["is_eligible"]:
            prob_pct = 100.0 * float(row["blunder_prob"])
            st.markdown(f"## {row['risk_emoji']} **{prob_pct:.1f}%** — {row['risk_tier']}")
        else:
            st.markdown("## ⚪ **Outside Model Range**")
            st.caption(
                "Blunder risk is only evaluated when the player has at least 20% Win% before moving."
            )

        win_before_val = float(row["win_before"])
        st.markdown(f"**{turn_title} Win% Before Move:** `{win_before_val:.1f}%`")
        st.progress(int(np.clip(round(win_before_val), 0, 100)))

        if reveal_actual:
            win_delta = -float(row["win_prob_loss"])
            if abs(win_delta) < 0.05:
                win_delta = 0.0
            if row["is_blunder"] == 1:
                st.error(
                    f"**Actual Outcome:** Played **{row['move_san']}** — **BLUNDER** "
                    f"(Win% dropped by **{row['win_prob_loss']:.1f}%**, "
                    f"from {row['win_before']:.1f}% → {row['win_after']:.1f}%)."
                )
            else:
                st.success(
                    f"**Actual Outcome:** Played **{row['move_san']}** — **No Blunder** "
                    f"(Win% change: {win_delta:+.1f}%, "
                    f"{row['win_before']:.1f}% → {row['win_after']:.1f}%)."
                )

        if not info.get("has_clocks", True):
            st.warning(
                "No clock timestamps found in this game — assuming neutral clock state (time pressure not measured)."
            )

        st.divider()

        peak_risk = float(eligible_df["blunder_prob"].max()) if not eligible_df.empty else np.nan
        high_risk_cnt = int((eligible_df["blunder_prob"] >= risk_tiers["elevated_max"]).sum())
        total_full_moves = (int(moves_df["ply"].max()) + 1) // 2
        riskiest_label = move_display_map.get(riskiest_ply, "")

        st.markdown("##### Game Highlights")
        m1, m2, m3 = st.columns(3)
        m1.metric(
            "Peak Risk",
            f"{100.0 * peak_risk:.1f}%" if not np.isnan(peak_risk) else "—",
            riskiest_label,
        )
        m2.metric("High-Risk Moves", f"{high_risk_cnt}", "≥25% risk")
        m3.metric(
            "Actual Blunders",
            f"{len(blunder_plies)}" if reveal_actual else "Hidden",
            f"{total_full_moves} moves",
        )

        eval_src = info.get("eval_source", "")
        meta_notes = []
        if eval_src:
            meta_notes.append(f"Evaluation: {eval_src}")
        if info.get("elo_calibrated", False) and reveal_actual:
            meta_notes.append(
                f"Chess.com ratings mapped to Lichess scale for blunder inference "
                f"({info['display_white_elo']}→{info['white_elo']}, "
                f"{info['display_black_elo']}→{info['black_elo']})"
            )
        if meta_notes:
            st.caption(" · ".join(meta_notes))

        st.divider()
        st.markdown(
            "**Risk Levels:**  \n"
            "🟢 **Low** (`0%–10%`) · 🟡 **Elevated** (`10%–25%`) · "
            "🟠 **High** (`25%–40%`) · 🔴 **Critical** (`40%+`)"
        )

    # === SECTION 2: RISK EXPLANATION GRAPH + EXPANDABLE MOVES TABLE ===
    st.divider()
    explain_col, table_col = st.columns([1.2, 1.0], gap="large")

    with explain_col:
        st.markdown("#### What Drives This Risk?")
        if row["is_eligible"]:
            breakdown = get_move_shap_breakdown(shap_vals[row_idx], row, features, top_k=8)
            shap_fig = plot_local_factors(breakdown, move_header)
            st.pyplot(shap_fig)
            plt.close(shap_fig)
        else:
            st.info(
                "Risk breakdown is unavailable for this move because the position is already below 20% Win%."
            )

    with table_col:
        st.markdown("#### Full Game Move Log")
        with st.expander("📋 Open Move-by-Move Table", expanded=False):
            move_col_vals = (
                moves_df["move_label"]
                if reveal_actual
                else [
                    f"{int(m)}. White" if t == "white" else f"{int(m)}... Black"
                    for m, t in zip(moves_df["move_num"], moves_df["turn"])
                ]
            )
            clock_col_vals = (
                ["—"] * len(moves_df)
                if not info.get("has_clocks", True)
                else moves_df["clock_before_sec"].apply(format_clock)
            )
            display_df = pd.DataFrame(
                {
                    "Move": move_col_vals,
                    "Win% Before": moves_df["win_before"].round(1),
                    "Clock": clock_col_vals,
                    "Risk %": (moves_df["blunder_prob"] * 100.0).round(1),
                    "Level": moves_df["risk_emoji"] + " " + moves_df["risk_tier"],
                }
            )
            if reveal_actual:
                display_df["Win% Loss"] = moves_df["win_prob_loss"].round(1)
                display_df["Blunder"] = np.where(moves_df["is_blunder"] == 1, "💥 Yes", "No")

            st.dataframe(display_df, hide_index=True)

    # === SECTION 3: GUESS THE ELO (GAME-LEVEL MODEL + SHAP) ===
    _render_guess_the_elo_section(
        elo_pred=elo_pred,
        info=info,
        reveal_actual=reveal_actual,
        white_name=white_name,
        black_name=black_name,
        key_hash=key_hash,
    )

    # === SECTION 4: FULL GAME SUMMARY TIMELINE (AT THE BOTTOM) ===
    st.divider()
    st.markdown("#### Full Game Summary")
    timeline_fig = plot_game_timeline(moves_df, selected_ply, risk_tiers, reveal_actual)
    st.pyplot(timeline_fig)
    plt.close(timeline_fig)


def _run_player_scouting_pipeline(
    platform: str,
    username: str,
    n_games: int,
    engine_depth: int,
    prefer_analyzed: bool,
    has_stockfish: bool,
    progress_slot: Any,
) -> dict[str, Any]:
    """Fetch a player's recent games, evaluate missing evals with Stockfish, and aggregate ELO + SHAP."""
    progress_slot.progress(0.05, text=f"Fetching up to {n_games} recent {platform} games for '{username}'...")
    if platform == "Lichess":
        raw_games = fetch_lichess_user_games_for_elo(
            username=username,
            n_games=n_games,
            prefer_analyzed=prefer_analyzed,
        )
    else:
        raw_games = fetch_chesscom_user_games(
            username=username,
            max_games=n_games,
            min_plies=10,
        )

    user_lower = username.strip().lower()
    entries: list[dict[str, Any]] = []
    base_times: list[int] = []
    skipped_no_engine = 0
    total_games = len(raw_games)

    for idx, g in enumerate(raw_games):
        base_frac = 0.10 + 0.85 * (idx / max(total_games, 1))
        step_span = 0.85 / max(total_games, 1)

        info, raw_df = parse_pgn_to_raw_df(g["pgn"])
        if len(raw_df) < 10:
            continue

        if info["needs_engine"]:
            if not has_stockfish:
                skipped_no_engine += 1
                continue

            def _on_move_progress(done: int, total: int, i: int = idx) -> None:
                frac = base_frac + step_span * (done / max(total, 1))
                progress_slot.progress(
                    min(frac, 0.98),
                    text=(
                        f"Game {i + 1}/{total_games} — Running Stockfish 19 (Depth {engine_depth})... "
                        f"Move {(done + 1) // 2} of {(total + 1) // 2}"
                    ),
                )

            raw_df = evaluate_raw_game_df(
                raw_df,
                depth=engine_depth,
                progress_callback=_on_move_progress,
            )
            eval_source = f"Stockfish (d{engine_depth})"
        else:
            progress_slot.progress(
                min(base_frac + step_span * 0.6, 0.98),
                text=f"Game {idx + 1}/{total_games} — Extracting features & SHAP (pre-analyzed)...",
            )
            eval_source = "Lichess evals ⚡"

        base_t = int(info.get("base_time_sec", 300))
        is_cc = (platform == "Chess.com") or bool(info.get("elo_calibrated", False))
        converter = (
            (lambda val, bt=base_t: convert_lichess_to_chesscom_elo(val, bt)) if is_cc else None
        )
        scale_lbl = "Chess.com" if is_cc else "Lichess"

        elo_res = predict_elo_for_game(
            raw_game_df=raw_df,
            scale_converter=converter,
            scale_label=scale_lbl,
            top_k_drivers=6,
        )
        if not elo_res.get("available", False):
            continue

        w_name = str(info.get("white", g.get("white_name", "White")))
        b_name = str(info.get("black", g.get("black_name", "Black")))
        if w_name.lower() == user_lower:
            user_side = "white"
        elif b_name.lower() == user_lower:
            user_side = "black"
        elif user_lower in w_name.lower():
            user_side = "white"
        elif user_lower in b_name.lower():
            user_side = "black"
        else:
            user_side = "white"

        actual_elo = (
            info.get("display_white_elo") if user_side == "white" else info.get("display_black_elo")
        )
        opp_name = b_name if user_side == "white" else w_name
        opp_elo = (
            info.get("display_black_elo") if user_side == "white" else info.get("display_white_elo")
        )

        entries.append(
            {
                "game_id": g.get("id", info.get("game_id", f"G{idx + 1}")),
                "user_side": user_side,
                "actual_elo": int(actual_elo) if actual_elo is not None else None,
                "opponent_name": opp_name,
                "opponent_elo": int(opp_elo) if opp_elo is not None else None,
                "time_control": g.get("tc_str", info.get("time_control", "—")),
                "result": g.get("result", info.get("result", "*")),
                "eval_source": eval_source,
                "elo_res": elo_res,
            }
        )
        base_times.append(base_t)

    progress_slot.empty()

    if not entries:
        if skipped_no_engine > 0:
            raise ValueError(
                "These games require Stockfish analysis, but no Stockfish binary was found in `engines/`. "
                "For Lichess, try a player with analyzed games or install Stockfish."
            )
        raise ValueError(f"Could not analyze any eligible games (≥5 moves) for '{username}'.")

    dom_base_t = int(round(float(np.median(base_times)))) if base_times else 300
    is_cc_player = (platform == "Chess.com") or any(
        e["elo_res"].get("scale_label") == "Chess.com" for e in entries
    )
    player_converter = (
        (lambda val, bt=dom_base_t: convert_lichess_to_chesscom_elo(val, bt))
        if is_cc_player
        else None
    )

    report = aggregate_player_elo_analysis(
        game_entries=entries,
        username=username.strip(),
        platform_label=platform,
        scale_converter=player_converter,
        top_k_drivers=8,
    )
    report["skipped_no_engine"] = skipped_no_engine
    return report


def render_player_scouting_view(has_stockfish: bool) -> None:
    """Full-width Multi-Game Player Rating & SHAP Scouting Report view (3, 5, or 10 games)."""
    st.markdown("### 🔎 Player Rating Scouting")
    st.caption(
        "Estimate a player's playing strength across 3, 5, or 10 recent games using "
        "**Two-Stage Ridge-Calibrated Stacking** over our 2D-balanced LightGBM v3 model "
        "(900 unseen players: R² = 0.845, MAE = 162) plus a recurring SHAP strengths & weaknesses report."
    )

    game_count_options = list(SCOUT_GAME_COUNT_MAP.keys())
    depth_options = list(SCOUT_DEPTH_MAP.keys())

    # Restore saved widget values safely (validating against current option lists)
    st.session_state.setdefault(
        "scout_platform_input",
        st.session_state.get("scout_platform", "Lichess"),
    )
    st.session_state.setdefault(
        "scout_username_input",
        st.session_state.get("scout_last_user", ""),
    )
    if st.session_state.get("scout_n_games_input") not in game_count_options:
        saved_n = st.session_state.get("scout_n_games_saved", game_count_options[0])
        st.session_state["scout_n_games_input"] = (
            saved_n if saved_n in game_count_options else game_count_options[0]
        )
    if st.session_state.get("scout_depth_input") not in depth_options:
        saved_d = st.session_state.get("scout_depth_saved", depth_options[0])
        st.session_state["scout_depth_input"] = (
            saved_d if saved_d in depth_options else depth_options[0]
        )
    st.session_state.setdefault(
        "scout_prefer_analyzed_input",
        st.session_state.get("scout_prefer_analyzed_saved", True),
    )

    with st.form("player_scouting_form", border=True):
        c_plat, c_user, c_n, c_depth = st.columns([1.15, 2.0, 1.35, 1.45])
        platform = c_plat.selectbox(
            "Platform",
            ["Lichess", "Chess.com"],
            key="scout_platform_input",
            filter_mode=None,
        )
        username = c_user.text_input(
            "Username",
            placeholder="e.g. DrNykterstein or Hikaru",
            key="scout_username_input",
        )
        n_choice = c_n.selectbox(
            "Games to Scout",
            game_count_options,
            key="scout_n_games_input",
            filter_mode=None,
        )
        depth_choice = c_depth.selectbox(
            "Stockfish Depth (if unanalyzed)",
            depth_options,
            key="scout_depth_input",
            filter_mode=None,
        )

        opt_col, btn_col = st.columns([3.5, 1.3], vertical_alignment="center")
        prefer_analyzed = opt_col.checkbox(
            "Lichess: prioritize already-analyzed games (instant, 0 Stockfish calls)",
            key="scout_prefer_analyzed_input",
        )
        submitted = btn_col.form_submit_button("Scout Player", type="primary")

    if not has_stockfish:
        st.info(
            "Stockfish binary not found in `engines/`. Lichess players with pre-analyzed games still work instantly."
        )

    progress_slot = st.empty()

    if submitted:
        st.session_state["scout_platform"] = platform
        st.session_state["scout_last_user"] = username.strip()
        st.session_state["scout_n_games_saved"] = n_choice
        st.session_state["scout_depth_saved"] = depth_choice
        st.session_state["scout_prefer_analyzed_saved"] = prefer_analyzed

        if not username.strip():
            st.warning("Please enter a username.")
        else:
            n_games = SCOUT_GAME_COUNT_MAP[n_choice]
            engine_depth = SCOUT_DEPTH_MAP[depth_choice]
            try:
                report = _run_player_scouting_pipeline(
                    platform=platform,
                    username=username.strip(),
                    n_games=n_games,
                    engine_depth=engine_depth,
                    prefer_analyzed=prefer_analyzed,
                    has_stockfish=has_stockfish,
                    progress_slot=progress_slot,
                )
                st.session_state["player_scouting_report"] = report
            except (ValueError, FileNotFoundError) as exc:
                progress_slot.empty()
                st.error(str(exc))

    report = st.session_state.get("player_scouting_report")
    if not report or not report.get("available", False):
        return

    st.divider()
    hdr_col, toggle_col = st.columns([3.2, 1.4], vertical_alignment="center")
    with hdr_col:
        st.markdown(
            f"#### Scouting Report — **{report['username']}** "
            f"({report['platform_label']} · {report['n_games']} games)"
        )
    with toggle_col:
        reveal_scout_actual = st.checkbox(
            "Reveal actual rating",
            value=bool(st.session_state.get("scout_reveal_actual", True)),
            key="scout_reveal_checkbox",
        )
        st.session_state["scout_reveal_actual"] = reveal_scout_actual

    est_elo = int(report["estimated_elo"])
    actual_avg = report.get("actual_avg_elo")
    agg_label = str(report.get("aggregator_label", "50/50 Mean + Median"))

    # Prominent Hero Comparison Card: Estimated vs. Actual front-and-center
    if reveal_scout_actual and actual_avg is not None:
        diff = est_elo - int(actual_avg)
        abs_diff = abs(diff)
        if abs_diff <= 150:
            badge_bg, badge_fg = "#dcfce7", "#166534"
        elif abs_diff <= 250:
            badge_bg, badge_fg = "#fef3c7", "#92400e"
        else:
            badge_bg, badge_fg = "#fee2e2", "#991b1b"

        actual_block_html = (
            f'<div style="text-align:center; padding:6px 18px; border-left:1px solid #e5e7eb;">'
            f'<div style="font-size:0.82rem; color:#6b7280; font-weight:600; text-transform:uppercase;">'
            f'Actual Avg Rating</div>'
            f'<div style="font-size:2.3rem; font-weight:800; color:#111827; line-height:1.15;">{int(actual_avg)}</div>'
            f'<div style="font-size:0.8rem; color:#6b7280;">{html.escape(report["platform_label"])} official</div>'
            f"</div>"
            f'<div style="text-align:center; padding:6px 18px; border-left:1px solid #e5e7eb;">'
            f'<div style="font-size:0.82rem; color:#6b7280; font-weight:600; text-transform:uppercase;">'
            f'Est. vs Actual</div>'
            f'<div style="display:inline-block; margin-top:6px; padding:6px 14px; border-radius:999px; '
            f'background:{badge_bg}; color:{badge_fg}; font-size:1.25rem; font-weight:800;">{diff:+d} pts</div>'
            f"</div>"
        )
    else:
        actual_block_html = (
            '<div style="text-align:center; padding:6px 18px; border-left:1px solid #e5e7eb;">'
            '<div style="font-size:0.82rem; color:#6b7280; font-weight:600; text-transform:uppercase;">'
            "Actual Avg Rating</div>"
            '<div style="font-size:1.9rem; font-weight:700; color:#9ca3af; line-height:1.25;">Hidden</div>'
            '<div style="font-size:0.8rem; color:#6b7280;">Toggle Reveal to compare</div>'
            "</div>"
        )

    hero_html = (
        '<div style="display:flex; flex-wrap:wrap; align-items:center; justify-content:space-around; '
        "gap:12px; padding:16px 20px; border-radius:12px; background:#f8fafc; "
        "border:1px solid #cbd5e1; margin-bottom:14px; "
        "font-family:-apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;\">"
        '<div style="text-align:center; padding:6px 18px;">'
        f'<div style="font-size:0.82rem; color:#15803d; font-weight:700; text-transform:uppercase;">'
        f"Estimated Strength ({html.escape(agg_label)})</div>"
        f'<div style="font-size:2.3rem; font-weight:800; color:#15803d; line-height:1.15;">{est_elo}</div>'
        f'<div style="font-size:0.8rem; color:#6b7280;">{html.escape(report["platform_label"])} scale</div>'
        "</div>"
        f"{actual_block_html}"
        "</div>"
    )
    st.markdown(hero_html, unsafe_allow_html=True)

    # Secondary performance metrics row
    avg_acc = report.get("avg_accuracy", np.nan)
    avg_acpl = report.get("avg_acpl", np.nan)
    med_disp = report.get("median_elo", est_elo)
    s1, s2, s3 = st.columns(3)
    s1.metric(
        "Single-Game Range (Raw)",
        f"{report['min_elo']} – {report['max_elo']}",
        f"Raw mean: {report['mean_elo']} · med: {med_disp}",
        delta_color="off",
    )
    s2.metric(
        "Avg Lichess Accuracy",
        f"{avg_acc:.1f}%" if not pd.isna(avg_acc) else "—",
        f"Avg ACPL: {avg_acpl:.0f}" if not pd.isna(avg_acpl) else "",
        delta_color="off",
    )
    s3.metric(
        "Avg Opening Book Depth",
        f"{report['avg_book_plies']:.1f} plies",
        f"~{report['avg_book_plies'] / 2.0:.1f} moves",
        delta_color="off",
    )

    st.divider()
    trend_col, shap_col = st.columns([1.08, 1.12], gap="large")

    with trend_col:
        is_cal = bool(report.get("calibrated", False))
        trend_fig = plot_scouting_trend(
            per_game=report["per_game"],
            scouting_est=est_elo,
            actual_avg=actual_avg,
            reveal_actual=reveal_scout_actual,
            platform_label=report["platform_label"],
            calibrated=is_cal,
        )
        st.pyplot(trend_fig)
        plt.close(trend_fig)
        if is_cal:
            st.caption(
                "Blue points are raw single-game predictions (naturally shrunk toward ~1630 Lichess). "
                "The dashed green line applies the multi-game Ridge de-shrinking calibration, so at low/high "
                "ratings it intentionally extends beyond the raw per-game average."
            )

    with shap_col:
        include_tc = st.checkbox(
            "Include time-control metadata in SHAP breakdown",
            value=False,
            key="scout_include_tc",
        )
        drivers = report["all_drivers"] if include_tc else report["gameplay_drivers"]
        if drivers:
            shap_fig = plot_elo_shap_drivers(
                drivers,
                title=f"Recurring Strengths & Weaknesses ({report['n_games']}-Game Avg SHAP)",
                figsize=(6.8, 4.0),
            )
            st.pyplot(shap_fig)
            plt.close(shap_fig)

    st.divider()
    st.markdown("##### Analyzed Games Breakdown (Newest → Oldest)")
    table_rows = []
    for g in report["per_game"]:
        opp_str = (
            f"{g['opponent']} ({g['opponent_elo']})"
            if (reveal_scout_actual and g.get("opponent_elo") is not None)
            else str(g["opponent"])
        )
        row_dict: dict[str, Any] = {
            "#": g["game_num"],
            "Color": g["color"],
            "Opponent": opp_str,
            "TC": g["time_control"],
            "Result": g["result"],
            "Moves": g["full_moves"],
            "Book (plies)": g["book_plies"],
            "Accuracy %": g["accuracy"],
            "ACPL": g["acpl"],
            "Est. ELO": g["est_elo"],
        }
        if reveal_scout_actual:
            act_v = g.get("actual_elo")
            row_dict["Actual ELO"] = act_v
            row_dict["Diff"] = f"{int(g['est_elo']) - int(act_v):+d}" if act_v is not None else "—"
        row_dict["Source"] = g["eval_source"]
        table_rows.append(row_dict)

    st.dataframe(pd.DataFrame(table_rows), hide_index=True)

    st.caption(
        "Methodology note: Each game is scored independently by an ELO-blind LightGBM Huber regressor "
        "(v3 · 123 features, 2D ELO × Time-Control balanced across 26,500 stratified games), then "
        "aggregated via a scale-invariant **5-feature Ridge calibration layer** (fitted on 900 unseen "
        "players) to undo single-game regression-to-the-mean bias at rating extremes."
    )


def main() -> None:
    st.markdown(
        """
        <style>
            .block-container {
                padding-top: 1.4rem;
                padding-bottom: 2rem;
            }
            div.stButton > button,
            div.stFormSubmitButton > button {
                padding: 0.35rem 0.75rem;
                font-size: 0.88rem;
                width: 100%;
            }
            [data-testid="stSelectbox"] [data-baseweb="select"],
            [data-testid="stSelectbox"] [data-baseweb="select"] * {
                cursor: pointer !important;
                user-select: none !important;
                -webkit-user-select: none !important;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.session_state.setdefault("loaded_by_mode", {})
    st.session_state.setdefault("pref_reveal_actual", True)
    st.session_state.setdefault("pref_flip_to_turn", False)
    st.session_state.setdefault("pref_engine_depth", 18)

    _, metadata, _ = get_model_bundle()
    risk_tiers = metadata["risk_tiers"]
    has_stockfish = find_stockfish_binary() is not None

    # === SIDEBAR: TOP-LEVEL APP MODE ===
    st.sidebar.header("Navigation")
    app_mode = st.sidebar.radio(
        "Choose feature:",
        ["♟️ Single Game Analysis", "🔎 Player Scouting"],
        label_visibility="collapsed",
    )

    if app_mode == "🔎 Player Scouting":
        st.markdown("## ♟️ Chess Blunder Predictor & ELO Scout")
        render_player_scouting_view(has_stockfish)
        return

    # === SINGLE GAME ANALYSIS MODE ===
    st.markdown("## ♟️ Chess Blunder Predictor & ELO Scout")
    st.caption(
        "Predict human blunder risk strictly before each move is played, inspect local SHAP factors, "
        "and estimate playing strength with Guess the ELO."
    )

    st.sidebar.divider()
    st.sidebar.header("Game Source")
    samples = load_sample_games(n_games=8)
    mode_options = (
        ["Sample Game", "Lichess", "Chess.com", "Paste PGN"]
        if samples
        else ["Lichess", "Chess.com", "Paste PGN"]
    )
    input_mode = st.sidebar.radio("Choose input source:", mode_options)

    result: dict[str, Any] | None = None
    active_game_key: str = ""

    if input_mode == "Sample Game":
        chosen_label = st.sidebar.selectbox(
            "Select a game:",
            list(samples.keys()),
            filter_mode=None,
        )
        active_game_key = f"sample::{chosen_label}"
        with st.spinner("Analyzing game moves & estimating ELO..."):
            result = run_cached_raw_prediction(chosen_label, samples[chosen_label])
    else:
        loaded_entry = st.session_state["loaded_by_mode"].get(input_mode)
        if loaded_entry is not None:
            active_game_key = loaded_entry["key"]
            result = loaded_entry["result"]
            st.sidebar.divider()
            if st.sidebar.button("← Choose Another Game"):
                del st.session_state["loaded_by_mode"][input_mode]
                st.rerun()

    # Show board-viewing controls ONLY when a game is actually open
    if result is not None:
        st.sidebar.divider()
        reveal_actual = st.sidebar.checkbox(
            "Reveal played move, outcome & ratings",
            value=bool(st.session_state["pref_reveal_actual"]),
        )
        flip_to_turn = st.sidebar.checkbox(
            "Orient board to player to move",
            value=bool(st.session_state["pref_flip_to_turn"]),
        )
        st.session_state["pref_reveal_actual"] = reveal_actual
        st.session_state["pref_flip_to_turn"] = flip_to_turn

        render_analysis_view(
            result=result,
            active_game_key=active_game_key,
            risk_tiers=risk_tiers,
            reveal_actual=reveal_actual,
            flip_to_turn=flip_to_turn,
        )
    else:
        if input_mode == "Lichess":
            render_lichess_picker(has_stockfish)
        elif input_mode == "Chess.com":
            render_chesscom_picker(has_stockfish)
        else:
            render_pgn_picker(has_stockfish)


if __name__ == "__main__":
    main()

