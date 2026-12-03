from pathlib import Path

import chess
import numpy as np
import pandas as pd

BLUNDER_WIN_LOSS_THRESHOLD = 20.0

BASELINE_FEATURES = [
    "player_elo",
    "opponent_elo",
    "base_time_sec",
    "clock_before_sec",
    "ply",
    "win_before",
]

TIME_ELO_FEATURES = [
    "increment_sec",
    "opponent_clock_sec",
    "clock_ratio",
    "clock_diff",
    "elo_diff",
    "prev_think_time",
    "avg_think_time_ratio",
]

MOMENTUM_PSYCH_FEATURES = [
    "eval_momentum_2",
    "eval_volatility_4",
    "opponent_prev_loss",
    "player_prev_loss",
    "player_recent_blunders_6",
]

BOARD_FEATURES = [
    "piece_count",
    "material_balance",
    "queens_on_board",
    "eval_material_gap",
    "is_check",
    "num_legal_moves",
    "num_legal_captures",
    "attacked_pieces",
    "hanging_pieces",
    "pinned_pieces",
]


def centipawns_to_win_prob(cp: pd.Series | np.ndarray) -> np.ndarray:
    """Convert Stockfish centipawns to Lichess Expected Score (Win%) in [0, 100]."""
    cp_float = np.asarray(cp, dtype=np.float64)
    win_pct = 50.0 + 50.0 * (2.0 / (1.0 + np.exp(-0.00368208 * cp_float)) - 1.0)
    return win_pct.astype(np.float32)


def add_target_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Add Win% and blunder target columns without filtering rows."""
    out = df.copy()
    out["win_before"] = centipawns_to_win_prob(out["eval_before_cp"])
    out["win_after"] = centipawns_to_win_prob(out["eval_after_cp"])
    out["win_prob_loss"] = (out["win_before"] - out["win_after"]).astype(np.float32)
    out["is_blunder"] = (out["win_prob_loss"] >= BLUNDER_WIN_LOSS_THRESHOLD).astype(np.int8)
    return out


def prepare_target(df: pd.DataFrame) -> pd.DataFrame:
    """Compute target columns and filter out states where win_before < 20%."""
    out = add_target_columns(df)
    out = out[out["win_before"] >= BLUNDER_WIN_LOSS_THRESHOLD].reset_index(drop=True)
    return out


def _add_time_and_elo_features(df: pd.DataFrame) -> pd.DataFrame:
    """Group 1: Time pressure, pace, and ELO gap (computed before filtering)."""
    base_safe = df["base_time_sec"].clip(lower=1).astype(np.float32)

    df["clock_ratio"] = (df["clock_before_sec"] / base_safe).astype(np.float32)
    df["clock_diff"] = (df["clock_before_sec"] - df["opponent_clock_sec"]).astype(np.float32)
    df["elo_diff"] = (df["player_elo"] - df["opponent_elo"]).astype(np.float32)

    # Think time uses clock_after_sec -> ONLY allowed via past moves (shift >= 1)
    think_time = (
        df["clock_before_sec"] - df["clock_after_sec"] + df["increment_sec"]
    ).clip(lower=0.0)
    df["_think_time"] = think_time.astype(np.float32)

    g_player = df.groupby(["game_id", "turn"], sort=False)["_think_time"]
    df["prev_think_time"] = g_player.shift(1).astype(np.float32)

    prev_sum = g_player.cumsum() - df["_think_time"]
    prev_cnt = g_player.cumcount()
    avg_prev_think = np.where(prev_cnt > 0, prev_sum / np.maximum(prev_cnt, 1), np.nan)
    df["avg_think_time_ratio"] = (avg_prev_think / base_safe).astype(np.float32)

    df.drop(columns=["_think_time"], inplace=True)
    return df


def _add_momentum_and_psych_features(df: pd.DataFrame) -> pd.DataFrame:
    """Group 2: Eval momentum, volatility, and recent mistakes (computed before filtering)."""
    g_game = df.groupby("game_id", sort=False)
    g_player = df.groupby(["game_id", "turn"], sort=False)

    # Directional momentum: change in player's Win% since their previous turn
    df["eval_momentum_2"] = g_player["win_before"].diff(1).astype(np.float32)

    # Perspective-invariant volatility over the last 4 half-moves leading up to this turn
    white_win_before = np.where(
        df["turn"] == "white", df["win_before"], 100.0 - df["win_before"]
    )
    df["_abs_eval_delta"] = (
        pd.Series(white_win_before, index=df.index)
        .groupby(df["game_id"], sort=False)
        .diff()
        .abs()
    )
    g_delta = df.groupby("game_id", sort=False)["_abs_eval_delta"]
    df["eval_volatility_4"] = (
        pd.concat(
            [df["_abs_eval_delta"], g_delta.shift(1), g_delta.shift(2), g_delta.shift(3)],
            axis=1,
        )
        .mean(axis=1)
        .astype(np.float32)
    )
    df.drop(columns=["_abs_eval_delta"], inplace=True)

    # Opponent's loss on the immediately preceding half-move (t - 1)
    consecutive_ply = g_game["ply"].diff() == 1
    df["opponent_prev_loss"] = np.where(
        consecutive_ply, g_game["win_prob_loss"].shift(1), np.nan
    ).astype(np.float32)

    # Player's own loss on their previous move (t - 2)
    df["player_prev_loss"] = g_player["win_prob_loss"].shift(1).astype(np.float32)

    # Tilt proxy: player's blunder count in their last 3 moves (6 half-moves)
    g_blunder = g_player["is_blunder"]
    df["player_recent_blunders_6"] = (
        g_blunder.shift(1).fillna(0)
        + g_blunder.shift(2).fillna(0)
        + g_blunder.shift(3).fillna(0)
    ).astype(np.float32)

    return df


def _extract_single_board_features(fen: str) -> tuple[int, int, int, int, int, int, int, int, int]:
    """Extract tactical and material complexity features from a FEN string."""
    board = chess.Board(fen)
    me = board.turn
    opp = not me

    my_occ = board.occupied_co[me]
    opp_occ = board.occupied_co[opp]

    piece_count = board.occupied.bit_count()
    queens_on_board = board.queens.bit_count()

    my_mat = (
        (board.pawns & my_occ).bit_count() * 100
        + (board.knights & my_occ).bit_count() * 300
        + (board.bishops & my_occ).bit_count() * 300
        + (board.rooks & my_occ).bit_count() * 500
        + (board.queens & my_occ).bit_count() * 900
    )
    opp_mat = (
        (board.pawns & opp_occ).bit_count() * 100
        + (board.knights & opp_occ).bit_count() * 300
        + (board.bishops & opp_occ).bit_count() * 300
        + (board.rooks & opp_occ).bit_count() * 500
        + (board.queens & opp_occ).bit_count() * 900
    )
    material_balance = my_mat - opp_mat

    is_check = int(board.is_check())

    num_legal_moves = 0
    num_legal_captures = 0
    for move in board.legal_moves:
        num_legal_moves += 1
        if board.is_capture(move):
            num_legal_captures += 1

    attacked = 0
    hanging = 0
    pinned = 0
    my_non_king = my_occ & ~board.kings
    opp_pawns = board.pawns & opp_occ
    opp_minors = (board.knights | board.bishops) & opp_occ
    opp_rooks = board.rooks & opp_occ

    for sq in chess.SquareSet(my_non_king):
        if board.is_pinned(me, sq):
            pinned += 1
        attackers = board.attackers_mask(opp, sq)
        if attackers:
            attacked += 1
            if not board.is_attacked_by(me, sq):
                hanging += 1
            else:
                # Defended, but attacked by a strictly cheaper piece
                p_type = board.piece_type_at(sq)
                if (
                    (p_type > chess.PAWN and (attackers & opp_pawns))
                    or (p_type > chess.BISHOP and (attackers & opp_minors))
                    or (p_type == chess.QUEEN and (attackers & opp_rooks))
                ):
                    hanging += 1

    return (
        piece_count,
        material_balance,
        queens_on_board,
        is_check,
        num_legal_moves,
        num_legal_captures,
        attacked,
        hanging,
        pinned,
    )


def _add_board_features(df: pd.DataFrame) -> pd.DataFrame:
    """Group 3: Board complexity & tactics from fen_before (computed after filtering)."""
    total = len(df)
    print(f"Extracting board features for {total:,} positions...")

    records = []
    for idx, fen in enumerate(df["fen_before"].tolist(), start=1):
        records.append(_extract_single_board_features(fen))
        if idx % 50_000 == 0 or idx == total:
            print(f"  Processed {idx:,} / {total:,} boards ({idx / total:.0%})")

    board_cols = [
        "piece_count",
        "material_balance",
        "queens_on_board",
        "is_check",
        "num_legal_moves",
        "num_legal_captures",
        "attacked_pieces",
        "hanging_pieces",
        "pinned_pieces",
    ]
    board_df = pd.DataFrame(records, columns=board_cols, index=df.index, dtype=np.int32)
    out = pd.concat([df, board_df], axis=1)

    # Tactical sharpness proxy: gap between Stockfish eval and raw material balance
    clipped_eval = np.clip(out["eval_before_cp"].to_numpy(), -2000, 2000)
    out["eval_material_gap"] = (clipped_eval - out["material_balance"].to_numpy()).astype(np.float32)

    return out


def build_features(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Full leakage-free feature engineering pipeline."""
    df = add_target_columns(raw_df)
    df = _add_time_and_elo_features(df)
    df = _add_momentum_and_psych_features(df)

    # Filter AFTER history features so shifts never skip over deleted plies
    df = df[df["win_before"] >= BLUNDER_WIN_LOSS_THRESHOLD].reset_index(drop=True)

    df = _add_board_features(df)
    return df


def load_or_build_features(
    raw_path: Path,
    cache_path: Path,
    force_rebuild: bool = False,
) -> pd.DataFrame:
    """Load cached engineered features if present, otherwise build and save to Parquet."""
    if cache_path.exists() and not force_rebuild:
        print(f"Loading cached features from {cache_path.name}...")
        return pd.read_parquet(cache_path)

    raw_df = pd.read_parquet(raw_path)
    df = build_features(raw_df)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(cache_path, index=False)
    print(f"Saved engineered features to {cache_path} ({cache_path.stat().st_size / 1e6:.1f} MB)")
    return df