import json
import re
import sys
import time
from functools import lru_cache
from pathlib import Path
from typing import Any

import chess
import numpy as np
import pandas as pd
import requests

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.features import add_target_columns
from src.train import RAW_DATA_PATH

ELO_FEATURES_CACHE_PATH = PROJECT_ROOT / "data" / "elo_features.parquet"
ECO_BOOK_PATH = PROJECT_ROOT / "data" / "eco_openings.json"
LICHESS_ECO_URLS = [
    f"https://raw.githubusercontent.com/lichess-org/chess-openings/master/{vol}.tsv"
    for vol in ("a", "b", "c", "d", "e")
]

CENTER_SQUARES = (chess.D4, chess.E4, chess.D5, chess.E5)
MAJOR_MINOR_TYPES = (chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN)
NON_KING_TYPES = (chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN)
PIECE_VALUES_CP = {
    chess.PAWN: 100.0,
    chess.KNIGHT: 300.0,
    chess.BISHOP: 300.0,
    chess.ROOK: 500.0,
    chess.QUEEN: 900.0,
}
WHITE_HOME_MINORS = (
    (chess.B1, chess.KNIGHT),
    (chess.C1, chess.BISHOP),
    (chess.F1, chess.BISHOP),
    (chess.G1, chess.KNIGHT),
)
BLACK_HOME_MINORS = (
    (chess.B8, chess.KNIGHT),
    (chess.C8, chess.BISHOP),
    (chess.F8, chess.BISHOP),
    (chess.G8, chess.KNIGHT),
)

# Core player features mirrored as opponent features (o_*) for relative skill calibration
OPPONENT_MIRROR_FEATURES = (
    "mean_win_loss",
    "p90_win_loss",
    "acpl_capped",
    "acpl_all_moves",
    "acpl_out_of_book",
    "lichess_acc_mean",
    "lichess_acc_game",
    "lichess_acc_harmonic",
    "lichess_acc_out_of_book",
    "lichess_acc_competitive",
    "top1_proxy_rate",
    "top2_proxy_rate",
    "zero_loss_rate",
    "inaccuracy_rate",
    "mistake_rate",
    "blunder_rate",
    "opening_win_loss",
    "middlegame_win_loss",
    "endgame_win_loss",
    "punish_opp_mistake_rate",
    "complex_pos_win_loss",
    "missed_mate_1_3_count",
    "missed_free_capture_rate",
    "did_castle",
    "developed_minors_m10",
    "early_queen_move",
    "left_hanging_rate",
    "avg_active_pieces_mobility",
    "pawn_weakness",
    "rook_open_file_rate",
    "avg_think_time_norm",
    "opening_think_norm",
    "mid_to_open_think_ratio",
    "time_trouble_rate",
    "lost_pos_rate",
)

_MOVE_NUM_RE = re.compile(r"^\d+\.+$")
_SAN_CLEAN_RE = re.compile(r"[+#!?]")


def _normalize_san(san: str) -> str:
    """Strip check/mate/annotation symbols so SAN tokens match cleanly across PGN sources."""
    return _SAN_CLEAN_RE.sub("", san.strip())


def ensure_opening_book(book_path: Path = ECO_BOOK_PATH) -> Path:
    """Download Lichess ECO TSV opening lines once and cache normalized move lists as JSON."""
    if book_path.exists():
        return book_path

    book_path.parent.mkdir(parents=True, exist_ok=True)
    lines_out: list[list[str]] = []

    print("Downloading Lichess ECO opening book (~3,800 lines)...")
    for url in LICHESS_ECO_URLS:
        resp = requests.get(url, timeout=20)
        resp.raise_for_status()
        for idx, line in enumerate(resp.text.splitlines()):
            if idx == 0 or not line.strip():
                continue
            parts = line.split("\t")
            if len(parts) < 3:
                continue
            pgn_moves = parts[2].strip()
            tokens = [
                _normalize_san(tok)
                for tok in pgn_moves.split()
                if not _MOVE_NUM_RE.match(tok)
            ]
            tokens = [t for t in tokens if t]
            if tokens:
                lines_out.append(tokens)

    with book_path.open("w", encoding="utf-8") as f:
        json.dump(lines_out, f, separators=(",", ":"))

    print(f"Saved {len(lines_out):,} ECO opening lines to {book_path}")
    return book_path


@lru_cache(maxsize=1)
def load_opening_book_prefixes(book_path: str = str(ECO_BOOK_PATH)) -> frozenset[tuple[str, ...]]:
    """Load all valid opening move-sequence prefixes into an O(1) lookup set."""
    path = ensure_opening_book(Path(book_path))
    with path.open("r", encoding="utf-8") as f:
        lines: list[list[str]] = json.load(f)

    prefixes: set[tuple[str, ...]] = set()
    for moves in lines:
        for k in range(1, len(moves) + 1):
            prefixes.add(tuple(moves[:k]))
    return frozenset(prefixes)


def _safe_mean(arr: np.ndarray) -> float:
    valid = arr[~np.isnan(arr)]
    return float(np.mean(valid)) if len(valid) > 0 else np.nan


def _safe_median(arr: np.ndarray) -> float:
    valid = arr[~np.isnan(arr)]
    return float(np.median(valid)) if len(valid) > 0 else np.nan


def _safe_std(arr: np.ndarray) -> float:
    valid = arr[~np.isnan(arr)]
    return float(np.std(valid)) if len(valid) >= 2 else np.nan


def _safe_percentile(arr: np.ndarray, q: float) -> float:
    valid = arr[~np.isnan(arr)]
    return float(np.percentile(valid, q)) if len(valid) > 0 else np.nan


def _safe_corr(x: np.ndarray, y: np.ndarray) -> float:
    mask = (~np.isnan(x)) & (~np.isnan(y))
    if int(np.sum(mask)) < 5:
        return np.nan
    xv, yv = x[mask], y[mask]
    if float(np.std(xv)) < 1e-9 or float(np.std(yv)) < 1e-9:
        return np.nan
    return float(np.corrcoef(xv, yv)[0, 1])


def _pair_avg(a: float, b: float) -> float:
    if np.isnan(a) and np.isnan(b):
        return np.nan
    if np.isnan(a):
        return float(b)
    if np.isnan(b):
        return float(a)
    return float(0.5 * (a + b))


def _pair_max(a: float, b: float) -> float:
    if np.isnan(a) and np.isnan(b):
        return np.nan
    if np.isnan(a):
        return float(b)
    if np.isnan(b):
        return float(a)
    return float(max(a, b))


def _pair_min(a: float, b: float) -> float:
    if np.isnan(a) and np.isnan(b):
        return np.nan
    if np.isnan(a):
        return float(b)
    if np.isnan(b):
        return float(a)
    return float(min(a, b))


def _compute_book_plies(move_sans: list[str], book_prefixes: frozenset[tuple[str, ...]]) -> int:
    """Count consecutive opening half-moves from move 1 that belong to the Lichess ECO book."""
    norm_moves = [_normalize_san(m) for m in move_sans]
    book_plies = 0
    for k in range(1, len(norm_moves) + 1):
        if tuple(norm_moves[:k]) in book_prefixes:
            book_plies = k
        else:
            break
    return book_plies


def _compute_lead_changes(white_win_series: np.ndarray) -> int:
    """Count decisive swings between White winning (>65%) and Black winning (<35%)."""
    leader = 0
    changes = 0
    for w in white_win_series:
        if np.isnan(w):
            continue
        if w > 65.0:
            if leader == -1:
                changes += 1
            leader = 1
        elif w < 35.0:
            if leader == 1:
                changes += 1
            leader = -1
    return changes


def _lichess_move_accuracy(win_prob_loss: np.ndarray) -> np.ndarray:
    """Official Lichess exponential per-move accuracy transformation (0-100)."""
    return np.clip(103.1668 * np.exp(-0.04354 * np.maximum(win_prob_loss, 0.0)) - 3.1669, 0.0, 100.0)


def _lichess_game_accuracy(
    white_win_before: np.ndarray,
    side_indices: np.ndarray,
    side_move_acc: np.ndarray,
) -> tuple[float, float, float]:
    """
    Official Lichess game-level accuracy:
      50% volatility-weighted mean (down-weights flat 'garbage time' positions by up to 24x)
    + 50% harmonic mean (heavily penalizes sharp blunders instead of letting quiet moves dilute them).
    Returns (game_acc, vol_weighted_acc, harmonic_acc).
    """
    valid_mask = ~np.isnan(side_move_acc)
    if not np.any(valid_mask):
        return np.nan, np.nan, np.nan

    acc_valid = side_move_acc[valid_mask]
    idx_valid = side_indices[valid_mask]
    total_plies = len(white_win_before)
    win_size = int(np.clip(round(total_plies / 10.0), 2, 8))

    weights = np.empty(len(idx_valid), dtype=np.float64)
    for k, ply_idx in enumerate(idx_valid):
        start = max(0, int(ply_idx) - win_size + 1)
        end = int(ply_idx) + 1
        if end - start < 2:
            end = min(total_plies, start + 2)
        window = white_win_before[start:end]
        window = window[~np.isnan(window)]
        sigma = float(np.std(window)) if len(window) >= 2 else 0.5
        weights[k] = float(np.clip(sigma, 0.5, 12.0))

    vol_weighted = float(np.sum(weights * acc_valid) / np.sum(weights))
    safe_acc = np.maximum(acc_valid, 1.0)
    harmonic = float(len(safe_acc) / np.sum(1.0 / safe_acc))
    game_acc = 0.5 * (vol_weighted + harmonic)
    return game_acc, vol_weighted, harmonic


def extract_elo_features_for_game(
    game_df: pd.DataFrame,
    book_prefixes: frozenset[tuple[str, ...]] | None = None,
    include_target: bool = False,
) -> list[dict[str, Any]]:
    """
    Aggregate a single game's move-level DataFrame into 2 player-level feature dicts
    (one for White, one for Black). Never reads any ELO column into features.
    """
    if book_prefixes is None:
        book_prefixes = load_opening_book_prefixes()

    df = game_df.sort_values("ply").reset_index(drop=True)
    total_plies = len(df)
    if total_plies < 2:
        return []

    if "win_before" not in df.columns or "win_prob_loss" not in df.columns:
        df = add_target_columns(df)

    plies = df["ply"].to_numpy(dtype=np.int32)
    turns = df["turn"].astype(str).to_numpy()
    move_sans = df["move_san"].astype(str).tolist()
    fens = df["fen_before"].astype(str).tolist()
    has_uci = "move_uci" in df.columns
    move_ucis = df["move_uci"].tolist() if has_uci else [None] * total_plies

    eval_before = df["eval_before_cp"].to_numpy(dtype=np.float64)
    eval_after = df["eval_after_cp"].to_numpy(dtype=np.float64)
    win_before = df["win_before"].to_numpy(dtype=np.float64)
    win_after = df["win_after"].to_numpy(dtype=np.float64)
    win_loss = df["win_prob_loss"].to_numpy(dtype=np.float64)
    move_acc = _lichess_move_accuracy(win_loss)

    raw_cp_loss = np.maximum(eval_before - eval_after, 0.0)
    capped_cp_loss = np.clip(raw_cp_loss, 0.0, 500.0)
    non_decided_mask = np.abs(eval_before) < 500.0

    base_time = float(df["base_time_sec"].iloc[0])
    inc_time = float(df["increment_sec"].iloc[0])
    clk_before = df["clock_before_sec"].to_numpy(dtype=np.float64)
    clk_after = df["clock_after_sec"].to_numpy(dtype=np.float64)
    has_clocks = bool(np.any(~np.isnan(clk_after)))

    white_win_before = np.where(turns == "white", win_before, 100.0 - win_before)
    opp_prev_loss = np.empty(total_plies, dtype=np.float64)
    opp_prev_loss[0] = np.nan
    opp_prev_loss[1:] = win_loss[:-1]

    w_series = pd.Series(white_win_before)
    eval_vol_4 = w_series.rolling(window=4, min_periods=2).std().to_numpy(dtype=np.float64)
    abs_momentum_2 = np.abs(w_series.diff(2).to_numpy(dtype=np.float64))

    if has_clocks:
        think_time = np.clip(clk_before - clk_after + inc_time, 0.0, None)
        think_time[plies <= 2] = np.nan
        clock_ratio = clk_before / max(base_time, 1.0)
    else:
        think_time = np.full(total_plies, np.nan, dtype=np.float64)
        clock_ratio = np.full(total_plies, np.nan, dtype=np.float64)

    # Single python-chess pass over the game for positional, structural, and tactical stats
    majors_and_minors = np.empty(total_plies, dtype=np.int32)
    material_balance = np.empty(total_plies, dtype=np.float64)
    num_legal_captures = np.empty(total_plies, dtype=np.int32)
    hanging_before = np.empty(total_plies, dtype=np.int32)
    left_hanging = np.empty(total_plies, dtype=np.int32)
    had_free_capture_opp = np.zeros(total_plies, dtype=np.int32)
    missed_free_capture = np.zeros(total_plies, dtype=np.int32)
    is_check_move = np.zeros(total_plies, dtype=np.int32)
    is_capture_move = np.zeros(total_plies, dtype=np.int32)
    center_ratio = np.full(total_plies, np.nan, dtype=np.float64)
    piece_mobility = np.full(total_plies, np.nan, dtype=np.float64)
    pawn_weakness = np.full(total_plies, np.nan, dtype=np.float64)
    rook_open_file = np.full(total_plies, np.nan, dtype=np.float64)
    king_shield = np.full(total_plies, np.nan, dtype=np.float64)

    dev_minors_m10: dict[str, float] = {"white": np.nan, "black": np.nan}
    early_queen: dict[str, float] = {"white": 0.0, "black": 0.0}

    for i in range(total_plies):
        board = chess.Board(fens[i])
        color = board.turn
        opp_color = not color
        side_str = "white" if color == chess.WHITE else "black"
        ply_i = int(plies[i])

        # Material & major/minor count (true endgame: majors_and_minors <= 6)
        my_mat = 0.0
        opp_mat = 0.0
        mm_cnt = 0
        for pt in NON_KING_TYPES:
            n_my = len(board.pieces(pt, color))
            n_opp = len(board.pieces(pt, opp_color))
            val = PIECE_VALUES_CP[pt]
            my_mat += n_my * val
            opp_mat += n_opp * val
            if pt != chess.PAWN:
                mm_cnt += n_my + n_opp

        majors_and_minors[i] = mm_cnt
        material_balance[i] = my_mat - opp_mat

        legal_caps = list(board.generate_legal_captures())
        num_legal_captures[i] = len(legal_caps)

        # Hanging own pieces before move
        h_before = 0
        for pt in NON_KING_TYPES:
            for sq in board.pieces(pt, color):
                if board.is_attacked_by(opp_color, sq) and not board.is_attacked_by(color, sq):
                    h_before += 1
        hanging_before[i] = h_before

        # Undefended opponent major/minor pieces that we can legally capture right now
        free_opp_targets: set[int] = set()
        if legal_caps:
            for pt in MAJOR_MINOR_TYPES:
                for sq in board.pieces(pt, opp_color):
                    if board.is_attacked_by(color, sq) and not board.is_attacked_by(opp_color, sq):
                        free_opp_targets.add(sq)
        capturable_free = (
            {m.to_square for m in legal_caps if m.to_square in free_opp_targets}
            if free_opp_targets
            else set()
        )
        if capturable_free:
            had_free_capture_opp[i] = 1

        # Center control (moves 5-20)
        if 9 <= ply_i <= 40:
            my_c = sum(len(board.attackers(color, sq)) for sq in CENTER_SQUARES)
            opp_c = sum(len(board.attackers(opp_color, sq)) for sq in CENTER_SQUARES)
            tot_c = my_c + opp_c
            center_ratio[i] = (my_c / tot_c) if tot_c > 0 else 0.5

        # Active piece mobility (from move 6 onward)
        if ply_i >= 11:
            tot_att = 0
            n_act = 0
            for pt in MAJOR_MINOR_TYPES:
                for sq in board.pieces(pt, color):
                    tot_att += len(board.attacks(sq))
                    n_act += 1
            if n_act > 0:
                piece_mobility[i] = tot_att / n_act

        # Structural markers in middlegame (moves 8-25 -> plies 15-50)
        if 15 <= ply_i <= 50:
            my_pawns = board.pieces(chess.PAWN, color)
            file_counts = [0] * 8
            for sq in my_pawns:
                file_counts[chess.square_file(sq)] += 1

            doubled = sum(c - 1 for c in file_counts if c > 1)
            isolated = sum(
                file_counts[f]
                for f in range(8)
                if file_counts[f] > 0
                and (f == 0 or file_counts[f - 1] == 0)
                and (f == 7 or file_counts[f + 1] == 0)
            )
            pawn_weakness[i] = float(doubled + isolated)

            my_rooks = board.pieces(chess.ROOK, color)
            if my_rooks:
                open_r = sum(1 for rsq in my_rooks if file_counts[chess.square_file(rsq)] == 0)
                rook_open_file[i] = open_r / len(my_rooks)

            ksq = board.king(color)
            if ksq is not None:
                kf = chess.square_file(ksq)
                kr = chess.square_rank(ksq)
                if color == chess.WHITE and kr <= 1 and (kf <= 2 or kf >= 5):
                    shield_cnt = sum(
                        1
                        for sq in my_pawns
                        if abs(chess.square_file(sq) - kf) <= 1 and kr < chess.square_rank(sq) <= kr + 2
                    )
                    king_shield[i] = float(shield_cnt)
                elif color == chess.BLACK and kr >= 6 and (kf <= 2 or kf >= 5):
                    shield_cnt = sum(
                        1
                        for sq in my_pawns
                        if abs(chess.square_file(sq) - kf) <= 1 and kr - 2 <= chess.square_rank(sq) < kr
                    )
                    king_shield[i] = float(shield_cnt)

        # Parse move BEFORE pushing so pre-move queries (queen move, capture, check) are exact
        uci_val = move_ucis[i]
        if uci_val is not None and pd.notna(uci_val):
            move = chess.Move.from_uci(str(uci_val))
        else:
            move = board.parse_san(move_sans[i])

        # Engine-verified missed free capture: ignored an undefended opponent piece AND lost eval
        if (
            capturable_free
            and move.to_square not in capturable_free
            and not move_sans[i].endswith("#")
            and ((win_loss[i] >= 5.0) or (raw_cp_loss[i] >= 150.0))
        ):
            missed_free_capture[i] = 1

        if ply_i <= 10 and board.piece_type_at(move.from_square) == chess.QUEEN:
            early_queen[side_str] = 1.0
        if board.is_capture(move):
            is_capture_move[i] = 1
        if board.gives_check(move):
            is_check_move[i] = 1

        board.push(move)

        # Left a valuable piece attacked & undefended after moving
        h_after = 0
        for pt in MAJOR_MINOR_TYPES:
            for sq in board.pieces(pt, color):
                if board.is_attacked_by(opp_color, sq) and not board.is_attacked_by(color, sq):
                    h_after = 1
                    break
            if h_after:
                break
        left_hanging[i] = h_after

        # Developed minor pieces at move 10
        if ply_i == 19 and color == chess.WHITE:
            still_home = sum(
                1 for sq, pt in WHITE_HOME_MINORS if board.piece_at(sq) == chess.Piece(pt, chess.WHITE)
            )
            dev_minors_m10["white"] = float(4 - still_home)
        elif ply_i == 20 and color == chess.BLACK:
            still_home = sum(
                1 for sq, pt in BLACK_HOME_MINORS if board.piece_at(sq) == chess.Piece(pt, chess.BLACK)
            )
            dev_minors_m10["black"] = float(4 - still_home)

    # Game-level opening book & outcome context
    book_plies = _compute_book_plies(move_sans, book_prefixes)
    first_out_ply = book_plies + 1 if book_plies < total_plies else -1
    lead_changes = _compute_lead_changes(white_win_before)
    ended_in_checkmate = 1.0 if move_sans[-1].endswith("#") else 0.0
    final_abs_mat_diff = float(abs(material_balance[-1]))
    final_white_win = float(win_after[-1]) if turns[-1] == "white" else float(100.0 - win_after[-1])

    eval_mat_gap = eval_before - material_balance

    # Aggregate per-side features
    side_stats: dict[str, dict[str, float]] = {}
    for side in ("white", "black"):
        smask = turns == side
        if not np.any(smask):
            return []

        side_indices = np.where(smask)[0]
        s_plies = plies[smask]
        s_wpl = win_loss[smask]
        s_acc = move_acc[smask]
        s_win_b = win_before[smask]
        s_eval_b = eval_before[smask]
        s_eval_a = eval_after[smask]
        s_raw_cp = raw_cp_loss[smask]
        s_cap_cp = capped_cp_loss[smask]
        s_non_dec = non_decided_mask[smask]
        s_mm = majors_and_minors[smask]
        s_opp_prev = opp_prev_loss[smask]
        s_caps = num_legal_captures[smask]
        s_gap = eval_mat_gap[smask]
        s_hang_b = hanging_before[smask]
        s_left_h = left_hanging[smask]
        s_free_opp = had_free_capture_opp[smask]
        s_miss_free = missed_free_capture[smask]
        s_chk = is_check_move[smask]
        s_cap_m = is_capture_move[smask]
        s_center = center_ratio[smask]
        s_mob = piece_mobility[smask]
        s_pweak = pawn_weakness[smask]
        s_ropen = rook_open_file[smask]
        s_kshld = king_shield[smask]
        s_vol = eval_vol_4[smask]
        s_mom = abs_momentum_2[smask]
        s_think = think_time[smask]
        s_clk_b = clk_before[smask]
        s_clk_r = clock_ratio[smask]
        s_sans = [move_sans[idx] for idx in side_indices]

        # Official Lichess Game Accuracy (50% Volatility-Weighted + 50% Harmonic)
        lichess_acc_game, lichess_acc_vol, lichess_acc_harm = _lichess_game_accuracy(
            white_win_before=white_win_before,
            side_indices=side_indices,
            side_move_acc=s_acc,
        )

        # Hopelessly lost / garbage-time persistence markers (strong low-ELO signal)
        lost_pos_rate = float(np.mean(s_win_b <= 10.0))
        lost_pos_moves = float(np.sum(s_win_b <= 10.0))

        # Masks: out-of-book, competitive positions, and structural game phases
        out_of_book_m = s_plies > book_plies
        comp_m = (s_win_b >= 15.0) & (s_win_b <= 85.0)
        endgame_m = s_mm <= 6
        opening_m = (s_plies <= 20) & (~endgame_m)
        middlegame_m = (s_plies > 20) & (~endgame_m)

        acpl_src = s_cap_cp[s_non_dec] if np.any(s_non_dec) else s_cap_cp
        acpl_all_moves = _safe_mean(s_cap_cp)
        acpl_oob_m = out_of_book_m & s_non_dec
        top_src = s_raw_cp[s_non_dec] if np.any(s_non_dec) else s_raw_cp

        # Missed free captures (mutual blindness marker for low ratings)
        n_free_opp = int(np.sum(s_free_opp))
        n_miss_free = int(np.sum(s_miss_free))
        missed_free_rate = float(n_miss_free / n_free_opp) if n_free_opp > 0 else np.nan

        # Castling
        castling_plies = [int(p) for p, san in zip(s_plies, s_sans) if san.startswith("O-O")]
        did_castle = 1.0 if castling_plies else 0.0
        castling_move_num = float((castling_plies[0] + 1) // 2) if castling_plies else np.nan

        # Punishing opponent mistakes (>= 15% win drop on previous ply)
        opp_err_m = (~np.isnan(s_opp_prev)) & (s_opp_prev >= 15.0)
        punish_rate = float(np.mean(s_wpl[opp_err_m] < 5.0)) if np.any(opp_err_m) else np.nan

        # Complex undecided tactical positions
        complex_m = s_non_dec & ((s_caps >= 4) | (np.abs(s_gap) >= 150.0))
        complex_win_loss = _safe_mean(s_wpl[complex_m]) if np.any(complex_m) else np.nan

        # Missed forced mate in 1/2/3
        missed_mate_1_3 = float(np.sum((s_eval_b >= 9997.0) & (s_eval_a < 9990.0)))

        # Who left the opening book first
        if first_out_ply == -1:
            left_book_first = 0.0
        else:
            out_side = "white" if (first_out_ply % 2 == 1) else "black"
            left_book_first = 1.0 if out_side == side else 0.0

        # Final game outcome & resignation threshold
        last_win_for_side = final_white_win if side == "white" else (100.0 - final_white_win)
        last_eval_for_side = float(eval_after[-1]) if turns[-1] == side else float(-eval_after[-1])
        if ended_in_checkmate == 1.0:
            player_won_eval = 1.0 if turns[-1] == side else 0.0
        elif last_win_for_side >= 75.0:
            player_won_eval = 1.0
        elif last_win_for_side <= 25.0:
            player_won_eval = 0.0
        else:
            player_won_eval = 0.5

        resign_eval_deficit = (
            float(min(max(-last_eval_for_side, 0.0), 1500.0))
            if (ended_in_checkmate == 0.0 and player_won_eval == 0.0)
            else np.nan
        )

        # Phase-specific clock discipline
        think_norm = s_think / max(base_time, 1.0)
        open_think = _safe_mean(think_norm[s_plies <= 20]) if has_clocks else np.nan
        mid_think = _safe_mean(think_norm[(s_plies > 20) & (s_plies <= 50)]) if has_clocks else np.nan
        mid_to_open_ratio = (
            float(np.clip(mid_think / (open_think + 0.002), 0.0, 20.0))
            if (not np.isnan(open_think) and not np.isnan(mid_think))
            else np.nan
        )
        valid_think_norm = think_norm[~np.isnan(think_norm)]
        fast_move_rate = (
            float(np.mean(valid_think_norm < 0.015)) if len(valid_think_norm) > 0 else np.nan
        )
        long_think_rate = (
            float(np.mean(valid_think_norm > 0.08)) if len(valid_think_norm) > 0 else np.nan
        )
        clk_end_ratio = float(s_clk_r[-1]) if (has_clocks and not np.isnan(s_clk_r[-1])) else np.nan
        time_trouble_r = float(np.mean(s_clk_r < 0.10)) if has_clocks else np.nan
        flagged_crit = (
            float(np.nanmin(s_clk_b) <= 2.0) if (has_clocks and np.any(~np.isnan(s_clk_b))) else np.nan
        )
        complexity_proxy = s_caps.astype(np.float64) + np.nan_to_num(s_vol, nan=0.0) / 5.0
        think_comp_corr = _safe_corr(think_norm, complexity_proxy) if has_clocks else np.nan

        side_stats[side] = {
            "mean_win_loss": _safe_mean(s_wpl),
            "median_win_loss": _safe_median(s_wpl),
            "p75_win_loss": _safe_percentile(s_wpl, 75.0),
            "p90_win_loss": _safe_percentile(s_wpl, 90.0),
            "max_win_loss": float(np.nanmax(s_wpl)) if len(s_wpl) > 0 else np.nan,
            "win_loss_competitive": _safe_mean(s_wpl[comp_m]) if np.any(comp_m) else np.nan,
            "acpl_capped": _safe_mean(acpl_src),
            "acpl_all_moves": acpl_all_moves,
            "acpl_out_of_book": _safe_mean(s_cap_cp[acpl_oob_m]) if np.any(acpl_oob_m) else np.nan,
            "lichess_acc_mean": _safe_mean(s_acc),
            "lichess_acc_game": lichess_acc_game,
            "lichess_acc_vol_weighted": lichess_acc_vol,
            "lichess_acc_harmonic": lichess_acc_harm,
            "lichess_acc_out_of_book": _safe_mean(s_acc[out_of_book_m]) if np.any(out_of_book_m) else np.nan,
            "lichess_acc_competitive": _safe_mean(s_acc[comp_m]) if np.any(comp_m) else np.nan,
            "lichess_acc_opening": _safe_mean(s_acc[opening_m]) if np.any(opening_m) else np.nan,
            "lichess_acc_middlegame": _safe_mean(s_acc[middlegame_m]) if np.any(middlegame_m) else np.nan,
            "lichess_acc_endgame": _safe_mean(s_acc[endgame_m]) if np.any(endgame_m) else np.nan,
            "top1_proxy_rate": float(np.mean(top_src <= 10.0)) if len(top_src) > 0 else np.nan,
            "top2_proxy_rate": float(np.mean((top_src > 10.0) & (top_src <= 35.0)))
            if len(top_src) > 0
            else np.nan,
            "zero_loss_rate": float(np.mean(s_wpl < 0.5)),
            "inaccuracy_rate": float(np.mean((s_wpl >= 5.0) & (s_wpl < 10.0))),
            "mistake_rate": float(np.mean((s_wpl >= 10.0) & (s_wpl < 20.0))),
            "blunder_rate": float(np.mean(s_wpl >= 20.0)),
            "blunder_count": float(np.sum(s_wpl >= 20.0)),
            "lost_pos_rate": lost_pos_rate,
            "lost_pos_moves": lost_pos_moves,
            "mean_abs_momentum": _safe_mean(s_mom),
            "mean_volatility": _safe_mean(s_vol),
            "left_book_first": left_book_first,
            "opening_win_loss": _safe_mean(s_wpl[opening_m]) if np.any(opening_m) else np.nan,
            "middlegame_win_loss": _safe_mean(s_wpl[middlegame_m]) if np.any(middlegame_m) else np.nan,
            "endgame_win_loss": _safe_mean(s_wpl[endgame_m]) if np.any(endgame_m) else np.nan,
            "endgame_blunder_rate": float(np.mean(s_wpl[endgame_m] >= 20.0))
            if np.any(endgame_m)
            else np.nan,
            "did_castle": did_castle,
            "castling_move_num": castling_move_num,
            "developed_minors_m10": dev_minors_m10[side],
            "early_queen_move": early_queen[side],
            "punish_opp_mistake_rate": punish_rate,
            "complex_pos_win_loss": complex_win_loss,
            "missed_mate_1_3_count": missed_mate_1_3,
            "missed_free_capture_rate": missed_free_rate,
            "missed_free_capture_count": float(n_miss_free),
            "avg_hanging_pieces": float(np.mean(s_hang_b)),
            "left_hanging_rate": float(np.mean(s_left_h)),
            "check_rate": float(np.mean(s_chk)),
            "capture_rate": float(np.mean(s_cap_m)),
            "center_control_ratio": _safe_mean(s_center),
            "avg_active_pieces_mobility": _safe_mean(s_mob),
            "pawn_weakness": _safe_mean(s_pweak),
            "rook_open_file_rate": _safe_mean(s_ropen),
            "king_pawn_shield": _safe_mean(s_kshld),
            "avg_think_time_norm": _safe_mean(think_norm),
            "std_think_time_norm": _safe_std(think_norm),
            "opening_think_norm": open_think,
            "middlegame_think_norm": mid_think,
            "mid_to_open_think_ratio": mid_to_open_ratio,
            "fast_move_rate": fast_move_rate,
            "long_think_rate": long_think_rate,
            "clock_end_ratio": clk_end_ratio,
            "time_trouble_rate": time_trouble_r,
            "flagged_or_crit_clock": flagged_crit,
            "think_complexity_corr": think_comp_corr,
            "player_won_eval": player_won_eval,
            "resign_eval_deficit": resign_eval_deficit,
        }

    # Room-level shared features combining both sides symmetrically
    w_s, b_s = side_stats["white"], side_stats["black"]
    game_shared: dict[str, float] = {
        "g_base_time_sec": base_time,
        "g_increment_sec": inc_time,
        "g_total_plies": float(total_plies),
        "g_book_plies": float(book_plies),
        "g_lead_changes": float(lead_changes),
        "g_lead_changes_per_move": float(lead_changes / max(total_plies / 2.0, 1.0)),
        "g_ended_in_checkmate": ended_in_checkmate,
        "g_final_abs_material_diff": final_abs_mat_diff,
        "g_final_abs_win_margin": float(abs(final_white_win - 50.0)),
        "g_avg_acpl_capped": _pair_avg(w_s["acpl_capped"], b_s["acpl_capped"]),
        "g_max_acpl_capped": _pair_max(w_s["acpl_capped"], b_s["acpl_capped"]),
        "g_avg_acpl_all_moves": _pair_avg(w_s["acpl_all_moves"], b_s["acpl_all_moves"]),
        "g_max_acpl_all_moves": _pair_max(w_s["acpl_all_moves"], b_s["acpl_all_moves"]),
        "g_avg_opening_loss": _pair_avg(w_s["opening_win_loss"], b_s["opening_win_loss"]),
        "g_avg_lichess_acc": _pair_avg(w_s["lichess_acc_mean"], b_s["lichess_acc_mean"]),
        "g_avg_lichess_acc_game": _pair_avg(w_s["lichess_acc_game"], b_s["lichess_acc_game"]),
        "g_min_lichess_acc_game": _pair_min(w_s["lichess_acc_game"], b_s["lichess_acc_game"]),
        "g_avg_lichess_acc_oob": _pair_avg(w_s["lichess_acc_out_of_book"], b_s["lichess_acc_out_of_book"]),
        "g_avg_blunder_rate": _pair_avg(w_s["blunder_rate"], b_s["blunder_rate"]),
        "g_min_blunder_rate": _pair_min(w_s["blunder_rate"], b_s["blunder_rate"]),
        "g_avg_missed_free_capture_rate": _pair_avg(
            w_s["missed_free_capture_rate"], b_s["missed_free_capture_rate"]
        ),
        "g_max_lost_pos_rate": _pair_max(w_s["lost_pos_rate"], b_s["lost_pos_rate"]),
        "g_avg_think_norm": _pair_avg(w_s["avg_think_time_norm"], b_s["avg_think_time_norm"]),
    }

    game_id = str(df["game_id"].iloc[0])
    rows_out: list[dict[str, Any]] = []
    for side, opp in (("white", "black"), ("black", "white")):
        rec: dict[str, Any] = {
            "game_id": game_id,
            "turn": side,
        }
        if include_target and "player_elo" in df.columns:
            side_rows = df[df["turn"] == side]
            rec["player_elo"] = float(side_rows["player_elo"].iloc[0])
            if "opponent_elo" in df.columns:
                rec["opponent_elo"] = float(side_rows["opponent_elo"].iloc[0])

        for k, v in side_stats[side].items():
            rec[f"p_{k}"] = v
        for k in OPPONENT_MIRROR_FEATURES:
            rec[f"o_{k}"] = side_stats[opp][k]
        rec.update(game_shared)
        rows_out.append(rec)

    return rows_out


def get_elo_feature_columns(elo_df: pd.DataFrame) -> list[str]:
    """Return all model input feature columns (strictly excluding IDs and ELO targets)."""
    return [c for c in elo_df.columns if c.startswith(("p_", "o_", "g_"))]


def build_elo_dataset(
    raw_path: Path = RAW_DATA_PATH,
    cache_path: Path = ELO_FEATURES_CACHE_PATH,
    min_plies: int = 10,
    force_rebuild: bool = False,
) -> pd.DataFrame:
    """Build and cache the game-player ELO regression dataset from a raw_moves parquet."""
    if cache_path.exists() and not force_rebuild:
        print(f"Loading cached ELO features from {cache_path}...")
        return pd.read_parquet(cache_path)

    book_prefixes = load_opening_book_prefixes()
    raw_df = pd.read_parquet(raw_path)
    raw_df = add_target_columns(raw_df)

    grouped = raw_df.groupby("game_id", sort=False)
    n_games = grouped.ngroups
    print(f"Extracting v3 ELO features across {n_games:,} games...")

    t0 = time.perf_counter()
    all_records: list[dict[str, Any]] = []
    for idx, (_, gdf) in enumerate(grouped, start=1):
        if len(gdf) < min_plies:
            continue
        all_records.extend(
            extract_elo_features_for_game(gdf, book_prefixes=book_prefixes, include_target=True)
        )
        if idx % 1000 == 0 or idx == n_games:
            print(f"  Processed {idx:,}/{n_games:,} games ({time.perf_counter() - t0:.1f}s)...")

    elo_df = pd.DataFrame(all_records)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    elo_df.to_parquet(cache_path, index=False)
    return elo_df