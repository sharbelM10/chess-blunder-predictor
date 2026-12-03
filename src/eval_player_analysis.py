import io
import json
import os
import re
import sys
import time
from collections import defaultdict
from concurrent.futures import Future, ProcessPoolExecutor
from pathlib import Path
from typing import Any, Iterator

import joblib
import numpy as np
import pandas as pd
import requests
import zstandard as zstd
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    median_absolute_error,
    r2_score,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.elo_features import (
    ECO_BOOK_PATH,
    ensure_opening_book,
    extract_elo_features_for_game,
    load_opening_book_prefixes,
)
from src.elo_predict import ELO_METADATA_PATH, ELO_MODEL_PATH
from src.predict import parse_pgn_to_raw_df

# Strictly temporally unseen month (model was trained on 2024-06)
UNSEEN_ARCHIVE_URL = (
    "https://database.lichess.org/standard/lichess_db_standard_rated_2024-05.pgn.zst"
)

BUCKETS: list[tuple[str, int, int]] = [
    ("<1200", 400, 1200),
    ("1200-1499", 1200, 1500),
    ("1500-1799", 1500, 1800),
    ("1800-2099", 1800, 2100),
    ("2100+", 2100, 3500),
]

PLAYERS_PER_BUCKET = 30        # 150 players total = 750 unseen games
GAMES_PER_PLAYER = 5
CANDIDATE_PGNS_PER_PLAYER = 6  # small buffer in case 1 PGN lacks final eval
MIN_PLIES = 10
MAX_SCAN_SECONDS = 240.0       # hard safety cap so the benchmark always finishes cleanly

_WHITE_RE = re.compile(r'^\[White "([^"]+)"\]', re.MULTILINE)
_BLACK_RE = re.compile(r'^\[Black "([^"]+)"\]', re.MULTILINE)
_WELO_RE = re.compile(r'^\[WhiteElo "(\d+)"\]', re.MULTILINE)
_BELO_RE = re.compile(r'^\[BlackElo "(\d+)"\]', re.MULTILINE)
_TC_RE = re.compile(r'^\[TimeControl "(\d+)\+(\d+)"\]', re.MULTILINE)

_W_BOOK: frozenset[tuple[str, ...]] | None = None
_W_MODEL: Any = None
_W_FEATURES: list[str] = []


def _init_worker(book_path_str: str) -> None:
    """Load ECO book and LightGBM ELO model once per worker (no SHAP overhead)."""
    global _W_BOOK, _W_MODEL, _W_FEATURES
    _W_BOOK = load_opening_book_prefixes(book_path_str)
    _W_MODEL = joblib.load(ELO_MODEL_PATH)
    with ELO_METADATA_PATH.open("r", encoding="utf-8") as f:
        _W_FEATURES = json.load(f)["features"]


def _bucket_name(elo: float) -> str | None:
    for name, lo, hi in BUCKETS:
        if lo <= elo < hi:
            return name
    return None


def _evaluate_player_pack(
    payload: tuple[str, str, list[tuple[str, int, str]]],
) -> dict[str, Any] | None:
    """Extract features & run LightGBM predictions for one player's candidate PGNs."""
    global _W_BOOK, _W_MODEL, _W_FEATURES
    bname, username, game_items = payload

    actuals: list[float] = []
    p_preds: list[float] = []
    g_preds: list[float] = []
    plies_list: list[int] = []

    for side, actual_elo, pgn_text in game_items:
        try:
            info, raw_df = parse_pgn_to_raw_df(pgn_text)
            if info["needs_engine"] or not info["has_clocks"] or len(raw_df) < MIN_PLIES:
                continue
            rows = extract_elo_features_for_game(
                raw_df,
                book_prefixes=_W_BOOK,
                include_target=False,
            )
            if len(rows) != 2:
                continue

            feat_df = pd.DataFrame(rows)
            for col in _W_FEATURES:
                if col not in feat_df.columns:
                    feat_df[col] = np.nan
            X = feat_df[_W_FEATURES].astype(np.float64)
            preds = np.clip(_W_MODEL.predict(X), 400.0, 3200.0)

            turn_idx = {str(r["turn"]): i for i, r in enumerate(rows)}
            w_p = float(preds[turn_idx["white"]])
            b_p = float(preds[turn_idx["black"]])

            actuals.append(float(actual_elo))
            p_preds.append(w_p if side == "white" else b_p)
            g_preds.append(0.5 * (w_p + b_p))
            plies_list.append(int(len(raw_df)))

            if len(actuals) >= GAMES_PER_PLAYER:
                break
        except Exception:
            continue

    if len(actuals) < GAMES_PER_PLAYER:
        return None

    return {
        "bucket": bname,
        "user": username,
        "actuals": actuals,
        "p_preds": p_preds,
        "g_preds": g_preds,
        "plies": plies_list,
    }


def _iter_pgns_from_url(url: str) -> Iterator[str]:
    headers = {"User-Agent": "ChessBlunderPredictor-Eval/2.0"}
    resp = requests.get(url, stream=True, timeout=30, headers=headers)
    resp.raise_for_status()
    try:
        dctx = zstd.ZstdDecompressor()
        with dctx.stream_reader(resp.raw) as reader:
            text_stream = io.TextIOWrapper(reader, encoding="utf-8", errors="ignore")
            buf: list[str] = []
            for line in text_stream:
                if line.startswith("[Event ") and buf:
                    yield "".join(buf)
                    buf = [line]
                else:
                    buf.append(line)
            if buf:
                yield "".join(buf)
    finally:
        resp.close()


def _agg_all(arr: np.ndarray, plies: np.ndarray) -> dict[str, float]:
    """Compute 7 robust and weighted estimators for a 5-game prediction array."""
    s = np.sort(arr)
    mean_v = float(np.mean(s))
    med_v = float(np.median(s))
    trimmed_v = float(np.mean(s[1:-1])) if len(s) >= 3 else mean_v
    winsor_v = float(np.mean(np.clip(s, s[1], s[-2]))) if len(s) >= 3 else mean_v
    trimean_v = float(0.25 * s[1] + 0.50 * s[2] + 0.25 * s[3]) if len(s) == 5 else med_v
    blend_v = 0.5 * (mean_v + med_v)

    w = np.sqrt(plies.astype(np.float64))
    w = w / np.sum(w)
    wmean_v = float(np.sum(w * arr))

    return {
        "mean": mean_v,
        "median": med_v,
        "trimmed": trimmed_v,
        "mean_med": blend_v,
        "trimean": trimean_v,
        "winsor": winsor_v,
        "w_plies": wmean_v,
    }


def _metric_row(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    err = np.abs(y_true - y_pred)
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "medae": float(median_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "r2": float(r2_score(y_true, y_pred)),
        "bias": float(np.mean(y_pred - y_true)),
        "w150": float(np.mean(err <= 150.0)) * 100.0,
        "w200": float(np.mean(err <= 200.0)) * 100.0,
    }


def _fmt_metrics(m: dict[str, float]) -> str:
    return (
        f"MAE={m['mae']:5.1f} | MedAE={m['medae']:5.1f} | RMSE={m['rmse']:5.1f} | "
        f"R²={m['r2']:+.3f} | Bias={m['bias']:+6.1f} | ±150={m['w150']:4.1f}% | ±200={m['w200']:4.1f}%"
    )


def main() -> None:
    ensure_opening_book(ECO_BOOK_PATH)
    n_workers = min(max((os.cpu_count() or 4) - 2, 2), 10)
    bucket_names = [b[0] for b in BUCKETS]
    goal_total = PLAYERS_PER_BUCKET * len(BUCKETS)

    print(
        f"Streaming temporally unseen games (2024-05) to collect {goal_total} players "
        f"({PLAYERS_PER_BUCKET}/bucket x {GAMES_PER_PLAYER} games) using {n_workers} workers..."
    )

    user_buffers: dict[str, list[tuple[str, int, str]]] = defaultdict(list)
    submitted_users: set[str] = set()
    done_by_bucket: dict[str, int] = {name: 0 for name in bucket_names}
    queued_by_bucket: dict[str, int] = {name: 0 for name in bucket_names}
    completed_players: list[dict[str, Any]] = []
    in_flight: list[tuple[str, Future]] = []

    t0 = time.perf_counter()
    last_print = t0
    scanned = 0

    def all_done() -> bool:
        return all(done_by_bucket[n] >= PLAYERS_PER_BUCKET for n in bucket_names)

    def bucket_full_or_covered(bname: str) -> bool:
        needed = PLAYERS_PER_BUCKET - done_by_bucket[bname]
        if needed <= 0:
            return True
        return queued_by_bucket[bname] >= needed + max(4, needed // 3)

    def drain(wait_all: bool = False) -> None:
        nonlocal in_flight, last_print
        still: list[tuple[str, Future]] = []
        for bname, fut in in_flight:
            if wait_all or fut.done():
                queued_by_bucket[bname] = max(0, queued_by_bucket[bname] - 1)
                res = fut.result()
                if res is not None and done_by_bucket[bname] < PLAYERS_PER_BUCKET:
                    completed_players.append(res)
                    done_by_bucket[bname] += 1
            else:
                still.append((bname, fut))
        in_flight = still

        now = time.perf_counter()
        if now - last_print >= 5.0 or wait_all:
            status = " · ".join(f"{n}:{done_by_bucket[n]}/{PLAYERS_PER_BUCKET}" for n in bucket_names)
            print(f"  [{now - t0:5.1f}s] {len(completed_players):3d}/{goal_total} players (scanned {scanned:,}) | {status}")
            last_print = now

    with ProcessPoolExecutor(
        max_workers=n_workers,
        initializer=_init_worker,
        initargs=(str(ECO_BOOK_PATH),),
    ) as pool:
        for raw_pgn in _iter_pgns_from_url(UNSEEN_ARCHIVE_URL):
            scanned += 1
            if scanned % 10_000 == 0:
                drain(wait_all=False)
                if all_done() or (time.perf_counter() - t0) >= MAX_SCAN_SECONDS:
                    break

            if "[%eval " not in raw_pgn or "[%clk " not in raw_pgn or " 10." not in raw_pgn:
                continue

            m_tc = _TC_RE.search(raw_pgn)
            if not m_tc or int(m_tc.group(1)) < 60:
                continue

            m_w = _WHITE_RE.search(raw_pgn)
            m_b = _BLACK_RE.search(raw_pgn)
            m_we = _WELO_RE.search(raw_pgn)
            m_be = _BELO_RE.search(raw_pgn)
            if not (m_w and m_b and m_we and m_be):
                continue

            for side, uname, elo_str in (
                ("white", m_w.group(1), m_we.group(1)),
                ("black", m_b.group(1), m_be.group(1)),
            ):
                if uname in submitted_users or uname == "?" or uname.startswith("Anonymous"):
                    continue
                elo_val = int(elo_str)
                bname = _bucket_name(float(elo_val))
                if bname is None or bucket_full_or_covered(bname):
                    continue

                buf = user_buffers[uname]
                buf.append((side, elo_val, raw_pgn))
                if len(buf) >= CANDIDATE_PGNS_PER_PLAYER:
                    avg_elo = float(np.mean([e for _, e, _ in buf]))
                    final_bucket = _bucket_name(avg_elo)
                    submitted_users.add(uname)
                    pack = user_buffers.pop(uname)
                    if final_bucket and not bucket_full_or_covered(final_bucket):
                        queued_by_bucket[final_bucket] += 1
                        in_flight.append(
                            (final_bucket, pool.submit(_evaluate_player_pack, (final_bucket, uname, pack)))
                        )

            while len(in_flight) >= n_workers * 4:
                time.sleep(0.05)
                drain(wait_all=False)

        drain(wait_all=True)

    # Aggregate results across all collected players
    single_true, single_p, single_g = [], [], []
    records: list[dict[str, Any]] = []

    for rec in completed_players:
        act = np.asarray(rec["actuals"], dtype=np.float64)
        p_arr = np.asarray(rec["p_preds"], dtype=np.float64)
        g_arr = np.asarray(rec["g_preds"], dtype=np.float64)
        pl_arr = np.asarray(rec["plies"], dtype=np.int32)

        single_true.extend(act.tolist())
        single_p.extend(p_arr.tolist())
        single_g.extend(g_arr.tolist())

        row: dict[str, Any] = {
            "bucket": rec["bucket"],
            "user": rec["user"],
            "actual_elo": float(np.mean(act)),
        }
        for k, v in _agg_all(p_arr, pl_arr).items():
            row[f"p_{k}"] = v
        for k, v in _agg_all(g_arr, pl_arr).items():
            row[f"g_{k}"] = v
        records.append(row)

    df = pd.DataFrame(records)
    print(f"\nEvaluated {len(df)} unique unseen players x {GAMES_PER_PLAYER} games ({len(single_true)} games total):")
    print("Players per bucket: " + ", ".join(f"{n}={int((df['bucket'] == n).sum())}" for n in bucket_names))

    print("\n=== Single-Game Baseline (same games) ===")
    print(f"  {'Single Game — Player-Side':<36} {_fmt_metrics(_metric_row(np.array(single_true), np.array(single_p)))}")
    print(f"  {'Single Game — Game-Avg':<36} {_fmt_metrics(_metric_row(np.array(single_true), np.array(single_g)))}")

    print(f"\n=== 5-Game Aggregation Comparison (n={len(df)} players, sorted by MAE) ===")
    y_true = df["actual_elo"].to_numpy()
    method_labels = [
        ("p_mean", "Player-Side · Mean"),
        ("p_median", "Player-Side · Median"),
        ("p_trimmed", "Player-Side · Trimmed Mean (mid 3)"),
        ("p_mean_med", "Player-Side · 50/50 Mean+Median"),
        ("p_trimean", "Player-Side · Tukey Trimean"),
        ("p_winsor", "Player-Side · Winsorized Mean"),
        ("p_w_plies", "Player-Side · √Plies Weighted"),
        ("g_mean", "Game-Avg    · Mean"),
        ("g_median", "Game-Avg    · Median"),
        ("g_trimmed", "Game-Avg    · Trimmed Mean (mid 3)"),
        ("g_mean_med", "Game-Avg    · 50/50 Mean+Median"),
        ("g_trimean", "Game-Avg    · Tukey Trimean"),
        ("g_winsor", "Game-Avg    · Winsorized Mean"),
        ("g_w_plies", "Game-Avg    · √Plies Weighted"),
    ]

    scored = [(col, lbl, _metric_row(y_true, df[col].to_numpy())) for col, lbl in method_labels]
    scored.sort(key=lambda x: x[2]["mae"])
    for rank, (col, lbl, m) in enumerate(scored, start=1):
        print(f"  {rank:2d}. {lbl:<35} {_fmt_metrics(m)}")

    best_col, best_lbl, _ = scored[0]
    print(f"\n=== Winning Method Breakdown by ELO Bucket: {best_lbl} ===")
    for n in bucket_names:
        sub = df[df["bucket"] == n]
        if sub.empty:
            continue
        m = _metric_row(sub["actual_elo"].to_numpy(), sub[best_col].to_numpy())
        print(f"  {n:<10} (n={len(sub):2d}) | {_fmt_metrics(m)}")


if __name__ == "__main__":
    main()