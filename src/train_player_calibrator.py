import io
import json
import os
import re
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import pandas as pd
import requests
from sklearn.linear_model import RidgeCV
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    median_absolute_error,
    r2_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

try:
    import zstandard as zstd
except ImportError as exc:
    raise ImportError("Missing 'zstandard' package. Install with: pip install zstandard") from exc

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.build_elo_dataset import ELO_TEST_V3_PATH, ELO_TRAIN_V3_PATH
from src.elo_features import (
    ECO_BOOK_PATH,
    ensure_opening_book,
    extract_elo_features_for_game,
    load_opening_book_prefixes,
)
from src.elo_predict import load_elo_artifacts
from src.predict import parse_pgn_to_raw_df

CAL_CACHE_PATH = PROJECT_ROOT / "data" / "player_calibration_games.parquet"
LEGACY_CACHE_PATH = PROJECT_ROOT / "data" / "exp_player_games.parquet"
CALIBRATOR_PATH = PROJECT_ROOT / "models" / "player_calibrator_v3.json"

# Strictly unseen Lichess months (v3 was trained on 2024-06, 2024-04, 2024-01)
UNSEEN_LICHESS_URLS = [
    "https://database.lichess.org/standard/lichess_db_standard_rated_2024-05.pgn.zst",
    "https://database.lichess.org/standard/lichess_db_standard_rated_2024-03.pgn.zst",
]

BUCKET_SPECS: list[tuple[str, int, int, int]] = [
    ("<950", 400, 950, 150),
    ("950-1199", 950, 1200, 150),
    ("1200-1499", 1200, 1500, 150),
    ("1500-1799", 1500, 1800, 150),
    ("1800-2099", 1800, 2100, 150),
    ("2100+", 2100, 3500, 150),
]
BUCKETS = [name for name, _, _, _ in BUCKET_SPECS]
TARGET_PLAYERS_PER_BUCKET: dict[str, int] = {name: tgt for name, _, _, tgt in BUCKET_SPECS}

FEATURES = [
    "v3_gavg_mean",
    "v3_gavg_median",
    "v3_side_mean",
    "v3_side_median",
    "v3_gavg_std",
]

GAMES_PER_PLAYER = 5
MAX_ELO_DIFF = 300
MAX_PLAYER_ELO_SPREAD = 250
MIN_PLIES = 10
MAX_STREAM_SECONDS = 480.0
RANDOM_STATE = 42
N_CV_FOLDS = 5

_SITE_RE = re.compile(r'^\[Site "https?://lichess\.org/([^"]+)"\]', re.MULTILINE)
_WHITE_RE = re.compile(r'^\[White "([^"]+)"\]', re.MULTILINE)
_BLACK_RE = re.compile(r'^\[Black "([^"]+)"\]', re.MULTILINE)
_WELO_RE = re.compile(r'^\[WhiteElo "(\d+)"\]', re.MULTILINE)
_BELO_RE = re.compile(r'^\[BlackElo "(\d+)"\]', re.MULTILINE)
_TC_RE = re.compile(r'^\[TimeControl "(\d+)\+(\d+)"\]', re.MULTILINE)

_WORKER_BOOK: frozenset[tuple[str, ...]] | None = None


def _init_worker(book_path_str: str) -> None:
    global _WORKER_BOOK
    _WORKER_BOOK = load_opening_book_prefixes(book_path_str)


def _bucket_for_elo(elo: float) -> str | None:
    for name, lo, hi, _ in BUCKET_SPECS:
        if lo <= elo < hi:
            return name
    return None


def _iter_pgn_strings_from_zst_stream(raw_binary_stream) -> Iterator[str]:
    dctx = zstd.ZstdDecompressor()
    with dctx.stream_reader(raw_binary_stream) as reader:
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


def _parse_player_bundle(
    args: tuple[str, str, list[tuple[str, str, str]]],
) -> list[dict[str, Any]]:
    global _WORKER_BOOK
    if _WORKER_BOOK is None:
        _WORKER_BOOK = load_opening_book_prefixes(str(ECO_BOOK_PATH))

    username, bucket_name, game_specs = args
    rows_out: list[dict[str, Any]] = []
    valid_games = 0

    for _, target_side, pgn_text in game_specs:
        try:
            info, raw_df = parse_pgn_to_raw_df(pgn_text)
            if info["needs_engine"] or not info["has_clocks"] or len(raw_df) < MIN_PLIES:
                continue
            recs = extract_elo_features_for_game(
                raw_df,
                book_prefixes=_WORKER_BOOK,
                include_target=True,
            )
            if len(recs) != 2:
                continue
            for r in recs:
                r["target_player"] = username
                r["target_bucket"] = bucket_name
                r["target_side"] = target_side
                r["is_target_side"] = 1 if r["turn"] == target_side else 0
            rows_out.extend(recs)
            valid_games += 1
        except Exception:
            continue

    return rows_out if valid_games == GAMES_PER_PLAYER else []


def _load_excluded_game_ids() -> set[str]:
    """Ensure zero game overlap with v3 train/test splits."""
    excluded: set[str] = set()
    for p in (ELO_TRAIN_V3_PATH, ELO_TEST_V3_PATH):
        if p.exists():
            s = pd.read_parquet(p, columns=["game_id"])["game_id"].astype(str)
            excluded.update(s.tolist())
    return excluded


def collect_or_load_calibration_games() -> pd.DataFrame:
    """Load cached unseen player bundles or stream them fresh from Lichess archives."""
    if CAL_CACHE_PATH.exists():
        print(f"Loading cached calibration games from {CAL_CACHE_PATH}...")
        return pd.read_parquet(CAL_CACHE_PATH)
    if LEGACY_CACHE_PATH.exists():
        print(f"Loading existing calibration games from {LEGACY_CACHE_PATH}...")
        return pd.read_parquet(LEGACY_CACHE_PATH)

    ensure_opening_book(ECO_BOOK_PATH)
    excluded_gids = _load_excluded_game_ids()

    stream_targets = {name: int(round(tgt * 1.06)) for name, tgt in TARGET_PLAYERS_PER_BUCKET.items()}
    completed_players: dict[str, list[tuple[str, str, list[tuple[str, str, str]]]]] = {
        name: [] for name in BUCKETS
    }
    pending: dict[str, list[tuple[str, str, int, str]]] = defaultdict(list)
    finished_users: set[str] = set()
    used_gids: set[str] = set(excluded_gids)

    t0 = time.perf_counter()
    last_print = t0
    scanned = 0
    headers = {"User-Agent": "ChessBlunderPredictor-Calibrator/1.0"}

    def _all_done() -> bool:
        return all(len(completed_players[b]) >= stream_targets[b] for b in stream_targets)

    print(
        f"Streaming unseen Lichess archives to collect {sum(TARGET_PLAYERS_PER_BUCKET.values())} "
        f"players x {GAMES_PER_PLAYER} games..."
    )

    for url in UNSEEN_LICHESS_URLS:
        if _all_done() or (time.perf_counter() - t0) >= MAX_STREAM_SECONDS:
            break
        print(f"  Streaming: {url}")
        resp = requests.get(url, stream=True, timeout=30, headers=headers)
        resp.raise_for_status()
        try:
            for raw_pgn in _iter_pgn_strings_from_zst_stream(resp.raw):
                scanned += 1
                now = time.perf_counter()
                if now - last_print >= 5.0:
                    prog = " · ".join(
                        f"{b}:{len(completed_players[b])}/{TARGET_PLAYERS_PER_BUCKET[b]}"
                        for b in BUCKETS
                    )
                    print(f"  [{now - t0:5.1f}s] scanned {scanned:,} | {prog}")
                    last_print = now
                    if now - t0 >= MAX_STREAM_SECONDS:
                        break

                if "[%eval " not in raw_pgn or "[%clk " not in raw_pgn or " 10." not in raw_pgn:
                    continue

                m_w_elo = _WELO_RE.search(raw_pgn)
                m_b_elo = _BELO_RE.search(raw_pgn)
                if not (m_w_elo and m_b_elo):
                    continue
                w_elo, b_elo = int(m_w_elo.group(1)), int(m_b_elo.group(1))
                if abs(w_elo - b_elo) > MAX_ELO_DIFF:
                    continue

                m_tc = _TC_RE.search(raw_pgn)
                if not m_tc or int(m_tc.group(1)) < 60:
                    continue

                m_w = _WHITE_RE.search(raw_pgn)
                m_b = _BLACK_RE.search(raw_pgn)
                m_site = _SITE_RE.search(raw_pgn)
                if not (m_w and m_b and m_site):
                    continue

                gid = m_site.group(1)
                if gid in used_gids:
                    continue

                candidates: list[tuple[str, str, int, str]] = []
                for user_raw, side, elo in ((m_w.group(1), "white", w_elo), (m_b.group(1), "black", b_elo)):
                    u_low = user_raw.strip().lower()
                    if not u_low or u_low in ("anonymous", "?") or u_low in finished_users:
                        continue
                    bname = _bucket_for_elo(float(elo))
                    if bname is None or len(completed_players[bname]) >= stream_targets[bname]:
                        continue
                    if u_low in pending:
                        elos_so_far = [x[2] for x in pending[u_low]] + [elo]
                        if max(elos_so_far) - min(elos_so_far) > MAX_PLAYER_ELO_SPREAD:
                            continue
                    candidates.append((u_low, side, elo, bname))

                if not candidates:
                    continue

                candidates.sort(key=lambda c: len(pending.get(c[0], [])), reverse=True)
                chosen_user, chosen_side, chosen_elo, _ = candidates[0]

                used_gids.add(gid)
                pending[chosen_user].append((gid, chosen_side, chosen_elo, raw_pgn))

                if len(pending[chosen_user]) >= GAMES_PER_PLAYER:
                    bundle = pending.pop(chosen_user)[:GAMES_PER_PLAYER]
                    final_bucket = _bucket_for_elo(float(np.mean([x[2] for x in bundle])))
                    finished_users.add(chosen_user)
                    if final_bucket is not None and len(completed_players[final_bucket]) < stream_targets[final_bucket]:
                        specs = [(g, s, p) for g, s, _, p in bundle]
                        completed_players[final_bucket].append((chosen_user, final_bucket, specs))
                        if _all_done():
                            break

                if len(pending) > 75_000 and scanned % 20_000 == 0:
                    drop_keys = [k for k, v in pending.items() if len(v) == 1]
                    for k in drop_keys[:40_000]:
                        del pending[k]
        finally:
            resp.close()

    all_bundles = [item for b in BUCKETS for item in completed_players[b]]
    n_workers = min(max((os.cpu_count() or 4) - 2, 2), 10)
    print(f"\nParsing {len(all_bundles)} player bundles with {n_workers} workers...")

    parsed_rows: list[dict[str, Any]] = []
    kept_by_bucket: dict[str, int] = defaultdict(int)

    with ProcessPoolExecutor(
        max_workers=n_workers,
        initializer=_init_worker,
        initargs=(str(ECO_BOOK_PATH),),
    ) as pool:
        for res in pool.map(_parse_player_bundle, all_bundles, chunksize=8):
            if not res:
                continue
            bname = str(res[0]["target_bucket"])
            if kept_by_bucket[bname] < TARGET_PLAYERS_PER_BUCKET[bname]:
                parsed_rows.extend(res)
                kept_by_bucket[bname] += 1

    games_df = pd.DataFrame(parsed_rows)
    CAL_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    games_df.to_parquet(CAL_CACHE_PATH, index=False)
    print(f"Cached {len(games_df) // 2:,} games across {games_df['target_player'].nunique():,} players to {CAL_CACHE_PATH}.")
    return games_df


def build_summary_table(target_df: pd.DataFrame, n_games: int) -> pd.DataFrame:
    """Aggregate each player's first `n_games` v3 Lichess-scale predictions into ScaleInv-5 features."""
    rows: list[dict[str, Any]] = []
    for player, pdf in target_df.groupby("target_player", sort=False):
        sub = pdf.head(n_games)
        if len(sub) < n_games:
            continue
        g_preds = sub["v3_game_avg_pred"].to_numpy(dtype=np.float64)
        s_preds = sub["v3_side_pred"].to_numpy(dtype=np.float64)
        g_mean = float(np.mean(g_preds))
        g_med = float(np.median(g_preds))
        g_std = float(np.std(g_preds, ddof=1)) if len(g_preds) >= 2 else 0.0

        rows.append(
            {
                "target_player": str(player),
                "target_bucket": str(pdf["target_bucket"].iloc[0]),
                "actual_avg_elo": float(pdf["player_elo"].mean()),
                "dom_base_time_sec": float(pdf["g_base_time_sec"].median()),
                "v3_gavg_blend": 0.5 * (g_mean + g_med),
                "v3_gavg_mean": g_mean,
                "v3_gavg_median": g_med,
                "v3_side_mean": float(np.mean(s_preds)),
                "v3_side_median": float(np.median(s_preds)),
                "v3_gavg_std": g_std,
            }
        )
    return pd.DataFrame(rows)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    abs_err = np.abs(y_true - y_pred)
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "medae": float(median_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
        "within_150": float(np.mean(abs_err <= 150.0)),
        "within_200": float(np.mean(abs_err <= 200.0)),
    }


def compute_bucket_weights(buckets: np.ndarray) -> np.ndarray:
    w = np.ones(len(buckets), dtype=np.float64)
    unique_b = np.unique(buckets)
    for b in unique_b:
        m = buckets == b
        w[m] = len(buckets) / (len(unique_b) * float(np.sum(m)))
    return w / float(np.mean(w))


def _make_ridge_pipeline() -> Pipeline:
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            ("reg", RidgeCV(alphas=np.logspace(-2, 3, 40))),
        ]
    )


def main() -> None:
    t0 = time.perf_counter()
    games_df = collect_or_load_calibration_games()

    v3_model, v3_meta, _ = load_elo_artifacts()
    v3_feats: list[str] = v3_meta["features"]
    for col in v3_feats:
        if col not in games_df.columns:
            games_df[col] = np.nan

    games_df["v3_side_pred"] = np.clip(
        v3_model.predict(games_df[v3_feats].astype(np.float64)), 400.0, 3200.0
    )
    games_df["v3_game_avg_pred"] = games_df.groupby(["target_player", "game_id"])[
        "v3_side_pred"
    ].transform("mean")

    target_df = games_df[games_df["is_target_side"] == 1].copy()
    df5 = build_summary_table(target_df, n_games=5)
    df3 = build_summary_table(target_df, n_games=3)

    y = df5["actual_avg_elo"].to_numpy(dtype=np.float64)
    buckets = df5["target_bucket"].to_numpy()
    w = compute_bucket_weights(buckets)

    base5 = df5["v3_gavg_blend"].to_numpy(dtype=np.float64)
    base3 = df3["v3_gavg_blend"].to_numpy(dtype=np.float64)

    skf = StratifiedKFold(n_splits=N_CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    oof5 = np.empty(len(y), dtype=np.float64)
    oof3 = np.empty(len(y), dtype=np.float64)

    for tr_idx, val_idx in skf.split(df5[FEATURES], buckets):
        pipe = _make_ridge_pipeline()
        pipe.fit(df5[FEATURES].iloc[tr_idx], y[tr_idx], reg__sample_weight=w[tr_idx])
        oof5[val_idx] = np.clip(pipe.predict(df5[FEATURES].iloc[val_idx]), 400.0, 3200.0)
        oof3[val_idx] = np.clip(pipe.predict(df3[FEATURES].iloc[val_idx]), 400.0, 3200.0)

    m_base5 = compute_metrics(y, base5)
    m_ridge5 = compute_metrics(y, oof5)
    m_base3 = compute_metrics(y, base3)
    m_ridge3 = compute_metrics(y, oof3)

    print(f"=== 1. ScaleInv-5 Ridge Calibration vs. Baseline ({len(df5):,} Unseen Players, 5-Fold OOF) ===")
    print(
        f"  Baseline 5g (v3 50/50)     | MAE={m_base5['mae']:5.1f} | MedAE={m_base5['medae']:5.1f} | "
        f"R²={m_base5['r2']:+.3f} | ±150={m_base5['within_150']*100:4.1f}% | ±200={m_base5['within_200']*100:4.1f}%"
    )
    print(
        f"  ScaleInv-5 Ridge 5g        | MAE={m_ridge5['mae']:5.1f} | MedAE={m_ridge5['medae']:5.1f} | "
        f"R²={m_ridge5['r2']:+.3f} | ±150={m_ridge5['within_150']*100:4.1f}% | ±200={m_ridge5['within_200']*100:4.1f}%"
    )
    print(
        f"  3-Game Transfer            | Baseline MAE={m_base3['mae']:5.1f} (R²={m_base3['r2']:+.3f}) -> "
        f"Ridge MAE={m_ridge3['mae']:5.1f} (R²={m_ridge3['r2']:+.3f})"
    )

    bucket_breakdown: dict[str, dict[str, float]] = {}
    print("\n=== 2. 5-Game Bucket Breakdown (Baseline vs. ScaleInv-5 Ridge) ===")
    for b in BUCKETS:
        m = buckets == b
        if not np.any(m):
            continue
        yt = y[m]
        b_mae, b_bias = float(mean_absolute_error(yt, base5[m])), float(np.mean(base5[m] - yt))
        r_mae, r_bias = float(mean_absolute_error(yt, oof5[m])), float(np.mean(oof5[m] - yt))
        r_w200 = float(np.mean(np.abs(oof5[m] - yt) <= 200.0))
        bucket_breakdown[b] = {
            "n": int(np.sum(m)),
            "baseline_mae": b_mae,
            "baseline_bias": b_bias,
            "ridge_mae": r_mae,
            "ridge_bias": r_bias,
            "ridge_within_200": r_w200,
        }
        print(
            f"  {b:<10} (n={int(np.sum(m)):>3}) | Base: {b_mae:5.1f} ({b_bias:+6.1f}) -> "
            f"Ridge: {r_mae:5.1f} ({r_bias:+6.1f}) | ±200={r_w200*100:4.1f}%"
        )

    final_pipe = _make_ridge_pipeline()
    final_pipe.fit(df5[FEATURES], y, reg__sample_weight=w)

    scaler: StandardScaler = final_pipe.named_steps["scaler"]
    reg: RidgeCV = final_pipe.named_steps["reg"]
    coef_raw = reg.coef_ / scaler.scale_
    intercept_raw = float(reg.intercept_ - np.sum(coef_raw * scaler.mean_))

    X_np = df5[FEATURES].to_numpy(dtype=np.float64)
    assert np.allclose(final_pipe.predict(df5[FEATURES]), intercept_raw + X_np @ coef_raw, atol=1e-6)

    coefs_dict = {f: float(c) for f, c in zip(FEATURES, coef_raw)}
    elo_slope_sum = sum(coefs_dict[f] for f in FEATURES if f != "v3_gavg_std")
    fixed_point = -intercept_raw / (elo_slope_sum - 1.0) if abs(elo_slope_sum - 1.0) > 1e-6 else np.nan

    payload = {
        "calibrator_version": "scaleinv5_ridge_v3",
        "base_model_version": v3_meta.get("model_version", "lgbm_elo_v3_2d_balanced"),
        "scale": "lichess",
        "min_games": 2,
        "clip_min": 400.0,
        "clip_max": 3200.0,
        "features": FEATURES,
        "intercept": intercept_raw,
        "coefficients": coefs_dict,
        "ridge_alpha": float(reg.alpha_),
        "elo_slope_sum": float(elo_slope_sum),
        "fixed_point_elo": float(fixed_point),
        "n_calibration_players": int(len(df5)),
        "oof_metrics_5g": m_ridge5,
        "oof_metrics_3g_transfer": m_ridge3,
        "baseline_metrics_5g": m_base5,
        "bucket_breakdown_5g": bucket_breakdown,
    }

    CALIBRATOR_PATH.parent.mkdir(parents=True, exist_ok=True)
    with CALIBRATOR_PATH.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print(f"\nSaved calibrator to {CALIBRATOR_PATH} in {time.perf_counter() - t0:.2f}s.")


if __name__ == "__main__":
    main()