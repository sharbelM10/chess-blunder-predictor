import io
import os
import re
import sys
import time
from collections import Counter
from concurrent.futures import Future, ProcessPoolExecutor
from pathlib import Path
from typing import Any, Iterator

import pandas as pd
import requests

try:
    import zstandard as zstd
except ImportError as exc:
    raise ImportError(
        "Missing 'zstandard' package. Install it with: pip install zstandard"
    ) from exc

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.elo_features import (
    ECO_BOOK_PATH,
    ensure_opening_book,
    extract_elo_features_for_game,
    get_elo_feature_columns,
    load_opening_book_prefixes,
)
from src.features import add_target_columns
from src.predict import parse_pgn_to_raw_df
from src.train import FEATURES_CACHE_PATH, RAW_DATA_PATH, split_train_test_by_game

ELO_TRAIN_V3_PATH = PROJECT_ROOT / "data" / "elo_train_v3.parquet"
ELO_TEST_V3_PATH = PROJECT_ROOT / "data" / "elo_test_v3.parquet"

# 6 stratified buckets (splitting <1200 into <950 and 950-1199) = 26,500 games = 53,000 training rows
BUCKETS: list[tuple[str, int, int, int]] = [
    ("<950", 400, 950, 4_000),
    ("950-1199", 950, 1200, 4_500),
    ("1200-1499", 1200, 1500, 4_500),
    ("1500-1799", 1500, 1800, 4_500),
    ("1800-2099", 1800, 2100, 4_500),
    ("2100+", 2100, 3500, 4_500),
]
TARGET_BY_BUCKET: dict[str, int] = {name: tgt for name, _, _, tgt in BUCKETS}
MAX_ELO_DIFF = 300
MIN_PLIES = 10
BATCH_SIZE = 64

# Permanent Lichess monthly standard rated archives (streamed on the fly — never saved to disk)
LICHESS_STREAM_URLS = [
    "https://database.lichess.org/standard/lichess_db_standard_rated_2024-06.pgn.zst",
    "https://database.lichess.org/standard/lichess_db_standard_rated_2024-04.pgn.zst",
    "https://database.lichess.org/standard/lichess_db_standard_rated_2024-01.pgn.zst",
]

_SITE_RE = re.compile(r'^\[Site "https?://lichess\.org/([^"]+)"\]', re.MULTILINE)
_WELO_RE = re.compile(r'^\[WhiteElo "(\d+)"\]', re.MULTILINE)
_BELO_RE = re.compile(r'^\[BlackElo "(\d+)"\]', re.MULTILINE)
_TC_RE = re.compile(r'^\[TimeControl "(\d+)\+(\d+)"\]', re.MULTILINE)

_WORKER_BOOK: frozenset[tuple[str, ...]] | None = None


def _init_worker(book_path_str: str) -> None:
    """Load ECO opening prefixes once per worker process."""
    global _WORKER_BOOK
    _WORKER_BOOK = load_opening_book_prefixes(book_path_str)


def _process_pgn_batch(
    pgn_batch: list[tuple[str, str]],
) -> tuple[dict[str, int], list[tuple[str, list[dict[str, Any]]]]]:
    """Parse a batch of pre-filtered PGNs and return (submitted_counts, valid_results)."""
    global _WORKER_BOOK
    if _WORKER_BOOK is None:
        _WORKER_BOOK = load_opening_book_prefixes(str(ECO_BOOK_PATH))

    submitted_by_bucket: dict[str, int] = dict(Counter(b for b, _ in pgn_batch))
    results: list[tuple[str, list[dict[str, Any]]]] = []

    for bucket_name, pgn_text in pgn_batch:
        try:
            info, raw_df = parse_pgn_to_raw_df(pgn_text)
            if info["needs_engine"] or not info["has_clocks"] or len(raw_df) < MIN_PLIES:
                continue
            recs = extract_elo_features_for_game(
                raw_df,
                book_prefixes=_WORKER_BOOK,
                include_target=True,
            )
            if len(recs) == 2:
                results.append((bucket_name, recs))
        except Exception:
            continue
    return submitted_by_bucket, results


def _bucket_for_elo(avg_elo: float) -> str | None:
    for name, lo, hi, _ in BUCKETS:
        if lo <= avg_elo < hi:
            return name
    return None


def _iter_pgn_strings_from_zst_stream(raw_binary_stream) -> Iterator[str]:
    """Yield complete raw PGN strings from a compressed .pgn.zst binary stream."""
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


def _iter_sources() -> Iterator[tuple[str, Iterator[str]]]:
    """Yield local data/*.pgn.zst files first (if any), then Lichess HTTPS streams."""
    data_dir = PROJECT_ROOT / "data"
    local_zsts = sorted(data_dir.glob("*.pgn.zst"))
    for p in local_zsts:
        print(f"Streaming from local archive: {p.name}")
        with p.open("rb") as fh:
            yield p.name, _iter_pgn_strings_from_zst_stream(fh)

    headers = {"User-Agent": "ChessBlunderPredictor-Research/1.0"}
    for url in LICHESS_STREAM_URLS:
        print(f"Streaming directly from Lichess DB: {url}")
        resp = requests.get(url, stream=True, timeout=30, headers=headers)
        resp.raise_for_status()
        try:
            yield url, _iter_pgn_strings_from_zst_stream(resp.raw)
        finally:
            resp.close()


def build_locked_test_v3() -> set[str]:
    """Build v3 ELO features for the exact 1,000 locked Test games and return their game_ids."""
    feat_df = pd.read_parquet(FEATURES_CACHE_PATH)
    _, test_b = split_train_test_by_game(feat_df)
    test_ids = set(test_b["game_id"].unique())

    print(f"Building locked v3 Test set ({len(test_ids):,} unseen games from raw_moves.parquet)...")
    book_prefixes = load_opening_book_prefixes()
    raw_all = pd.read_parquet(RAW_DATA_PATH)
    raw_test = raw_all[raw_all["game_id"].isin(test_ids)].copy()
    raw_test = add_target_columns(raw_test)

    t0 = time.perf_counter()
    test_records: list[dict[str, Any]] = []
    for _, gdf in raw_test.groupby("game_id", sort=False):
        if len(gdf) < MIN_PLIES:
            continue
        test_records.extend(
            extract_elo_features_for_game(gdf, book_prefixes=book_prefixes, include_target=True)
        )

    test_df = pd.DataFrame(test_records)
    ELO_TEST_V3_PATH.parent.mkdir(parents=True, exist_ok=True)
    test_df.to_parquet(ELO_TEST_V3_PATH, index=False)
    print(
        f"Saved locked Test v3: {len(test_df):,} player-games ({test_df['game_id'].nunique():,} games) "
        f"with {len(get_elo_feature_columns(test_df))} features to {ELO_TEST_V3_PATH} "
        f"in {time.perf_counter() - t0:.1f}s.\n"
    )
    return test_ids


def _format_progress(counts: dict[str, int], scanned: int, elapsed: float) -> str:
    parts = [f"{name}:{counts[name]}/{TARGET_BY_BUCKET[name]}" for name, _, _, _ in BUCKETS]
    total = sum(counts.values())
    goal = sum(TARGET_BY_BUCKET.values())
    return f"  [{elapsed:5.1f}s] {total:,}/{goal:,} games (scanned {scanned:,}) | " + " · ".join(parts)


def main() -> None:
    ensure_opening_book(ECO_BOOK_PATH)
    locked_test_ids = build_locked_test_v3()

    n_workers = min(max((os.cpu_count() or 4) - 2, 2), 10)
    goal_total = sum(TARGET_BY_BUCKET.values())
    print(
        f"Collecting {goal_total:,} stratified training games across {len(BUCKETS)} ELO buckets "
        f"(with dedicated <950 bucket) using {n_workers} parallel workers..."
    )

    counts: dict[str, int] = {name: 0 for name, _, _, _ in BUCKETS}
    queued_counts: dict[str, int] = {name: 0 for name, _, _, _ in BUCKETS}
    seen_ids: set[str] = set(locked_test_ids)
    collected_records: list[dict[str, Any]] = []

    t0 = time.perf_counter()
    scanned = 0
    last_print = t0
    last_flush = t0
    pending_batch: list[tuple[str, str]] = []
    in_flight: list[Future] = []

    def bucket_cap_reached(bname: str) -> bool:
        needed = TARGET_BY_BUCKET[bname] - counts[bname]
        if needed <= 0:
            return True
        allowed_queue = needed + min(max(needed // 3, 6), 300)
        return queued_counts[bname] >= allowed_queue

    def all_buckets_full() -> bool:
        return all(counts[name] >= TARGET_BY_BUCKET[name] for name, _, _, _ in BUCKETS)

    def all_buckets_covered() -> bool:
        return all(bucket_cap_reached(name) for name, _, _, _ in BUCKETS)

    def drain_completed(wait_all: bool = False) -> None:
        nonlocal in_flight, last_print
        still_running: list[Future] = []
        for fut in in_flight:
            if wait_all or fut.done():
                batch_sub, batch_res = fut.result()
                for bname, n_sub in batch_sub.items():
                    queued_counts[bname] = max(0, queued_counts[bname] - n_sub)
                for bname, recs in batch_res:
                    if counts[bname] < TARGET_BY_BUCKET[bname]:
                        collected_records.extend(recs)
                        counts[bname] += 1
            else:
                still_running.append(fut)
        in_flight = still_running

        now = time.perf_counter()
        if now - last_print >= 5.0 or wait_all:
            print(_format_progress(counts, scanned, now - t0))
            last_print = now

    with ProcessPoolExecutor(
        max_workers=n_workers,
        initializer=_init_worker,
        initargs=(str(ECO_BOOK_PATH),),
    ) as pool:

        def flush_pending() -> None:
            nonlocal pending_batch, last_flush
            if pending_batch:
                in_flight.append(pool.submit(_process_pgn_batch, pending_batch))
                pending_batch = []
                last_flush = time.perf_counter()

        for _, pgn_iter in _iter_sources():
            for raw_pgn in pgn_iter:
                scanned += 1

                if scanned % 10_000 == 0:
                    now = time.perf_counter()
                    if pending_batch and (now - last_flush >= 3.0):
                        flush_pending()
                    drain_completed(wait_all=False)
                    if all_buckets_full():
                        break

                if "[%eval " not in raw_pgn or "[%clk " not in raw_pgn:
                    continue
                if " 10." not in raw_pgn:
                    continue

                m_w = _WELO_RE.search(raw_pgn)
                m_b = _BELO_RE.search(raw_pgn)
                if not (m_w and m_b):
                    continue
                w_elo = int(m_w.group(1))
                b_elo = int(m_b.group(1))
                if abs(w_elo - b_elo) > MAX_ELO_DIFF:
                    continue

                bname = _bucket_for_elo(0.5 * (w_elo + b_elo))
                if bname is None or bucket_cap_reached(bname):
                    continue

                m_tc = _TC_RE.search(raw_pgn)
                if not m_tc or int(m_tc.group(1)) < 60:
                    continue

                m_site = _SITE_RE.search(raw_pgn)
                if not m_site:
                    continue
                gid = m_site.group(1)
                if gid in seen_ids:
                    continue
                seen_ids.add(gid)

                queued_counts[bname] += 1
                pending_batch.append((bname, raw_pgn))

                if len(pending_batch) >= BATCH_SIZE or all_buckets_covered():
                    flush_pending()

                    while len(in_flight) >= n_workers * 3:
                        time.sleep(0.05)
                        drain_completed(wait_all=False)

                    if all_buckets_covered() and in_flight:
                        drain_completed(wait_all=True)

                    if all_buckets_full():
                        break

            if not all_buckets_full():
                flush_pending()
            drain_completed(wait_all=True)

            if all_buckets_full():
                break

    train_df = pd.DataFrame(collected_records)
    overlap = set(train_df["game_id"]).intersection(locked_test_ids)
    assert len(overlap) == 0, f"Leakage detected: {len(overlap)} overlapping games!"

    ELO_TRAIN_V3_PATH.parent.mkdir(parents=True, exist_ok=True)
    train_df.to_parquet(ELO_TRAIN_V3_PATH, index=False)

    elapsed = time.perf_counter() - t0
    feat_cols = get_elo_feature_columns(train_df)
    print(
        f"\nDone in {elapsed:.1f}s! Saved {len(train_df):,} training player-games "
        f"({train_df['game_id'].nunique():,} unique games) with {len(feat_cols)} features "
        f"to {ELO_TRAIN_V3_PATH}."
    )
    print(
        f"Train ELO distribution: mean={train_df['player_elo'].mean():.1f}, "
        f"std={train_df['player_elo'].std():.1f}, "
        f"min={train_df['player_elo'].min():.0f}, max={train_df['player_elo'].max():.0f}"
    )


if __name__ == "__main__":
    main()