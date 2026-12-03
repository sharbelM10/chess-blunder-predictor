import os
import queue
import shutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable

import chess
import chess.engine
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ENGINES_DIR = PROJECT_ROOT / "engines"
MATE_CP = 10_000.0
INITIAL_EVAL_WHITE_CP = 20.0

# Node caps match Lichess-style bounded depth: full depth on normal moves, no stalls on rare spikes
ANALYSIS_PRESETS: dict[str, dict[str, int]] = {
    "fast": {"depth": 14, "nodes": 300_000},
    "deep": {"depth": 18, "nodes": 600_000},
}

_STARTUP_LOCK = threading.Lock()


def find_stockfish_binary() -> Path | None:
    """Locate Stockfish executable in env var, local engines/ folder, or system PATH."""
    env_path = os.environ.get("STOCKFISH_PATH")
    if env_path:
        p = Path(env_path)
        if p.is_file():
            return p

    if ENGINES_DIR.exists():
        skip_suffixes = {".zip", ".tar", ".gz", ".txt", ".md", ".nnue", ".pdf", ".json"}
        candidates: list[Path] = []
        for path in ENGINES_DIR.rglob("*"):
            if not path.is_file():
                continue
            name_l = path.name.lower()
            if "stockfish" not in name_l or path.suffix.lower() in skip_suffixes:
                continue
            if os.name == "nt" and path.suffix.lower() != ".exe":
                continue
            candidates.append(path)

        if candidates:
            candidates.sort(key=lambda p: (len(p.parts), len(p.name)))
            return candidates[0]

    sys_bin = shutil.which("stockfish")
    if sys_bin:
        return Path(sys_bin)

    return None


def _default_worker_count() -> int:
    """Choose number of parallel 1-thread Stockfish workers based on available CPU cores."""
    cpu_cnt = os.cpu_count() or 2
    if cpu_cnt <= 2:
        return 1
    return min(max(cpu_cnt // 2, 2), 10)


def _default_node_cap(depth: int) -> int:
    """Safety node limit per ply to prevent single-move tail stalls while preserving depth."""
    if depth >= 18:
        return 600_000
    if depth >= 16:
        return 450_000
    return 300_000


def _evaluate_chunk_worker(
    binary: Path,
    chunk_tasks: list[tuple[int, str]],
    limit: chess.engine.Limit,
    result_queue: queue.Queue[tuple[str, Any]],
) -> None:
    """Analyze a contiguous chunk of post-move FENs in reverse order for Hash table reuse."""
    try:
        with _STARTUP_LOCK:
            engine = chess.engine.SimpleEngine.popen_uci(str(binary))
        try:
            engine.configure({"Threads": 1, "Hash": 64})
            game_token = object()
            # Reverse order ensures child positions are already cached in the transposition table
            for idx, fen_after in reversed(chunk_tasks):
                board = chess.Board(fen_after)
                info = engine.analyse(board, limit, game=game_token)
                score = info["score"].white().score(mate_score=int(MATE_CP))
                eval_white_cp = float(score) if score is not None else 0.0
                result_queue.put(("ok", (idx, eval_white_cp)))
        finally:
            engine.quit()
        result_queue.put(("done", None))
    except Exception as exc:
        result_queue.put(("err", exc))


def evaluate_raw_game_df(
    raw_df: pd.DataFrame,
    depth: int = 18,
    nodes: int | None = None,
    progress_callback: Callable[[int, int], None] | None = None,
    engine_path: Path | None = None,
) -> pd.DataFrame:
    """Populate eval_before_cp and eval_after_cp using parallel Stockfish workers."""
    binary = engine_path or find_stockfish_binary()
    if binary is None:
        raise FileNotFoundError(
            "Stockfish executable not found. Download Stockfish from "
            "https://stockfishchess.org/download/ and place it inside the 'engines/' folder."
        )

    out = raw_df.sort_values("ply").reset_index(drop=True).copy()
    total_moves = len(out)
    if total_moves == 0:
        return out

    node_cap = nodes if nodes is not None else _default_node_cap(depth)
    limit = chess.engine.Limit(depth=depth, nodes=node_cap)

    eval_after_white: list[float | None] = [None] * total_moves
    engine_tasks: list[tuple[int, str]] = []
    completed = 0

    # Pre-build post-move positions on main thread and resolve terminal boards immediately
    for idx, row in out.iterrows():
        board = chess.Board(str(row["fen_before"]))
        turn_str = str(row["turn"])

        if "move_uci" in out.columns and pd.notna(row["move_uci"]):
            move = chess.Move.from_uci(str(row["move_uci"]))
        else:
            move = board.parse_san(str(row["move_san"]))

        board.push(move)

        if board.is_checkmate():
            eval_after_white[idx] = MATE_CP if turn_str == "white" else -MATE_CP
            completed += 1
        elif board.is_game_over():
            eval_after_white[idx] = 0.0
            completed += 1
        else:
            engine_tasks.append((idx, board.fen()))

    if progress_callback is not None and completed > 0:
        progress_callback(completed, total_moves)

    if engine_tasks:
        n_workers = min(_default_worker_count(), len(engine_tasks))
        # Split into contiguous slices so each worker maximizes transposition table reuse
        chunk_size = (len(engine_tasks) + n_workers - 1) // n_workers
        chunks = [
            engine_tasks[i : i + chunk_size]
            for i in range(0, len(engine_tasks), chunk_size)
        ]

        result_queue: queue.Queue[tuple[str, Any]] = queue.Queue()
        workers_done = 0

        with ThreadPoolExecutor(max_workers=len(chunks)) as pool:
            for chunk in chunks:
                pool.submit(_evaluate_chunk_worker, binary, chunk, limit, result_queue)

            # Consume queue on main thread (100% safe for Streamlit progress callbacks)
            while workers_done < len(chunks):
                status, payload = result_queue.get()
                if status == "ok":
                    idx, val = payload
                    eval_after_white[idx] = val
                    completed += 1
                    if progress_callback is not None:
                        progress_callback(completed, total_moves)
                elif status == "done":
                    workers_done += 1
                elif status == "err":
                    raise payload

    # Reconstruct player-perspective eval_before_cp and eval_after_cp sequentially
    eval_before_list: list[float] = []
    eval_after_list: list[float] = []
    prev_eval_white_cp = INITIAL_EVAL_WHITE_CP

    for idx, row in out.iterrows():
        cur_white = float(eval_after_white[idx]) if eval_after_white[idx] is not None else 0.0
        if str(row["turn"]) == "white":
            eval_before_list.append(prev_eval_white_cp)
            eval_after_list.append(cur_white)
        else:
            eval_before_list.append(-prev_eval_white_cp)
            eval_after_list.append(-cur_white)
        prev_eval_white_cp = cur_white

    out["eval_before_cp"] = eval_before_list
    out["eval_after_cp"] = eval_after_list
    return out


def _run_smoke_test() -> None:
    """Benchmark parallel Stockfish speed on a real ~60-ply game."""
    binary = find_stockfish_binary()
    if binary is None:
        print("Stockfish binary NOT found in engines/ or PATH.")
        return

    print(f"Found Stockfish binary: {binary}")
    print(f"Parallel workers: {_default_worker_count()} x 1-thread (Hash=64MB each)")

    raw_path = PROJECT_ROOT / "data" / "raw_moves.parquet"
    if raw_path.exists():
        raw_all = pd.read_parquet(raw_path)
        counts = raw_all.groupby("game_id")["ply"].count()
        mid_games = counts[counts.between(60, 85)]
        gid = mid_games.index[0] if not mid_games.empty else counts.index[0]
        sample_df = raw_all[raw_all["game_id"] == gid].sort_values("ply").reset_index(drop=True)
        print(f"Benchmark game: {gid} ({len(sample_df)} half-moves / {(len(sample_df) + 1) // 2} full moves)")
    else:
        sample_moves = ["e4", "e5", "Bc4", "Nc6", "Qh5", "Nf6", "Qxf7#"]
        board = chess.Board()
        rows = []
        for ply, san in enumerate(sample_moves, start=1):
            move = board.parse_san(san)
            rows.append(
                {
                    "game_id": "smoke_test",
                    "ply": ply,
                    "turn": "white" if board.turn == chess.WHITE else "black",
                    "fen_before": board.fen(),
                    "move_san": san,
                    "move_uci": move.uci(),
                }
            )
            board.push(move)
        sample_df = pd.DataFrame(rows)

    for mode, cfg in ANALYSIS_PRESETS.items():
        t0 = time.perf_counter()
        res = evaluate_raw_game_df(
            sample_df,
            depth=cfg["depth"],
            nodes=cfg["nodes"],
            engine_path=binary,
        )
        elapsed = time.perf_counter() - t0
        print(
            f"  [{mode.upper()} depth={cfg['depth']}, cap={cfg['nodes']:,} nodes] "
            f"{len(res)} plies in {elapsed:.2f}s ({elapsed / len(res) * 1000:.0f} ms/ply effective)"
        )


if __name__ == "__main__":
    _run_smoke_test()