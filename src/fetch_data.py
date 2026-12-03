import io
from pathlib import Path
from typing import Iterator
import chess
import chess.pgn
import pandas as pd
import requests
import zstandard as zstd
from tqdm import tqdm

# Configuration
LICHESS_URL = (
    "https://database.lichess.org/standard/"
    "lichess_db_standard_rated_2026-10.pgn.zst"
)
TARGET_GAMES = 5_000
MIN_PLIES = 10
MATE_SCORE_CP = 10_000

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_PATH = PROJECT_ROOT / "data" / "raw_moves.parquet"


def iter_analyzed_pgn_strings(text_stream: io.TextIOBase) -> Iterator[str]:
    """
    Fast pre-filter over a streaming Lichess PGN archive.
    Yields raw PGN strings only for games that contain both [%eval] and [%clk],
    skipping ~90% of games before invoking the slower python-chess parser.
    """
    headers: list[str] = []

    for line in text_stream:
        if line.startswith("[Event "):
            headers = [line]
        elif line.startswith("["):
            headers.append(line)
        elif not line.strip():
            continue
        else:
            # In Lichess monthly archives, the entire movetext is a single line
            if headers and "[%eval" in line and "[%clk" in line:
                yield "".join(headers) + "\n" + line
            headers = []


def parse_time_control(tc_str: str) -> tuple[int, int] | None:
    """Parse Lichess TimeControl header like '180+2' into (base_sec, inc_sec)."""
    if "+" not in tc_str:
        return None
    parts = tc_str.split("+")
    if len(parts) != 2 or not (parts[0].isdigit() and parts[1].isdigit()):
        return None
    base_sec, inc_sec = int(parts[0]), int(parts[1])
    if base_sec <= 0:
        return None
    return base_sec, inc_sec


def extract_game_moves(pgn_text: str, min_plies: int = MIN_PLIES) -> list[dict] | None:
    """Parse a single PGN string into a list of move-level dictionaries."""
    game = chess.pgn.read_game(io.StringIO(pgn_text))
    if game is None:
        return None

    headers = game.headers

    # Extract unique game_id from Lichess URL (e.g., https://lichess.org/AbCdEfGh)
    site = headers.get("Site", "")
    game_id = site.rstrip("/").split("/")[-1] if site else ""
    if not game_id:
        return None

    # Validate ELO ratings
    white_elo_str = headers.get("WhiteElo", "")
    black_elo_str = headers.get("BlackElo", "")
    if not (white_elo_str.isdigit() and black_elo_str.isdigit()):
        return None
    white_elo, black_elo = int(white_elo_str), int(black_elo_str)

    # Validate TimeControl (skip correspondence / unlimited games)
    tc = parse_time_control(headers.get("TimeControl", ""))
    if tc is None:
        return None
    base_time_sec, increment_sec = tc

    board = game.board()
    clocks = {
        chess.WHITE: float(base_time_sec),
        chess.BLACK: float(base_time_sec),
    }
    # Standard opening advantage for White (~+0.20 pawns) before ply 1
    prev_eval_white_cp = 20
    rows: list[dict] = []

    for ply, node in enumerate(game.mainline(), start=1):
        move = node.move
        mover = board.turn
        fen_before = board.fen()
        move_san = board.san(move)

        clock_after = node.clock()
        eval_obj = node.eval()

        board.push(move)

        if clock_after is None:
            break

        if eval_obj is not None:
            curr_eval_white_cp = eval_obj.white().score(mate_score=MATE_SCORE_CP)
        elif board.is_checkmate():
            curr_eval_white_cp = (
                MATE_SCORE_CP if mover == chess.WHITE else -MATE_SCORE_CP
            )
        else:
            break

        # Align evaluation to the active player's perspective (+ is good for mover)
        if mover == chess.WHITE:
            eval_before_cp = prev_eval_white_cp
            eval_after_cp = curr_eval_white_cp
            player_elo, opponent_elo = white_elo, black_elo
            turn_str = "white"
        else:
            eval_before_cp = -prev_eval_white_cp
            eval_after_cp = -curr_eval_white_cp
            player_elo, opponent_elo = black_elo, white_elo
            turn_str = "black"

        rows.append(
            {
                "game_id": game_id,
                "ply": ply,
                "turn": turn_str,
                "move_san": move_san,
                "player_elo": player_elo,
                "opponent_elo": opponent_elo,
                "base_time_sec": base_time_sec,
                "increment_sec": increment_sec,
                "clock_before_sec": clocks[mover],
                "clock_after_sec": clock_after,
                "opponent_clock_sec": clocks[not mover],
                "eval_before_cp": eval_before_cp,
                "eval_after_cp": eval_after_cp,
                "fen_before": fen_before,
            }
        )

        clocks[mover] = clock_after
        prev_eval_white_cp = curr_eval_white_cp

    if len(rows) < min_plies:
        return None

    return rows


def fetch_and_save_dataset(
    url: str = LICHESS_URL,
    target_games: int = TARGET_GAMES,
    output_path: Path = OUTPUT_PATH,
) -> None:
    """Stream games from Lichess, extract move-level data, and save as Parquet."""
    all_moves: list[dict] = []
    games_collected = 0

    req_headers = {"User-Agent": "ChessBlunderPredictor-PortfolioProject/1.0"}
    print(f"Streaming from: {url}")

    with requests.get(url, stream=True, headers=req_headers, timeout=30) as response:
        response.raise_for_status()
        dctx = zstd.ZstdDecompressor()

        with dctx.stream_reader(response.raw) as reader:
            text_stream = io.TextIOWrapper(reader, encoding="utf-8", errors="replace")

            with tqdm(total=target_games, desc="Collecting analyzed games") as pbar:
                for pgn_text in iter_analyzed_pgn_strings(text_stream):
                    game_moves = extract_game_moves(pgn_text)
                    if game_moves is None:
                        continue

                    all_moves.extend(game_moves)
                    games_collected += 1
                    pbar.update(1)
                    pbar.set_postfix(moves=f"{len(all_moves):,}")

                    if games_collected >= target_games:
                        break

    df = pd.DataFrame(all_moves)

    # Downcast numeric columns to save disk space and RAM
    int_cols = [
        "ply",
        "player_elo",
        "opponent_elo",
        "base_time_sec",
        "increment_sec",
        "eval_before_cp",
        "eval_after_cp",
    ]
    float_cols = ["clock_before_sec", "clock_after_sec", "opponent_clock_sec"]

    for col in int_cols:
        df[col] = df[col].astype("int32")
    for col in float_cols:
        df[col] = df[col].astype("float32")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(output_path, index=False)

    file_size_mb = output_path.stat().st_size / (1024 * 1024)
    print(
        f"\nSaved {len(df):,} moves from {games_collected:,} games "
        f"to {output_path} ({file_size_mb:.1f} MB)"
    )


if __name__ == "__main__":
    fetch_and_save_dataset()