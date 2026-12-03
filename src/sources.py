import io
import json
import re
from typing import Any

import chess.pgn
import requests

USER_AGENT = "ChessBlunderPredictor/1.0 (https://github.com/local-app)"
REQUEST_TIMEOUT = 15


def _format_tc_label(tc_raw: str) -> str:
    """Format raw TimeControl like '600' or '180+2' into clean '10+0' / '3+2'."""
    if not tc_raw or tc_raw == "-" or "/" in tc_raw:
        return "Custom"
    parts = tc_raw.split("+")
    try:
        base = int(parts[0])
        inc = int(parts[1]) if len(parts) > 1 else 0
        if base % 60 == 0 and base >= 60:
            return f"{base // 60}+{inc}"
        return f"{base}s+{inc}"
    except ValueError:
        return tc_raw


def _count_pgn_plies(pgn_text: str) -> int:
    """Quickly count half-moves in a PGN string."""
    game = chess.pgn.read_game(io.StringIO(pgn_text))
    if game is None:
        return 0
    return sum(1 for _ in game.mainline_moves())


def _extract_pgn_header(pgn_text: str, tag: str, default: str = "*") -> str:
    m = re.search(rf'^\[{tag}\s+"([^"]+)"\]', pgn_text, re.MULTILINE)
    return m.group(1) if m else default


def extract_lichess_game_id(url_or_id: str) -> str:
    """Extract the 8-character Lichess game ID from a URL or raw ID."""
    cleaned = url_or_id.strip()
    match = re.search(r"lichess\.org/(?:game/(?:export/)?)?([A-Za-z0-9]{8})", cleaned)
    if match:
        return match.group(1)
    if re.fullmatch(r"[A-Za-z0-9]{8,12}", cleaned):
        return cleaned[:8]
    raise ValueError(
        "Invalid Lichess game link or ID. Example: https://lichess.org/0CWBckAl"
    )


def fetch_lichess_game_by_url(url_or_id: str) -> dict[str, Any]:
    """Fetch a single Lichess game PGN (with evals & clocks when available)."""
    game_id = extract_lichess_game_id(url_or_id)
    export_url = f"https://lichess.org/game/export/{game_id}"
    params = {"evals": "true", "clocks": "true", "opening": "true"}
    headers = {"Accept": "application/x-chess-pgn", "User-Agent": USER_AGENT}

    try:
        resp = requests.get(export_url, params=params, headers=headers, timeout=REQUEST_TIMEOUT)
    except requests.RequestException as exc:
        raise ValueError(f"Network error contacting Lichess: {exc}") from exc

    if resp.status_code == 404:
        raise ValueError(f"Lichess game '{game_id}' was not found.")
    if resp.status_code != 200:
        raise ValueError(f"Lichess returned HTTP {resp.status_code} for game '{game_id}'.")

    pgn_text = resp.text.strip()
    if not pgn_text:
        raise ValueError("Lichess returned an empty PGN.")

    return {
        "id": game_id,
        "source": "lichess",
        "pgn": pgn_text,
        "has_evals": "[%eval" in pgn_text,
    }


def _parse_lichess_ndjson_games(
    text: str,
    min_plies: int = 6,
) -> list[dict[str, Any]]:
    """Parse Lichess NDJSON game export into standardized game dicts."""
    items: list[dict[str, Any]] = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        data = json.loads(line)
        if data.get("variant", "standard") != "standard":
            continue
        pgn_text = data.get("pgn", "").strip()
        if not pgn_text:
            continue

        plies = _count_pgn_plies(pgn_text)
        if plies < min_plies:
            continue

        players = data.get("players", {})
        w_info = players.get("white", {})
        b_info = players.get("black", {})
        w_name = w_info.get("user", {}).get("name", "White")
        b_name = b_info.get("user", {}).get("name", "Black")
        w_elo = w_info.get("rating")
        b_elo = b_info.get("rating")

        clk = data.get("clock", {})
        tc_raw = f"{clk.get('initial', 300)}+{clk.get('increment', 0)}" if clk else "Custom"
        tc_str = _format_tc_label(tc_raw)
        has_evals = "[%eval" in pgn_text
        has_clocks = "[%clk" in pgn_text
        full_moves = (plies + 1) // 2

        tag = "⚡" if has_evals else "🔧"
        label = (
            f"{w_name} ({w_elo if w_elo is not None else '?'}) vs "
            f"{b_name} ({b_elo if b_elo is not None else '?'}) | {tc_str} | {full_moves}m {tag}"
        )

        items.append(
            {
                "id": str(data.get("id", f"lichess_{len(items)}")),
                "source": "lichess",
                "label": label,
                "pgn": pgn_text,
                "has_evals": has_evals,
                "has_clocks": has_clocks,
                "white_name": w_name,
                "black_name": b_name,
                "white_elo": int(w_elo) if w_elo is not None else None,
                "black_elo": int(b_elo) if b_elo is not None else None,
                "tc_str": tc_str,
                "result": _extract_pgn_header(pgn_text, "Result", "*"),
                "plies": plies,
            }
        )
    return items


def fetch_lichess_user_games(username: str, max_games: int = 12) -> list[dict[str, Any]]:
    """Fetch recent standard timed games (with clocks) for a Lichess username."""
    user = username.strip()
    if not user:
        raise ValueError("Please enter a Lichess username.")

    url = f"https://lichess.org/api/games/user/{user}"
    params = {
        "max": max_games * 2,
        "evals": "true",
        "clocks": "true",
        "opening": "true",
        "pgnInJson": "true",
        "perfType": "ultraBullet,bullet,blitz,rapid,classical",
    }
    headers = {"Accept": "application/x-ndjson", "User-Agent": USER_AGENT}

    try:
        resp = requests.get(url, params=params, headers=headers, timeout=REQUEST_TIMEOUT)
    except requests.RequestException as exc:
        raise ValueError(f"Network error contacting Lichess: {exc}") from exc

    if resp.status_code == 404:
        raise ValueError(f"Lichess user '{user}' was not found.")
    if resp.status_code != 200:
        raise ValueError(f"Lichess API returned HTTP {resp.status_code}.")

    parsed = _parse_lichess_ndjson_games(resp.text, min_plies=6)
    with_clocks = [g for g in parsed if g["has_clocks"]]
    without_clocks = [g for g in parsed if not g["has_clocks"]]

    games = with_clocks[:max_games] if with_clocks else without_clocks[:max_games]
    if not games:
        raise ValueError(f"No recent standard timed games found for Lichess user '{user}'.")
    return games


def fetch_lichess_user_games_for_elo(
    username: str,
    n_games: int = 5,
    prefer_analyzed: bool = True,
) -> list[dict[str, Any]]:
    """
    Fetch recent standard games (≥10 plies, with clocks) for multi-game Player Analysis.
    Prioritizes already-analyzed Lichess games so evaluation is instant when available.
    """
    user = username.strip()
    if not user:
        raise ValueError("Please enter a Lichess username.")

    url = f"https://lichess.org/api/games/user/{user}"
    headers = {"Accept": "application/x-ndjson", "User-Agent": USER_AGENT}
    collected: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    def _pull(analysed_only: bool) -> None:
        params: dict[str, Any] = {
            "max": n_games * 4,
            "evals": "true",
            "clocks": "true",
            "opening": "true",
            "pgnInJson": "true",
            "perfType": "bullet,blitz,rapid,classical",
        }
        if analysed_only:
            params["analysed"] = "true"

        try:
            resp = requests.get(url, params=params, headers=headers, timeout=REQUEST_TIMEOUT)
        except requests.RequestException as exc:
            raise ValueError(f"Network error contacting Lichess: {exc}") from exc

        if resp.status_code == 404:
            raise ValueError(f"Lichess user '{user}' was not found.")
        if resp.status_code == 429:
            raise ValueError("Lichess rate limit reached — please wait a few seconds and try again.")
        if resp.status_code != 200:
            raise ValueError(f"Lichess API returned HTTP {resp.status_code}.")

        for g in _parse_lichess_ndjson_games(resp.text, min_plies=10):
            if g["id"] in seen_ids or not g["has_clocks"]:
                continue
            if analysed_only and not g["has_evals"]:
                continue
            seen_ids.add(g["id"])
            collected.append(g)
            if len(collected) >= n_games:
                break

    if prefer_analyzed:
        _pull(analysed_only=True)
    if len(collected) < n_games:
        _pull(analysed_only=False)

    if not collected:
        raise ValueError(
            f"No eligible standard timed games (≥5 moves) found for Lichess user '{user}'."
        )
    return collected[:n_games]


def fetch_chesscom_user_games(
    username: str,
    max_games: int = 12,
    min_plies: int = 6,
) -> list[dict[str, Any]]:
    """Fetch recent standard live games (Bullet/Blitz/Rapid) for a Chess.com username."""
    user = username.strip().lower()
    if not user:
        raise ValueError("Please enter a Chess.com username.")

    headers = {"User-Agent": USER_AGENT}
    archives_url = f"https://api.chess.com/pub/player/{user}/games/archives"

    try:
        resp = requests.get(archives_url, headers=headers, timeout=REQUEST_TIMEOUT)
    except requests.RequestException as exc:
        raise ValueError(f"Network error contacting Chess.com: {exc}") from exc

    if resp.status_code == 404:
        raise ValueError(f"Chess.com user '{username.strip()}' was not found.")
    if resp.status_code != 200:
        raise ValueError(f"Chess.com API returned HTTP {resp.status_code}.")

    archives: list[str] = resp.json().get("archives", [])
    if not archives:
        raise ValueError(f"No game archives found for Chess.com user '{username.strip()}'.")

    games: list[dict[str, Any]] = []
    for archive_url in reversed(archives[-4:]):
        try:
            a_resp = requests.get(archive_url, headers=headers, timeout=REQUEST_TIMEOUT)
        except requests.RequestException:
            continue
        if a_resp.status_code != 200:
            continue

        month_games = a_resp.json().get("games", [])
        for g in reversed(month_games):
            if g.get("rules") != "chess":
                continue
            if g.get("time_class") == "daily":
                continue
            pgn_text = g.get("pgn", "").strip()
            if not pgn_text:
                continue

            plies = _count_pgn_plies(pgn_text)
            if plies < min_plies:
                continue

            w_info = g.get("white", {})
            b_info = g.get("black", {})
            w_name = w_info.get("username", "White")
            b_name = b_info.get("username", "Black")
            w_elo = w_info.get("rating")
            b_elo = b_info.get("rating")
            tc_str = _format_tc_label(str(g.get("time_control", "")))
            full_moves = (plies + 1) // 2

            game_url = str(g.get("url", ""))
            gid = game_url.rstrip("/").split("/")[-1] if game_url else f"cc_{len(games)}"
            label = (
                f"{w_name} ({w_elo if w_elo is not None else '?'}) vs "
                f"{b_name} ({b_elo if b_elo is not None else '?'}) | {tc_str} | {full_moves}m"
            )

            games.append(
                {
                    "id": gid,
                    "source": "chesscom",
                    "label": label,
                    "pgn": pgn_text,
                    "has_evals": "[%eval" in pgn_text,
                    "has_clocks": "[%clk" in pgn_text,
                    "white_name": w_name,
                    "black_name": b_name,
                    "white_elo": int(w_elo) if w_elo is not None else None,
                    "black_elo": int(b_elo) if b_elo is not None else None,
                    "tc_str": tc_str,
                    "result": _extract_pgn_header(pgn_text, "Result", "*"),
                    "plies": plies,
                }
            )
            if len(games) >= max_games:
                return games

    if not games:
        raise ValueError(f"No recent live standard games found for Chess.com user '{username.strip()}'.")

    return games


if __name__ == "__main__":
    print("Testing Lichess URL fetch (1VNzqXDD)...")
    li_game = fetch_lichess_game_by_url("https://lichess.org/game/1VNzqXDD#0")
    print(f"  OK -> id={li_game['id']} | has_evals={li_game['has_evals']} | chars={len(li_game['pgn'])}")

    print("\nTesting Chess.com user fetch (Hikaru, 3 latest live games)...")
    cc_games = fetch_chesscom_user_games("Hikaru", max_games=3)
    for item in cc_games:
        print(f"  OK -> {item['label']} | has_evals={item['has_evals']}")