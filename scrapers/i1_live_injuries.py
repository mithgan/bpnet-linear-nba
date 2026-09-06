"""Injury source A. NBA live box-score feed (cdn.nba.com), 2019-20 onward.

The only NBA source with a structured inactivity reason: per player it gives
status, notPlayingReason (an enum separating injury from coach's decision and
G-League assignment) and notPlayingDescription ("Left Knee; Soreness").

nba_api's live wrapper fails against this host; a modern Chrome UA plus
Origin/Referer/Sec-Fetch headers succeeds, so this calls the CDN directly.

Output: injury_data/live_boxscore_injuries_{first}_{last}.csv
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import pandas as pd
import requests

from common import INJURY_DIR, OUTPUT_ROOT

CDN_URL = "https://cdn.nba.com/static/json/liveData/boxscore/boxscore_{game_id}.json"
HEADERS = {
    "User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                   "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"),
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "en-US,en;q=0.9",
    "Origin": "https://www.nba.com",
    "Referer": "https://www.nba.com/",
    "Sec-Fetch-Dest": "empty",
    "Sec-Fetch-Mode": "cors",
    "Sec-Fetch-Site": "same-site",
}

FIRST_LIVE_SEASON = 2019
RATE_LIMIT = 0.5
MAX_RETRIES = 5
# The CDN throttles with 403, not 429, so a single 403 cannot be read as
# "game absent". Only a game that 403s on every attempt is unavailable.
CONSEC_403_COOLDOWN = 8
COOLDOWN_SECONDS = 90

INJURY_REASONS = {"INACTIVE_INJURY", "DNP_INJURY", "DND_INJURY",
                  "INACTIVE_HEALTH_AND_SAFETY_PROTOCOLS"}


def game_ids(seasons: list[int]) -> pd.DataFrame:
    rows = []
    for sy in seasons:
        gl = OUTPUT_ROOT / f"season_{sy}" / f"game_log_{sy}.csv"
        if not gl.exists():
            print(f"  no game log for {sy}")
            continue
        df = pd.read_csv(gl, dtype={"GAME_ID": str},
                         usecols=["GAME_ID", "GAME_DATE"]).drop_duplicates("GAME_ID")
        df["GAME_ID"] = df["GAME_ID"].str.zfill(10)
        rows.append(df)
    if not rows:
        return pd.DataFrame(columns=["GAME_ID", "GAME_DATE"])
    return pd.concat(rows, ignore_index=True).sort_values("GAME_DATE").reset_index(drop=True)


def fetch_game(game_id: str, session: requests.Session, state: dict):
    url = CDN_URL.format(game_id=game_id)
    delay = 1.0
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            r = session.get(url, headers=HEADERS, timeout=25)
        except requests.RequestException:
            time.sleep(delay)
            delay *= 2
            continue

        if r.status_code == 403:
            state["consec_403"] = state.get("consec_403", 0) + 1
            if attempt < MAX_RETRIES:
                time.sleep(delay)
                delay *= 2
                continue
            return None

        if r.status_code == 200 and r.content[:1] == b"{":
            state["consec_403"] = 0
            try:
                game = r.json()["game"]
            except (ValueError, KeyError):
                return None
            rows = []
            for side in ("homeTeam", "awayTeam"):
                team = game.get(side) or {}
                for pl in team.get("players", []):
                    rows.append({
                        "game_id": game_id,
                        "game_date_utc": game.get("gameTimeUTC"),
                        "team": team.get("teamTricode"),
                        "person_id": pl.get("personId"),
                        "player": pl.get("name"),
                        "status": pl.get("status"),
                        "notPlayingReason": pl.get("notPlayingReason"),
                        "notPlayingDescription": pl.get("notPlayingDescription"),
                    })
            return rows

        time.sleep(delay)
        delay *= 2
    return None


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--seasons", default="2020,2021,2022,2023,2024",
                   help="season START years")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--out", default="")
    args = p.parse_args()

    seasons = [int(s) for s in args.seasons.split(",") if s.strip()]
    old = [s for s in seasons if s < FIRST_LIVE_SEASON]
    if old:
        print(f"WARNING: {old} predate CDN coverage and will return 403")

    INJURY_DIR.mkdir(parents=True, exist_ok=True)
    out_csv = Path(args.out) if args.out else (
        INJURY_DIR / f"live_boxscore_injuries_{min(seasons)}_{max(seasons)}.csv")
    cp_path = INJURY_DIR / "live_boxscore_checkpoint.json"

    games = game_ids(seasons)
    cp = json.loads(cp_path.read_text()) if cp_path.exists() else {"processed": [], "unavailable": []}
    done = set(cp["processed"]) | set(cp["unavailable"])
    todo = [g for g in games["GAME_ID"].tolist() if g not in done]
    if args.limit:
        todo = todo[:args.limit]
    date_of = dict(zip(games["GAME_ID"], games["GAME_DATE"]))
    print(f"{len(games):,} games, {len(done):,} done, {len(todo):,} to scrape")

    session = requests.Session()
    buf, n_players, n_injury = [], 0, 0
    state = {"consec_403": 0}
    start = time.time()

    for i, gid in enumerate(todo, 1):
        if state.get("consec_403", 0) >= CONSEC_403_COOLDOWN:
            print(f"  throttled ({state['consec_403']} consecutive 403s); "
                  f"cooling down {COOLDOWN_SECONDS}s", flush=True)
            time.sleep(COOLDOWN_SECONDS)
            session.close()
            session = requests.Session()
            state["consec_403"] = 0

        rows = fetch_game(gid, session, state)
        if rows is None:
            cp["unavailable"].append(gid)
        else:
            for r in rows:
                r["game_date"] = date_of.get(gid)
            buf.extend(rows)
            n_players += len(rows)
            n_injury += sum(1 for r in rows
                            if (r["notPlayingReason"] or "") in INJURY_REASONS)
            cp["processed"].append(gid)

        time.sleep(RATE_LIMIT)

        if len(buf) >= 800:
            pd.DataFrame(buf).to_csv(out_csv, mode="a" if out_csv.exists() else "w",
                                     header=not out_csv.exists(), index=False)
            buf = []
            cp["last_updated"] = datetime.now().isoformat()
            cp_path.write_text(json.dumps(cp, indent=2))

        if i % 50 == 0 or i == len(todo):
            rate = i / max(time.time() - start, 1e-9)
            print(f"  {i}/{len(todo)} players={n_players:,} injuries={n_injury:,} "
                  f"unavailable={len(cp['unavailable'])} "
                  f"ETA {(len(todo)-i)/rate/60:.1f}m", flush=True)

    if buf:
        pd.DataFrame(buf).to_csv(out_csv, mode="a" if out_csv.exists() else "w",
                                 header=not out_csv.exists(), index=False)
    cp["last_updated"] = datetime.now().isoformat()
    cp_path.write_text(json.dumps(cp, indent=2))
    print(f"done: {n_players:,} player rows, {n_injury:,} injury-coded -> {out_csv}")


if __name__ == "__main__":
    main()
