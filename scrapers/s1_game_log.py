"""Stage 1. LeagueGameLog per season -> the game-id list everything else uses.

Output: game_data_output/season_{year}/game_log_{year}.csv
"""
from __future__ import annotations

import argparse

import pandas as pd

from common import (DEFAULT_TIMEOUT, SEASONS, call_endpoint, parse_matchup,
                    parse_minutes, season_dir, season_to_year)

KEEP_COLS = ["SEASON_ID", "PLAYER_ID", "PLAYER_NAME", "TEAM_ID",
             "TEAM_ABBREVIATION", "GAME_ID", "GAME_DATE", "MATCHUP",
             "WL", "MIN", "PTS"]


def scrape_season(season: str, force: bool = False) -> pd.DataFrame | None:
    year = season_to_year(season)
    out_path = season_dir(year) / f"game_log_{year}.csv"
    if out_path.exists() and not force:
        return pd.read_csv(out_path, dtype={"GAME_ID": str})

    from nba_api.stats.endpoints import leaguegamelog

    df = call_endpoint(lambda: leaguegamelog.LeagueGameLog(
        season=season, season_type_all_star="Regular Season",
        player_or_team_abbreviation="P", timeout=DEFAULT_TIMEOUT))
    if df is None or df.empty:
        print(f"  {season}: empty game log")
        return None

    out = df[[c for c in KEEP_COLS if c in df.columns]].copy()
    out["GAME_ID"] = out["GAME_ID"].astype(str).str.zfill(10)
    out["GAME_DATE"] = pd.to_datetime(out["GAME_DATE"]).dt.strftime("%Y-%m-%d")
    out["MIN"] = out["MIN"].apply(parse_minutes)

    parsed = out["MATCHUP"].apply(parse_matchup)
    out["HOME_AWAY"] = parsed.apply(lambda t: t[0])
    out["OPPONENT_TEAM_ABBREVIATION"] = parsed.apply(lambda t: t[1])

    out = out[out["MIN"].fillna(0) > 0].reset_index(drop=True)
    out["SEASON"] = season
    out = out.sort_values(["GAME_DATE", "GAME_ID", "PLAYER_ID"]).reset_index(drop=True)
    out.to_csv(out_path, index=False)
    print(f"  {season}: {len(out):,} player-games, {out['GAME_ID'].nunique()} games")
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--seasons", default=",".join(SEASONS))
    p.add_argument("--force", action="store_true")
    args = p.parse_args()
    for s in [x.strip() for x in args.seasons.split(",") if x.strip()]:
        scrape_season(s, force=args.force)


if __name__ == "__main__":
    main()
