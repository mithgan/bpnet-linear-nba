"""Stage 4. Left-join the seven box scores onto the game log, add player
info and schedule context.

Output: game_data_output/game_level_stats_combined_{year}.csv
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from common import OUTPUT_ROOT, SEASONS, season_dir, season_to_year

ENDPOINTS = ["traditional", "advanced", "usage", "track", "fourfactors",
             "hustle", "defensive"]
PLAYER_INFO = OUTPUT_ROOT / "player_info.csv"

# Roster preamble columns each endpoint repeats, plus the duplicate metrics.
DROP_COLS = ["teamId", "teamTricode", "position", "minutes", "fieldGoalPercentage"]


def age_at_game(birthdate, game_date) -> float:
    if not birthdate or not game_date:
        return float("nan")
    try:
        bd, gd = pd.to_datetime(birthdate), pd.to_datetime(game_date)
    except (ValueError, TypeError):
        return float("nan")
    if pd.isna(bd) or pd.isna(gd):
        return float("nan")
    return float((gd - bd).days / 365.25)


def experience(draft_year, season_year: int) -> int:
    if draft_year is None or pd.isna(draft_year):
        return 5
    s = str(draft_year).strip().lower()
    if s in ("", "nan", "undrafted"):
        return 5
    try:
        return max(0, season_year - int(float(s)))
    except ValueError:
        return 5


def add_schedule_context(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["GAME_DATE"] = pd.to_datetime(df["GAME_DATE"])
    df = df.sort_values(["PLAYER_ID", "GAME_DATE", "GAME_ID"])
    prev = df.groupby("PLAYER_ID")["GAME_DATE"].shift(1)
    df["DAYS_REST"] = (df["GAME_DATE"] - prev).dt.days.astype("Float64").fillna(99).astype(int)
    df["IS_BACK_TO_BACK"] = (df["DAYS_REST"] == 1).astype(int)
    df["GAME_NUMBER_IN_SEASON"] = df.groupby("PLAYER_ID").cumcount() + 1
    df["GAME_DATE"] = df["GAME_DATE"].dt.strftime("%Y-%m-%d")
    return df


def combine(season: str, force: bool = False):
    year = season_to_year(season)
    sdir = season_dir(year)
    out_path = OUTPUT_ROOT / f"game_level_stats_combined_{year}.csv"
    if out_path.exists() and not force:
        return out_path

    gl = sdir / f"game_log_{year}.csv"
    if not gl.exists():
        print(f"  missing {gl}")
        return None

    base = pd.read_csv(gl, dtype={"GAME_ID": str})
    base["GAME_ID"] = base["GAME_ID"].astype(str).str.zfill(10)
    base["PLAYER_ID"] = base["PLAYER_ID"].astype(np.int64)
    base["SEASON"] = season
    # Canonical MIN comes from BoxScoreTraditionalV3, not LeagueGameLog.
    base = base.drop(columns=[c for c in ["MIN"] if c in base.columns])

    merged = base
    for ep in ENDPOINTS:
        path = sdir / f"boxscore_{ep}_{year}.csv"
        if not path.exists():
            print(f"  {season}: no {ep} file, leaving those columns missing")
            continue
        bs = pd.read_csv(path, dtype={"gameId": str})
        if bs.empty:
            continue
        bs["gameId"] = bs["gameId"].astype(str).str.zfill(10)
        bs = bs.rename(columns={"gameId": "GAME_ID", "personId": "PLAYER_ID"})
        bs["PLAYER_ID"] = bs["PLAYER_ID"].astype(np.int64)
        drop = list(DROP_COLS) + (["points"] if ep == "hustle" else [])
        bs = bs.drop(columns=[c for c in drop if c in bs.columns])
        bs = bs.drop_duplicates(subset=["GAME_ID", "PLAYER_ID"])
        merged = merged.merge(bs, on=["GAME_ID", "PLAYER_ID"], how="left",
                              validate="m:1")

    # Not exposed by BoxScoreTraditionalV3.
    for col in ("BASIC_BLKA", "BASIC_PFD"):
        if col not in merged.columns:
            merged[col] = np.nan

    if PLAYER_INFO.exists():
        info = pd.read_csv(PLAYER_INFO)
        info["PLAYER_ID"] = info["PLAYER_ID"].astype(np.int64)
        merged = merged.merge(info.drop_duplicates("PLAYER_ID"),
                              on="PLAYER_ID", how="left")
    else:
        print(f"  {PLAYER_INFO} missing; run s3_player_info.py first")

    merged["AGE"] = merged.apply(
        lambda r: age_at_game(r.get("BIRTHDATE"), r.get("GAME_DATE")), axis=1)
    merged["EXPERIENCE"] = merged["DRAFT_YEAR"].apply(
        lambda v: experience(v, year))
    merged = add_schedule_context(merged)

    front = ["PLAYER_ID", "PLAYER_NAME", "GAME_ID", "GAME_DATE", "SEASON",
             "TEAM_ABBREVIATION", "OPPONENT_TEAM_ABBREVIATION", "HOME_AWAY",
             "WL", "MATCHUP", "DAYS_REST", "IS_BACK_TO_BACK",
             "GAME_NUMBER_IN_SEASON", "POSITION", "COUNTRY", "AGE",
             "PLAYER_HEIGHT_INCHES", "PLAYER_WEIGHT", "EXPERIENCE",
             "BIRTHDATE", "DRAFT_YEAR", "DRAFT_NUMBER", "MIN"]
    front = [c for c in front if c in merged.columns]
    merged = merged[front + [c for c in merged.columns if c not in front]]
    merged = merged.drop_duplicates(subset=["GAME_ID", "PLAYER_ID"]).reset_index(drop=True)

    merged.to_csv(out_path, index=False)
    print(f"  {season}: {len(merged):,} rows, {len(merged.columns)} cols")
    return out_path


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--seasons", default=",".join(SEASONS))
    p.add_argument("--force", action="store_true")
    args = p.parse_args()
    for s in [x.strip() for x in args.seasons.split(",") if x.strip()]:
        combine(s, force=args.force)


if __name__ == "__main__":
    main()
