"""Stage 5. Concatenate seasons, then add rolling / calendar / ACWR features.

Every feature for game G uses only games with GAME_DATE < G.GAME_DATE for the
same player: sort by (PLAYER_ID, GAME_DATE), shift(1) within player, then roll.

Outputs: game_level_stats_2015_2025_raw.csv, game_level_stats_2015_2025.csv
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from common import OUTPUT_ROOT, SEASONS, season_to_year

RAW_OUT = OUTPUT_ROOT / "game_level_stats_2015_2025_raw.csv"
FINAL_OUT = OUTPUT_ROOT / "game_level_stats_2015_2025.csv"


def concat_seasons(force: bool = False):
    if RAW_OUT.exists() and not force:
        return RAW_OUT
    parts = []
    for season in SEASONS:
        path = OUTPUT_ROOT / f"game_level_stats_combined_{season_to_year(season)}.csv"
        if path.exists():
            parts.append(pd.read_csv(path, dtype={"GAME_ID": str}))
        else:
            print(f"  missing {path}")
    if not parts:
        return None
    full = pd.concat(parts, ignore_index=True, sort=False)
    full["GAME_DATE"] = pd.to_datetime(full["GAME_DATE"]).dt.strftime("%Y-%m-%d")
    full = full.sort_values(["PLAYER_ID", "GAME_DATE", "GAME_ID"])
    full = full.drop_duplicates(subset=["GAME_ID", "PLAYER_ID"]).reset_index(drop=True)
    full.to_csv(RAW_OUT, index=False)
    print(f"  raw: {len(full):,} rows, {len(full.columns)} cols")
    return RAW_OUT


def _num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")


def _rolling(df: pd.DataFrame, col: str, window: int, agg: str) -> pd.Series:
    if col not in df.columns:
        return pd.Series(np.nan, index=df.index)
    shifted = _num(df[col]).groupby(df["PLAYER_ID"]).shift(1)
    roller = shifted.groupby(df["PLAYER_ID"]).rolling(window=window, min_periods=1)
    out = roller.sum() if agg == "sum" else roller.mean()
    return out.reset_index(level=0, drop=True)


def _calendar_sum(df: pd.DataFrame, col: str, days: int) -> pd.Series:
    if col not in df.columns:
        return pd.Series(np.nan, index=df.index)
    out = pd.Series(np.nan, index=df.index, dtype="float64")
    vals = _num(df[col])
    dates = pd.to_datetime(df["GAME_DATE"])
    for _, idxs in df.groupby("PLAYER_ID").indices.items():
        sub_dates = pd.DatetimeIndex(dates.iloc[idxs].values)
        ts = pd.Series(vals.iloc[idxs].values, index=sub_dates).sort_index()
        rolled = ts.shift(1).rolling(f"{days}D", closed="right").sum()
        out.iloc[idxs] = rolled.reindex(sub_dates).values
    return out


def _calendar_count(df: pd.DataFrame, days: int) -> pd.Series:
    out = pd.Series(0, index=df.index, dtype="int64")
    dates = pd.to_datetime(df["GAME_DATE"])
    for _, idxs in df.groupby("PLAYER_ID").indices.items():
        sub_dates = pd.DatetimeIndex(dates.iloc[idxs].values)
        ts = pd.Series(1, index=sub_dates).sort_index()
        rolled = ts.shift(1).rolling(f"{days}D", closed="right").sum().fillna(0)
        out.iloc[idxs] = rolled.reindex(sub_dates).fillna(0).astype(int).values
    return out


def _running_mean(df: pd.DataFrame, col: str) -> pd.Series:
    if col not in df.columns:
        return pd.Series(np.nan, index=df.index)
    s = _num(df[col])
    grouped = s.groupby([df["PLAYER_ID"], df["SEASON"]])
    prior_sum = grouped.cumsum() - s
    prior_cnt = grouped.cumcount()
    return (prior_sum / prior_cnt.where(prior_cnt > 0)).astype("float64")


def _prior_season_min(df: pd.DataFrame) -> pd.Series:
    seasons = sorted(df["SEASON"].dropna().unique(), key=season_to_year)
    prior = {seasons[i]: seasons[i - 1] for i in range(1, len(seasons))}
    means = (df.assign(_min=_num(df["MIN"]))
               .groupby(["PLAYER_ID", "SEASON"])["_min"].mean().to_dict())
    keys = df[["PLAYER_ID", "SEASON"]].copy()
    keys["_PRIOR"] = keys["SEASON"].map(prior)
    return keys.apply(lambda r: means.get((r["PLAYER_ID"], r["_PRIOR"]), np.nan), axis=1)


def add_rolling_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["GAME_DATE"] = pd.to_datetime(df["GAME_DATE"])
    df = df.sort_values(["PLAYER_ID", "GAME_DATE", "GAME_ID"]).reset_index(drop=True)

    df["MIN_L5"] = _rolling(df, "MIN", 5, "sum")
    df["MIN_L10"] = _rolling(df, "MIN", 10, "sum")
    df["MIN_L20"] = _rolling(df, "MIN", 20, "sum")
    df["DIST_L5"] = _rolling(df, "DIST_MILES", 5, "sum")
    df["DIST_L10"] = _rolling(df, "DIST_MILES", 10, "sum")
    df["DIST_L20"] = _rolling(df, "DIST_MILES", 20, "sum")
    df["USG_AVG_L5"] = _rolling(df, "USG_PCT", 5, "mean")
    df["USG_AVG_L10"] = _rolling(df, "USG_PCT", 10, "mean")
    df["PACE_AVG_L5"] = _rolling(df, "PACE", 5, "mean")
    df["PACE_AVG_L10"] = _rolling(df, "PACE", 10, "mean")
    df["TOUCHES_SUM_L10"] = _rolling(df, "TOUCHES", 10, "sum")

    df["GAMES_L7_DAYS"] = _calendar_count(df, 7)
    df["GAMES_L14_DAYS"] = _calendar_count(df, 14)
    df["PRIOR_SEASON_MIN_PER_GAME"] = _prior_season_min(df)

    df["DEF_POSS_L5"] = _rolling(df, "DEF_PARTIAL_POSS", 5, "sum")
    df["DEF_POSS_L10"] = _rolling(df, "DEF_PARTIAL_POSS", 10, "sum")
    df["DEF_MATCHUP_MIN_L10"] = _rolling(df, "DEF_MATCHUP_MIN", 10, "sum")

    df["MIN_L7_DAYS"] = _calendar_sum(df, "MIN", 7)
    df["MIN_L28_DAYS"] = _calendar_sum(df, "MIN", 28)
    df["DIST_L7_DAYS"] = _calendar_sum(df, "DIST_MILES", 7)
    df["DIST_L28_DAYS"] = _calendar_sum(df, "DIST_MILES", 28)

    # ACWR: acute / chronic, chronic expressed as a weekly equivalent.
    # Zero or missing chronic gives NaN, never 0 or inf.
    chronic_min = df["MIN_L28_DAYS"] / 4.0
    df["ACWR_min_7_28"] = np.where(chronic_min.notna() & (chronic_min > 0),
                                   df["MIN_L7_DAYS"] / chronic_min, np.nan)
    chronic_dist = df["DIST_L28_DAYS"] / 4.0
    df["ACWR_dist_7_28"] = np.where(chronic_dist.notna() & (chronic_dist > 0),
                                    df["DIST_L7_DAYS"] / chronic_dist, np.nan)

    df["STD_GAMES_PLAYED"] = df.groupby(["PLAYER_ID", "SEASON"]).cumcount() + 1
    df["STD_MIN_MEAN"] = _running_mean(df, "MIN")
    df["STD_DIST_MEAN"] = _running_mean(df, "DIST_MILES")
    df["STD_USG_MEAN"] = _running_mean(df, "USG_PCT")

    df["GAME_DATE"] = df["GAME_DATE"].dt.strftime("%Y-%m-%d")
    return df.sort_values(["PLAYER_ID", "GAME_DATE", "GAME_ID"]).reset_index(drop=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--force", action="store_true")
    args = p.parse_args()

    if concat_seasons(force=args.force) is None:
        return
    if FINAL_OUT.exists() and not args.force:
        print(f"  {FINAL_OUT} exists; use --force")
        return

    df = pd.read_csv(RAW_OUT, dtype={"GAME_ID": str})
    out = add_rolling_features(df)
    out.to_csv(FINAL_OUT, index=False)
    print(f"  final: {len(out):,} rows, {len(out.columns)} cols -> {FINAL_OUT}")


if __name__ == "__main__":
    main()
