"""Stage 2. The seven box-score endpoint families, one call per game.

Output: game_data_output/season_{year}/boxscore_{endpoint}_{year}.csv
Resumable via checkpoint_{endpoint}_{year}.json; failed games get three
retry passes with escalating cooldowns before being left as NaN.

    python s2_boxscores.py --seasons 2017-18 --endpoints traditional,advanced
"""
from __future__ import annotations

import argparse
import time

import pandas as pd

from common import (COOLDOWN_AFTER, COOLDOWN_MINUTES, DEFAULT_TIMEOUT,
                    FLUSH_EVERY, SEASONS, append_csv, call_endpoint, cooldown,
                    load_checkpoint, parse_minutes, rate_limit_sleep,
                    save_checkpoint, season_dir, season_to_year)

TRADITIONAL = {
    "points": "BASIC_PTS", "reboundsOffensive": "BASIC_OREB",
    "reboundsDefensive": "BASIC_DREB", "reboundsTotal": "BASIC_REB",
    "assists": "BASIC_AST", "steals": "BASIC_STL", "blocks": "BASIC_BLK",
    "turnovers": "BASIC_TOV", "foulsPersonal": "BASIC_PF",
    "fieldGoalsMade": "BASIC_FGM", "fieldGoalsAttempted": "BASIC_FGA",
    "fieldGoalsPercentage": "BASIC_FG_PCT", "threePointersMade": "BASIC_FG3M",
    "threePointersAttempted": "BASIC_FG3A",
    "threePointersPercentage": "BASIC_FG3_PCT", "freeThrowsMade": "BASIC_FTM",
    "freeThrowsAttempted": "BASIC_FTA", "freeThrowsPercentage": "BASIC_FT_PCT",
    "plusMinusPoints": "PLUS_MINUS",
}

ADVANCED = {
    "usagePercentage": "USG_PCT", "effectiveFieldGoalPercentage": "EFG_PCT",
    "trueShootingPercentage": "TS_PCT", "offensiveRating": "ADV_OFF_RATING",
    "defensiveRating": "ADV_DEF_RATING", "netRating": "ADV_NET_RATING",
    "offensiveReboundPercentage": "ADV_OREB_PCT",
    "defensiveReboundPercentage": "ADV_DREB_PCT",
    "reboundPercentage": "ADV_REB_PCT", "assistRatio": "ADV_AST_RATIO",
    "assistToTurnover": "ADV_AST_TO", "assistPercentage": "ADV_AST_PCT",
    "turnoverRatio": "ADV_TOV_RATIO", "PIE": "ADV_PIE", "pace": "PACE",
    "pacePer40": "PACE_PER40", "possessions": "POSSESSIONS",
}

# usagePercentage is dropped here; it duplicates Advanced's USG_PCT.
USAGE = {
    "percentageFieldGoalsMade": "USG_PCT_FGM",
    "percentageFieldGoalsAttempted": "USG_PCT_FGA",
    "percentageThreePointersMade": "USG_PCT_FG3M",
    "percentageThreePointersAttempted": "USG_PCT_FG3A",
    "percentageFreeThrowsMade": "USG_PCT_FTM",
    "percentageFreeThrowsAttempted": "USG_PCT_FTA",
    "percentageReboundsOffensive": "USG_PCT_OREB",
    "percentageReboundsDefensive": "USG_PCT_DREB",
    "percentageReboundsTotal": "USG_PCT_REB", "percentageAssists": "USG_PCT_AST",
    "percentageTurnovers": "USG_PCT_TOV", "percentageSteals": "USG_PCT_STL",
    "percentageBlocks": "USG_PCT_BLK", "percentageBlocksAllowed": "USG_PCT_BLKA",
    "percentagePersonalFouls": "USG_PCT_PF",
    "percentagePersonalFoulsDrawn": "USG_PCT_PFD",
    "percentagePoints": "USG_PCT_PTS",
}

# `assists` -> TRACK_AST so it does not collide with Traditional's BASIC_AST.
# Drives are season-level only (LeagueDashPtStats) and are deliberately absent.
TRACK = {
    "distance": "DIST_MILES", "speed": "AVG_SPEED", "touches": "TOUCHES",
    "passes": "PASSES", "assists": "TRACK_AST",
    "secondaryAssists": "SECONDARY_AST", "freeThrowAssists": "FT_AST",
    "reboundChancesTotal": "REB_CHANCES",
    "reboundChancesOffensive": "REB_CHANCES_OFF",
    "reboundChancesDefensive": "REB_CHANCES_DEF",
    "contestedFieldGoalsMade": "CFGM",
    "contestedFieldGoalsAttempted": "CFGA",
    "contestedFieldGoalPercentage": "CFG_PCT",
    "uncontestedFieldGoalsMade": "UCFGM",
    "uncontestedFieldGoalsAttempted": "UCFGA",
    "uncontestedFieldGoalsPercentage": "UCFG_PCT",
    "defendedAtRimFieldGoalsMade": "DEF_RIM_FGM",
    "defendedAtRimFieldGoalsAttempted": "DEF_RIM_FGA",
    "defendedAtRimFieldGoalPercentage": "DEF_RIM_FG_PCT",
}

# eFG% and OREB% are dropped; both already arrive via Advanced.
FOURFACTORS = {
    "freeThrowAttemptRate": "FTA_RATE", "teamTurnoverPercentage": "TM_TOV_PCT",
    "oppEffectiveFieldGoalPercentage": "OPP_EFG_PCT",
    "oppFreeThrowAttemptRate": "OPP_FTA_RATE",
    "oppTeamTurnoverPercentage": "OPP_TOV_PCT",
    "oppOffensiveReboundPercentage": "OPP_OREB_PCT",
}

HUSTLE = {
    "contestedShots": "CONTESTED_SHOTS",
    "contestedShots2pt": "CONTESTED_SHOTS_2PT",
    "contestedShots3pt": "CONTESTED_SHOTS_3PT",
    "deflections": "DEFLECTIONS", "chargesDrawn": "CHARGES_DRAWN",
    "screenAssists": "SCREEN_AST", "screenAssistPoints": "SCREEN_AST_PTS",
    "looseBallsRecoveredOffensive": "LOOSE_BALLS_OFF",
    "looseBallsRecoveredDefensive": "LOOSE_BALLS_DEF",
    "looseBallsRecoveredTotal": "LOOSE_BALLS",
    "offensiveBoxOuts": "BOX_OUTS_OFF", "defensiveBoxOuts": "BOX_OUTS_DEF",
    "boxOuts": "BOX_OUTS",
}

DEFENSIVE = {
    "matchupMinutes": "DEF_MATCHUP_MIN", "partialPossessions": "DEF_PARTIAL_POSS",
    "switchesOn": "DEF_SWITCHES_ON", "playerPoints": "DEF_PTS_ALLOWED",
    "defensiveRebounds": "DEF_REB", "matchupAssists": "DEF_AST_ALLOWED",
    "matchupTurnovers": "DEF_TOV_FORCED", "steals": "DEF_STL",
    "blocks": "DEF_BLK", "matchupFieldGoalsMade": "DEF_FGM_ALLOWED",
    "matchupFieldGoalsAttempted": "DEF_FGA_ALLOWED",
    "matchupFieldGoalPercentage": "DEF_FG_PCT_ALLOWED",
    "matchupThreePointersMade": "DEF_FG3M_ALLOWED",
    "matchupThreePointersAttempted": "DEF_FG3A_ALLOWED",
    "matchupThreePointerPercentage": "DEF_FG3_PCT_ALLOWED",
}


def _traditional(gid):
    from nba_api.stats.endpoints import boxscoretraditionalv3
    return boxscoretraditionalv3.BoxScoreTraditionalV3(game_id=gid, timeout=DEFAULT_TIMEOUT)


def _advanced(gid):
    from nba_api.stats.endpoints import boxscoreadvancedv3
    return boxscoreadvancedv3.BoxScoreAdvancedV3(game_id=gid, timeout=DEFAULT_TIMEOUT)


def _usage(gid):
    from nba_api.stats.endpoints import boxscoreusagev3
    return boxscoreusagev3.BoxScoreUsageV3(game_id=gid, timeout=DEFAULT_TIMEOUT)


def _track(gid):
    from nba_api.stats.endpoints import boxscoreplayertrackv3
    return boxscoreplayertrackv3.BoxScorePlayerTrackV3(game_id=gid, timeout=DEFAULT_TIMEOUT)


def _fourfactors(gid):
    from nba_api.stats.endpoints import boxscorefourfactorsv3
    return boxscorefourfactorsv3.BoxScoreFourFactorsV3(game_id=gid, timeout=DEFAULT_TIMEOUT)


def _hustle(gid):
    from nba_api.stats.endpoints import boxscorehustlev2
    return boxscorehustlev2.BoxScoreHustleV2(game_id=gid, timeout=DEFAULT_TIMEOUT)


def _defensive(gid):
    from nba_api.stats.endpoints import boxscoredefensivev2
    return boxscoredefensivev2.BoxScoreDefensiveV2(game_id=gid, timeout=DEFAULT_TIMEOUT)


# name -> (factory, rename map, extra columns to keep, minutes target, optional)
# `minutes` is kept only for Traditional, where it becomes the canonical MIN;
# every other endpoint re-emits it and would collide on merge.
ENDPOINTS = {
    "traditional": (_traditional, TRADITIONAL,
                    ("gameId", "personId", "teamId", "teamTricode", "position"),
                    "MIN", False),
    "advanced":    (_advanced, ADVANCED, ("gameId", "personId"), None, False),
    "usage":       (_usage, USAGE, ("gameId", "personId"), None, False),
    "track":       (_track, TRACK, ("gameId", "personId"), None, False),
    "fourfactors": (_fourfactors, FOURFACTORS, ("gameId", "personId"), None, False),
    "hustle":      (_hustle, HUSTLE, ("gameId", "personId"), None, True),
    "defensive":   (_defensive, DEFENSIVE, ("gameId", "personId"), None, True),
}


def normalize(df: pd.DataFrame, rename: dict, extras: tuple,
              minutes_to: str | None) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    out = df.copy()
    keep = set(rename) | set(extras)
    if "minutes" in out.columns:
        if minutes_to:
            out["minutes"] = out["minutes"].apply(parse_minutes)
            out = out.rename(columns={"minutes": minutes_to})
            keep.discard("minutes")
            keep.add(minutes_to)
        else:
            keep.add("minutes")
    if "matchupMinutes" in out.columns:
        out["matchupMinutes"] = out["matchupMinutes"].apply(parse_minutes)
    out = out[[c for c in out.columns if c in keep]].rename(columns=rename)
    if "gameId" in out.columns:
        out["gameId"] = out["gameId"].astype(str).str.zfill(10)
    return out


def scrape(endpoint: str, season: str) -> None:
    factory, rename, extras, minutes_to, optional = ENDPOINTS[endpoint]
    year = season_to_year(season)
    sdir = season_dir(year)

    gl = sdir / f"game_log_{year}.csv"
    if not gl.exists():
        print(f"  missing {gl}; run s1_game_log.py first")
        return

    ids = sorted(pd.read_csv(gl, dtype={"GAME_ID": str})["GAME_ID"]
                 .astype(str).str.zfill(10).unique().tolist())
    out_csv = sdir / f"boxscore_{endpoint}_{year}.csv"
    cp_path = sdir / f"checkpoint_{endpoint}_{year}.json"
    cp = load_checkpoint(cp_path)
    done, failed = set(cp["processed_game_ids"]), set(cp["failed_game_ids"])
    todo = [g for g in ids if g not in done]
    if not todo:
        return

    buf: list[pd.DataFrame] = []
    since_cooldown = 0
    t0 = time.time()

    def flush():
        nonlocal buf
        if buf:
            append_csv(pd.concat(buf, ignore_index=True), out_csv)
            buf = []
        save_checkpoint(cp_path, done, failed)

    for i, gid in enumerate(todo, 1):
        df = call_endpoint(lambda g=gid: factory(g))
        if df is None or df.empty:
            failed.add(gid)
        else:
            buf.append(normalize(df, rename, extras, minutes_to))
            done.add(gid)
            failed.discard(gid)

        rate_limit_sleep()
        since_cooldown += 1
        if len(buf) >= FLUSH_EVERY:
            flush()
        if i % 25 == 0 or i == len(todo):
            rate = i / max(time.time() - t0, 1e-9)
            eta = (len(todo) - i) / rate / 60
            print(f"  [{endpoint} {season}] {i}/{len(todo)} "
                  f"failed={len(failed)} ETA {eta:.1f}m", flush=True)
        if since_cooldown >= COOLDOWN_AFTER:
            flush()
            cooldown(COOLDOWN_MINUTES * 60)
            since_cooldown = 0

    flush()

    for wait_min in (2, 5, 10):
        if not failed:
            break
        cooldown(wait_min * 60)
        still: set[str] = set()
        for gid in sorted(failed):
            df = call_endpoint(lambda g=gid: factory(g))
            if df is None or df.empty:
                still.add(gid)
            else:
                append_csv(normalize(df, rename, extras, minutes_to), out_csv)
                done.add(gid)
            rate_limit_sleep()
        failed = still
        save_checkpoint(cp_path, done, failed)

    print(f"  {endpoint} {season}: {len(done)} done, {len(failed)} unavailable"
          f"{' (optional endpoint)' if optional else ''}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--seasons", default=",".join(SEASONS))
    p.add_argument("--endpoints", default=",".join(ENDPOINTS))
    args = p.parse_args()
    for s in [x.strip() for x in args.seasons.split(",") if x.strip()]:
        for e in [x.strip() for x in args.endpoints.split(",") if x.strip()]:
            scrape(e, s)


if __name__ == "__main__":
    main()
