"""Derive absences from the box score, then attach a body part.

An absence is a run of >= min_games_missed consecutive team games in which the
player did not appear, inside his (player, team) stint window. Detection is
anchored on the box score rather than on any injury report, so every positive
label corresponds to a real absence.

absence_start is the date of the FIRST MISSED GAME, not the date of injury:
a public box score contains no injury date.

Output: injury_data/injuries_derived.csv
"""
from __future__ import annotations

import argparse
import glob

import numpy as np
import pandas as pd

from common import INJURY_DIR, OUTPUT_ROOT

ATTRIBUTION_FILES = ["injuries_live.csv", "injuries_prosports_normalised.csv"]


def load_box() -> pd.DataFrame:
    parts = []
    for f in sorted(glob.glob(str(OUTPUT_ROOT / "season_*" / "game_log_*.csv"))):
        yr = int(f.rsplit("_", 1)[-1].replace(".csv", ""))
        df = pd.read_csv(f, dtype={"GAME_ID": str},
                         usecols=["GAME_ID", "GAME_DATE", "TEAM_ABBREVIATION",
                                  "TEAM_ID", "PLAYER_ID", "PLAYER_NAME", "MIN"])
        df["GAME_DATE"] = pd.to_datetime(df["GAME_DATE"])
        df["SEASON_YEAR"] = yr
        parts.append(df)
    box = pd.concat(parts, ignore_index=True)
    box["SEASON"] = (box["SEASON_YEAR"].astype(str) + "-"
                     + ((box["SEASON_YEAR"] + 1) % 100).astype(str).str.zfill(2))
    return box


def derive_season(box: pd.DataFrame, season_year: int, *, min_games_missed: int,
                  max_gap_days: int, skip_trades: bool) -> pd.DataFrame:
    sub = box[box["SEASON_YEAR"] == season_year].copy()
    sub = sub.sort_values(["TEAM_ID", "GAME_DATE", "PLAYER_ID"]).reset_index(drop=True)
    season_str = f"{season_year}-{str((season_year + 1) % 100).zfill(2)}"

    team_schedule = (sub[["TEAM_ID", "TEAM_ABBREVIATION", "GAME_ID", "GAME_DATE"]]
                     .drop_duplicates(subset=["TEAM_ID", "GAME_ID"])
                     .sort_values(["TEAM_ID", "GAME_DATE"]).reset_index(drop=True))

    appearances = (sub.assign(MIN_NUM=pd.to_numeric(sub["MIN"], errors="coerce").fillna(0))
                      .query("MIN_NUM > 0")[["PLAYER_ID", "TEAM_ID", "GAME_ID", "GAME_DATE"]]
                      .drop_duplicates(subset=["PLAYER_ID", "GAME_ID"]))

    stints = (appearances.groupby(["PLAYER_ID", "TEAM_ID"])["GAME_DATE"]
              .agg(["min", "max"]).reset_index()
              .rename(columns={"min": "first_game", "max": "last_game"}))

    rows: list[dict] = []
    for (pid, tid), stint in stints.groupby(["PLAYER_ID", "TEAM_ID"]):
        first, last = stint["first_game"].iloc[0], stint["last_game"].iloc[0]
        games = team_schedule[(team_schedule["TEAM_ID"] == tid)
                              & (team_schedule["GAME_DATE"] >= first)
                              & (team_schedule["GAME_DATE"] <= last)].copy()
        if games.empty:
            continue

        played_gids = set(appearances[(appearances["PLAYER_ID"] == pid)
                                      & (appearances["TEAM_ID"] == tid)]["GAME_ID"])
        games["played"] = games["GAME_ID"].isin(played_gids)
        games = games.sort_values("GAME_DATE").reset_index(drop=True)

        runs, cur = [], None
        for _, r in games.iterrows():
            if not r["played"]:
                if cur is None:
                    cur = {"start_game_id": r["GAME_ID"], "start_date": r["GAME_DATE"],
                           "end_game_id": r["GAME_ID"], "end_date": r["GAME_DATE"],
                           "games_missed": 1}
                else:
                    cur["end_game_id"] = r["GAME_ID"]
                    cur["end_date"] = r["GAME_DATE"]
                    cur["games_missed"] += 1
            elif cur is not None:
                runs.append(cur)
                cur = None
        if cur is not None:
            runs.append(cur)

        merged: list[dict] = []
        for r in runs:
            if merged and (r["start_date"] - merged[-1]["end_date"]).days <= max_gap_days:
                merged[-1]["end_game_id"] = r["end_game_id"]
                merged[-1]["end_date"] = r["end_date"]
                merged[-1]["games_missed"] += r["games_missed"]
            else:
                merged.append(r.copy())

        plays = appearances[appearances["PLAYER_ID"] == pid].sort_values("GAME_DATE")
        for r in merged:
            if r["games_missed"] < min_games_missed:
                continue
            after = plays[plays["GAME_DATE"] > r["end_date"]]
            return_date = after["GAME_DATE"].iloc[0] if not after.empty else pd.NaT
            rows.append({
                "player_id": pid, "team_id": tid, "season": season_str,
                "season_year": season_year,
                "absence_start": r["start_date"], "absence_end": r["end_date"],
                "return_date": return_date,
                "days_missed": (r["end_date"] - r["start_date"]).days + 1,
                "games_missed": r["games_missed"],
                "is_season_ending": pd.isna(return_date),
                "start_game_id": r["start_game_id"], "end_game_id": r["end_game_id"],
            })

    out = pd.DataFrame(rows)
    if out.empty:
        return out

    if skip_trades:
        teams = (sub.groupby(["PLAYER_ID", "SEASON_YEAR"])["TEAM_ID"]
                    .apply(lambda s: list(dict.fromkeys(s))).to_dict())
        keep = [len(teams.get((r["player_id"], season_year), [])) <= 1
                or r["team_id"] == teams[(r["player_id"], season_year)][-1]
                for _, r in out.iterrows()]
        out = out[pd.Series(keep, index=out.index)].reset_index(drop=True)
    return out


def attach_body_parts(derived: pd.DataFrame) -> pd.DataFrame:
    """Best-overlap match against the normalised attribution records."""
    parts = []
    for name in ATTRIBUTION_FILES:
        p = INJURY_DIR / name
        if p.exists():
            parts.append(pd.read_csv(p))
    if not parts:
        print("  no attribution files; run i4_normalise_sources.py first")
        return derived

    src = pd.concat(parts, ignore_index=True)
    src["injured_date"] = pd.to_datetime(src["injured_date"], errors="coerce")
    src["return_date"] = pd.to_datetime(src["return_date"], errors="coerce")
    src["player_id"] = pd.to_numeric(src["player_id"], errors="coerce")
    src = src.dropna(subset=["player_id", "injured_date"])
    src["player_id"] = src["player_id"].astype(np.int64)
    # A claimed return more than a year out is a bad pairing, not a real span.
    src.loc[(src["return_date"] - src["injured_date"]).dt.days > 365, "return_date"] = pd.NaT
    by_player = {pid: g for pid, g in src.groupby("player_id")}

    out = derived.copy()
    for col in ("body_part", "injury_type", "severity_bin", "match_overlap_days"):
        out[col] = None

    for i, row in out.iterrows():
        cands = by_player.get(int(row["player_id"]))
        if cands is None:
            continue
        a0, a1 = pd.Timestamp(row["absence_start"]), pd.Timestamp(row["absence_end"])
        best, best_overlap = None, -1
        for _, r in cands.iterrows():
            r0 = r["injured_date"]
            r1 = r["return_date"] if pd.notna(r["return_date"]) else a1 + pd.Timedelta(days=365)
            overlap = (min(a1, r1) - max(a0, r0)).days
            if overlap >= 0 and overlap > best_overlap:
                best, best_overlap = r, overlap
        if best is not None:
            out.at[i, "body_part"] = best.get("body_part_consolidated") or best.get("body_part")
            out.at[i, "injury_type"] = best.get("injury_type")
            out.at[i, "severity_bin"] = best.get("severity_bin")
            out.at[i, "match_overlap_days"] = best_overlap
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--min-games-missed", type=int, default=2)
    p.add_argument("--max-gap-days", type=int, default=0)
    p.add_argument("--no-skip-trades", action="store_true")
    p.add_argument("--out", default=str(INJURY_DIR / "injuries_derived.csv"))
    args = p.parse_args()

    box = load_box()
    print(f"{len(box):,} player-game rows, {box['SEASON_YEAR'].nunique()} seasons")

    frames = []
    for sy in sorted(box["SEASON_YEAR"].unique()):
        sub = derive_season(box, sy, min_games_missed=args.min_games_missed,
                            max_gap_days=args.max_gap_days,
                            skip_trades=not args.no_skip_trades)
        print(f"  {sy}: {len(sub):>5} absences of >= {args.min_games_missed} games")
        frames.append(sub)

    derived = pd.concat(frames, ignore_index=True)
    names = box.dropna(subset=["PLAYER_ID"]).groupby("PLAYER_ID")["PLAYER_NAME"].first()
    teams = box.dropna(subset=["TEAM_ID"]).groupby("TEAM_ID")["TEAM_ABBREVIATION"].first()
    derived["player_name"] = derived["player_id"].map(names)
    derived["team"] = derived["team_id"].map(teams)

    derived = attach_body_parts(derived)
    n = derived["body_part"].notna().sum()
    print(f"\nbody part attached: {n:,} / {len(derived):,} ({n/len(derived)*100:.1f}%)")

    front = ["player_id", "player_name", "team", "team_id", "season", "season_year",
             "absence_start", "absence_end", "return_date", "days_missed",
             "games_missed", "is_season_ending", "start_game_id", "end_game_id",
             "body_part", "injury_type", "severity_bin", "match_overlap_days"]
    front = [c for c in front if c in derived.columns]
    derived = derived[front + [c for c in derived.columns if c not in front]]
    derived.to_csv(args.out, index=False)
    print(f"wrote {len(derived):,} absences -> {args.out}")


if __name__ == "__main__":
    main()
