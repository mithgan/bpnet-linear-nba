"""Add end-of-season absences, which the stint-window detector cannot see.

i5 searches between a player's first and last appearance, so an injury in late
March that ends his season is invisible: his last appearance IS the pre-injury
game. This detects, per (player, season, team), the gap between his last
appearance and his team's last game, and logs it when it spans >= 2 games.

Modifies injury_data/injuries_derived.csv in place.
"""
from __future__ import annotations

import argparse
import glob

import numpy as np
import pandas as pd

from common import INJURY_DIR, OUTPUT_ROOT

ATTRIBUTION_FILES = ["injuries_live.csv", "injuries_prosports_normalised.csv"]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--path", default=str(INJURY_DIR / "injuries_derived.csv"))
    args = p.parse_args()

    existing = pd.read_csv(args.path)
    for c in ("absence_start", "absence_end", "return_date"):
        existing[c] = pd.to_datetime(existing[c], errors="coerce")
    existing["player_id"] = existing["player_id"].astype(int)
    print(f"existing absences: {len(existing):,}")

    new_rows: list[dict] = []
    for f in sorted(glob.glob(str(OUTPUT_ROOT / "season_*" / "game_log_*.csv"))):
        yr = int(f.rsplit("_", 1)[-1].replace(".csv", ""))
        df = pd.read_csv(f, dtype={"GAME_ID": str},
                         usecols=["PLAYER_ID", "PLAYER_NAME", "TEAM_ID",
                                  "TEAM_ABBREVIATION", "GAME_ID", "GAME_DATE", "MIN"])
        df["GAME_DATE"] = pd.to_datetime(df["GAME_DATE"])
        df["MIN"] = pd.to_numeric(df["MIN"], errors="coerce").fillna(0)
        season = f"{yr}-{(yr + 1) % 100:02d}"

        team_last = (df.drop_duplicates(["TEAM_ID", "GAME_ID"]).sort_values("GAME_DATE")
                     .groupby("TEAM_ID")
                     .agg(last_date=("GAME_DATE", "max"), tabb=("TEAM_ABBREVIATION", "last")))
        sched = df.drop_duplicates(["TEAM_ID", "GAME_ID"])[["TEAM_ID", "GAME_DATE", "GAME_ID"]]
        sched_by_team = {t: g.sort_values("GAME_DATE") for t, g in sched.groupby("TEAM_ID")}

        plays = df[df["MIN"] > 0]
        player_last = (plays.sort_values("GAME_DATE").groupby(["PLAYER_ID", "TEAM_ID"])
                       .agg(player_last=("GAME_DATE", "max"),
                            player_name=("PLAYER_NAME", "last")).reset_index())

        for _, r in player_last.iterrows():
            if r["TEAM_ID"] not in team_last.index:
                continue
            info = team_last.loc[r["TEAM_ID"]]
            if r["player_last"] >= info["last_date"]:
                continue
            missed = sched_by_team[r["TEAM_ID"]]
            missed = missed[missed["GAME_DATE"] > r["player_last"]]
            if len(missed) < 2:
                continue
            new_rows.append({
                "player_id": int(r["PLAYER_ID"]), "player_name": r["player_name"],
                "team": info["tabb"], "team_id": int(r["TEAM_ID"]),
                "season": season, "season_year": yr,
                "absence_start": missed["GAME_DATE"].iloc[0],
                "absence_end": missed["GAME_DATE"].iloc[-1],
                "return_date": pd.NaT,
                "days_missed": (missed["GAME_DATE"].iloc[-1]
                                - missed["GAME_DATE"].iloc[0]).days + 1,
                "games_missed": len(missed), "is_season_ending": True,
                "start_game_id": missed["GAME_ID"].iloc[0],
                "end_game_id": missed["GAME_ID"].iloc[-1],
                "body_part": np.nan, "injury_type": np.nan,
                "severity_bin": np.nan, "match_overlap_days": np.nan,
            })

    new_df = pd.DataFrame(new_rows)
    print(f"new end-of-season absences: {len(new_df):,}")

    parts = [pd.read_csv(INJURY_DIR / n) for n in ATTRIBUTION_FILES
             if (INJURY_DIR / n).exists()]
    if parts and not new_df.empty:
        src = pd.concat(parts, ignore_index=True)
        src["injured_date"] = pd.to_datetime(src["injured_date"], errors="coerce")
        src["return_date"] = pd.to_datetime(src["return_date"], errors="coerce")
        src["player_id"] = pd.to_numeric(src["player_id"], errors="coerce")
        src = src.dropna(subset=["player_id", "injured_date"])
        by_pid = {int(pid): g for pid, g in src.groupby("player_id")}

        n_enriched = 0
        for idx, row in new_df.iterrows():
            cands = by_pid.get(int(row["player_id"]))
            if cands is None:
                continue
            a0, a1 = pd.Timestamp(row["absence_start"]), pd.Timestamp(row["absence_end"])
            best, best_overlap = None, -1
            for _, pr in cands.iterrows():
                r1 = (pr["return_date"] if pd.notna(pr["return_date"])
                      else a1 + pd.Timedelta(days=365))
                overlap = (min(a1, r1) - max(a0, pr["injured_date"])).days
                if overlap > best_overlap:
                    best, best_overlap = pr, overlap
            if best is not None and best_overlap >= 0:
                new_df.at[idx, "body_part"] = (best.get("body_part_consolidated")
                                               or best.get("body_part"))
                new_df.at[idx, "injury_type"] = best.get("injury_type")
                new_df.at[idx, "severity_bin"] = best.get("severity_bin")
                new_df.at[idx, "match_overlap_days"] = best_overlap
                n_enriched += 1
        print(f"  of which body-part attributed: {n_enriched:,}")

    combined = pd.concat([existing, new_df], ignore_index=True)
    combined = combined.sort_values(["player_id", "absence_start"]).reset_index(drop=True)
    combined.to_csv(args.path, index=False)
    print(f"total: {len(combined):,} -> {args.path}")


if __name__ == "__main__":
    main()
