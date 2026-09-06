"""Group fragmented absence records into clinical episodes.

Three defects in the raw spans, fixed by adding columns rather than merging
rows, so per-record analysis is unaffected:

  trade splits     detection groups by (player, team), so one absence spanning
                   a trade becomes two records
  pass overlap     the end-of-season pass re-detects spans the primary pass
                   already had, producing overlapping windows
  re-aggravation   one game played between two absences is one episode

Adds episode_id, episode_n_records, games_missed_corrected (an episode-level
value repeated on every member row, not a share) and games_missed_flag.

Output: injury_data/injuries_derived_corrected.csv
"""
from __future__ import annotations

import argparse
import glob

import numpy as np
import pandas as pd

from common import INJURY_DIR, OUTPUT_ROOT


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--src", default=str(INJURY_DIR / "injuries_derived.csv"))
    p.add_argument("--out", default=str(INJURY_DIR / "injuries_derived_corrected.csv"))
    args = p.parse_args()

    logs = sorted(glob.glob(str(OUTPUT_ROOT / "season_*" / "game_log_*.csv")))
    bs = pd.concat([pd.read_csv(f, usecols=["PLAYER_ID", "GAME_DATE", "MIN"])
                    for f in logs], ignore_index=True)
    bs["GAME_DATE"] = pd.to_datetime(bs["GAME_DATE"])
    bs["MIN"] = pd.to_numeric(bs["MIN"], errors="coerce").fillna(0)
    plays = {p_: np.sort(g.loc[g["MIN"] > 0, "GAME_DATE"].values)
             for p_, g in bs.groupby("PLAYER_ID")}

    sc = pd.concat([pd.read_csv(f, usecols=["GAME_ID", "GAME_DATE", "TEAM_ID"])
                    for f in logs], ignore_index=True)
    sc["GAME_DATE"] = pd.to_datetime(sc["GAME_DATE"])
    sc = sc.drop_duplicates(["TEAM_ID", "GAME_ID"])
    team_sched = {t: np.sort(g["GAME_DATE"].values) for t, g in sc.groupby("TEAM_ID")}

    d = pd.read_csv(args.src)
    for c in ("absence_start", "absence_end", "return_date"):
        d[c] = pd.to_datetime(d[c], errors="coerce")
    d = d.sort_values(["player_id", "absence_start"]).reset_index(drop=True)

    prev = lambda col: d.groupby("player_id")[col].shift(1)
    d["_p_end"] = prev("absence_end")
    d["_p_seas"] = prev("season")
    d["_p_bp"] = prev("body_part")

    def games_in_gap(r):
        if pd.isna(r["_p_end"]):
            return np.nan
        a = plays.get(int(r["player_id"]))
        if a is None:
            return np.nan
        return int(((a > np.datetime64(r["_p_end"]))
                    & (a < np.datetime64(r["absence_start"]))).sum())

    d["_gib"] = d.apply(games_in_gap, axis=1)

    def bp_compatible(a, b):
        if pd.isna(a) or pd.isna(b) or a == "Unknown" or b == "Unknown":
            return True
        return a == b

    # A player cannot be absent twice at once: if this record's window overlaps
    # the running episode window it is the same absence and must merge even
    # when the two rows carry different body-part labels (the trade case).
    eids, cur, prev_pid, run_end = [], 0, None, None
    for _, r in d.iterrows():
        overlaps = (run_end is not None and r["player_id"] == prev_pid
                    and r["season"] == r["_p_seas"] and r["absence_start"] <= run_end)
        start_new = (not overlaps) and (
            r["player_id"] != prev_pid
            or pd.isna(r["_gib"])
            or r["_gib"] > 1
            or r["season"] != r["_p_seas"]
            or not bp_compatible(r["body_part"], r["_p_bp"]))
        if start_new:
            cur += 1
            run_end = r["absence_end"]
        else:
            run_end = max(run_end, r["absence_end"]) if run_end is not None else r["absence_end"]
        eids.append(cur)
        prev_pid = r["player_id"]
    d["episode_id"] = eids

    rows = []
    for _, g in d.groupby("episode_id", sort=False):
        g = g.sort_values("absence_start")
        lo, hi = g["absence_start"].min(), g["absence_end"].max()
        sched = team_sched.get(g["team_id"].iloc[-1])
        if sched is None:
            corrected = int(g["games_missed"].sum())
        else:
            in_win = int(((sched >= np.datetime64(lo)) & (sched <= np.datetime64(hi))).sum())
            pa = plays.get(int(g["player_id"].iloc[0]))
            played = 0 if pa is None else int(((pa >= np.datetime64(lo))
                                               & (pa <= np.datetime64(hi))).sum())
            corrected = max(0, in_win - played) or int(g["games_missed"].max())

        n = len(g)
        traded = g["team_id"].nunique() > 1
        overlapped = bool(n > 1 and (g["absence_start"].values[1:]
                                     <= g["absence_end"].values[:-1]).any())
        flag = ("trade_split" if traded else "overlap_fixed" if overlapped
                else "episode_merged" if n > 1 else "ok")
        for idx in g.index:
            rows.append((idx, corrected, n, flag))

    corr = pd.DataFrame(rows, columns=["idx", "games_missed_corrected",
                                       "episode_n_records", "games_missed_flag"]
                        ).set_index("idx")
    d = d.join(corr).drop(columns=[c for c in d.columns if c.startswith("_")])
    d.to_csv(args.out, index=False)

    print(f"wrote {len(d):,} rows, {d['episode_id'].nunique():,} episodes -> {args.out}")
    print(d["games_missed_flag"].value_counts().to_string())
    old = d.groupby(["player_id", "season"])["games_missed"].sum()
    new = (d.drop_duplicates(["episode_id"])
             .groupby(["player_id", "season"])["games_missed_corrected"].sum())
    print(f"player-seasons summing >82 games: {(old > 82).sum()} -> {(new > 82).sum()}"
          f" (max after: {new.max():.0f})")


if __name__ == "__main__":
    main()
