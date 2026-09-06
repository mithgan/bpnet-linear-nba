"""Build the modelling arrays: 145 tabular features, the per-body-part
history block, and the two labels.

    y_next[i,j]  1 iff an absence attributed to part j starts within the
                 horizon after game i
    y_pre[i,j]   the single game immediately preceding each within-season
                 absence at part j
    cnt_log/days_log  the two body-part-specific history dimensions; the
                 remaining 18 of each part's 20-dim vector are an identity
                 one-hot, added at train time

--horizon-games k denominates the horizon in the player's team's next k games
instead of days, which holds the label's exposure constant across rows.

Output: model_cache.npz
"""
from __future__ import annotations

import argparse
from collections import defaultdict

import numpy as np
import pandas as pd

from common import INJURY_DIR, OUTPUT_ROOT

BODY_PARTS = ["Abdomen/Core", "Achilles", "Ankle", "Arm/Elbow", "Back", "Calf",
              "Foot", "Groin/Adductor", "Hamstring", "Hand/Wrist",
              "Head/Face/Neck", "Heel", "Hip", "Knee", "Leg/Shin",
              "Quadriceps", "Shoulder", "Other"]
BP = {v: i for i, v in enumerate(BODY_PARTS)}
N = 18
KEEP_TIERS = {"official", "high", "medium"}
DAYS_CAP = 730
SEASONS = ["2017-18", "2018-19", "2019-20", "2020-21", "2021-22", "2022-23",
           "2023-24"]

# Identifiers and free-text columns; everything else becomes a feature.
DROP = ["PLAYER_ID", "PLAYER_NAME", "GAME_ID", "GAME_DATE", "SEASON",
        "TEAM_ABBREVIATION", "OPPONENT_TEAM_ABBREVIATION", "MATCHUP", "WL",
        "BIRTHDATE", "DRAFT_YEAR", "DRAFT_NUMBER", "SEASON_ID", "TEAM_ID",
        "SEASON_YEAR", "POSITION", "COUNTRY"]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--horizon-days", type=int, default=7)
    p.add_argument("--horizon-games", type=int, default=0,
                   help="if >0, use the team's next k games instead of days")
    p.add_argument("--seasons", default=",".join(SEASONS))
    p.add_argument("--out", default=str(OUTPUT_ROOT / "model_cache.npz"))
    args = p.parse_args()
    seasons = [s.strip() for s in args.seasons.split(",") if s.strip()]

    games = pd.read_csv(OUTPUT_ROOT / "game_level_stats_2015_2025.csv",
                        dtype={"GAME_ID": str})
    games["GAME_DATE"] = pd.to_datetime(games["GAME_DATE"])
    games = games[games["SEASON"].isin(seasons)].reset_index(drop=True)
    games["SEASON_YEAR"] = games["SEASON"].str[:4].astype(int)
    games = games.sort_values(["PLAYER_ID", "GAME_DATE"]).reset_index(drop=True)
    n = len(games)
    print(f"{n:,} player-games over {len(seasons)} seasons")

    inj = pd.read_csv(INJURY_DIR / "injuries_derived_corrected.csv")
    inj = inj[inj.body_part.isin(BP) & inj.body_part_confidence.isin(KEEP_TIERS)].copy()
    inj["d"] = pd.to_datetime(inj["absence_start"])
    inj["b"] = inj["body_part"].map(BP)
    print(f"{len(inj):,} label events at the {sorted(KEEP_TIERS)} tiers")

    events = defaultdict(list)
    for _, r in inj.iterrows():
        events[r["player_id"]].append((r["d"], int(r["b"])))
    for k in events:
        events[k].sort()

    pid = games["PLAYER_ID"].values
    gdi = games["GAME_DATE"].values.astype("datetime64[D]").astype(np.int64)
    tm = games["TEAM_ABBREVIATION"].values

    if args.horizon_games > 0:
        sched = {t: np.unique(gdi[tm == t]) for t in np.unique(tm)}
        cut = np.full(n, -1, np.int64)
        for t, dates in sched.items():
            ix = np.where(tm == t)[0]
            hi = np.searchsorted(dates, gdi[ix], "right") + args.horizon_games - 1
            ok = hi < len(dates)
            cut[ix] = np.where(ok, dates[np.clip(hi, 0, len(dates) - 1)], -1)
        valid_row = cut > 0
        cut_used = np.where(valid_row, cut, gdi)
        print(f"horizon: next {args.horizon_games} team games; "
              f"{(~valid_row).sum():,} rows dropped for having fewer left")
    else:
        valid_row = np.ones(n, bool)
        cut_used = gdi + args.horizon_days
        print(f"horizon: {args.horizon_days} days")

    y_next = np.zeros((n, N), np.uint8)
    for i in range(n):
        for d, b in events.get(pid[i], ()):
            di = np.datetime64(d, "D").astype(np.int64)
            if di <= gdi[i]:
                continue
            if di <= cut_used[i]:
                y_next[i, b] = 1
            else:
                break

    # y_pre marks only the single game before each absence. Labelling every
    # earlier game would give one sprain ~40 positives and teach the model
    # "this player is due" rather than the event itself.
    season_end = games.groupby("SEASON_YEAR")["GAME_DATE"].max().to_dict()
    y_pre = np.zeros((n, N), np.uint8)
    rows_by_player = {p_: g[["SEASON_YEAR"]].assign(idx=g.index,
                                                    date=g["GAME_DATE"])
                      for p_, g in games.groupby("PLAYER_ID", sort=False)}
    for p_, g in rows_by_player.items():
        for d, b in events.get(p_, ()):
            sy = next((s for s, e in season_end.items()
                       if pd.Timestamp(f"{s}-09-01") <= d <= e), None)
            if sy is None:
                continue
            sub = g[(g["SEASON_YEAR"] == sy) & (g["date"] < d)]
            if not sub.empty:
                y_pre[int(sub["idx"].iloc[-1]), b] = 1

    cnt = np.zeros((n, N), np.float32)
    dsn = np.full((n, N), 9999.0, np.float32)
    for i in range(n):
        for d, b in events.get(pid[i], ()):
            di = np.datetime64(d, "D").astype(np.int64)
            if di >= gdi[i]:
                break
            cnt[i, b] += 1
            dsn[i, b] = gdi[i] - di

    cnt_log = np.log1p(cnt).astype(np.float32)
    days_log = np.log1p(np.minimum(dsn, DAYS_CAP)).astype(np.float32)

    fcols = [c for c in games.columns if c not in DROP]
    games["HOME_AWAY"] = games["HOME_AWAY"].map({"home": 1, "away": 0}).fillna(0).astype(int)
    games["IS_BACK_TO_BACK"] = games["IS_BACK_TO_BACK"].astype(int)
    tab_X = games[fcols].fillna(0).values.astype(np.float32)

    print(f"y_next positives {y_next.sum():,}  y_pre positives {y_pre.sum():,}")
    print(f"tab_X {tab_X.shape}")
    np.savez_compressed(args.out, y_next=y_next, y_pre=y_pre, cnt=cnt, dsn=dsn,
                        cnt_log=cnt_log, days_log=days_log, tab_X=tab_X,
                        valid_row=valid_row,
                        season=games["SEASON"].values.astype("U8"),
                        season_year=games["SEASON_YEAR"].values.astype(np.int32),
                        player_id=games["PLAYER_ID"].values.astype(np.int64),
                        feature_names=np.array(fcols, dtype=object))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
