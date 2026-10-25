"""Which record won each v1 body-part match, and was it a stale copy-forward?

Read-only. Replays derive_injuries.enrich_with_prosports (lines 248-311) in memory
against the frozen v1 absence rows and records, for every row whose body part came
straight from that matcher (body_part_source == 'original_enrichment'):

  win_file    which input file the winning record came from
              (injuries_2015_2016 / injuries_2017_2019 = ProSports, injuries_main = live feed)
  open_ended  the winner had no usable return date (missing, or clamped at :279-280)
  stale       the winner's injured_date precedes the end of this player's previous
              absence -- it began before an earlier absence, i.e. it is copied forward
  tied        more than one candidate reached the winning overlap (strict > at :302
              keeps the first in file order)
  fresh_lost  a candidate with onset inside [max(start-7, prev_end+1), end] existed
              and did not win (the exclusive-onset rule's admissible set)

Written before computing:
  denominator  v1 rows with body_part_source == 'original_enrichment' (5,472 expected);
               headline cut = retained tiers (official/high/medium) in 2020-21..2023-24
               (2,569 expected) and in 2017-18..2019-20 (1,505 expected)
  partition    every denominator row gets exactly one winner or none; win_file shares sum to 1
  control      the replayed winner must reproduce v1's body_part AND match_overlap_days;
               expected ~100% if the input files are unchanged since v1 was built. Any
               shortfall is reported, not hidden.
Writes revision/matcher_provenance.json and nothing else. Never touches injury_data/.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
INJ = ROOT / "injury_data"
FILES = ["injuries_2015_2016.csv", "injuries_2017_2019.csv", "injuries_main.csv"]
KEPT = {"official", "high", "medium"}
VAL = {"2020-21", "2021-22", "2022-23", "2023-24"}
EARLY = {"2017-18", "2018-19", "2019-20"}


def load_records():
    parts = []
    for f in FILES:
        df = pd.read_csv(INJ / f)
        df["_file"] = f.replace(".csv", "")
        parts.append(df)
    ps = pd.concat(parts, ignore_index=True)
    ps["injured_date"] = pd.to_datetime(ps["injured_date"], errors="coerce")
    ps["return_date"] = pd.to_datetime(ps["return_date"], errors="coerce")
    ps["player_id"] = pd.to_numeric(ps["player_id"], errors="coerce")
    ps = ps.dropna(subset=["player_id", "injured_date"])
    ps["player_id"] = ps["player_id"].astype(np.int64)
    bad = (ps["return_date"] - ps["injured_date"]).dt.days > 365
    ps["_clamped"] = bad
    ps.loc[bad, "return_date"] = pd.NaT
    return {pid: g for pid, g in ps.groupby("player_id")}


def main():
    v1 = pd.read_csv(INJ / "injuries_derived.csv", dtype=str)
    v1["a0"] = pd.to_datetime(v1["absence_start"])
    v1["a1"] = pd.to_datetime(v1["absence_end"])
    v1["pid"] = v1["player_id"].astype(np.int64)
    v1 = v1.sort_values(["pid", "a0"]).reset_index()
    v1["prev_end"] = v1.groupby("pid")["a1"].shift(1)

    by_player = load_records()
    den = v1[v1["body_part_source"] == "original_enrichment"]
    rows = []
    for _, row in den.iterrows():
        cands = by_player.get(row["pid"])
        a0, a1, prev_end = row["a0"], row["a1"], row["prev_end"]
        lo = a0 - pd.Timedelta(days=7)
        if pd.notna(prev_end):
            lo = max(lo, prev_end + pd.Timedelta(days=1))
        best, best_ov, overlaps, fresh_idx = None, -1, [], []
        if cands is not None:
            for idx, r in cands.iterrows():
                r0 = r["injured_date"]
                r1 = r["return_date"] if pd.notna(r["return_date"]) else a1 + pd.Timedelta(days=365)
                ov = (min(a1, r1) - max(a0, r0)).days
                if ov < 0:
                    continue
                overlaps.append(ov)
                if lo <= r0 <= a1 and pd.notna(r["return_date"]):
                    fresh_idx.append(idx)
                if ov > best_ov:
                    best_ov, best = ov, r
        rec = {"season": row["season"], "conf": row["body_part_confidence"],
               "v1_bp": row["body_part"], "v1_ov": row["match_overlap_days"]}
        if best is None:
            rec.update(win_file=None)
        else:
            bp = best.get("body_part_consolidated", best.get("body_part"))
            rec.update(
                win_file=best["_file"],
                win_bp=bp,
                open_ended=bool(pd.isna(best["return_date"])),
                clamped=bool(best["_clamped"]),
                stale=bool(pd.notna(prev_end) and best["injured_date"] <= prev_end),
                tied=int(sum(o == best_ov for o in overlaps)) > 1,
                fresh_exists=len(fresh_idx) > 0,
                fresh_lost=len(fresh_idx) > 0 and best.name not in fresh_idx,
                reproduces=(str(bp) == str(row["body_part"])
                            and pd.notna(row["match_overlap_days"])
                            and float(row["match_overlap_days"]) == float(best_ov)),
            )
        rows.append(rec)
    d = pd.DataFrame(rows)

    def summarise(sub):
        n = len(sub)
        w = sub[sub["win_file"].notna()]
        out = {"n": int(n), "no_winner": int(n - len(w))}
        if len(w):
            out["control_reproduces_v1"] = round(float(w["reproduces"].mean()), 4)
            shares = w["win_file"].value_counts(normalize=True)
            assert abs(shares.sum() - 1) < 1e-9 and len(w) + (n - len(w)) == n
            out["win_file_share"] = {k: round(v, 4) for k, v in shares.items()}
            for c in ("open_ended", "clamped", "stale", "tied", "fresh_exists", "fresh_lost"):
                out[c] = round(float(w[c].mean()), 4)
            rep = w[w["reproduces"]]
            out["among_reproduced"] = {
                "n": int(len(rep)),
                "stale": round(float(rep["stale"].mean()), 4) if len(rep) else None,
                "stale_and_prosports": round(float((rep["stale"] & rep["win_file"].ne("injuries_main")).mean()), 4) if len(rep) else None,
                "won_by_prosports_file": round(float(rep["win_file"].ne("injuries_main").mean()), 4) if len(rep) else None,
            }
        return out

    kept = d["conf"].isin(KEPT)
    res = {
        "all_original_enrichment": summarise(d),
        "kept_2017_20": summarise(d[kept & d["season"].isin(EARLY)]),
        "kept_2020_24_validation": summarise(d[kept & d["season"].isin(VAL)]),
    }
    out = ROOT / "revision" / "matcher_provenance.json"
    out.write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    sys.exit(main())
