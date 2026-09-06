"""Assign a body-part confidence tier to every derived absence.

An attribution date can trail the true injury, so tiers are set by how closely
the source record lines up with the observed absence window:

    high    the windows overlap directly
    medium  within 14 days
    lower   within 30 days
    unknown no record matchable within 30 days -> body_part = 'Unknown'

Adds body_part_confidence and body_part_source. Modifies
injury_data/injuries_derived.csv in place.
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from common import INJURY_DIR

ATTRIBUTION_FILES = ["injuries_live.csv", "injuries_prosports_normalised.csv"]


def load_sources() -> pd.DataFrame:
    parts = []
    for name in ATTRIBUTION_FILES:
        p = INJURY_DIR / name
        if p.exists():
            df = pd.read_csv(p)
            df["_source"] = name
            parts.append(df)
    src = pd.concat(parts, ignore_index=True)
    src["injured_date"] = pd.to_datetime(src["injured_date"], errors="coerce")
    src["return_date"] = pd.to_datetime(src["return_date"], errors="coerce")
    src["player_id"] = pd.to_numeric(src["player_id"], errors="coerce")
    src = src.dropna(subset=["player_id", "injured_date"]).reset_index(drop=True)
    src["player_id"] = src["player_id"].astype(int)
    src["_body_part"] = src["body_part_consolidated"].combine_first(src["body_part"])
    return src[src["_body_part"].notna()].reset_index(drop=True)


def best_match(cands: pd.DataFrame, a0, a1, tolerance: int):
    """Smallest date offset within tolerance; 0 means the windows overlap."""
    best, best_score = None, None
    lo = a0 - pd.Timedelta(days=tolerance)
    hi = a1 + pd.Timedelta(days=tolerance)
    for _, r in cands.iterrows():
        r0 = r["injured_date"]
        r1 = r["return_date"] if pd.notna(r["return_date"]) else r0
        if r1 < lo or r0 > hi:
            continue
        if r0 <= a1 and r1 >= a0:
            score = 0
        else:
            score = int(min(abs((r0 - a1).days), abs((a0 - r1).days)))
        if best_score is None or score < best_score:
            best, best_score = r, score
    return best, best_score


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--path", default=str(INJURY_DIR / "injuries_derived.csv"))
    args = p.parse_args()

    der = pd.read_csv(args.path)
    der["absence_start"] = pd.to_datetime(der["absence_start"])
    der["absence_end"] = pd.to_datetime(der["absence_end"])
    der["player_id"] = der["player_id"].astype(int)
    for col in ("body_part_confidence", "body_part_source"):
        if col not in der.columns:
            der[col] = ""

    src = load_sources()
    by_pid = {pid: g.reset_index(drop=True) for pid, g in src.groupby("player_id")}
    print(f"{len(der):,} absences, {len(src):,} attribution records")

    # Records i5 already matched by direct overlap are high confidence.
    already = der["body_part"].notna() & der["body_part_confidence"].eq("")
    der.loc[already, "body_part_confidence"] = "high"
    der.loc[already, "body_part_source"] = "overlap_match"

    counts = {"high": 0, "medium": 0, "lower": 0, "unknown": 0}
    for idx in der[der["body_part"].isna()].index:
        row = der.loc[idx]
        cands = by_pid.get(int(row["player_id"]))
        if cands is None or cands.empty:
            der.at[idx, "body_part"] = "Unknown"
            der.at[idx, "body_part_confidence"] = "unknown"
            der.at[idx, "body_part_source"] = "no_source_record"
            counts["unknown"] += 1
            continue

        a0, a1 = row["absence_start"], row["absence_end"]
        for tier, tol in (("high", 0), ("medium", 14), ("lower", 30)):
            b, score = best_match(cands, a0, a1, tol)
            if b is None or (tier == "high" and score != 0):
                continue
            der.at[idx, "body_part"] = b["_body_part"]
            der.at[idx, "injury_type"] = b.get("injury_type")
            der.at[idx, "severity_bin"] = b.get("severity_bin")
            der.at[idx, "body_part_confidence"] = tier
            der.at[idx, "body_part_source"] = b["_source"]
            der.at[idx, "match_overlap_days"] = score
            counts[tier] += 1
            break
        else:
            der.at[idx, "body_part"] = "Unknown"
            der.at[idx, "body_part_confidence"] = "unknown"
            der.at[idx, "body_part_source"] = "no_close_match"
            counts["unknown"] += 1

    der.to_csv(args.path, index=False)
    print("newly matched by tier:", counts)
    print("\nconfidence distribution:")
    print(der["body_part_confidence"].value_counts().to_string())
    known = (der["body_part"] != "Unknown").sum()
    print(f"\nknown body part: {known:,} / {len(der):,} ({known/len(der)*100:.1f}%)")


if __name__ == "__main__":
    main()
