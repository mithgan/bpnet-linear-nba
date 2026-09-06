"""Normalise both attribution sources into one schema.

i1 emits one row per player per game; i2 emits paired transaction records.
The attribution step (i7) needs a single shape:

    player_id, name, team, team_id, injured_date, return_date, days_missed,
    games_missed, body_part, injury_type, body_part_consolidated, severity_bin,
    season_year

Live feed: an injury record is a run of consecutive team games in which the
player is INACTIVE with a medical notPlayingReason. injured_date is the first
such game, return_date the first game he plays afterwards. The description
("Left Knee; Soreness") splits into body_part and injury_type.

ProSports: the paired records already carry dates; only the body-part
vocabulary needs consolidating.

Outputs:
    injury_data/injuries_live.csv        (2020-21 onward)
    injury_data/injuries_prosports_normalised.csv
"""
from __future__ import annotations

import argparse
import glob
import re

import numpy as np
import pandas as pd

from common import INJURY_DIR, OUTPUT_ROOT

INJURY_REASONS = {"INACTIVE_INJURY", "DNP_INJURY", "DND_INJURY",
                  "INACTIVE_HEALTH_AND_SAFETY_PROTOCOLS"}

# Specific patterns first: "patella" must beat "knee", "lower back" beat "back".
BODY_PART_KEYWORDS = [
    ("achilles", "Achilles"), ("achillies", "Achilles"),
    ("groin", "Groin/Adductor"), ("adductor", "Groin/Adductor"),
    ("hamstring", "Hamstring"),
    ("quad", "Quadriceps"), ("thigh", "Quadriceps"),
    ("calf", "Calf"), ("gastrocnemius", "Calf"), ("soleus", "Calf"),
    ("heel", "Heel"), ("plantar", "Heel"),
    ("ankle", "Ankle"),
    ("foot", "Foot"), ("toe", "Foot"), ("metatarsal", "Foot"), ("lisfranc", "Foot"),
    ("patell", "Knee"), ("acl", "Knee"), ("mcl", "Knee"), ("meniscus", "Knee"),
    ("knee", "Knee"),
    ("tibia", "Leg/Shin"), ("fibula", "Leg/Shin"), ("shin", "Leg/Shin"),
    ("lowerleg", "Leg/Shin"),
    ("hip", "Hip"), ("pelvi", "Hip"),
    ("lowback", "Back"), ("lowerback", "Back"), ("lumbar", "Back"),
    ("tailbone", "Back"), ("coccyx", "Back"), ("sacr", "Back"),
    ("back", "Back"), ("spine", "Back"),
    ("abdom", "Abdomen/Core"), ("oblique", "Abdomen/Core"), ("rib", "Abdomen/Core"),
    ("core", "Abdomen/Core"), ("hernia", "Abdomen/Core"),
    ("stomach", "Abdomen/Core"), ("lung", "Abdomen/Core"),
    ("shoulder", "Shoulder"), ("rotatorcuff", "Shoulder"), ("clavicle", "Shoulder"),
    ("elbow", "Arm/Elbow"), ("forearm", "Arm/Elbow"), ("bicep", "Arm/Elbow"),
    ("tricep", "Arm/Elbow"), ("humerus", "Arm/Elbow"), ("arm", "Arm/Elbow"),
    ("wrist", "Hand/Wrist"), ("hand", "Hand/Wrist"), ("finger", "Hand/Wrist"),
    ("thumb", "Hand/Wrist"),
    ("concussion", "Head/Face/Neck"), ("head", "Head/Face/Neck"),
    ("facial", "Head/Face/Neck"), ("face", "Head/Face/Neck"),
    ("nasal", "Head/Face/Neck"), ("nose", "Head/Face/Neck"),
    ("jaw", "Head/Face/Neck"), ("eye", "Head/Face/Neck"),
    ("neck", "Head/Face/Neck"), ("cervical", "Head/Face/Neck"),
    ("dental", "Head/Face/Neck"),
]

# Descriptions with no anatomical site. They stay unmapped on purpose: the
# taxonomy has 18 body parts and no illness category, so these records carry
# no label and drop out at the attribution step.
NON_ANATOMICAL = {"illness", "n/a", "na", "general", "noncovid", "non covid",
                  "notavailable", "not available", "flulike", "flu like", ""}


def consolidate(text) -> str | None:
    if not isinstance(text, str) or not text.strip():
        return None
    compact = re.sub(r"\s+", "", text.lower().replace("/", " ").replace("-", " "))
    for kw, part in BODY_PART_KEYWORDS:
        if kw.replace(" ", "") in compact:
            return part
    return None


def split_description(desc) -> tuple[str | None, str | None]:
    """'Left Knee; Soreness' -> ('Left Knee', 'Soreness')."""
    if not isinstance(desc, str) or not desc.strip():
        return (None, None)
    if ";" in desc:
        site, _, kind = desc.partition(";")
        return (site.strip() or None, kind.strip() or None)
    return (desc.strip(), None)


def load_game_logs() -> pd.DataFrame:
    parts = []
    for f in sorted(glob.glob(str(OUTPUT_ROOT / "season_*" / "game_log_*.csv"))):
        parts.append(pd.read_csv(f, dtype={"GAME_ID": str},
                                 usecols=["PLAYER_ID", "PLAYER_NAME", "TEAM_ID",
                                          "TEAM_ABBREVIATION", "GAME_ID",
                                          "GAME_DATE", "MIN", "SEASON"]))
    g = pd.concat(parts, ignore_index=True)
    g["GAME_DATE"] = pd.to_datetime(g["GAME_DATE"])
    g["GAME_ID"] = g["GAME_ID"].str.zfill(10)
    g["MIN"] = pd.to_numeric(g["MIN"], errors="coerce").fillna(0)
    return g


def build_live(live_glob: str, logs: pd.DataFrame) -> pd.DataFrame:
    files = sorted(glob.glob(live_glob))
    if not files:
        print(f"  no live files matching {live_glob}")
        return pd.DataFrame()
    live = pd.concat([pd.read_csv(f, dtype={"game_id": str}) for f in files],
                     ignore_index=True)
    live["game_id"] = live["game_id"].astype(str).str.zfill(10)
    live["game_date"] = pd.to_datetime(live["game_date"])
    live = live.dropna(subset=["person_id"]).drop_duplicates(["game_id", "person_id"])
    live["person_id"] = live["person_id"].astype(np.int64)

    # Team schedule from the box scores, so a missed game is a real team game.
    sched = (logs.drop_duplicates(["TEAM_ID", "GAME_ID"])
                 [["TEAM_ID", "TEAM_ABBREVIATION", "GAME_ID", "GAME_DATE", "SEASON"]])
    tri_to_id = dict(zip(sched["TEAM_ABBREVIATION"], sched["TEAM_ID"]))
    played = {pid: np.sort(g.loc[g["MIN"] > 0, "GAME_DATE"].values)
              for pid, g in logs.groupby("PLAYER_ID")}

    live["is_injury"] = live["notPlayingReason"].fillna("").isin(INJURY_REASONS)

    rows = []
    # The feed lists every rostered player for every game his team played, so
    # the per-player row sequence IS that player's team schedule. A run of
    # consecutive injury-coded rows is therefore a run of consecutive team
    # games missed, with no calendar heuristic needed.
    for pid, seq in live.sort_values(["person_id", "game_date"]).groupby(
            "person_id", sort=False):
        seq = seq.reset_index(drop=True)
        flag = seq["is_injury"].to_numpy()
        if not flag.any():
            continue
        # Runs stay unmerged. This file only supplies body-part labels, which
        # i7 matches to derived absences by date proximity; finer-grained
        # records match better, and i5 is what enforces the >=2-game rule.
        edges = np.diff(np.concatenate([[False], flag, [False]]).astype(int))
        starts = np.where(edges == 1)[0]
        ends = np.where(edges == -1)[0] - 1
        appearances = played.get(pid)
        for s, e in zip(starts, ends):
            first, last = seq.loc[s], seq.loc[e]
            d0, d1 = first["game_date"], last["game_date"]
            ret = pd.NaT
            if appearances is not None:
                after = appearances[appearances > np.datetime64(d1)]
                if len(after):
                    ret = pd.Timestamp(after[0])
            site, kind = split_description(first["notPlayingDescription"])
            tri = first.get("team")
            season_year = int(d0.year if d0.month >= 9 else d0.year - 1)
            rows.append({
                "name": first.get("player"),
                "player_id": int(pid),
                "team": tri,
                "team_id": tri_to_id.get(tri),
                "injured_date": d0,
                "return_date": ret,
                "days_missed": (ret - d0).days if pd.notna(ret) else np.nan,
                "games_missed": int(e - s + 1),
                "body_part": site,
                "injury_type": kind,
                "body_part_consolidated": consolidate(site),
                "severity_bin": np.nan,
                "season_year": season_year,
            })
    out = pd.DataFrame(rows)
    return out.sort_values(["player_id", "injured_date"]).reset_index(drop=True)


def build_prosports(path, logs: pd.DataFrame) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["injured_date"] = pd.to_datetime(df["injured_date"], errors="coerce")
    df["return_date"] = pd.to_datetime(df["return_date"], errors="coerce")
    df = df.dropna(subset=["injured_date"])
    tri_to_id = dict(zip(logs["TEAM_ABBREVIATION"], logs["TEAM_ID"]))
    out = pd.DataFrame({
        "name": df.get("player_name"),
        "player_id": pd.to_numeric(df.get("player_id"), errors="coerce").astype("Int64"),
        "team": df.get("team"),
        "team_id": df.get("team").map(tri_to_id),
        "injured_date": df["injured_date"],
        "return_date": df["return_date"],
        "days_missed": (df["return_date"] - df["injured_date"]).dt.days,
        "games_missed": np.nan,
        "body_part": df.get("body_part"),
        "injury_type": df.get("category"),
        "body_part_consolidated": df.get("body_part").apply(consolidate),
        "severity_bin": np.nan,
        "season_year": df["injured_date"].apply(
            lambda d: d.year if d.month >= 9 else d.year - 1),
    })
    return out.dropna(subset=["player_id"]).reset_index(drop=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--live-glob",
                   default=str(INJURY_DIR / "live_boxscore_injuries_*.csv"))
    p.add_argument("--prosports", default=str(INJURY_DIR / "injuries_prosports.csv"))
    args = p.parse_args()

    logs = load_game_logs()

    live = build_live(args.live_glob, logs)
    if not live.empty:
        out = INJURY_DIR / "injuries_live.csv"
        live.to_csv(out, index=False)
        print(f"live: {len(live):,} records -> {out}")

    if pd.io.common.file_exists(args.prosports):
        ps = build_prosports(args.prosports, logs)
        out = INJURY_DIR / "injuries_prosports_normalised.csv"
        ps.to_csv(out, index=False)
        print(f"prosports: {len(ps):,} records -> {out}")
    else:
        print(f"  {args.prosports} not found; run i2_prosports.py first")


if __name__ == "__main__":
    main()
