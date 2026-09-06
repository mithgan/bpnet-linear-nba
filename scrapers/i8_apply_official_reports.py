"""Resolve still-Unknown absences against the official injury report.

Two jobs. Where the report gives an anatomical Reason, the body part is
upgraded to the 'official' tier. Where the player is absent from the report
entirely, that is recorded as absence_cause='not_on_injury_report': the report
lists every player with a real designation, so no entry means the absence was
almost certainly non-medical.

Only applies to the seasons the report covers (2021-22 onward).
Modifies injury_data/injuries_derived.csv in place.
"""
from __future__ import annotations

import argparse
import glob
import re
from collections import Counter

import pandas as pd

from common import INJURY_DIR, OUTPUT_ROOT
from i4_normalise_sources import BODY_PART_KEYWORDS

REPORTS = INJURY_DIR / "official_injury_reports_2021_2025.csv"
OFFICIAL_SEASONS = [2021, 2022, 2023, 2024]
SUFFIXES = {"jr", "sr", "ii", "iii", "iv", "v"}


def normalize_name(name) -> str:
    if not isinstance(name, str):
        return ""
    n = name.lower().replace(".", " ").replace(",", " ").replace("'", "").replace("-", " ")
    # Sorted tokens so "Last, First" and "First Last" collapse to one key.
    return " ".join(sorted(t for t in n.split() if t and t not in SUFFIXES))


def build_name_to_id() -> dict[str, int]:
    parts = [pd.read_csv(f, usecols=["PLAYER_ID", "PLAYER_NAME"])
             for f in sorted(glob.glob(str(OUTPUT_ROOT / "season_*" / "game_log_*.csv")))]
    allp = pd.concat(parts, ignore_index=True).drop_duplicates("PLAYER_ID")
    mapping: dict[str, int] = {}
    collisions: set[str] = set()
    for _, r in allp.iterrows():
        nm = normalize_name(r["PLAYER_NAME"])
        if nm in mapping and mapping[nm] != int(r["PLAYER_ID"]):
            collisions.add(nm)
        mapping[nm] = int(r["PLAYER_ID"])
    for c in collisions:
        mapping.pop(c, None)
    return mapping


def match_body_part(compact: str, low: str) -> str | None:
    # The reason slot sits after "Injury/Illness -" and before the ";".
    m = re.search(r"injury\s*illness\s*[-:]?\s*(.*?)(?:;|$)", low)
    space = re.sub(r"\s+", "", m.group(1) if m else low)
    for kw, part in BODY_PART_KEYWORDS:
        if kw.replace(" ", "") in space:
            return part
    for kw, part in BODY_PART_KEYWORDS:
        if kw.replace(" ", "") in compact:
            return part
    return None


def classify_reason(reason) -> tuple[str, str | None]:
    if not isinstance(reason, str) or not reason.strip():
        return ("other", None)
    low = reason.strip().lower().replace("/", " ").replace("-", " ")
    compact = re.sub(r"\s+", "", reason.strip().lower())

    if "gleague" in compact or "two way" in low or "assignment" in low:
        return ("g_league", None)
    if "notwithteam" in compact or "personal" in low or "bereavement" in low \
            or "family" in low or "suspension" in low or "suspended" in low:
        return ("not_with_team", None)
    if "health and safety" in low or "covid" in low or "h&s" in low:
        return ("illness", None)
    if ("coach" in low or "dnd" in low) and "injury" not in compact[:7]:
        return ("coach", None)

    bp = match_body_part(compact, low)
    load_mgmt = ("injurymanagement" in compact or low.strip() == "rest"
                 or low.strip().endswith(" rest")
                 or "return to competition" in low or "recond" in low)
    if bp:
        return ("rest_load_mgmt" if load_mgmt else "medical", bp)
    if load_mgmt:
        return ("rest_load_mgmt", None)
    if "illness" in low or "medical" in low or "n a" in low or "concussion" in low:
        return ("illness", None)
    return ("other", None)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--path", default=str(INJURY_DIR / "injuries_derived.csv"))
    args = p.parse_args()

    if not REPORTS.exists():
        raise SystemExit(f"{REPORTS} not found; run i3_official_reports.py first")

    reports = pd.read_csv(REPORTS)
    reports["report_date"] = pd.to_datetime(reports["report_date"])
    reports["pid"] = reports["player"].apply(normalize_name).map(build_name_to_id())
    cls = reports["reason"].apply(classify_reason)
    reports["cause"] = [c[0] for c in cls]
    reports["bp"] = [c[1] for c in cls]
    print(f"{len(reports):,} report rows, "
          f"{reports['pid'].notna().mean()*100:.1f}% matched to a player_id")

    idx: dict = {}
    valid = reports.dropna(subset=["pid"]).copy()
    valid["pid"] = valid["pid"].astype(int)
    for r in valid.itertuples(index=False):
        idx.setdefault((r.pid, r.report_date.normalize()), []).append((r.cause, r.bp))

    der = pd.read_csv(args.path)
    der["absence_start"] = pd.to_datetime(der["absence_start"])
    der["absence_end"] = pd.to_datetime(der["absence_end"])
    der["player_id"] = der["player_id"].astype(int)
    if "absence_cause" not in der.columns:
        der["absence_cause"] = ""

    target = der[(der["body_part"] == "Unknown")
                 & der["season_year"].isin(OFFICIAL_SEASONS)]
    print(f"unknown absences in the official era: {len(target):,}")

    medical = nonmedical = absent = 0
    causes: Counter = Counter()
    for i in target.index:
        row = der.loc[i]
        # +/- 2 days catches games covered by an adjacent day's snapshot.
        days = pd.date_range(row["absence_start"] - pd.Timedelta(days=2),
                             row["absence_end"] + pd.Timedelta(days=2), freq="D")
        hits = [h for d in days for h in idx.get((int(row["player_id"]), d.normalize()), [])]
        if not hits:
            der.at[i, "absence_cause"] = "not_on_injury_report"
            absent += 1
            continue

        med = [(c, bp) for c, bp in hits if c == "medical" and bp]
        load = [(c, bp) for c, bp in hits if c == "rest_load_mgmt" and bp]
        if med:
            cause, bp = med[0]
        elif load:
            cause, bp = load[0]
        else:
            cause, bp = Counter(c for c, _ in hits).most_common(1)[0][0], None

        causes[cause] += 1
        der.at[i, "absence_cause"] = cause
        if bp:
            der.at[i, "body_part"] = bp
            der.at[i, "body_part_confidence"] = "official"
            der.at[i, "body_part_source"] = "nba_official_report"
            medical += 1
        else:
            nonmedical += 1

    der.to_csv(args.path, index=False)
    print(f"  resolved with a body part: {medical:,}")
    print(f"  resolved as non-medical:   {nonmedical:,}")
    print(f"  not on the report at all:  {absent:,}")
    print("  causes:", dict(causes))
    known = (der["body_part"] != "Unknown").sum()
    print(f"known body part: {known:,} / {len(der):,} ({known/len(der)*100:.1f}%)")


if __name__ == "__main__":
    main()
