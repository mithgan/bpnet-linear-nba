"""Re-derive every §2.2 count from the committed data. Run from the repo root."""
import os
import sys

import pandas as pd

BODY_PARTS = {"Abdomen/Core", "Achilles", "Ankle", "Arm/Elbow", "Back", "Calf",
              "Foot", "Groin/Adductor", "Hamstring", "Hand/Wrist",
              "Head/Face/Neck", "Heel", "Hip", "Knee", "Leg/Shin",
              "Quadriceps", "Shoulder", "Other"}
KEEP = {"official", "high", "medium"}
BACKFILL = "data/provenance/official_injury_reports_backfill_2018_2021.csv.gz"

inj = pd.read_csv(sys.argv[1] if len(sys.argv) > 1
                  else "data/injuries_derived.csv.gz")
inj["onset"] = pd.to_datetime(inj["absence_start"])
att = inj[inj.body_part.isin(BODY_PARTS)]
kept = att[att.body_part_confidence.isin(KEEP)]

failed = []


def check(label, got, want):
    ok = got == want
    if not ok:
        failed.append(label.strip())
    print("  %-52s %7s  expected %-7s %s"
          % (label, f"{got:,}" if isinstance(got, int) else got,
             f"{want:,}" if isinstance(want, int) else want, "OK" if ok else "MISMATCH"))


print("Paper §2.2 counts (whole file, 2015-16 through 2024-25)")
check("filtered label set", len(kept), 7032)
check("broader label set (any attributed)", len(att), 8010)
check("lower-confidence attributions",
      int((att.body_part_confidence == "lower").sum()), 978)
check("unattributed absences", len(inj) - len(att), 7779)
check("total absence records", len(inj), 15789)

print("\nThe official injury report's contribution")
check("label events at the 'official' tier",
      int((kept.body_part_confidence == "official").sum()), 191)
check("  ...all sourced nba_official_report",
      int((kept[kept.body_part_confidence == "official"].body_part_source
           == "nba_official_report").sum()), 191)

unatt = inj[~inj.body_part.isin(BODY_PARTS)]
causes = unatt.absence_cause.dropna()
check("unattributed absences given a cause by it", len(causes), 3411)
print("     breakdown:", causes.value_counts().to_dict())

print("\nThe unused portion of the report archive")
win = unatt[(unatt.onset >= "2018-12-17") & (unatt.onset <= "2021-05-16")]
check("unattributed absences inside it", len(win), 1873)
check("  ...of which already carry a cause", int(win.absence_cause.notna().sum()), 0)

# The archive itself now ships, so "since December 2018" is checkable from the repo.
if os.path.exists(BACKFILL):
    bf = pd.read_csv(BACKFILL)
    dcol = next(c for c in bf.columns if "date" in c.lower())
    d = pd.to_datetime(bf[dcol], errors="coerce").dropna()
    check("archive first report date", str(d.min().date()), "2018-12-17")
    check("archive rows", len(bf), 37877)
    print("     spans %s to %s" % (d.min().date(), d.max().date()))
else:
    print("  [SKIP] %s not present" % BACKFILL)

print("\n2017-24 window equivalents (the figures the paper must NOT use)")
w = lambda d: d[d.onset.between("2017-07-01", "2024-07-01")]
check("filtered label set, windowed", len(w(kept)), 5123)
check("broader label set, windowed", len(w(att)), 5816)
check("official tier, windowed",
      int((w(kept).body_part_confidence == "official").sum()), 106)

print("\nProSports contributes nothing after 2020-21")
# Match the source FILENAMES. Do not substring-match "prosports": the value
# no_prosports_record is a negative marker meaning no ProSports record was
# found, and injuries_main*.csv is the live feed despite load_prosports()
# naming in the old code. Either mistake inflates this count by ~900.
late = inj[inj.season_year >= 2021]
ps = late.body_part_source.fillna("").str.contains("2015_2016|2017_2019").sum()
check("ProSports-sourced rows, 2021-22 onward", int(ps), 7)

print("\nNot checkable from the repo (needs files not committed):")
print("  40.1% / 6.8% consistency -> needs the raw box scores")

print()
if failed:
    print("%d check(s) MISMATCHED: %s" % (len(failed), "; ".join(failed)))
    sys.exit(1)
print("all checks passed")
