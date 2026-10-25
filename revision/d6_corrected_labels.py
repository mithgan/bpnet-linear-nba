"""D6: rebuild the body-part labels that the copy-forward defect touched, into a NEW file, and check
both versions against the league's official injury reports.

THE DEFECT (Correction 2; revision/matcher_provenance.py).  derive_injuries.enrich_with_prosports
(:248-311) gives every derived absence the body part of the candidate record with the largest day
overlap.  A record whose return date is missing, or more than 365 days after its start (clamped to
missing at :279-280), is treated as lasting until 365 days after the absence ends (:298), so an old
open-ended record overlaps every later absence of the same player and can win them all.  The
replay found that 45% of the retained validation-season matcher labels were won by a record that
began before the player's previous absence ended.

THE FIX, one rule, applied only to rows whose body part came straight from that matcher
(body_part_source == 'original_enrichment') and whose v1 label the replay reproduces:
  a record is admissible only if it began within this absence -- on or after the day after the
  player's previous absence ended, no earlier than 7 days before this absence's first missed game,
  and no later than its last -- AND it has a usable return date.  Among admissible records the
  largest overlap wins, as before.  If none is admissible the absence becomes unattributed
  ('Unknown', confidence 'unknown'), exactly as an absence with no matching record is in v1.
Rows the replay does not reproduce keep their v1 label, because the defect cannot be attributed
to them; rows from any other source are untouched.

WRITES revision/d6/injuries_derived_d6.csv (v1's columns plus d6_status) and revision/d6/d6.json.
Reads v1 with dtype=str and writes every untouched cell back byte for byte.  Never writes inside
injury_data/: v1 stays frozen for the revision and v2 stays canonical.

THE CHECK AGAINST THE OFFICIAL REPORTS (injury_data/official_only/report_reasons.csv: 154,714 report
rows, 2018-12-17 onward, players matched by person_id, reasons parsed to the same 18 regions).  For
an attributed absence, the reported region is the most common reason_region over report rows for
that player with status Out, a medical reason and a region, on game dates inside the absence (ties
go to the earliest report).  An absence with no such row is not covered and is not scored.

EXPECTED VALUES, written 2026-10-22 before the first run
  D1 control.  Replaying v1's own rule reproduces v1's body part and overlap for at least 90% of
     the retained validation-season matcher rows (matcher_provenance.py measured 92.06%).
  D2 partition.  Every v1 row ends in exactly one of: not a matcher row / not reproduced (kept) /
     unchanged / changed body part / became unattributed.
  D3 size.  Among retained validation-season matcher rows, changed + became unattributed is
     between 30% and 50% (the replay's stale share was 45%).
  D4 report control.  v1 rows whose body part came from the official report (nba_official_report)
     agree with the reported region at least 95% of the time where covered.
  D5 the defect.  Among covered matcher rows whose v1 winner began before the previous absence
     ended, v1's label agrees with the report less than 60% of the time.
  D6 the fix.  Among covered rows whose body part CHANGED, the corrected label agrees with the
     report at least 20 points more often than v1's label did.
  NOT PREDICTED, reported either way: report coverage by season; agreement of the whole corrected
  file against the whole v1 file; how many retained injuries the fix removes.

Run (Windows or WSL):  python -I revision/d6_corrected_labels.py
                       python -I revision/d6_corrected_labels.py --keep-unadmissible
The second form (added 10-22, after the first refit) is the other bound: rows with no admissible record
KEEP their v1 label instead of becoming unattributed, so only the 704 re-attributions are applied.  The
strict form removes labels that were right about half the time, mostly genuine same-site recurrences,
which biases the history signal down; this form keeps labels that are wrong about half the time, which
biases it up.  Writes injuries_derived_d6keep.csv and d6keep.json; D3 does not apply to it.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding='utf-8')
ROOT = Path(__file__).resolve().parent.parent
INJ = ROOT / 'injury_data'
OUT = ROOT / 'revision' / 'd6'
OUT.mkdir(exist_ok=True)
KEEP_UNADMISSIBLE = '--keep-unadmissible' in sys.argv
TAGNAME = 'd6keep' if KEEP_UNADMISSIBLE else 'd6'
FILES = ['injuries_2015_2016.csv', 'injuries_2017_2019.csv', 'injuries_main.csv']
KEPT = {'official', 'high', 'medium'}
VAL = {'2020-21', '2021-22', '2022-23', '2023-24'}
WINDOW = {'2017-18', '2018-19', '2019-20', '2020-21', '2021-22', '2022-23', '2023-24'}


def load_records():
    """As matcher_provenance.load_records / derive_injuries :268-280."""
    parts = []
    for f in FILES:
        df = pd.read_csv(INJ / f)
        df['_file'] = f.replace('.csv', '')
        parts.append(df)
    ps = pd.concat(parts, ignore_index=True)
    ps['injured_date'] = pd.to_datetime(ps['injured_date'], errors='coerce')
    ps['return_date'] = pd.to_datetime(ps['return_date'], errors='coerce')
    ps['player_id'] = pd.to_numeric(ps['player_id'], errors='coerce')
    ps = ps.dropna(subset=['player_id', 'injured_date'])
    ps['player_id'] = ps['player_id'].astype(np.int64)
    bad = (ps['return_date'] - ps['injured_date']).dt.days > 365
    ps.loc[bad, 'return_date'] = pd.NaT
    return {pid: g for pid, g in ps.groupby('player_id')}


def record_bp(r):
    bp = r.get('body_part_consolidated')
    return bp if isinstance(bp, str) else r.get('body_part')


v1_raw = pd.read_csv(INJ / 'injuries_derived.csv', dtype=str, keep_default_na=False)
v1 = v1_raw.copy()
v1['_row'] = np.arange(len(v1))
v1['a0'] = pd.to_datetime(v1['absence_start'])
v1['a1'] = pd.to_datetime(v1['absence_end'])
v1['pid'] = v1['player_id'].astype(np.int64)
order = v1.sort_values(['pid', 'a0'], kind='mergesort')
v1['prev_end'] = order.groupby('pid')['a1'].shift(1).reindex(v1.index)
by_player = load_records()

status = pd.Series('not a matcher row', index=v1.index)
new_bp, new_ov = v1['body_part'].copy(), v1['match_overlap_days'].copy()
stale_won = pd.Series(False, index=v1.index)
for i, row in v1[v1['body_part_source'] == 'original_enrichment'].iterrows():
    cands = by_player.get(row['pid'])
    a0, a1, prev_end = row['a0'], row['a1'], row['prev_end']
    lo = a0 - pd.Timedelta(days=7)
    if pd.notna(prev_end):
        lo = max(lo, prev_end + pd.Timedelta(days=1))
    best, best_ov, fbest, fbest_ov = None, -1, None, -1
    if cands is not None:
        for _, r in cands.iterrows():
            r0 = r['injured_date']
            r1 = r['return_date'] if pd.notna(r['return_date']) else a1 + pd.Timedelta(days=365)
            ov = (min(a1, r1) - max(a0, r0)).days
            if ov < 0:
                continue
            if ov > best_ov:                       # v1's rule (strict >, file order)
                best_ov, best = ov, r
            if lo <= r0 <= a1 and pd.notna(r['return_date']) and ov > fbest_ov:
                fbest_ov, fbest = ov, r            # the corrected rule
    ok = (best is not None and str(record_bp(best)) == row['body_part'] and row['match_overlap_days'] != ''
          and float(row['match_overlap_days']) == float(best_ov))
    if not ok:
        status[i] = 'not reproduced (kept)'
        continue
    stale_won[i] = bool(pd.notna(prev_end) and best['injured_date'] <= prev_end)
    if fbest is None and KEEP_UNADMISSIBLE:
        status[i] = 'no admissible record (kept v1)'
    elif fbest is None:
        status[i] = 'became unattributed'
        new_bp[i], new_ov[i] = 'Unknown', ''
    elif str(record_bp(fbest)) == row['body_part']:
        status[i] = 'unchanged'
        new_ov[i] = str(int(fbest_ov)) if fbest_ov != best_ov else row['match_overlap_days']
    else:
        status[i] = 'changed body part'
        new_bp[i], new_ov[i] = str(record_bp(fbest)), str(int(fbest_ov))

STATES = ['not a matcher row', 'not reproduced (kept)', 'unchanged', 'changed body part', 'became unattributed',
          'no admissible record (kept v1)']
assert status.isin(STATES).all() and len(status) == len(v1)          # D2

out = v1_raw.copy()
out['body_part'] = new_bp.values
out['match_overlap_days'] = new_ov.values
gone = (status == 'became unattributed').values
chg = (status == 'changed body part').values
out.loc[gone, 'body_part_confidence'] = 'unknown'
out.loc[gone, 'body_part_source'] = 'd6_no_admissible_record'
out.loc[chg, 'body_part_source'] = 'd6_admissible_match'
out['d6_status'] = status.values
untouched = ~(gone | chg)
for c in v1_raw.columns:
    if c == 'match_overlap_days':
        continue
    assert (out.loc[untouched, c] == v1_raw.loc[untouched, c]).all(), 'untouched rows changed in ' + c
out.to_csv(OUT / ('injuries_derived_%s.csv' % TAGNAME), index=False)

# ------------------------------------------------------------------ counts
kept = v1['body_part_confidence'].isin(KEPT)
matcher = v1['body_part_source'] == 'original_enrichment'
val_m = matcher & kept & v1['season'].isin(VAL)
rep_val = val_m & (status != 'not reproduced (kept)')
R = {'meta': {'script': 'revision/d6_corrected_labels.py', 'v1_rows': int(len(v1)),
              'rule': 'admissible = onset in [max(start-7, previous absence end + 1), end] and a usable return date'}}
R['states_all_rows'] = status.value_counts().reindex(STATES).fillna(0).astype(int).to_dict()
R['states_retained_validation_matcher_rows'] = status[val_m].value_counts().reindex(STATES).fillna(0).astype(int).to_dict()
R['D1_control_reproduced_share'] = float((status[val_m] != 'not reproduced (kept)').mean())
R['D3_affected_share'] = float(status[rep_val].isin(['changed body part', 'became unattributed']).sum() / val_m.sum())


def retained(df_bp, df_conf, seasons):
    m = (df_bp != 'Unknown') & (df_bp != '') & df_conf.isin(KEPT) & v1['season'].isin(seasons)
    return int(m.sum())


R['retained_attributed_injuries'] = {
    'window_2017_24_v1': retained(v1['body_part'], v1['body_part_confidence'], WINDOW),
    'window_2017_24_d6': retained(out['body_part'], out['body_part_confidence'], WINDOW),
    'all_seasons_v1': retained(v1['body_part'], v1['body_part_confidence'], set(v1['season'])),
    'all_seasons_d6': retained(out['body_part'], out['body_part_confidence'], set(v1['season']))}

# ------------------------------------------------------------------ check against the official reports
rr = pd.read_csv(INJ / 'official_only' / 'report_reasons.csv', dtype=str,
                 usecols=['game_date', 'report_date', 'status', 'person_id', 'reason_region', 'is_medical'])
rr = rr[(rr['status'] == 'Out') & (rr['is_medical'] == 'True') & rr['reason_region'].notna() & rr['person_id'].notna()]
rr = rr.assign(gd=pd.to_datetime(rr['game_date'], format='%m/%d/%Y', errors='coerce'),
               pid=pd.to_numeric(rr['person_id'], errors='coerce')).dropna(subset=['gd', 'pid'])
rr['pid'] = rr['pid'].astype(np.int64)
rr = rr.sort_values(['pid', 'gd', 'report_date'], kind='mergesort')
rep_by = {pid: g for pid, g in rr.groupby('pid')}
FIRST = rr['gd'].min()


def reported_region(pid, a0, a1):
    g = rep_by.get(pid)
    if g is None:
        return None
    w = g[(g['gd'] >= a0) & (g['gd'] <= a1)]
    if not len(w):
        return None
    counts = w['reason_region'].value_counts()
    top = counts[counts == counts.max()].index
    return w[w['reason_region'].isin(top)]['reason_region'].iloc[0]


attributed_any = ((v1['body_part'] != 'Unknown') | (out['body_part'] != 'Unknown')) & kept & (v1['a0'] >= FIRST)
rep = pd.Series(None, index=v1.index, dtype=object)
for i, row in v1[attributed_any].iterrows():
    rep[i] = reported_region(row['pid'], row['a0'], row['a1'])
cov = rep.notna()


def agree(mask, labels):
    m = mask & cov & (labels != 'Unknown')
    return {'n_scored': int(m.sum()), 'agree': float((labels[m] == rep[m]).mean()) if m.any() else None}


src = v1['body_part_source']
groups = {
    'official report rows (D4 control)': src.eq('nba_official_report'),
    'matcher rows, stale winner (D5)': matcher & stale_won,
    'matcher rows, winner not stale': matcher & ~stale_won & status.isin(['unchanged', 'changed body part', 'became unattributed',
                                                                          'no admissible record (kept v1)']),
    'matcher rows not reproduced (kept)': status.eq('not reproduced (kept)'),
    'second-stage tolerance matches': src.str.contains('injuries_', regex=False),
}
V = {'first_report_game_date': str(FIRST.date()),
     'coverage_of_attributed_rows_from_first_report': float(cov[attributed_any].mean()),
     'coverage_by_season': {s: float(cov[attributed_any & v1['season'].eq(s)].mean())
                            for s in sorted(v1.loc[attributed_any, 'season'].unique())},
     'v1_label_by_source': {k: agree(m & attributed_any, v1['body_part']) for k, m in groups.items()},
     'changed rows: v1 label': agree(attributed_any & pd.Series(chg, index=v1.index), v1['body_part']),
     'changed rows: corrected label': agree(attributed_any & pd.Series(chg, index=v1.index), out['body_part']),
     'became-unattributed rows: v1 label (what was removed)': agree(attributed_any & pd.Series(gone, index=v1.index), v1['body_part']),
     'whole file, retained, attributed: v1': agree(attributed_any & (v1['body_part'] != 'Unknown'), v1['body_part']),
     'whole file, retained, attributed: corrected': agree(attributed_any & (out['body_part'] != 'Unknown'), out['body_part'])}
for s in ('2018-19', '2019-20', '2020-21', '2021-22', '2022-23', '2023-24', '2024-25'):
    m = attributed_any & v1['season'].eq(s)
    V.setdefault('by_season', {})[s] = {'v1': agree(m, v1['body_part']), 'corrected': agree(m, out['body_part'])}
R['report_check'] = V

E = {}
E['D1'] = (R['D1_control_reproduced_share'] >= 0.90, 'reproduced share >= 0.90', round(R['D1_control_reproduced_share'], 4))
E['D2'] = (True, 'states partition every row', R['states_all_rows'])
E['D3'] = (0.30 <= R['D3_affected_share'] <= 0.50, 'affected share in [0.30, 0.50]', round(R['D3_affected_share'], 4))
d4 = V['v1_label_by_source']['official report rows (D4 control)']
E['D4'] = (d4['agree'] is not None and d4['agree'] >= 0.95, 'official-report rows agree >= 0.95', d4)
d5 = V['v1_label_by_source']['matcher rows, stale winner (D5)']
E['D5'] = (d5['agree'] is not None and d5['agree'] < 0.60, 'stale-won v1 labels agree < 0.60', d5)
a, b = V['changed rows: v1 label'], V['changed rows: corrected label']
E['D6'] = (a['agree'] is not None and b['agree'] is not None and b['agree'] - a['agree'] >= 0.20,
           'corrected beats v1 on changed rows by >= 0.20', {'v1': a, 'corrected': b})
R['expectations'] = {k: {'as_expected': bool(v[0]), 'expected': v[1], 'measured': v[2]} for k, v in E.items()}
(OUT / ('%s.json' % TAGNAME)).write_text(json.dumps(R, indent=1, default=str), encoding='utf-8')
print(json.dumps(R, indent=1, default=str))
