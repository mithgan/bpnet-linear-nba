"""Labels AND history inputs rebuilt from the D6-corrected injury file, for the v70 harness.

revision/d6_corrected_labels.py writes revision/d6/injuries_derived_d6.csv: v1 with the copy-forward
body parts re-attributed or removed.  A model run "on corrected labels" must change everything the
harness derives from the injury table, not only the target: the labels (y_next, y_season) and the two
history inputs (prior injuries at the site, days since the last one began), because a copied-forward
body part is also a false prior injury at that site.

CONTROLS, asserted by apply() before anything is rebound:
  C1  the harness's own filter, applied here to v1, gives the harness's injury table (same rows, same
      dates, same sites), so the corrected file is read exactly as v1 would be
  C2  the label loops (episode_label.harness_labels) and the history loops below, run on v1,
      reproduce the harness's y_next, y_season, inj_count_raw and days_since_raw bit for bit
  C3  the corrected file differs from v1 only in rows d6_corrected_labels.py marked as changed or
      unattributed

Use, after exec'ing the harness into G (and before reading any of its arrays):
    import d6_labels
    D = d6_labels.apply(G)    # rebinds G['inj'], labels and history; D['episode'] = (y_next, y_season)
"""
import os

import numpy as np
import pandas as pd

import episode_label

HERE = os.path.dirname(os.path.abspath(__file__))
D6_CSV = os.path.join(HERE, 'd6', 'injuries_derived_d6.csv')
D6KEEP_CSV = os.path.join(HERE, 'd6', 'injuries_derived_d6keep.csv')   # the other bound (10-22)
PATHS = {'d6': D6_CSV, 'd6keep': D6KEEP_CSV}


def harness_inj(path, G):
    """v70_run.py:106-111 applied to a file."""
    inj = pd.read_csv(path)
    inj = inj[(inj['body_part'].notna()) & (inj['body_part'] != 'Unknown')].copy()
    inj = inj[inj['body_part_confidence'].isin(G['CONFIDENCE_KEEP'])].copy()
    inj = inj.rename(columns={'absence_start': 'injured_date'})
    inj['injured_date'] = pd.to_datetime(inj['injured_date'])
    inj['body_part_id'] = inj['body_part'].map(G['BODY_PART_TO_ID']).astype(int)
    return inj


def history(G, inj):
    """v70_run.py:154-163: prior injuries at each site strictly before the game, and days since the
    most recent one began (9999 when there is none), vectorised per player."""
    games, N = G['games'], G['N_LABELS']
    cnt = np.zeros((len(games), N), dtype=np.float32)
    days = np.full((len(games), N), 9999.0, dtype=np.float32)
    gd_all = games['GAME_DATE'].values.astype('datetime64[ns]')
    rows_of = games.groupby('PLAYER_ID', sort=False).indices
    for pid, g in inj.groupby('player_id'):
        rows = rows_of.get(pid)
        if rows is None:
            continue
        rows = np.sort(rows)
        gd = gd_all[rows]
        events = sorted(zip(g['injured_date'].values.astype('datetime64[ns]'), g['body_part_id'].values.astype(int)))
        for d, bp in events:                      # ascending, so the last write is the most recent injury
            before = d < gd
            cnt[rows[before], bp] += 1
            days[rows[before], bp] = ((gd[before] - d) // np.timedelta64(1, 'D')).astype(np.float32)
    return cnt, days


def labels(G, inj):
    args = (G['season_end_date'], G['N_LABELS'], G['Y_NEXT_DAYS'])
    raw = episode_label.harness_labels(G['games'], inj, *args)
    starts = episode_label.episode_starts(inj)
    ep = episode_label.harness_labels(G['games'], inj[starts.values], *args)
    return raw, ep, int(starts.sum())


def apply(G, path=D6_CSV):
    v1_path = os.path.join(os.environ.get('BPNET_DATA_DIR', os.path.expanduser('~/nba_data')), 'injuries_derived.csv')
    ref = harness_inj(v1_path, G)
    h = G['inj']
    assert len(ref) == len(h) and (ref['player_id'].values == h['player_id'].values).all() \
        and (ref['injured_date'].values == h['injured_date'].values).all() \
        and (ref['body_part_id'].values == h['body_part_id'].values).all(), 'C1 failed'
    (rn, rs), _, _ = labels(G, h)
    cnt0, days0 = history(G, h)
    assert np.array_equal(rn, G['y_next']) and np.array_equal(rs, G['y_season']), 'C2 failed (labels)'
    assert np.array_equal(cnt0, G['inj_count_raw']) and np.array_equal(days0, G['days_since_raw']), 'C2 failed (history)'

    full = pd.read_csv(path, dtype=str, keep_default_na=False)
    v1 = pd.read_csv(v1_path, dtype=str, keep_default_na=False)
    touched = full['d6_status'].isin(['changed body part', 'became unattributed'])
    same = (full.drop(columns=['d6_status', 'match_overlap_days', 'body_part_source']).values
            == v1.drop(columns=['match_overlap_days', 'body_part_source']).values).all(axis=1)
    assert (same | touched.values).all(), 'C3 failed: rows differ that d6 did not mark'

    inj = harness_inj(path, G)
    (yn, ys), (en, es), n_starts = labels(G, inj)
    cnt, days = history(G, inj)
    counts = {'coded_rows_v1': int(len(h)), 'coded_rows_d6': int(len(inj)),
              'raw_y_next_v1': int(G['y_next'].sum()), 'raw_y_next_d6': int(yn.sum()),
              'raw_y_season_v1': int(G['y_season'].sum()), 'raw_y_season_d6': int(ys.sum()),
              'episode_starting_rows_d6': n_starts, 'episode_y_next_d6': int(en.sum()),
              'episode_y_season_d6': int(es.sum()),
              'cells_with_prior_injury_v1': int((G['inj_count_raw'] > 0).sum()),
              'cells_with_prior_injury_d6': int((cnt > 0).sum()),
              'touched_rows': int(touched.sum())}
    G['inj'] = inj
    G['y_next'], G['y_season'] = yn, ys
    G['inj_count_raw'], G['days_since_raw'] = cnt, days
    G['inj_count_log'] = np.log1p(cnt).astype(np.float32)
    G['days_log'] = np.log1p(np.minimum(days, G['DAYS_SINCE_CAP'])).astype(np.float32)
    print('D6 LABELS  coded rows %s -> %s; y_next %s -> %s; y_pre %s -> %s; episode y_next %s, y_pre %s  (C1-C3 passed)'
          % tuple(format(x, ',') for x in (counts['coded_rows_v1'], counts['coded_rows_d6'], counts['raw_y_next_v1'],
                                           counts['raw_y_next_d6'], counts['raw_y_season_v1'], counts['raw_y_season_d6'],
                                           counts['episode_y_next_d6'], counts['episode_y_season_d6'])), flush=True)
    return {'episode': (en, es), 'counts': counts}
