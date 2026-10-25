"""Episode-aware labels for the v70 harness: the non-persistence label Referee 1 asks for (R1-M7).

ONE DEFINITION, shared with the risk-ratio scripts (revision/phantom_sensitivity.py:145-155 and
freeze/specificity.json; CMSAC_2026_PLAN_D_LABEL.md:92).  Coded absences are merged into episodes
at a 30-day gap within (player, site): sorted by start, a coded row STARTS an episode when it is
the first at that (player, site) or begins more than 30 days after the end of the previous coded
row there (end = absence_end, or the start when that is missing).  Every later row in the run is
a continuation (an "early recurrence", Fuller et al. 2006), not a new event.

THE LABELS.  The harness's own y_next and y_season rules (v70_run.py:123-151), unchanged, applied
to the episode-starting rows only.  The horizon stays 7 days; "30-day" is the merge gap.  Only
positives move: a cell whose next coded absence at that site is a continuation becomes negative.

WHAT DOES NOT CHANGE.  The history features (inj_count_log, days_log) stay counts of and days since
prior coded ABSENCES, as computed by the harness, so a run on this label differs from the paper's
run in the target only.  Class weights follow automatically: the harness computes pos_weight from
y_next / y_season inside each fit.  pred_store's fingerprint hashes y_next and y_season, so a
prediction stored for the raw label can never stand in for an episode fit.

CONTROLS, asserted by apply() before anything is rebound:
  E1  the loops below, run on the FULL coded list, reproduce the harness's y_next and y_season bit
      for bit (so the episode arrays come from the harness's rule, not a re-implementation of it)
  E2  y_next on episode starts has 9,573 positive cells, the count the risk-ratio scripts reach by
      different code (phantom_sensitivity.cells(), its F1 control)
  E3  only positives are removed: episode <= raw, elementwise, on both labels
UNVERIFIED: whether freeze_v2c.py (the source of the 0.6716 figure, in WSL) also moved y_pre to
episodes or left it raw.  The first episode run of BPNet-Linear should land near its per-split
y_next 0.6859 / 0.6692 / 0.6656 / 0.6660; if it does not, check that script before quoting either.

Use, after exec'ing the harness into G:
    import episode_label
    EP = episode_label.apply(G)        # asserts E1-E3, rebinds G['y_next'] and G['y_season']
"""
import numpy as np
import pandas as pd

GAP_DAYS = 30
EXPECTED = {
    'raw_y_next': 12835, 'raw_y_season': 5123,
    'episode_y_next': 9573,        # E2: the risk-ratio scripts' F1 count
    # From the first validation run (episode_label_check.py, 2026-10-17, E1-E3 passed); asserted
    # on every later run so a drift in the inputs stops the run instead of changing the label.
    'episode_y_season': 3564, 'episode_last_game': 3490, 'episode_earlier': 6083,
}


def episode_starts(inj):
    """Boolean Series over inj.index: True where the row starts an episode.

    inj is the harness's filtered frame: coded rows only, absence_start renamed injured_date,
    with player_id, body_part_id and absence_end."""
    end = pd.to_datetime(inj['absence_end'])
    start = pd.to_datetime(inj['injured_date'])
    end = end.where(end.notna(), start)
    out = pd.Series(False, index=inj.index)
    frame = pd.DataFrame({'p': inj['player_id'].values, 'bp': inj['body_part_id'].values,
                          's': start.values, 'e': end.values}, index=inj.index)
    # Same order as phantom_sensitivity.episodes(): sort by start, then group by (player, site).
    for _, g in frame.sort_values('s').groupby(['p', 'bp']):
        pe = None
        for idx, s, e in zip(g.index, g['s'], g['e']):
            if pe is None or (s - pe).days > GAP_DAYS:
                out.at[idx] = True
            pe = e
    return out


def harness_labels(games, inj, season_end_date, n_labels, y_next_days):
    """The harness's y_next and y_season (v70_run.py:123-151) for the injuries in inj.

    Vectorised per player; E1 checks it against the harness's own arrays bit for bit."""
    y_next = np.zeros((len(games), n_labels), dtype=np.uint8)
    y_season = np.zeros((len(games), n_labels), dtype=np.uint8)
    gd_all = games['GAME_DATE'].values.astype('datetime64[ns]')
    sy_all = games['SEASON_YEAR'].values
    rows_of = games.groupby('PLAYER_ID', sort=False).indices
    window = np.timedelta64(int(y_next_days), 'D')
    seasons = [(sy, np.datetime64(pd.Timestamp('%d-09-01' % sy), 'ns'), np.datetime64(end, 'ns'))
               for sy, end in season_end_date.items()]
    for pid, g in inj.groupby('player_id'):
        rows = rows_of.get(pid)
        if rows is None:
            continue
        rows = np.sort(rows)
        gd, sy_g = gd_all[rows], sy_all[rows]
        for d, bp in zip(g['injured_date'].values.astype('datetime64[ns]'), g['body_part_id'].values):
            # y_next: games with gd < d <= gd + 7 days
            hit = (gd < d) & (d <= gd + window)
            y_next[rows[hit], int(bp)] = 1
            # y_season: the last game of the injury's season strictly before d
            sy_i = next((sy for sy, lo, hi in seasons if lo <= d <= hi), None)
            if sy_i is None:
                continue
            cand = np.where((sy_g == sy_i) & (gd < d))[0]
            if len(cand):
                y_season[rows[cand[-1]], int(bp)] = 1
    return y_next, y_season


def build(G):
    """(episode y_next, episode y_season, counts) from a harness namespace, with E1-E3 checked."""
    games, inj = G['games'], G['inj']
    args = (G['season_end_date'], G['N_LABELS'], G['Y_NEXT_DAYS'])
    full_next, full_season = harness_labels(games, inj, *args)
    assert np.array_equal(full_next, G['y_next']) and np.array_equal(full_season, G['y_season']), \
        'E1 failed: the label loops do not reproduce the harness'
    starts = episode_starts(inj)
    ep_next, ep_season = harness_labels(games, inj[starts.values], *args)
    assert (ep_next <= G['y_next']).all() and (ep_season <= G['y_season']).all(), 'E3 failed'
    counts = {'coded_rows': int(len(inj)), 'episode_starting_rows': int(starts.sum()),
              'raw_y_next': int(G['y_next'].sum()), 'raw_y_season': int(G['y_season'].sum()),
              'episode_y_next': int(ep_next.sum()), 'episode_y_season': int(ep_season.sum()),
              'episode_last_game': int(((ep_next > 0) & (ep_season > 0)).sum()),
              'episode_earlier': int(((ep_next > 0) & ~(ep_season > 0)).sum())}
    assert counts['episode_y_next'] == EXPECTED['episode_y_next'], \
        'E2 failed: %d episode y_next positives, expected 9,573' % counts['episode_y_next']
    for k in ('episode_y_season', 'episode_last_game', 'episode_earlier'):
        if EXPECTED[k] is not None:
            assert counts[k] == EXPECTED[k], '%s is %d, expected %d' % (k, counts[k], EXPECTED[k])
    return ep_next, ep_season, counts


def apply(G):
    """Check E1-E3, then rebind G['y_next'] and G['y_season'] to the episode label."""
    ep_next, ep_season, counts = build(G)
    G['y_next'], G['y_season'] = ep_next, ep_season
    counts['definition'] = ('episode label: coded absences merged at a %d-day gap within (player, site); '
                            'harness y_next / y_season rules applied to episode starts only; '
                            'history features unchanged' % GAP_DAYS)
    print('EPISODE LABEL  y_next %s -> %s positive cells, y_pre %s -> %s  (E1-E3 passed)'
          % (format(counts['raw_y_next'], ','), format(counts['episode_y_next'], ','),
             format(counts['raw_y_season'], ','), format(counts['episode_y_season'], ',')), flush=True)
    return counts
