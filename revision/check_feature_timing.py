"""Which of the 145 game-log inputs are known before tip-off, and which describe the target game?

Both referees ask for the main comparison to be rerun "without current-game statistics".  That
is only meaningful if the columns that remain do not themselves contain the target game.  This
script settles it from the data, not from column names or from a group label:

  1. every engineered column is recomputed twice, once EXCLUDING the target game (what
     build_rolling_windows.py says it does) and once INCLUDING it, and the stored value is
     compared with both;
  2. the schedule columns are recomputed from game dates alone;
  3. everything else that came straight from a per-game box-score endpoint is same-game by
     definition, and the static player attributes are pre-game by definition.

EXPECTED, written before running: every engineered column matches its excluding-the-target-game
recomputation on at least 99.9% of rows and its including version on well under half.  If any
engineered column matches the INCLUDING version instead, the rerun must drop it as well.

The result is written to revision/feature_timing.json and is the one definition the revision
scripts read.  It is then compared with the "same-game box score (post-hoc)" group in
~/nba_data/freeze/features.json, which is what earlier analyses used.

This reads the game table read-only and needs only pandas and numpy, so it runs anywhere; the
table it reads has to be the 231,673,469-byte game_level_stats_2015_2025.csv the harness loads.

Run:  python check_feature_timing.py <path to game_level_stats_2015_2025.csv> [features.json]
"""
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = sys.argv[1]
FEATURES_JSON = sys.argv[2] if len(sys.argv) > 2 else None
assert os.path.getsize(SRC) == 231673469, 'not the game table the harness loads'

# the harness's own rule for what is a model input (repo/reference/v70_run.py, lines 166-169)
DROP = ['PLAYER_ID', 'PLAYER_NAME', 'GAME_ID', 'GAME_DATE', 'SEASON', 'TEAM_ABBREVIATION',
        'OPPONENT_TEAM_ABBREVIATION', 'MATCHUP', 'WL', 'BIRTHDATE', 'DRAFT_YEAR', 'DRAFT_NUMBER',
        'SEASON_ID', 'TEAM_ID', 'SEASON_YEAR', 'POSITION', 'COUNTRY']
STATIC = ['AGE', 'PLAYER_HEIGHT_INCHES', 'PLAYER_WEIGHT', 'EXPERIENCE']

df = pd.read_csv(SRC, dtype={'GAME_ID': str})
df['GAME_DATE'] = pd.to_datetime(df['GAME_DATE'])
df = df.sort_values(['PLAYER_ID', 'GAME_DATE', 'GAME_ID']).reset_index(drop=True)
feature_cols = [c for c in df.columns if c not in DROP]
print('rows %s, players %s, model inputs %d' % (format(len(df), ','), format(df['PLAYER_ID'].nunique(), ','),
                                               len(feature_cols)))
assert len(feature_cols) == 145, 'the harness has 145 game-log inputs'
assert not df.duplicated(['PLAYER_ID', 'GAME_DATE']).any(), 'a player has two rows on one date'

pid = df['PLAYER_ID']


def num(col):
    return pd.to_numeric(df[col], errors='coerce')


def match(stored, recomputed):
    a, b = np.asarray(stored, dtype=float), np.asarray(recomputed, dtype=float)
    both_nan = np.isnan(a) & np.isnan(b)
    close = np.abs(a - b) <= 1e-6 * np.maximum(1.0, np.abs(b))
    return float((both_nan | close).mean())


def roll_games(col, window, agg, include_current):
    s = num(col)
    base = s if include_current else s.groupby(pid).shift(1)
    r = base.groupby(pid).rolling(window=window, min_periods=1)
    return (r.sum() if agg == 'sum' else r.mean()).reset_index(level=0, drop=True).sort_index()


def roll_days(col, days, include_current, count=False):
    """The build's calendar window: a time-offset rolling sum per player, on the series shifted
    by one game (excluding) or unshifted (including)."""
    out = np.full(len(df), np.nan)
    vals = np.ones(len(df)) if count else num(col).values
    for _, idx in df.groupby('PLAYER_ID').indices.items():
        ts = pd.Series(vals[idx], index=pd.DatetimeIndex(df['GAME_DATE'].values[idx]))
        base = ts if include_current else ts.shift(1)
        out[idx] = base.rolling('%dD' % days, closed='right').sum().values
    return np.nan_to_num(out, nan=0.0) if count else out


def season_mean(col, include_current):
    s = num(col)
    g = s.groupby([pid, df['SEASON']])
    total, n = g.cumsum(), g.cumcount() + 1
    if include_current:
        return total / n
    return (total - s) / (n - 1).where(n > 1)


ENGINEERED = {}
for name, col, w, agg in [('MIN_L5', 'MIN', 5, 'sum'), ('MIN_L10', 'MIN', 10, 'sum'), ('MIN_L20', 'MIN', 20, 'sum'),
                          ('DIST_L5', 'DIST_MILES', 5, 'sum'), ('DIST_L10', 'DIST_MILES', 10, 'sum'),
                          ('DIST_L20', 'DIST_MILES', 20, 'sum'), ('USG_AVG_L5', 'USG_PCT', 5, 'mean'),
                          ('USG_AVG_L10', 'USG_PCT', 10, 'mean'), ('PACE_AVG_L5', 'PACE', 5, 'mean'),
                          ('PACE_AVG_L10', 'PACE', 10, 'mean'), ('TOUCHES_SUM_L10', 'TOUCHES', 10, 'sum'),
                          ('DEF_POSS_L5', 'DEF_PARTIAL_POSS', 5, 'sum'), ('DEF_POSS_L10', 'DEF_PARTIAL_POSS', 10, 'sum'),
                          ('DEF_MATCHUP_MIN_L10', 'DEF_MATCHUP_MIN', 10, 'sum')]:
    ENGINEERED[name] = (lambda c=col, ww=w, a=agg: roll_games(c, ww, a, False),
                        lambda c=col, ww=w, a=agg: roll_games(c, ww, a, True))
for name, col, d in [('MIN_L7_DAYS', 'MIN', 7), ('MIN_L28_DAYS', 'MIN', 28),
                     ('DIST_L7_DAYS', 'DIST_MILES', 7), ('DIST_L28_DAYS', 'DIST_MILES', 28)]:
    ENGINEERED[name] = (lambda c=col, dd=d: roll_days(c, dd, False), lambda c=col, dd=d: roll_days(c, dd, True))
for name, col in [('STD_MIN_MEAN', 'MIN'), ('STD_DIST_MEAN', 'DIST_MILES'), ('STD_USG_MEAN', 'USG_PCT')]:
    ENGINEERED[name] = (lambda c=col: season_mean(c, False), lambda c=col: season_mean(c, True))

print('\n%-28s %12s %12s   verdict' % ('engineered column', 'excl. target', 'incl. target'))
timing = {}
cache = {}
for name, (excl, incl) in ENGINEERED.items():
    cache[name] = excl()
    m_ex, m_in = match(df[name], cache[name]), match(df[name], incl())
    ok = m_ex >= 0.999 and m_in < 0.5
    timing[name] = {'timing': 'pre-game' if ok else 'UNRESOLVED',
                    'basis': 'recomputed from earlier games only: matches %.4f of rows; including the target '
                             'game matches %.4f' % (m_ex, m_in)}
    print('%-28s %12.4f %12.4f   %s' % (name, m_ex, m_in, timing[name]['timing']))

# ratios of two verified pre-game windows
for name, acute, chronic in [('ACWR_min_7_28', 'MIN_L7_DAYS', 'MIN_L28_DAYS'),
                             ('ACWR_dist_7_28', 'DIST_L7_DAYS', 'DIST_L28_DAYS')]:
    ch = cache[chronic] / 4.0
    rec = np.where(~np.isnan(ch) & (ch > 0), cache[acute] / np.where(ch > 0, ch, np.nan), np.nan)
    m = match(df[name], rec)
    timing[name] = {'timing': 'pre-game' if m >= 0.999 else 'UNRESOLVED',
                    'basis': 'ratio of two recomputed pre-game windows: matches %.4f of rows' % m}
    print('%-28s %12.4f %12s   %s' % (name, m, '-', timing[name]['timing']))

# schedule and calendar columns, from game dates alone
prev_date = df.groupby('PLAYER_ID')['GAME_DATE'].shift(1)
gap = (df['GAME_DATE'] - prev_date).dt.days
season_count = df.groupby(['PLAYER_ID', 'SEASON']).cumcount() + 1
prior_mpg = (df.assign(_m=num('MIN')).groupby(['PLAYER_ID', 'SEASON'])['_m'].mean())
seasons = sorted(df['SEASON'].dropna().unique(), key=lambda s: int(s.split('-')[0]))
prev_season = {seasons[i]: seasons[i - 1] for i in range(1, len(seasons))}
lookup = prior_mpg.to_dict()
prior_rec = np.array([lookup.get((p, prev_season.get(s)), np.nan) for p, s in zip(df['PLAYER_ID'], df['SEASON'])])
SCHEDULE = {
    'GAMES_L7_DAYS': ('games by this player in the 7 days up to and including this date, minus nothing: a count of '
                      'dates, no box score', roll_days(None, 7, False, count=True)),
    'GAMES_L14_DAYS': ('same over 14 days', roll_days(None, 14, False, count=True)),
    'STD_GAMES_PLAYED': ('this player\'s game number within the season', season_count),
    'PRIOR_SEASON_MIN_PER_GAME': ('this player\'s minutes per game in the previous season', prior_rec),
}
print('\n%-28s %12s   verdict' % ('schedule / calendar column', 'match'))
for name, (what, rec) in SCHEDULE.items():
    m = match(df[name], rec)
    timing[name] = {'timing': 'pre-game' if m >= 0.999 else 'UNRESOLVED',
                    'basis': '%s: recomputation matches %.4f of rows' % (what.split(':')[0], m)}
    print('%-28s %12.4f   %s' % (name, m, timing[name]['timing']))

# DAYS_REST and IS_BACK_TO_BACK: decide which date-only definition they follow
if 'DAYS_REST' in df.columns:
    cands = {'days since this player\'s previous game': gap, 'that minus one': gap - 1}
    best = max(cands, key=lambda k: match(df['DAYS_REST'].where(prev_date.notna()), cands[k].where(prev_date.notna())))
    m = match(df['DAYS_REST'].where(prev_date.notna()), cands[best].where(prev_date.notna()))
    team_prev = df.sort_values(['TEAM_ID', 'GAME_DATE']).groupby(['TEAM_ID', 'SEASON'])['GAME_DATE'].shift(1)
    tgap = (df['GAME_DATE'] - team_prev.reindex(df.index)).dt.days
    mt = max(match(df['DAYS_REST'].where(tgap.notna()), (tgap - k).where(tgap.notna())) for k in (0, 1))
    timing['DAYS_REST'] = {'timing': 'pre-game' if max(m, mt) >= 0.98 else 'UNRESOLVED',
                           'basis': 'a gap between game dates: player-based "%s" matches %.4f, team-based matches %.4f'
                                    % (best, m, mt)}
    print('%-28s %12.4f   %s  (player gap %.4f, team gap %.4f)' % ('DAYS_REST', max(m, mt),
                                                                   timing['DAYS_REST']['timing'], m, mt))
if 'IS_BACK_TO_BACK' in df.columns:
    b2b = df['IS_BACK_TO_BACK'].astype(float)
    rest = pd.to_numeric(df['DAYS_REST'], errors='coerce')
    by_rest = max(match(b2b, (rest == k).astype(float)) for k in (0, 1))
    timing['IS_BACK_TO_BACK'] = {'timing': 'pre-game' if by_rest >= 0.98 else 'UNRESOLVED',
                                 'basis': 'a function of DAYS_REST alone on %.4f of rows' % by_rest}
    print('%-28s %12.4f   %s' % ('IS_BACK_TO_BACK', by_rest, timing['IS_BACK_TO_BACK']['timing']))
for name in ('HOME_AWAY', 'GAME_NUMBER_IN_SEASON'):
    if name == 'GAME_NUMBER_IN_SEASON':
        # two different things could carry this name; say which one the column is
        team_num = df.groupby(['TEAM_ID', 'SEASON'])['GAME_DATE'].rank(method='dense')
        m_team, m_own = match(df[name], team_num), match(df[name], season_count)
        what = ('the player\'s own count of games played this season, including this one'
                if m_own >= m_team else 'the team\'s game number in its schedule')
        timing[name] = {'timing': 'pre-game' if max(m_team, m_own) >= 0.98 else 'UNRESOLVED',
                        'basis': '%s: matches %.4f of rows (the other reading, %s, matches %.4f)'
                                 % (what, max(m_team, m_own),
                                    'team schedule ordinal' if m_own >= m_team else 'own games played',
                                    min(m_team, m_own))}
        print('%-28s %12.4f   %s  (own games played %.4f, team schedule ordinal %.4f)'
              % (name, max(m_team, m_own), timing[name]['timing'], m_own, m_team))
    else:
        timing[name] = {'timing': 'pre-game', 'basis': 'venue, fixed by the schedule'}
for name in STATIC:
    timing[name] = {'timing': 'pre-game', 'basis': 'player attribute, constant within a season'}

# everything else is a per-game box-score, tracking, hustle or matchup statistic of the target game
for c in feature_cols:
    if c not in timing:
        timing[c] = {'timing': 'same-game', 'basis': 'statistic of the target game from a per-game endpoint'}

unresolved = [c for c in feature_cols if timing[c]['timing'] == 'UNRESOLVED']
pre = [c for c in feature_cols if timing[c]['timing'] == 'pre-game']
same = [c for c in feature_cols if timing[c]['timing'] == 'same-game']
assert len(pre) + len(same) + len(unresolved) == 145 and set(timing) == set(feature_cols)
print('\nPARTITION of the 145 inputs: %d pre-game, %d same-game, %d unresolved' % (len(pre), len(same), len(unresolved)))
if unresolved:
    print('UNRESOLVED (treat as same-game until explained): %s' % ', '.join(unresolved))

# negative control on the classifier itself: a column known to be same-game must NOT pass as lagged
ctrl = match(df['MIN'], roll_games('MIN', 1, 'sum', False))
print('CONTROL same-game MIN equals the previous game\'s MIN on %.4f of rows (expected well under 0.5)' % ctrl)
assert ctrl < 0.5

out = {'source': os.path.basename(SRC), 'bytes': os.path.getsize(SRC), 'rows': int(len(df)),
       'n_pre_game': len(pre), 'n_same_game': len(same), 'n_unresolved': len(unresolved),
       'pre_game': pre, 'same_game': same, 'unresolved': unresolved, 'columns': timing}

if FEATURES_JSON:
    groups = json.load(open(FEATURES_JSON))['groups']
    label = 'same-game box score (post-hoc)'
    in_group = set(groups[label])
    wrongly_in = sorted(c for c in in_group if timing[c]['timing'] == 'pre-game')
    wrongly_out = sorted(c for g, cols in groups.items() if g != label for c in cols
                         if c in timing and timing[c]['timing'] != 'pre-game')
    print('\nfeatures.json group "%s": %d columns' % (label, len(in_group)))
    print('  of which pre-game by the checks above: %d  %s' % (len(wrongly_in), ', '.join(wrongly_in)))
    print('  same-game columns sitting in other groups: %d  %s' % (len(wrongly_out), ', '.join(wrongly_out)))
    out['features_json_comparison'] = {'group': label, 'group_size': len(in_group),
                                       'pre_game_columns_inside_it': wrongly_in,
                                       'same_game_columns_outside_it': wrongly_out}

with open(os.path.join(HERE, 'feature_timing.json'), 'w') as f:
    json.dump(out, f, indent=1)
print('\nwrote feature_timing.json')
