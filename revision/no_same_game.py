"""Convergence revision, Task B: the main comparison without statistics of the target game.

Referee 1: "Current-game statistics are model inputs.  If an injury occurs in-game, truncated
minutes or tracking output encode it, especially for y-pre.  Clarify timing, and whether rows
during ongoing absences are scored.  A label shuffle cannot detect this."
Referee 2, item 1: "Please state when the prediction is meant to be made (before or after the
game).  Please also rerun the main comparison without current-game statistics, or with pre-game
values only."

INPUTS.  The frozen v1 build through the shared harness, raw labels y_next and y_season (y-pre),
the standard protocol (train on inner, choose the stopping point on the hold season, score the
validation season, mean of per-seed macro AUC).  Model code, hyperparameters and seeds are the
harness's own, unmodified; only the game-log matrix handed to them changes.

FEATURE SETS.  Which columns describe the target game comes from feature_timing.json, where each
engineered column was recomputed from earlier games only and matched on 100% of rows.
  all 145          the paper's inputs.  Control arm: must reproduce Table 5.
  pre-game 35      the 110 target-game columns removed.  THE REFEREES' REQUEST.
  lagged 145       the 110 target-game columns replaced by the same statistics from the
                   player's PREVIOUS game ("or with pre-game values only").
  wrong-player 145 the 110 target-game columns replaced by another player's.  Negative control:
                   same width as the paper's inputs, no information about the target game.
  frozen group 22  the 123-column "post-hoc" group of freeze/features.json removed.  Only for
                   reconciling with earlier project numbers: it also removes 13 pre-game columns.
The last three are run for the finalists only (BPNet-Linear, BPNet-MLP, CB-long).

The transformer baseline reads the player's previous 20 games as well as the target game.  For
it, "pre-game 35" would also strip the box scores of games already played, which are legitimate
pre-game information, so it gets a third arm, "target game masked", in which only the target
game's token loses its 110 columns.

DENOMINATORS, asserted: 175,349 games, 3,156,282 cells, 12,835 / 5,123 positive cells; every
validation season scored on all of its rows with every feature set, so differences between
feature sets are differences on identical cells.

EXPECTED VALUES, written before the first run.
  B1 control.  Every model's "all 145" arm is within 0.005 of its Table 5 entry on both labels.
  B2 direction.  For every model the y_pre loss from removing target-game columns is larger
     than its y_next loss.
  B3 size, BPNet-Linear.  y_next falls by between 0.000 and 0.012; y_pre falls by between 0.030
     and 0.080.  Reasoning: with no history at all the paper's T0 tier scores 0.57 on y_next but
     0.66 on y_pre from the same raw columns, and with history the two horizons sit 0.06 apart;
     if the target game's box score is what separates them, removing it should close most of
     that gap and cost y_next little.
  B4 the gap.  With pre-game inputs the y_pre minus y_next gap for BPNet-Linear is under 0.03.
  B5 negative control.  "wrong-player 145" equals "pre-game 35" to within 0.004 for each
     finalist on both labels.  If it does not, input width or regularisation, not information
     about the target game, is moving the number.
  B6 lagged.  "lagged 145" lies between "pre-game 35" and "all 145" and within 0.004 of
     "pre-game 35": the previous game's box score adds little beyond the rolling windows.
  NOT PREDICTED, reported either way: whether the paper's two structural claims survive on
  pre-game inputs.  (a) No shared-parameter model beats BPNet-Linear by 0.005 on 3 of 4 seasons
  on both horizons.  (b) Sharing still helps: BPNet-Linear above per-body-part logistic
  regression and CB-long above per-body-part CatBoost by more than 0.02 on y_next.

LABEL (added 2026-10-17).  --label episode swaps both targets for the episode-aware label of
episode_label.py: coded absences merged at a 30-day gap within (player, site), the harness's own
y_next / y_season rules applied to episode starts only (9,573 / 3,564 positive cells; 3,490
last-game and 6,083 earlier-window y_next positives).  Inputs, history features, models, seeds and
protocol are untouched.  Own result file and prediction store (no_same_game_ep[_rep*].json).
Table 5 and the stored v70 values do not apply to this label, so B1 and B3/B4 are replaced by
expectations written for it from the Sep 13 freeze runs (freeze_v2c / v3 / v4, which averaged
predictions over seeds, so the control is set on this run's ens_auc):
  EB1 control.  BPNet-Linear "all 145" y_next ens_auc within 0.010 of the freeze per split
      (0.6859 / 0.6692 / 0.6656 / 0.6660); CB-long and BPNet-PLR within 0.010 of their freeze
      means (0.6952, 0.6818).  If not, read freeze_v2c.py's treatment of y_pre before quoting.
  EB2 removing the 110 target-game columns costs BPNet-Linear and CB-long between 0.000 and 0.020
      on y_next (freeze_v4: 0.0103 and 0.0074).
  EB3 CB-long minus BPNet-Linear on "pre-game 35", y_next: +0.015 to +0.035 (freeze_v4 +0.0264).
  EB4 BPNet-PLR minus BPNet-Linear on "all 145", y_next: +0.005 to +0.015 (freeze_v3 +0.0101, 3/4).
  B2, B5 and B6 keep their raw-label statements.

Run (WSL):  python3 -u no_same_game.py                 everything; resumes from its own JSON
            python3 -u no_same_game.py --quick         BPNet-Linear only, last split, one seed
            python3 -u no_same_game.py --only A,B      a subset of model names
            python3 -u no_same_game.py --label episode the same on the episode label
"""
import gc as pygc
import hashlib
import io
import json
import os
import sys
import time

import numpy as np
from scipy.stats import rankdata

import episode_label
import stackdump  # noqa: F401  (kill -USR1 <pid> prints where the run is)
from pred_store import PredStore, atomic_json, keep_harness_scores

QUICK = '--quick' in sys.argv
ONLY = None
SETS = None       # --sets lagged_145,wrong-player_145 : fit only these input sets (underscores stand for spaces)
LABEL = 'raw'     # --label episode : the episode-aware label (see LABEL in the docstring)
for i, a in enumerate(sys.argv):
    if a == '--only':
        ONLY = set(sys.argv[i + 1].split(','))
    if a == '--sets':
        SETS = [x.replace('_', ' ') for x in sys.argv[i + 1].split(',')]
    if a == '--label':
        LABEL = sys.argv[i + 1]
assert LABEL in ('raw', 'episode'), 'unknown --label %s' % LABEL
EPISODE = LABEL == 'episode'
# --labels d6 (added 10-22): labels AND history inputs from revision/d6/injuries_derived_d6.csv (d6_labels.py).
# Comparisons with the paper's stored values are skipped: those are v1-label values.
LABELS_SRC = sys.argv[sys.argv.index('--labels') + 1] if '--labels' in sys.argv else 'v1'
assert LABELS_SRC in ('v1', 'd6', 'd6keep'), LABELS_SRC
D6 = LABELS_SRC != 'v1'
PAPERLABEL = not EPISODE and not D6
# REVISION_REPLICATE=B in the environment: a second, independent run of the same fits, with its
# own result file and prediction store, to be compared with the first bit for bit
# (compare_replicates.py).  Nothing else about the run changes.
REP = os.environ.get('REVISION_REPLICATE', '')
NAME = 'no_same_game' + ('_ep' if EPISODE else '') + ('_' + LABELS_SRC if D6 else '') + ('_rep' + REP if REP else '')

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = '/mnt/c/Users/Mithran/Desktop/Claude_Projects/NBA_Game_Scraper'
DATA = os.path.expanduser('~/nba_data')
OUT = os.path.join(DATA, 'revision')
os.makedirs(OUT, exist_ok=True)
os.environ.setdefault('BPNET_DATA_DIR', DATA)
os.environ['BPNET_OUTPUT_DIR'] = os.path.join(OUT, 'harness_scratch')
os.environ.setdefault('TQDM_DISABLE', '1')
TAG = NAME + '_quick' if QUICK else NAME
RESULT = os.path.join(OUT, TAG + '.json')

PAPER = {'BPNet-Linear': (0.7478, 0.8085), 'BPNet-MLP': (0.7516, 0.8098), 'BPNet-PLR': (0.7530, 0.8146),
         'CB-long': (0.7552, 0.8151), 'Flat-MLP': (0.7444, 0.7932), 'CatBoost-perBP': (0.7228, 0.7536),
         'LogisticRegression': (0.7185, 0.7501), 'XGBoost': (0.6874, 0.7413), 'BPNet-GAT': (0.7371, 0.7983),
         'EBBS-anat': (0.7110, 0.7506), 'METIC-style': (0.7066, 0.7352)}
SHARED = ['BPNet-Linear', 'BPNet-MLP', 'BPNet-PLR', 'CB-long', 'Flat-MLP']
FINALISTS = ['BPNet-Linear', 'BPNet-MLP', 'CB-long']
KEYS = [('y_next', 'y_next'), ('y_season', 'y_pre')]
WIN = 0.005

t0 = time.time()


def stamp():
    return '[%.1f min]' % ((time.time() - t0) / 60)


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def banner(text):
    print('\n' + '=' * 100 + '\n' + text + '\n' + '=' * 100, flush=True)


frozen = sha(ROOT + '/injury_data/injuries_derived.csv')
assert frozen == sha(os.path.join(DATA, 'injuries_derived.csv')), 'the harness would not read the frozen v1 build'
SRC = io.open(ROOT + '/repo/reference/v70_run.py', encoding='utf-8').read()
CUT = SRC.index("PART = os.path.join(OUTPUT_DIR, 'v70_partial.json')")
G = {'__name__': '__main__', '__file__': ROOT + '/repo/reference/v70_run.py'}
exec(compile(SRC[:CUT], 'v70_definitions', 'exec'), G)

games, N = G['games'], G['N_LABELS']
TABN = list(G['feature_cols'])
n_games = len(games)
assert n_games == 175349 and n_games * N == 3156282 and len(TABN) == 145
assert int(G['y_next'].sum()) == 12835 and int(G['y_season'].sum()) == 5123
if D6:
    import d6_labels                                    # asserts C1-C3, then rebinds labels and history
    _D6 = d6_labels.apply(G, d6_labels.PATHS[LABELS_SRC])
    if EPISODE:
        G['y_next'], G['y_season'] = _D6['episode']
    EP_COUNTS = _D6['counts']
else:
    EP_COUNTS = episode_label.apply(G) if EPISODE else None     # asserts E1-E3, then rebinds both labels
TAB_FULL = G['tab_X'].copy()

TIMING = json.load(io.open(os.path.join(HERE, 'feature_timing.json')))
assert TIMING['bytes'] == os.path.getsize(os.path.join(DATA, 'game_level_stats_2015_2025.csv'))
assert not TIMING['unresolved']
same_idx = np.array(sorted(TABN.index(c) for c in TIMING['same_game']))
pre_idx = np.array(sorted(TABN.index(c) for c in TIMING['pre_game']))
assert len(same_idx) == 110 and len(pre_idx) == 35 and not set(same_idx) & set(pre_idx)
frozen_group = json.load(io.open(os.path.join(DATA, 'freeze', 'features.json')))['groups'][
    'same-game box score (post-hoc)']
frozen22 = np.array(sorted(set(range(145)) - {TABN.index(c) for c in frozen_group}))
assert len(frozen22) == 22 and set(frozen22) <= set(pre_idx)
print('CONTROL panel 175,349 games, 3,156,282 cells; 110 target-game columns, 35 pre-game columns  %s' % stamp(),
      flush=True)

# ---- timing facts the referees ask to have stated, read off the panel itself
MINUTES = games['MIN'].values.astype(float)
player = games['PLAYER_ID'].values.astype(np.int64)
prev_row = G['prev_idx'][:, -1]
facts = {'rows_with_zero_or_missing_minutes': int((~(MINUTES > 0)).sum()),
         'rows_total': n_games}
for key, nice in KEYS:
    pos = G[key].any(1)
    facts[nice] = {'rows_with_a_positive_site': int(pos.sum()),
                   'median_minutes_positive_rows': float(np.nanmedian(MINUTES[pos])),
                   'median_minutes_other_rows': float(np.nanmedian(MINUTES[~pos])),
                   'share_under_12_min_positive_rows': float((MINUTES[pos] < 12).mean()),
                   'share_under_12_min_other_rows': float((MINUTES[~pos] < 12).mean())}
print('TIMING FACTS')
print('  the panel has a row only for a game the player appeared in: %s of %s rows have zero or missing minutes'
      % (format(facts['rows_with_zero_or_missing_minutes'], ','), format(n_games, ',')))
for _, nice in KEYS:
    f = facts[nice]
    print('  %-6s positive rows %6s: median minutes %.1f (other rows %.1f); under 12 minutes %.1f%% (other rows %.1f%%)'
          % (nice, format(f['rows_with_a_positive_site'], ','), f['median_minutes_positive_rows'],
             f['median_minutes_other_rows'], 100 * f['share_under_12_min_positive_rows'],
             100 * f['share_under_12_min_other_rows']), flush=True)

# ---- feature sets
uniq, pinv = np.unique(player, return_inverse=True)
rows_of = [np.where(pinv == k)[0] for k in range(len(uniq))]
order = np.random.default_rng(424242).permutation(len(uniq))
swap = np.empty(n_games, dtype=np.int64)
for a, b in zip(order, np.roll(order, -1)):
    swap[rows_of[a]] = rows_of[b][np.arange(len(rows_of[a])) % len(rows_of[b])]
assert (player[swap] != player).all()

lagged = TAB_FULL.copy()
has_prev = prev_row >= 0
lagged[:, same_idx] = 0.0
lagged[np.ix_(has_prev, same_idx)] = TAB_FULL[prev_row[has_prev]][:, same_idx]
assert (player[prev_row[has_prev]] == player[has_prev]).all()
assert (games['GAME_DATE'].values[prev_row[has_prev]] < games['GAME_DATE'].values[has_prev]).all()
wrong = TAB_FULL.copy()
wrong[:, same_idx] = TAB_FULL[swap][:, same_idx]

FEATURE_SETS = {'all 145': TAB_FULL, 'pre-game 35': TAB_FULL[:, pre_idx], 'lagged 145': lagged,
                'wrong-player 145': wrong, 'frozen group 22': TAB_FULL[:, frozen22]}
EVERY_MODEL = ['all 145', 'pre-game 35']


def use(matrix):
    G['tab_X'] = np.ascontiguousarray(matrix, dtype=np.float32)
    G['TAB_DIM'] = matrix.shape[1]


class MaskTargetGame(G['AnatDS']):
    """The transformer's dataset with the target game's 110 columns set to the training mean
    (zero after standardisation); the 20 previous games keep their full box scores."""
    def __getitem__(self, i):
        item = super().__getitem__(i)
        tab = item['tab'].clone()
        tab[same_idx] = 0.0
        item['tab'] = tab
        return item


if QUICK:
    G['VAL_SCHEDULE'] = G['VAL_SCHEDULE'][-1:]
    G['SEEDS_NEURAL'] = G['SEEDS_NEURAL'][:1]
    G['SEEDS_TREE'] = G['SEEDS_TREE'][:1]
SPLITS = [s['name'] for s in G['VAL_SCHEDULE']]

# Where a loss sits.  A y_next positive is either the last game the player appeared in before
# the absence (5,025 cells; these are also the y_pre positives, and the game in which an in-game
# injury would show) or an earlier game in the seven-day window (7,810 cells).  Every model's
# y_next is additionally scored on each kind of positive against all negatives, by wrapping the
# harness scorer; the wrapped scorer returns everything the original does.
LAST_GAME = (G['y_next'] > 0) & (G['y_season'] > 0)
if D6:
    print('D6 labels: %d last-game and %d earlier y_next positive cells' % (int(LAST_GAME.sum()), int(((G['y_next'] > 0) & ~LAST_GAME).sum())), flush=True)
else:
    assert (int(LAST_GAME.sum()), int(((G['y_next'] > 0) & ~LAST_GAME).sum())) == ((3490, 6083) if EPISODE else (5025, 7810))


def auc_rank(y, s):
    pos = y > 0
    n1, n0 = int(pos.sum()), int((~pos).sum())
    if n1 == 0 or n0 == 0:
        return np.nan
    return (rankdata(s)[pos].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0)


def macro_subset(y, keep_pos, s, sites):
    vals = []
    for i in sites:
        pos = keep_pos[:, i]
        rows = pos | (y[:, i] == 0)
        vals.append(auc_rank(pos[rows], s[rows, i]))
    return float(np.mean(vals)) if vals else float('nan')


_harness_score_seeds = G['score_seeds']


def score_seeds_split(vl, vps):
    """The harness scorer, plus y_next scored separately on its two kinds of positive.  Both
    kinds, and the all-positives figure stored beside them, use ONE site list: the sites where
    each kind has at least the minimum support in this season."""
    sc = _harness_score_seeds(vl, vps)
    yv, last = G['y_next'][vl], LAST_GAME[vl]
    early = (yv > 0) & ~last
    k = G['MIN_VAL_SUPPORT']
    sites = [i for i in range(N) if last[:, i].sum() >= k and early[:, i].sum() >= k]
    sc['mean_auc']['y_next_last_game'] = float(np.mean([macro_subset(yv, last, pn, sites) for pn, _ in vps]))
    sc['mean_auc']['y_next_earlier'] = float(np.mean([macro_subset(yv, early, pn, sites) for pn, _ in vps]))
    sc['mean_auc']['y_next_both_kinds_same_sites'] = float(np.mean(
        [np.mean([auc_rank(yv[:, i], pn[:, i]) for i in sites]) for pn, _ in vps]))
    sc['mean_auc']['n_sites_both_kinds'] = len(sites)
    return sc


G['score_seeds'] = score_seeds_split
# Added 13 Oct, after the first eight runs: every arm's per-seed validation predictions are kept
# too (pred_store.py), so a paired comparison asked for later needs no new fit.  No score depends
# on it, and a file that cannot be written is reported and counted, never raised.
KEEP = PredStore(OUT, NAME, QUICK, sha(ROOT + '/repo/reference/v70_run.py'))
CURRENT = {'arm': None}
keep_harness_scores(G, KEEP, CURRENT)
_y, _s = G['y_next'][:5000], np.random.default_rng(0).random((5000, N))
assert abs(np.nanmean([auc_rank(_y[:, i], _s[:, i]) for i in range(N) if 10 <= _y[:, i].sum()])
           - G['macro_auc'](_y, _s)) < 1e-12, 'local AUC disagrees with the harness'
V70 = json.load(io.open(ROOT + '/repo/reference/v70_table2.json'))['results']

MODELS = [('BPNet-Linear', lambda: G['run_neural']('linear', 'BPNet-Linear')),
          ('BPNet-MLP', lambda: G['run_neural']('mlp', 'BPNet-MLP')),
          ('BPNet-PLR', lambda: G['run_neural']('plr', 'BPNet-PLR')),
          ('Flat-MLP', lambda: G['run_neural']('flat', 'Flat-MLP')),
          ('BPNet-GAT', lambda: G['run_neural']('gat', 'BPNet-GAT')),
          ('CB-long', lambda: G['run_cblong']('CB-long')),
          ('LogisticRegression', lambda: G['run_perbp']('lr', 'LR')),
          ('METIC-style', lambda: G['run_neural']('metic', 'METIC-style')),
          ('XGBoost', lambda: G['run_perbp']('xgb', 'XGB')),
          ('CatBoost-perBP', lambda: G['run_perbp']('cb', 'CB-perBP')),
          ('EBBS-anat', lambda: G['run_ebbs']('EBBS-anat'))]
ALL_NAMES = [m for m, _ in MODELS]
if QUICK:
    MODELS = MODELS[:1]
if ONLY:
    assert ONLY <= set(ALL_NAMES), 'unknown model name in --only'
    MODELS = [m for m in MODELS if m[0] in ONLY]

R = json.load(open(RESULT)) if os.path.exists(RESULT) else {}
R.setdefault('runs', {})
R['meta'] = {'script': 'revision/no_same_game.py', 'quick': QUICK, 'frozen_injuries_sha256': frozen,
             'harness_sha256': sha(ROOT + '/repo/reference/v70_run.py'), 'splits': SPLITS,
             'seeds_neural': list(G['SEEDS_NEURAL']), 'seeds_tree': list(G['SEEDS_TREE']),
             'n_same_game_columns': 110, 'n_pre_game_columns': 35, 'timing_facts': facts,
             'aggregation': 'mean over validation seasons of the mean of per-seed macro AUC',
             'label': LABEL, 'labels_source': LABELS_SRC, 'episode_counts': EP_COUNTS}


def save():
    atomic_json(RESULT, R, indent=1, default=float)


def run(model, fn, fs, dataset=None):
    key = '%s | %s' % (model, fs)
    if key in R['runs']:
        print('=== %s: already done ===' % key, flush=True)
        return
    banner('%s   %s' % (key, stamp()))
    use(FEATURE_SETS.get(fs, TAB_FULL))
    original = G['AnatDS']
    if dataset is not None:
        G['AnatDS'] = dataset
    CURRENT['arm'] = key
    try:
        res = fn()
    finally:
        CURRENT['arm'] = None
        G['AnatDS'] = original
        use(TAB_FULL)
    R['runs'][key] = {s: {'per_seed': res[s]['per_seed'], 'mean_auc': res[s]['mean_auc'],
                          'seed_std': res[s]['seed_std'], 'ens_auc': res[s].get('ens_auc')} for s in SPLITS}
    save()
    pygc.collect()


for model, fn in MODELS:
    sets = list(EVERY_MODEL) + ([k for k in FEATURE_SETS if k not in EVERY_MODEL] if model in FINALISTS else [])
    for fs in sets:
        if SETS is None or fs in SETS:
            run(model, fn, fs)
    if model == 'METIC-style' and (SETS is None or 'target game masked' in SETS):
        run(model, fn, 'target game masked', dataset=MaskTargetGame)


# ================================================================== tables
def per_split(model, fs, key):
    r = R['runs'].get('%s | %s' % (model, fs))
    return None if r is None else np.array([r[s]['mean_auc'][key] for s in SPLITS])


def mean(model, fs, key):
    v = per_split(model, fs, key)
    return np.nan if v is None else float(v.mean())


done = [m for m in ALL_NAMES if per_split(m, 'all 145', 'y_next') is not None
        and per_split(m, 'pre-game 35', 'y_next') is not None]
if len(done) < len(ALL_NAMES):
    print('NOT YET RUN: %s' % ', '.join(m for m in ALL_NAMES if m not in done), flush=True)
banner('TABLE 5 WITHOUT TARGET-GAME STATISTICS   %s label   mean over %d validation seasons' % (LABEL, len(SPLITS)))
print('  %-20s %-17s %-17s %-17s %s' % ('model', 'all 145', 'pre-game 35', 'change',
                                        'paper (all 145)' if PAPERLABEL else '(no paper value: %s)' % ('d6 labels' if D6 else 'episode label')))
print('  %-20s %-17s %-17s %-17s' % ('', 'y_next / y_pre', 'y_next / y_pre', 'y_next / y_pre'))
for m in done:
    a = [mean(m, 'all 145', k) for k, _ in KEYS]
    b = [mean(m, 'pre-game 35', k) for k, _ in KEYS]
    print('  %-20s %.4f / %.4f   %.4f / %.4f   %+.4f / %+.4f   %s'
          % (m, a[0], a[1], b[0], b[1], b[0] - a[0], b[1] - a[1],
             '' if not PAPERLABEL else '%.4f / %.4f' % PAPER[m]), flush=True)
if per_split('METIC-style', 'target game masked', 'y_next') is not None:
    b = [mean('METIC-style', 'target game masked', k) for k, _ in KEYS]
    print('  %-20s %-17s %.4f / %.4f   (previous 20 games keep their box scores)'
          % ('METIC-style', 'target masked', b[0], b[1]))

banner('FINALISTS ON EVERY FEATURE SET')
print('  %-14s %-18s %-17s  per-season y_next | per-season y_pre' % ('model', 'feature set', 'y_next / y_pre'))
for m in [x for x in FINALISTS if x in done]:
    for fs in FEATURE_SETS:
        v = [per_split(m, fs, k) for k, _ in KEYS]
        if v[0] is None:
            continue
        print('  %-14s %-18s %.4f / %.4f   %s | %s' % (m, fs, v[0].mean(), v[1].mean(),
                                                      ' '.join('%.4f' % x for x in v[0]),
                                                      ' '.join('%.4f' % x for x in v[1])), flush=True)

banner('WHERE THE y_next LOSS SITS: last-game positives against earlier-window positives')
if done:
    print('  all three columns use one site list per season, the sites where each kind of positive has ten or more '
          '(%s sites by season)' % '/'.join('%d' % x for x in per_split(done[0], 'all 145', 'n_sites_both_kinds')))
print('  %-14s %-18s %-20s %-24s %-22s' % ('model', 'feature set', 'all y_next positives', 'last game before absence',
                                           'earlier game in window'))
WHERE = ('y_next_both_kinds_same_sites', 'y_next_last_game', 'y_next_earlier')
for m in [x for x in ALL_NAMES if x in done]:
    base = [per_split(m, 'all 145', k) for k in WHERE]
    for fs in [f for f in FEATURE_SETS if per_split(m, f, 'y_next') is not None]:
        v = [per_split(m, fs, k) for k in WHERE]
        print('  %-14s %-18s %.4f (%+.4f)     %.4f (%+.4f)         %.4f (%+.4f)'
              % (m, fs, v[0].mean(), v[0].mean() - base[0].mean(), v[1].mean(), v[1].mean() - base[1].mean(),
                 v[2].mean(), v[2].mean() - base[2].mean()), flush=True)

banner('CONTROL: this run against the paper\'s stored per-season values (all 145 inputs)'
       + ('  -- skipped: they are v1 raw-label values' if not PAPERLABEL else ''))
for m in [x for x in ALL_NAMES if x in done and PAPERLABEL]:
    dev = max(abs(per_split(m, 'all 145', k)[i] - V70[m][s]['mean_auc'][k])
              for k, _ in KEYS for i, s in enumerate(SPLITS))
    print('  %-20s largest per-season difference %.1e' % (m, dev), flush=True)

banner('THE PAPER\'S TWO STRUCTURAL CLAIMS, ON EACH FEATURE SET (not predicted; reported either way)')
for fs in EVERY_MODEL:
    print('  feature set: %s' % fs)
    base = {k: per_split('BPNet-Linear', fs, k) for k, _ in KEYS}
    if base['y_next'] is None:
        continue
    for m in [x for x in SHARED if x != 'BPNet-Linear' and x in done]:
        d = {k: per_split(m, fs, k) - base[k] for k, _ in KEYS}
        wins = {k: int((d[k] >= WIN).sum()) for k in d}
        beats = all(w >= 3 for w in wins.values())
        print('    %-12s minus BPNet-Linear  %+.4f / %+.4f   seasons at +0.005 or more: %d/%d, %d/%d   %s'
              % (m, d['y_next'].mean(), d['y_season'].mean(), wins['y_next'], len(SPLITS), wins['y_season'],
                 len(SPLITS), 'BEATS IT ON BOTH' if beats else 'does not clear the criterion'), flush=True)
    for a, b in [('BPNet-Linear', 'LogisticRegression'), ('CB-long', 'CatBoost-perBP')]:
        if a in done and b in done:
            d = {k: per_split(a, fs, k) - per_split(b, fs, k) for k, _ in KEYS}
            print('    sharing: %-12s minus %-18s %+.4f / %+.4f' % (a, b, d['y_next'].mean(), d['y_season'].mean()),
                  flush=True)

# ================================================================== expected against measured
banner('EXPECTED AGAINST MEASURED')
R['expectations'] = {}


def verdict(key, expected, measured, ok):
    R['expectations'][key] = {'expected': expected, 'measured': measured, 'as_expected': bool(ok)}
    print('  %-3s %-13s expected %s\n      %13s measured %s' % (key, 'AS EXPECTED' if ok else 'NOT EXPECTED',
                                                               expected, '', measured), flush=True)


FREEZE_EP = {'BPNet-Linear': [0.6859, 0.6692, 0.6656, 0.6660], 'CB-long': 0.6952, 'BPNet-PLR': 0.6818}


def ens_split(model, fs, key):
    r = R['runs'].get('%s | %s' % (model, fs))
    if r is None or any(r[s].get('ens_auc') is None for s in SPLITS):
        return None
    return np.array([r[s]['ens_auc'][key] for s in SPLITS])


if EPISODE and not D6 and done and not QUICK:
    msg, ok = [], True
    v = ens_split('BPNet-Linear', 'all 145', 'y_next')
    if v is not None:
        ok &= bool(np.all(np.abs(v - np.array(FREEZE_EP['BPNet-Linear'])) <= 0.010))
        msg.append('BPNet-Linear ens per split %s' % ' '.join('%.4f' % x for x in v))
    for m in ('CB-long', 'BPNet-PLR'):
        v = ens_split(m, 'all 145', 'y_next')
        if v is not None:
            ok &= abs(v.mean() - FREEZE_EP[m]) <= 0.010
            msg.append('%s ens mean %.4f' % (m, v.mean()))
    verdict('EB1', 'freeze reproduced within 0.010 (Linear per split 0.6859/0.6692/0.6656/0.6660; CB-long 0.6952; '
                   'PLR 0.6818)', '; '.join(msg) or 'not yet run', ok and bool(msg))
    cost = {m: mean(m, 'all 145', 'y_next') - mean(m, 'pre-game 35', 'y_next') for m in ('BPNet-Linear', 'CB-long')
            if m in done}
    verdict('EB2', 'pre-game 35 costs BPNet-Linear and CB-long 0.000 to 0.020 on y_next',
            '; '.join('%s %.4f' % kv for kv in cost.items()), bool(cost) and all(0 <= c <= 0.020 for c in cost.values()))
    if 'CB-long' in done and 'BPNet-Linear' in done:
        d = per_split('CB-long', 'pre-game 35', 'y_next') - per_split('BPNet-Linear', 'pre-game 35', 'y_next')
        verdict('EB3', 'CB-long minus BPNet-Linear on pre-game 35, y_next: +0.015 to +0.035',
                '%+.4f (per split %s)' % (d.mean(), ' '.join('%+.4f' % x for x in d)), 0.015 <= d.mean() <= 0.035)
    if 'BPNet-PLR' in done and 'BPNet-Linear' in done:
        d = per_split('BPNet-PLR', 'all 145', 'y_next') - per_split('BPNet-Linear', 'all 145', 'y_next')
        verdict('EB4', 'BPNet-PLR minus BPNet-Linear on all 145, y_next: +0.005 to +0.015',
                '%+.4f (per split %s; %d/4 at +0.005)' % (d.mean(), ' '.join('%+.4f' % x for x in d),
                                                         int((d >= WIN).sum())), 0.005 <= d.mean() <= 0.015)

if done and not QUICK and PAPERLABEL:
    gaps = {m: [mean(m, 'all 145', k) - PAPER[m][i] for i, (k, _) in enumerate(KEYS)] for m in done}
    worst = max(done, key=lambda m: max(abs(x) for x in gaps[m]))
    verdict('B1', 'every control arm within 0.005 of Table 5',
            'largest gap %s %+.4f / %+.4f' % (worst, *gaps[worst]),
            all(abs(x) <= 0.005 for v in gaps.values() for x in v))
if done and not QUICK:
    drop = {m: [mean(m, 'all 145', k) - mean(m, 'pre-game 35', k) for k, _ in KEYS] for m in done}
    verdict('B2', 'y_pre loses more than y_next for every model',
            '; '.join('%s %.4f vs %.4f' % (m, v[1], v[0]) for m, v in drop.items()),
            all(v[1] > v[0] for v in drop.values()))
if 'BPNet-Linear' in done and PAPERLABEL:
    d = [mean('BPNet-Linear', 'all 145', k) - mean('BPNet-Linear', 'pre-game 35', k) for k, _ in KEYS]
    verdict('B3', 'BPNet-Linear loses 0.000 to 0.012 on y_next and 0.030 to 0.080 on y_pre',
            '%.4f on y_next, %.4f on y_pre' % (d[0], d[1]), 0.0 <= d[0] <= 0.012 and 0.030 <= d[1] <= 0.080)
    gap = mean('BPNet-Linear', 'pre-game 35', 'y_season') - mean('BPNet-Linear', 'pre-game 35', 'y_next')
    gap0 = mean('BPNet-Linear', 'all 145', 'y_season') - mean('BPNet-Linear', 'all 145', 'y_next')
    verdict('B4', 'with pre-game inputs y_pre minus y_next is under 0.03 for BPNet-Linear',
            '%.4f (it is %.4f with all 145)' % (gap, gap0), gap < 0.03)
fin = [m for m in FINALISTS if per_split(m, 'wrong-player 145', 'y_next') is not None]
if fin:
    d = {m: [mean(m, 'wrong-player 145', k) - mean(m, 'pre-game 35', k) for k, _ in KEYS] for m in fin}
    verdict('B5', 'wrong-player 145 equals pre-game 35 to within 0.004 for each finalist',
            '; '.join('%s %+.4f / %+.4f' % (m, *v) for m, v in d.items()),
            all(abs(x) <= 0.004 for v in d.values() for x in v))
    d = {m: [mean(m, 'lagged 145', k) - mean(m, 'pre-game 35', k) for k, _ in KEYS] for m in fin}
    between = all(mean(m, 'pre-game 35', k) <= mean(m, 'lagged 145', k) <= mean(m, 'all 145', k)
                  for m in fin for k, _ in KEYS)
    verdict('B6', 'lagged 145 lies between pre-game 35 and all 145 (as ordered, no slack), and within 0.004 of '
                  'pre-game 35',
            '%s; between: %s' % ('; '.join('%s %+.4f / %+.4f' % (m, *v) for m, v in d.items()), between),
            between and all(abs(x) <= 0.004 for v in d.values() for x in v))
save()
print('\nwrote %s  %s' % (RESULT, stamp()), flush=True)

# Which runs have their predictions on disk.  The eight finished before predictions were kept
# (BPNet-Linear on all five feature sets, BPNet-MLP on three) are expected in the second list;
# paired_pregame.py keeps four of those arms itself.
try:
    R['predictions'] = KEEP.report()
    R['predictions']['runs_without_a_stored_file'] = sorted(k for k in R['runs'] if not all(KEEP.has(k, s) for s in SPLITS))
    print('runs with no predictions on disk: %s' % ('; '.join(R['predictions']['runs_without_a_stored_file']) or 'none'), flush=True)
    save()
except Exception as e:
    print('could not list the stored predictions (%s: %s)' % (type(e).__name__, e), flush=True)
