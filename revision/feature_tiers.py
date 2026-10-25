"""Convergence revision: the feature-tier table (the paper's Table 4) under the Section 2.6 protocol.

Referee 2, item 4: "Table 4 averages seeds differently ... every number supporting a main claim
should come from the single protocol described in Section 2.6."

WHAT THE PRINTED TABLE 4 WAS.  Its BPNet-MLP rows chose the stopping epoch on the validation
season itself and trained on every training season; its CB-long rows were val-blind but a single
seed.  The caption says val-blind for both.  This script recomputes every cell the same way as
the main comparison: train on inner, stop on the hold season, three seeds, mean of per-seed
macro AUC, four validation seasons.  It adds the model the paper proposes, BPNet-Linear, which
the printed table omits.  Frozen v1 build, raw labels, harness code and seeds unmodified.

TIERS, as the paper defines them.  The column lists are read by key from the notebook output
that produced the printed table (~/nba_data/v64b_outputs/v64b_results.json), not rebuilt.
  T0  the 119 "raw" game columns, no injury history
  T1  the same 119 plus the two injury-history inputs
  T2  all 145 game columns plus history (the paper's model; control arm)
Two tiers are added because the paper's T0 mixes two things, statistics of the target game and
information available before it (feature_timing.json):
  P0  the 35 pre-game columns only, no history
  P1  the 35 pre-game columns plus history

EXPECTED VALUES, written before the first run
  T-a control.  T2 reproduces the main comparison: BPNet-Linear per-seed values equal the
      paper's stored ones exactly; BPNet-MLP and CB-long within 0.005 of Table 5.
  T-b the paper's headline tier effect survives the protocol change: T1 minus T0 is between
      +0.12 and +0.20 on y_next for every model (printed: +0.171 to +0.181), and T2 minus T1 is
      between -0.005 and +0.015 (printed: +0.004 to +0.010).
  T-c T0 is not a "no information about injury" baseline on y_pre: it stays at least 0.05 above
      P0, because T0 contains the box score of the game in which an in-game injury shows.
      On y_next the gap is smaller than on y_pre.
  T-d P0 is within 0.03 of 0.50 on y_next: without history and without the target game there
      is little to rank on.

LABEL (added 2026-10-19).  --label episode swaps both targets for the episode-aware label of
episode_label.py (same 7-day horizon; same-site absences merged at a 30-day gap; only episode
starts are positives); inputs, history features, models and protocol are untouched.  Own result
file and store (feature_tiers_ep[_rep*]).  On that label T-a's control is no_same_game_ep.json:
BPNet-Linear | T2 is the same fit as its "BPNet-Linear | all 145" and must equal it per seed
exactly; BPNet-MLP and CB-long within 0.005.  T-b is replaced by, written before the run:
  ET-b y_next, every model: T1 minus T0 in [+0.05, +0.15] and T2 minus T1 in [-0.01, +0.03]
       (freeze, episode label: one untrained history count reaches 0.650 against the model's
       0.672, so history still carries most of the signal, but less than on the raw label).
T-c and T-d keep their statements.

Run (WSL):  python3 -u feature_tiers.py            everything
            python3 -u feature_tiers.py --quick    BPNet-Linear, last split, one seed
            python3 -u feature_tiers_ep.py         the same on the episode label
"""
import gc as pygc
import hashlib
import io
import json
import os
import sys
import time

import numpy as np

import episode_label
import stackdump  # noqa: F401  (kill -USR1 <pid> prints where the run is)
from pred_store import PredStore, atomic_json, keep_harness_scores

QUICK = '--quick' in sys.argv
LABEL = sys.argv[sys.argv.index('--label') + 1] if '--label' in sys.argv else 'raw'
assert LABEL in ('raw', 'episode'), 'unknown --label %s' % LABEL
EPISODE = LABEL == 'episode'
# --labels d6keep|d6 (added 10-23): labels AND history inputs from the copy-forward-corrected file (d6_labels.py).
# The keep bound is the paper's primary label from 10-23; v1-specific controls are skipped.
LABELS_SRC = sys.argv[sys.argv.index('--labels') + 1] if '--labels' in sys.argv else 'v1'
assert LABELS_SRC in ('v1', 'd6', 'd6keep'), LABELS_SRC
D6 = LABELS_SRC != 'v1'
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = '/mnt/c/Users/Mithran/Desktop/Claude_Projects/NBA_Game_Scraper'
DATA = os.path.expanduser('~/nba_data')
OUT = os.path.join(DATA, 'revision')
os.makedirs(OUT, exist_ok=True)
os.environ.setdefault('BPNET_DATA_DIR', DATA)
os.environ['BPNET_OUTPUT_DIR'] = os.path.join(OUT, 'harness_scratch')
os.environ.setdefault('TQDM_DISABLE', '1')
# REVISION_REPLICATE=B in the environment (added 17 Oct): a second, independent run into its own
# result file and prediction store, compared with the first by compare_replicates.py.
REP = os.environ.get('REVISION_REPLICATE', '')
NAME = 'feature_tiers' + ('_ep' if EPISODE else '') + ('_' + LABELS_SRC if D6 else '') + ('_rep' + REP if REP else '')
TAG = NAME + '_quick' if QUICK else NAME
RESULT = os.path.join(OUT, TAG + '.json')
PAPER = {'BPNet-Linear': (0.7478, 0.8085), 'BPNet-MLP': (0.7516, 0.8098), 'CB-long': (0.7552, 0.8151)}
KEYS = [('y_next', 'y_next'), ('y_season', 'y_pre')]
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

N = G['N_LABELS']
TABN = list(G['feature_cols'])
n_games = len(G['games'])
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
FULL = {k: G[k] for k in ('tab_X', 'TAB_DIM', 'inj_count_log', 'days_log')}
V64 = json.load(io.open(os.path.join(DATA, 'v64b_outputs', 'v64b_results.json')))
raw_idx = np.array([TABN.index(c) for c in V64['raw_cols']])
tmp_idx = np.array([TABN.index(c) for c in V64['temporal_cols']])
assert len(raw_idx) == 119 and len(tmp_idx) == 26 and set(raw_idx) | set(tmp_idx) == set(range(145))
TIMING = json.load(io.open(os.path.join(HERE, 'feature_timing.json')))
assert TIMING['bytes'] == os.path.getsize(os.path.join(DATA, 'game_level_stats_2015_2025.csv'))
pre_idx = np.array(sorted(TABN.index(c) for c in TIMING['pre_game']))
same_set = {TABN.index(c) for c in TIMING['same_game']}
assert len(pre_idx) == 35
print('CONTROL panel 175,349 games; the paper\'s tiers: 119 raw + 26 engineered = 145.  Of the 119 "raw" columns '
      '%d describe the target game and %d are pre-game; all 26 engineered columns are pre-game: %s  %s'
      % (len(set(raw_idx) & same_set), len(set(raw_idx) - same_set), not (set(tmp_idx) & same_set), stamp()),
      flush=True)

TIERS = {'T0': (raw_idx, False), 'T1': (raw_idx, True), 'T2': (np.arange(145), True),
         'P0': (pre_idx, False), 'P1': (pre_idx, True)}
if QUICK:
    G['VAL_SCHEDULE'] = G['VAL_SCHEDULE'][-1:]
    G['SEEDS_NEURAL'] = G['SEEDS_NEURAL'][:1]
    G['SEEDS_TREE'] = G['SEEDS_TREE'][:1]
SPLITS = [s['name'] for s in G['VAL_SCHEDULE']]
MODELS = [('BPNet-Linear', lambda: G['run_neural']('linear', 'BPNet-Linear')),
          ('BPNet-MLP', lambda: G['run_neural']('mlp', 'BPNet-MLP')),
          ('CB-long', lambda: G['run_cblong']('CB-long'))]
if QUICK:
    MODELS = MODELS[:1]
V70 = json.load(io.open(ROOT + '/repo/reference/v70_table2.json'))['results']

R = json.load(open(RESULT)) if os.path.exists(RESULT) else {}
# rows are only resumed from a file written by this exact script and this exact column timing
ME = sha(os.path.abspath(__file__)) + sha(os.path.join(HERE, 'feature_timing.json'))
assert not R or R.get('meta', {}).get('script_sha256') == ME, \
    RESULT + ' was written by another version of this script: move it away'
R.setdefault('runs', {})
R['meta'] = {'script': 'revision/feature_tiers.py', 'script_sha256': ME, 'quick': QUICK, 'frozen_injuries_sha256': frozen,
             'splits': SPLITS, 'tiers': {k: {'n_game_columns': int(len(v[0])), 'history': v[1]} for k, v in TIERS.items()},
             'aggregation': 'mean over validation seasons of the mean of per-seed macro AUC',
             'label': LABEL, 'episode_counts': EP_COUNTS}


def save():
    atomic_json(RESULT, R, indent=1, default=float)


# every arm's per-seed validation predictions are kept as well (pred_store.py), so a paired
# comparison of two tiers asked for later needs no new fit; no score depends on it
KEEP = PredStore(OUT, NAME, QUICK, sha(ROOT + '/repo/reference/v70_run.py'))
CURRENT = {'arm': None}
keep_harness_scores(G, KEEP, CURRENT)

for model, fn in MODELS:
    for tier, (cols, history) in TIERS.items():
        key = '%s | %s' % (model, tier)
        if key in R['runs']:
            print('=== %s: already done ===' % key, flush=True)
            continue
        banner('%s   %s' % (key, stamp()))
        G['tab_X'] = np.ascontiguousarray(FULL['tab_X'][:, cols])
        G['TAB_DIM'] = len(cols)
        if not history:
            # a constant history input is standardised to zero by the harness, so it carries nothing
            G['inj_count_log'] = np.zeros_like(FULL['inj_count_log'])
            G['days_log'] = np.zeros_like(FULL['days_log'])
        CURRENT['arm'] = key
        try:
            res = fn()
        finally:
            CURRENT['arm'] = None
            G.update(FULL)
        R['runs'][key] = {s: {'per_seed': res[s]['per_seed'], 'mean_auc': res[s]['mean_auc']} for s in SPLITS}
        save()
        pygc.collect()
assert G['tab_X'] is FULL['tab_X'] and G['inj_count_log'] is FULL['inj_count_log']


def per_split(model, tier, k):
    r = R['runs'].get('%s | %s' % (model, tier))
    return None if r is None else np.array([r[s]['mean_auc'][k] for s in SPLITS])


def mean(model, tier, k):
    return float(per_split(model, tier, k).mean())


done = [m for m, _ in MODELS if all(per_split(m, t, 'y_next') is not None for t in TIERS)]
for k, nice in KEYS:
    banner('FEATURE TIERS, %s, mean over %d validation seasons' % (nice, len(SPLITS)))
    print('  %-13s %8s %8s %8s %8s %8s   %9s %9s %9s %9s' % ('model', 'T0', 'T1', 'T2', 'P0', 'P1', 'T1-T0', 'T2-T1',
                                                             'T0-P0', 'P1-P0'))
    for m in done:
        v = {t: mean(m, t, k) for t in TIERS}
        print('  %-13s %8.4f %8.4f %8.4f %8.4f %8.4f   %+9.4f %+9.4f %+9.4f %+9.4f'
              % (m, v['T0'], v['T1'], v['T2'], v['P0'], v['P1'], v['T1'] - v['T0'], v['T2'] - v['T1'],
                 v['T0'] - v['P0'], v['P1'] - v['P0']), flush=True)

banner('EXPECTED AGAINST MEASURED')
R['expectations'] = {}


def verdict(key, expected, measured, ok):
    R['expectations'][key] = {'expected': expected, 'measured': measured, 'as_expected': bool(ok)}
    print('  %-3s %-13s expected %s\n      %13s measured %s' % (key, 'AS EXPECTED' if ok else 'NOT EXPECTED',
                                                               expected, '', measured), flush=True)


if done and not QUICK and EPISODE and not D6:
    EPF = os.path.join(OUT, 'no_same_game_ep.json')
    EPR = json.load(open(EPF))['runs'] if os.path.exists(EPF) else {}
    if 'BPNet-Linear | all 145' in EPR:
        ref = {m: EPR.get('%s | all 145' % m) for m in done}
        dev = max(abs(R['runs']['BPNet-Linear | T2'][s]['per_seed'][j][k] - ref['BPNet-Linear'][s]['per_seed'][j][k])
                  for s in SPLITS for j in range(len(G['SEEDS_NEURAL'])) for k, _ in KEYS)
        gaps = {m: [mean(m, 'T2', k) - float(np.mean([ref[m][s]['mean_auc'][k] for s in SPLITS]))
                    for k, _ in KEYS] for m in done if ref[m] is not None}
        verdict('T-a', 'episode: T2 reproduces no_same_game_ep all 145 (BPNet-Linear exactly, the others within 0.005)',
                'BPNet-Linear largest per-seed difference %.1e; %s'
                % (dev, '; '.join('%s %+.4f / %+.4f' % (m, *v) for m, v in gaps.items())),
                dev < 1e-9 and all(abs(x) <= 0.005 for v in gaps.values() for x in v))
if done and not QUICK and not EPISODE and not D6:
    dev = max(abs(R['runs']['BPNet-Linear | T2'][s]['per_seed'][j][k] - V70['BPNet-Linear'][s]['per_seed'][j][k])
              for s in SPLITS for j in range(len(G['SEEDS_NEURAL'])) for k, _ in KEYS)
    gaps = {m: [mean(m, 'T2', k) - PAPER[m][i] for i, (k, _) in enumerate(KEYS)] for m in done}
    verdict('T-a', 'T2 reproduces the main comparison (BPNet-Linear exactly, the others within 0.005)',
            'BPNet-Linear largest per-seed difference %.1e; %s'
            % (dev, '; '.join('%s %+.4f / %+.4f' % (m, *v) for m, v in gaps.items())),
            dev < 1e-9 and all(abs(x) <= 0.005 for v in gaps.values() for x in v))
if done:
    t10 = {m: mean(m, 'T1', 'y_next') - mean(m, 'T0', 'y_next') for m in done}
    t21 = {m: mean(m, 'T2', 'y_next') - mean(m, 'T1', 'y_next') for m in done}
    lo10, hi10, lo21, hi21 = (0.05, 0.15, -0.01, 0.03) if EPISODE else (0.12, 0.20, -0.005, 0.015)
    verdict('ET-b' if EPISODE else 'T-b',
            'y_next: T1 minus T0 in [%+.2f, %+.2f] and T2 minus T1 in [%+.3f, %+.3f] for every model'
            % (lo10, hi10, lo21, hi21),
            '; '.join('%s %+.4f, %+.4f' % (m, t10[m], t21[m]) for m in done),
            all(lo10 <= v <= hi10 for v in t10.values()) and all(lo21 <= v <= hi21 for v in t21.values()))
    gp = {m: [mean(m, 'T0', k) - mean(m, 'P0', k) for k, _ in KEYS] for m in done}
    verdict('T-c', 'T0 minus P0 at least 0.05 on y_pre, and smaller on y_next than on y_pre',
            '; '.join('%s %+.4f (y_next) %+.4f (y_pre)' % (m, *v) for m, v in gp.items()),
            all(v[1] >= 0.05 and v[0] < v[1] for v in gp.values()))
    p0 = {m: mean(m, 'P0', 'y_next') for m in done}
    verdict('T-d', 'P0 within 0.03 of 0.50 on y_next', '; '.join('%s %.4f' % kv for kv in p0.items()),
            all(abs(v - 0.5) <= 0.03 for v in p0.values()))
save()
print('\nwrote %s  %s' % (RESULT, stamp()), flush=True)
R['predictions'] = KEEP.report()
R['predictions']['runs_without_a_stored_file'] = sorted(k for k in R['runs'] if not all(KEEP.has(k, s) for s in SPLITS))
print('runs with no predictions on disk: %s' % ('; '.join(R['predictions']['runs_without_a_stored_file']) or 'none'), flush=True)
save()
