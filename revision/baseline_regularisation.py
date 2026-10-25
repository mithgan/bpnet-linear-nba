"""Convergence revision: how strongly are the per-body-part baselines regularised, and does it matter?

Referee 2, minor 3: "Please state how strongly the per-body-part logistic and XGBoost baselines
are regularised.  With about 30 positives per part, under-regularised baselines would exaggerate
the benefit of sharing."
Referee 1: "Baselines use fixed settings (XGBoost near defaults), which favors a null."

WHAT THE BASELINES WERE.  Read from the code that produced the main table (v70_run.py), not from
the manuscript, which describes a different notebook:
  logistic regression  L2, C = 1.0, lbfgs, max_iter 500, class_weight balanced, season weights;
                       the 145 game columns standardised on the training rows, the two history
                       columns left in raw units under the same penalty; one fit per site.
  XGBoost              400 trees, max_depth 4, learning rate 0.05, subsample 0.7, colsample 0.7,
                       reg_lambda 10, min_child_weight 10, early stopping after 40 rounds on the
                       hold season, scale_pos_weight = negatives/positives; one fit per site.
In sklearn C multiplies the summed loss, so C = 1.0 over 52,000 to 123,000 class-weighted rows is
close to no penalty at all.

WHAT THIS RUNS.  The referee's point is a claim about the paper's central structural result:
"sharing parameters across body parts is worth +0.029 / +0.058".  If a properly regularised
per-site model closes that gap, the result is an artefact of weak baselines.  So each baseline is
refitted over a grid of penalties, the penalty is chosen ON THE HOLD SEASON (the same val-blind
rule every model in the paper uses), and the chosen model is scored on the validation season.
BPNet-Linear is trained in the same script as the comparator.  Frozen v1 build, raw labels.

  logistic regression  C in {0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 1.0}, all 147 inputs
                       standardised on the training rows (so one penalty means one thing), plus
                       the paper's own configuration as a control.
  XGBoost              the paper's configuration and three stronger ones (shallower trees, larger
                       reg_lambda and min_child_weight).

EXPECTED VALUES, written before the first run
  R1 control.  Logistic regression in the paper's configuration reproduces the stored per-season
     values exactly (it is deterministic).
  R2 in the paper's configuration lbfgs stops at the 500-iteration cap, unconverged, in more
     than half of the fits.
  R3 the hold-chosen penalty is at C = 0.1 or below in every season, and the tuned logistic
     regression is better than the paper's by between 0.000 and 0.030 on y_next.
  R4 sharing survives: BPNet-Linear minus the tuned per-site logistic regression is at least
     +0.010 on y_next and +0.020 on y_pre.  It is expected to be SMALLER than the paper's
     +0.029 / +0.058; by how much is the result.
  R5 tuned XGBoost is better than the paper's configuration by between 0.000 and 0.030 on y_next.

Run (WSL):  python3 -u baseline_regularisation.py           everything (about an hour and a half)
            python3 -u baseline_regularisation.py --quick   last split, three penalties, one seed
"""
import gc as pygc
import hashlib
import io
import json
import os
import sys
import time

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

import stackdump  # noqa: F401  (kill -USR1 <pid> prints where the run is)
from pred_store import PredStore, atomic_json

QUICK = '--quick' in sys.argv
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
# --labels d6keep|d6 and --sets pre-game_35 (added 10-23): the paper's primary labels and inputs from 10-23.
LABELS_SRC = sys.argv[sys.argv.index('--labels') + 1] if '--labels' in sys.argv else 'v1'
assert LABELS_SRC in ('v1', 'd6', 'd6keep'), LABELS_SRC
D6 = LABELS_SRC != 'v1'
PREGAME = '--sets' in sys.argv and sys.argv[sys.argv.index('--sets') + 1] == 'pre-game_35'
NAME = ('baseline_regularisation' + ('_' + LABELS_SRC if D6 else '') + ('_pregame' if PREGAME else '')
        + ('_cext' if '--c-grid-ext' in sys.argv else '') + ('_rep' + REP if REP else ''))
TAG = NAME + '_quick' if QUICK else NAME
RESULT = os.path.join(OUT, TAG + '.json')
C_GRID = [0.001, 0.03, 1.0] if QUICK else [0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 1.0]
# --c-grid-ext (added 10-24): the hold season chose C = 0.0003, the grid's edge, in every season on the corrected
# labels, so the grid is extended downward to find where the tuned per-site regression actually peaks.
C_EXT = '--c-grid-ext' in sys.argv
if C_EXT:
    C_GRID = [1e-6, 3e-6, 1e-5, 3e-5, 1e-4] + C_GRID
XGB_GRID = {'paper (depth 4, lambda 10, min child 10)': {},
            'depth 3, lambda 30, min child 30': {'max_depth': 3, 'reg_lambda': 30.0, 'min_child_weight': 30},
            'depth 2, lambda 30, min child 30': {'max_depth': 2, 'reg_lambda': 30.0, 'min_child_weight': 30},
            'depth 2, lambda 100, min child 100': {'max_depth': 2, 'reg_lambda': 100.0, 'min_child_weight': 100}}
if C_EXT:   # the most regularised XGBoost configuration was also chosen every season: extend that edge too
    XGB_GRID.update({'depth 2, lambda 300, min child 300': {'max_depth': 2, 'reg_lambda': 300.0, 'min_child_weight': 300},
                     'depth 1, lambda 100, min child 100': {'max_depth': 1, 'reg_lambda': 100.0, 'min_child_weight': 100},
                     'depth 1, lambda 300, min child 300': {'max_depth': 1, 'reg_lambda': 300.0, 'min_child_weight': 300}})
if QUICK:
    XGB_GRID = dict(list(XGB_GRID.items())[:2])
KEYS = ['y_next', 'y_season']
NICE = {'y_next': 'y_next', 'y_season': 'y_pre'}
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
n_games = len(G['games'])
LABELS = {k: G[k] for k in KEYS}
assert n_games == 175349 and n_games * N == 3156282 and G['TAB_DIM'] == 145
assert int(LABELS['y_next'].sum()) == 12835 and int(LABELS['y_season'].sum()) == 5123
if D6:
    import d6_labels                                            # C1-C3 asserted, then labels and history rebound
    D6_COUNTS = d6_labels.apply(G, d6_labels.PATHS[LABELS_SRC])['counts']
    LABELS = {k: G[k] for k in KEYS}
if PREGAME:
    _t = json.load(io.open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'feature_timing.json')))
    _pre = np.array(sorted(list(G['feature_cols']).index(c) for c in _t['pre_game']))
    assert len(_pre) == 35
    G['tab_X'] = np.ascontiguousarray(G['tab_X'][:, _pre], dtype=np.float32)
    G['TAB_DIM'] = 35
tab_X, ic, dl, sw_all = G['tab_X'], G['inj_count_log'], G['days_log'], G['sample_weights']
V70 = json.load(io.open(ROOT + '/repo/reference/v70_table2.json'))['results']
SPLITS = []
for sp in G['VAL_SCHEDULE']:
    inner, hold, vl = G['split_idx'](sp)
    SPLITS.append({'name': sp['name'], 'inner': inner, 'hold': hold, 'val': vl})
if QUICK:
    SPLITS = SPLITS[-1:]
SEEDS_N = G['SEEDS_NEURAL'][:1] if QUICK else G['SEEDS_NEURAL']
SEEDS_T = G['SEEDS_TREE'][:1] if QUICK else G['SEEDS_TREE']
macro = G['macro_auc']
print('CONTROL panel 175,349 games, 3,156,282 cells  %s' % stamp(), flush=True)

R = json.load(open(RESULT)) if os.path.exists(RESULT) else {}
# rows are only resumed from a file written by this exact script
ME = sha(os.path.abspath(__file__))
if D6:
    ME += sha(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'd6', 'injuries_derived_%s.csv' % LABELS_SRC))
assert not R or R.get('meta', {}).get('script_sha256') == ME, \
    RESULT + ' was written by another version of this script: move it away'
R.setdefault('logistic', {})
R.setdefault('xgboost', {})
R.setdefault('bpnet_linear', {})
R['meta'] = {'script': 'revision/baseline_regularisation.py', 'script_sha256': ME, 'quick': QUICK,
             'frozen_injuries_sha256': frozen,
             'splits': [s['name'] for s in SPLITS], 'C_grid': C_GRID, 'xgb_grid': XGB_GRID,
             'selection': 'penalty chosen on the hold season by the mean of the two hold macro AUCs',
             'paper_logistic': 'L2 C=1.0 lbfgs max_iter=500 class_weight=balanced, history columns unstandardised',
             'paper_xgboost': {k: v for k, v in G['XGB_PARAMS'].items()}}


def save():
    atomic_json(RESULT, R, indent=1, default=float)


# every configuration's validation predictions are kept as well (pred_store.py), so a paired
# comparison asked for later needs no new fit.  scores() leaves each fit's validation pair in VAL;
# the loop that called it hands VAL to KEEP and empties it.  No score depends on any of this.
KEEP = PredStore(OUT, NAME, QUICK, sha(ROOT + '/repo/reference/v70_run.py'))
VAL = []


def scores(s, ph, pv):
    """Hold and validation macro AUC for one pair of prediction dicts {label: matrix}."""
    VAL.append((pv['y_next'], pv['y_season']))
    return {'hold': {k: macro(LABELS[k][s['hold']], ph[k]) for k in KEYS},
            'val': {k: macro(LABELS[k][s['val']], pv[k]) for k in KEYS}}


# ------------------------------------------------------------------ per-site logistic regression
def logistic(s, C, standardise_history):
    inner, hold, vl = s['inner'], s['hold'], s['val']
    std = StandardScaler().fit(tab_X[inner]).transform(tab_X).astype(np.float32)
    h1, h2 = ic, dl
    if standardise_history:
        h1 = StandardScaler().fit(ic[inner]).transform(ic).astype(np.float32)
        h2 = StandardScaler().fit(dl[inner]).transform(dl).astype(np.float32)
    ph = {k: np.full((len(hold), N), 0.5) for k in KEYS}
    pv = {k: np.full((len(vl), N), 0.5) for k in KEYS}
    iters, fits, capped = [], 0, 0
    for bp in range(N):
        X = {name: np.hstack([std[idx], h1[idx][:, bp:bp + 1], h2[idx][:, bp:bp + 1]]).astype(np.float32)
             for name, idx in (('in', inner), ('ho', hold), ('vl', vl))}
        for k in KEYS:
            y = LABELS[k][inner, bp]
            if y.sum() < G['MIN_TRAIN_POS'] or len(np.unique(y)) < 2:
                continue
            m = LogisticRegression(max_iter=G['LR_MAX_ITER'], C=C, solver='lbfgs', class_weight='balanced')
            m.fit(X['in'], y, sample_weight=sw_all[inner])
            ph[k][:, bp] = m.predict_proba(X['ho'])[:, 1]
            pv[k][:, bp] = m.predict_proba(X['vl'])[:, 1]
            fits += 1
            capped += int(m.n_iter_[0] >= G['LR_MAX_ITER'])
            iters.append(int(m.n_iter_[0]))
        del X
    out = scores(s, ph, pv)
    out.update({'fits': fits, 'fits_at_iteration_cap': capped, 'median_iterations': float(np.median(iters))})
    return out


banner('PER-SITE LOGISTIC REGRESSION')
CONFIGS = [('paper (C=1, history in raw units)', 1.0, False)] + [('C=%g' % c, c, True) for c in C_GRID]
for label, C, std_hist in CONFIGS:
    for s in SPLITS:
        key = '%s | %s' % (label, s['name'])
        if key in R['logistic']:
            continue
        del VAL[:]
        R['logistic'][key] = logistic(s, C, std_hist)
        if not KEEP.put('logistic | ' + label, s['name'], s['val'], VAL):
            R.setdefault('predictions_not_kept', []).append('logistic | ' + key)
        del VAL[:]
        r = R['logistic'][key]
        print('  %-36s %s  hold %.4f / %.4f   val %.4f / %.4f   %d of %d fits at the iteration cap  %s'
              % (label, s['name'], r['hold']['y_next'], r['hold']['y_season'], r['val']['y_next'],
                 r['val']['y_season'], r['fits_at_iteration_cap'], r['fits'], stamp()), flush=True)
        save()
        pygc.collect()


# ------------------------------------------------------------------ per-site XGBoost
def xgboost_config(s, overrides, seed):
    inner, hold, vl = s['inner'], s['hold'], s['val']
    saved = G['XGB_PARAMS']
    G['XGB_PARAMS'] = dict(saved, **overrides)
    ph = {k: np.full((len(hold), N), 0.5) for k in KEYS}
    pv = {k: np.full((len(vl), N), 0.5) for k in KEYS}
    try:
        for bp in range(N):
            Xin, Xho, Xvl = G['perbp_X'](inner, bp), G['perbp_X'](hold, bp), G['perbp_X'](vl, bp)
            for k in KEYS:
                y = LABELS[k]
                m = G['xgb_fit'](Xin, y[inner, bp], sw_all[inner], Xho, y[hold, bp], seed)
                if m is None:
                    continue
                ph[k][:, bp] = m.predict_proba(Xho)[:, 1]
                pv[k][:, bp] = m.predict_proba(Xvl)[:, 1]
            del Xin, Xho, Xvl
    finally:
        G['XGB_PARAMS'] = saved
    return scores(s, ph, pv)


if G['HAS_XGB']:
    banner('PER-SITE XGBOOST')
    for label, overrides in XGB_GRID.items():
        for s in SPLITS:
            key = '%s | %s' % (label, s['name'])
            if key in R['xgboost']:
                continue
            del VAL[:]
            per_seed = [xgboost_config(s, overrides, seed) for seed in SEEDS_T]
            if not KEEP.put('XGBoost | ' + label, s['name'], s['val'], VAL, seeds=SEEDS_T):
                R.setdefault('predictions_not_kept', []).append('XGBoost | ' + key)
            del VAL[:]
            R['xgboost'][key] = {part: {k: float(np.mean([x[part][k] for x in per_seed])) for k in KEYS}
                                 for part in ('hold', 'val')}
            r = R['xgboost'][key]
            print('  %-40s %s  hold %.4f / %.4f   val %.4f / %.4f  %s'
                  % (label, s['name'], r['hold']['y_next'], r['hold']['y_season'], r['val']['y_next'],
                     r['val']['y_season'], stamp()), flush=True)
            save()
            pygc.collect()

# ------------------------------------------------------------------ BPNet-Linear in the same script
banner('BPNet-Linear (comparator, same script)')
for s in SPLITS:
    if s['name'] in R['bpnet_linear']:
        continue
    preds = [G['train_neural_one'](seed, s['inner'], s['hold'], s['val'], 'linear') for seed in SEEDS_N]
    if not KEEP.put('BPNet-Linear', s['name'], s['val'], preds, seeds=SEEDS_N):
        R.setdefault('predictions_not_kept', []).append('BPNet-Linear | ' + s['name'])
    R['bpnet_linear'][s['name']] = {k: float(np.mean([macro(LABELS[k][s['val']], p[j]) for p in preds]))
                                    for j, k in enumerate(KEYS)}
    print('  %s  %.4f / %.4f  %s' % (s['name'], R['bpnet_linear'][s['name']]['y_next'],
                                     R['bpnet_linear'][s['name']]['y_season'], stamp()), flush=True)
    save()


# ------------------------------------------------------------------ tables
def tuned(family, labels):
    """For each season take the configuration with the best mean hold AUC; return its validation
    AUCs and which configuration it was."""
    out = {k: [] for k in KEYS}
    chosen = []
    for s in SPLITS:
        best = max(labels, key=lambda lb: np.mean(list(R[family]['%s | %s' % (lb, s['name'])]['hold'].values())))
        chosen.append(best)
        for k in KEYS:
            out[k].append(R[family]['%s | %s' % (best, s['name'])]['val'][k])
    return {k: float(np.mean(v)) for k, v in out.items()}, chosen


def fixed(family, label):
    return {k: float(np.mean([R[family]['%s | %s' % (label, s['name'])]['val'][k] for s in SPLITS])) for k in KEYS}


banner('VALIDATION macro AUC, mean over %d seasons   (y_next / y_pre)' % len(SPLITS))
bp = {k: float(np.mean([R['bpnet_linear'][s['name']][k] for s in SPLITS])) for k in KEYS}
print('  %-44s %.4f / %.4f' % ('BPNet-Linear (shared across sites)', bp['y_next'], bp['y_season']))
PAPER_LR = 'paper (C=1, history in raw units)'
for label, _, _ in CONFIGS:
    v = fixed('logistic', label)
    print('  %-44s %.4f / %.4f   sharing benefit %+.4f / %+.4f'
          % ('logistic, ' + label, v['y_next'], v['y_season'], bp['y_next'] - v['y_next'],
             bp['y_season'] - v['y_season']), flush=True)
lr_tuned, lr_chosen = tuned('logistic', [c[0] for c in CONFIGS[1:]])
print('  %-44s %.4f / %.4f   sharing benefit %+.4f / %+.4f   chosen: %s'
      % ('logistic, penalty chosen on hold', lr_tuned['y_next'], lr_tuned['y_season'],
         bp['y_next'] - lr_tuned['y_next'], bp['y_season'] - lr_tuned['y_season'], ', '.join(lr_chosen)), flush=True)
xgb_tuned = None
if R['xgboost']:
    for label in XGB_GRID:
        v = fixed('xgboost', label)
        print('  %-44s %.4f / %.4f' % ('XGBoost, ' + label[:34], v['y_next'], v['y_season']), flush=True)
    xgb_tuned, xgb_chosen = tuned('xgboost', list(XGB_GRID))
    print('  %-44s %.4f / %.4f   chosen: %s' % ('XGBoost, configuration chosen on hold', xgb_tuned['y_next'],
                                               xgb_tuned['y_season'], '; '.join(xgb_chosen)), flush=True)

banner('EXPECTED AGAINST MEASURED')
R['expectations'] = {}


def verdict(key, expected, measured, ok):
    R['expectations'][key] = {'expected': expected, 'measured': measured, 'as_expected': bool(ok)}
    print('  %-3s %-13s expected %s\n      %13s measured %s' % (key, 'AS EXPECTED' if ok else 'NOT EXPECTED',
                                                               expected, '', measured), flush=True)


dev = max(abs(R['logistic']['%s | %s' % (PAPER_LR, s['name'])]['val'][k]
              - V70['LogisticRegression'][s['name']]['mean_auc'][k]) for s in SPLITS for k in KEYS)
verdict('R1', 'paper-configuration logistic regression reproduces the stored per-season values',
        'largest difference %.1e' % dev, dev < 1e-9)
cap = sum(R['logistic']['%s | %s' % (PAPER_LR, s['name'])]['fits_at_iteration_cap'] for s in SPLITS)
tot = sum(R['logistic']['%s | %s' % (PAPER_LR, s['name'])]['fits'] for s in SPLITS)
verdict('R2', 'more than half of the paper-configuration fits stop at the 500-iteration cap',
        '%d of %d' % (cap, tot), cap > tot / 2)
paper_lr = fixed('logistic', PAPER_LR)
gain = lr_tuned['y_next'] - paper_lr['y_next']
small = all(float(c.split('=')[1]) <= 0.1 for c in lr_chosen)
verdict('R3', 'hold chooses C <= 0.1 every season and tuning gains 0.000 to 0.030 on y_next',
        'chosen %s; gain %+.4f' % (', '.join(lr_chosen), gain), small and 0.0 <= gain <= 0.030)
share = [bp[k] - lr_tuned[k] for k in KEYS]
verdict('R4', 'BPNet-Linear minus tuned per-site logistic at least +0.010 (y_next) and +0.020 (y_pre)',
        '%+.4f / %+.4f   (against the paper\'s configuration: %+.4f / %+.4f)'
        % (share[0], share[1], bp['y_next'] - paper_lr['y_next'], bp['y_season'] - paper_lr['y_season']),
        share[0] >= 0.010 and share[1] >= 0.020)
if xgb_tuned is not None:
    g5 = xgb_tuned['y_next'] - fixed('xgboost', list(XGB_GRID)[0])['y_next']
    verdict('R5', 'tuned XGBoost gains 0.000 to 0.030 on y_next over the paper\'s configuration', '%+.4f' % g5,
            0.0 <= g5 <= 0.030)
save()
print('\nwrote %s  %s' % (RESULT, stamp()), flush=True)
R['predictions'] = KEEP.report()
print('configurations whose predictions are not on disk (this run and any it resumed): %s'
      % ('; '.join(R.get('predictions_not_kept', [])) or 'none'), flush=True)
save()
