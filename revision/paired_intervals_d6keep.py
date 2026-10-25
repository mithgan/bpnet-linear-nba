"""Paired intervals for the model comparison on the corrected labels (the paper's primary analysis
from 10-23): CB-long, BPNet-PLR and BPNet-MLP each minus BPNet-Linear, pre-game 35 inputs, both
labels, both horizons.

WHY.  §3.3 compares every model with BPNet-Linear (Mithran, 10-23).  The seed-and-season means are
in no_same_game_d6keep[_ep].json; this adds how sure those differences are.  No model is refitted:
every number comes from the per-seed validation predictions those runs stored (pred_store.py).

THE INTERVAL.  Hierarchical bootstrap, B replicates, two sources of error at once:
  players  within each validation season, players are drawn with replacement, every row of a drawn
           player kept (a player drawn twice counts twice); the same draw is used for every model,
           seed, horizon and site in that season, so the comparison is paired
  seeds    each model's three seeds are drawn with replacement, once per replicate, and the same
           draw is used in every season (a seed is one training run per season)
  Each replicate: per season and site, AUC with the row weights; macro AUC over the season's site
  list (the harness rule, fixed from the original rows: at least ten positives, not all positive;
  a site with no positive or no negative in a replicate is skipped); mean over the drawn seeds;
  difference between the two models; mean over the four seasons.  95% percentile interval.
  The weighted AUC sorts each score vector once and counts with weights, ties counted as half.

EXPECTED VALUES, written 2026-10-23 before the first run
  PI1 control.  Unweighted, the AUC routine reproduces the harness macro AUC (sklearn) of every
      stored per-seed prediction to 1e-9.
  PI2 control.  The point estimates equal the season means stored in no_same_game_d6keep.json and
      no_same_game_ep_d6keep.json to 1e-9.
  PI3.  CB-long minus BPNet-Linear at the pre-injury horizon: the interval excludes 0 on both labels
      (point estimates +0.016 original, +0.031 episode).
  NOT PREDICTED: the seven-day intervals; PLR and MLP minus BPNet-Linear.

Run (WSL):  python3 -u paired_intervals_d6keep.py           B = 1000
            python3 -u paired_intervals_d6keep.py --quick   B = 20
REVISION_REPLICATE=B writes an independent copy (the bootstrap draws are seeded, so it must agree).
"""
import glob
import hashlib
import io
import json
import os
import sys
import time

import numpy as np

import stackdump  # noqa: F401
from pred_store import atomic_json
import pred_store

QUICK = '--quick' in sys.argv
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import d6_labels  # noqa: E402

ROOT = '/mnt/c/Users/Mithran/Desktop/Claude_Projects/NBA_Game_Scraper'
DATA = os.path.expanduser('~/nba_data')
OUT = os.path.join(DATA, 'revision')
os.environ.setdefault('BPNET_DATA_DIR', DATA)
os.environ['BPNET_OUTPUT_DIR'] = os.path.join(OUT, 'harness_scratch')
os.environ.setdefault('TQDM_DISABLE', '1')
REP = os.environ.get('REVISION_REPLICATE', '')
NAME = 'paired_intervals_d6keep' + ('_rep' + REP if REP else '')
TAG = NAME + '_quick' if QUICK else NAME
RESULT = os.path.join(OUT, TAG + '.json')
B = 20 if QUICK else 1000
BASE = 'BPNet-Linear'
OTHERS = ['CB-long', 'BPNet-PLR', 'BPNet-MLP']
ARMS = [BASE] + OTHERS
HZ = ['y_next', 'y_season']
NICE = {'y_next': '7-day', 'y_season': 'pre-injury'}
t0 = time.time()


def stamp():
    return '[%.1f min]' % ((time.time() - t0) / 60)


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


frozen = sha(ROOT + '/injury_data/injuries_derived.csv')
assert frozen == sha(os.path.join(DATA, 'injuries_derived.csv')), 'the harness would not read the frozen v1 build'
SRC = io.open(ROOT + '/repo/reference/v70_run.py', encoding='utf-8').read()
CUT = SRC.index("PART = os.path.join(OUTPUT_DIR, 'v70_partial.json')")
G = {'__name__': '__main__', '__file__': ROOT + '/repo/reference/v70_run.py'}
exec(compile(SRC[:CUT], 'v70_definitions', 'exec'), G)
D6 = d6_labels.apply(G, d6_labels.PATHS['d6keep'])           # C1-C3 asserted; G now holds the corrected raw labels
LABELS = {'raw': {'y_next': G['y_next'], 'y_season': G['y_season']},
          'episode': {'y_next': D6['episode'][0], 'y_season': D6['episode'][1]}}
STORES = {'raw': 'no_same_game_d6keep', 'episode': 'no_same_game_ep_d6keep'}
player = G['games']['PLAYER_ID'].values.astype(np.int64)
N = G['N_LABELS']
SUPPORT = G['MIN_VAL_SUPPORT']
SEASONS = [sp['name'] for sp in G['VAL_SCHEDULE']]


def load_arm(store, arm, season):
    pat = os.path.join(OUT, 'predictions', store, '%s_pre-game_35_%s__*.npz' % (arm.replace(' ', '_'), season))
    files = glob.glob(pat)
    assert len(files) == 1, 'expected one stored file for %s, found %d' % (pat, len(files))
    meta, rows, per_seed = pred_store.load(files[0])
    return np.asarray(rows), per_seed


def prep(score, y):
    """Sorted order, tie groups and positives, so a weighted AUC is two bincounts."""
    order = np.argsort(score, kind='mergesort')
    s = score[order]
    grp = np.concatenate([[0], np.cumsum(s[1:] != s[:-1])]).astype(np.int64)
    return order, grp, int(grp[-1]) + 1, (y[order] > 0)


def wauc(pre, w):
    order, grp, ng, pos = pre
    ws = w[order]
    wp = np.bincount(grp, weights=ws * pos, minlength=ng)
    wn = np.bincount(grp, weights=ws * ~pos, minlength=ng)
    P, Q = wp.sum(), wn.sum()
    if P <= 0 or Q <= 0:
        return np.nan
    return float((wp * (np.cumsum(wn) - wn + 0.5 * wn)).sum() / (P * Q))


R = {'meta': {'script': 'revision/paired_intervals_d6keep.py', 'B': B, 'quick': QUICK, 'frozen_injuries_sha256': frozen,
              'labels': 'd6keep (corrected, primary from 10-23)', 'inputs': 'pre-game 35', 'base': BASE,
              'd6_counts': D6['counts']},
     'results': {}, 'controls': {}}
pi1, pi2 = 0.0, 0.0
for lab in ('raw', 'episode'):
    stored = json.load(open(os.path.join(OUT, STORES[lab] + '.json')))['runs']
    # per season: macro[b, arm, seed, hz]; the original (unweighted) per-seed macros
    MAC = np.full((len(SEASONS), B, len(ARMS), 3, len(HZ)), np.nan)
    ORIG = np.full((len(SEASONS), len(ARMS), 3, len(HZ)), np.nan)
    for si, season in enumerate(SEASONS):
        rows0 = None
        preds = {}
        for arm in ARMS:
            rows, per_seed = load_arm(STORES[lab], arm, season)
            assert len(per_seed) == 3, '%s %s: %d seeds stored' % (arm, season, len(per_seed))
            if rows0 is None:
                rows0 = rows
            assert np.array_equal(rows, rows0), 'models scored different rows'
            preds[arm] = per_seed
        _, pinv = np.unique(player[rows0], return_inverse=True)
        n_p = int(pinv.max()) + 1
        PRE = {}
        for hi, hz in enumerate(HZ):
            y = LABELS[lab][hz][rows0]
            sites = [i for i in range(N) if SUPPORT <= y[:, i].sum() < len(y)]
            for ai, arm in enumerate(ARMS):
                for k in range(3):
                    p = np.asarray(preds[arm][k][hi])
                    PRE[(ai, k, hi)] = [prep(p[:, i], y[:, i]) for i in sites]
                    ones = np.ones(len(rows0))
                    mine = float(np.nanmean([wauc(pr, ones) for pr in PRE[(ai, k, hi)]]))
                    harness = G['macro_auc'](y, p)
                    pi1 = max(pi1, abs(mine - harness))
                    ORIG[si, ai, k, hi] = mine
        rng = np.random.default_rng(20261023 + 1000 * (lab == 'episode') + si)
        for b in range(B):
            w = np.bincount(rng.integers(0, n_p, n_p), minlength=n_p)[pinv].astype(np.float64)
            for key, pres in PRE.items():
                ai, k, hi = key
                MAC[si, b, ai, k, hi] = np.nanmean([wauc(pr, w) for pr in pres])
        print('  %s %s: %d rows, %d players, bootstrap done  %s' % (lab, season, len(rows0), n_p, stamp()), flush=True)
    srng = np.random.default_rng(777 + (lab == 'episode'))
    seed_draw = srng.integers(0, 3, size=(B, len(ARMS), 3))
    for hi, hz in enumerate(HZ):
        base_i = ARMS.index(BASE)
        for oi, other in enumerate(OTHERS):
            ai = ARMS.index(other)
            point_season = ORIG[:, ai, :, hi].mean(1) - ORIG[:, base_i, :, hi].mean(1)
            point = float(point_season.mean())
            ref = [stored['%s | pre-game 35' % other][s]['mean_auc'][hz] - stored['%s | pre-game 35' % BASE][s]['mean_auc'][hz]
                   for s in SEASONS]
            pi2 = max(pi2, abs(point - float(np.mean(ref))))
            reps = np.empty(B)
            for b in range(B):
                a = np.take_along_axis(MAC[:, b, ai, :, hi], seed_draw[b, ai][None, :], axis=1).mean(1)
                c = np.take_along_axis(MAC[:, b, base_i, :, hi], seed_draw[b, base_i][None, :], axis=1).mean(1)
                reps[b] = float(np.mean(a - c))
            lo, hi_ = np.percentile(reps, [2.5, 97.5])
            R['results'].setdefault(lab, {}).setdefault(hz, {})['%s minus %s' % (other, BASE)] = {
                'point': point, 'ci95': [float(lo), float(hi_)], 'bootstrap_sd': float(reps.std(ddof=1)),
                'share_above_zero': float((reps > 0).mean()), 'per_season_point': [float(x) for x in point_season]}
            print('  %-8s %-10s %-26s %+.4f  (%+.4f to %+.4f)  share > 0 %.3f'
                  % (lab, NICE[hz], other + ' minus ' + BASE, point, lo, hi_, (reps > 0).mean()), flush=True)
    atomic_json(RESULT, R, indent=1, default=float)

R['controls'] = {'PI1_max_abs_dev_vs_harness_macro': pi1, 'PI2_max_abs_dev_vs_stored_means': pi2}
E = {}
E['PI1'] = (pi1 <= 1e-9, 'weighted AUC with unit weights equals the harness macro AUC to 1e-9', '%.2e' % pi1)
E['PI2'] = (pi2 <= 1e-9, 'point estimates equal the stored season means to 1e-9', '%.2e' % pi2)
c3 = [R['results'][lab]['y_season']['CB-long minus BPNet-Linear']['ci95'] for lab in ('raw', 'episode')]
E['PI3'] = (all(lo > 0 for lo, _ in c3), 'CB-long minus BPNet-Linear, pre-injury: interval excludes 0 on both labels',
            '; '.join('(%+.4f, %+.4f)' % tuple(c) for c in c3))
R['expectations'] = {k: {'as_expected': bool(v[0]), 'expected': v[1], 'measured': v[2]} for k, v in E.items()}
print('\nEXPECTED AGAINST MEASURED')
for k, v in R['expectations'].items():
    print('  %-4s %-13s expected %s\n       %13s measured %s' % (k, 'AS EXPECTED' if v['as_expected'] else 'NOT EXPECTED',
                                                                v['expected'], '', v['measured']), flush=True)
atomic_json(RESULT, R, indent=1, default=float)
print('\nwrote %s  %s' % (RESULT, stamp()), flush=True)
