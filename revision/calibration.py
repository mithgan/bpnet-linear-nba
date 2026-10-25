"""Convergence revision, Task E: calibration, precision-recall and decision curves.

Referee 1: "Given 1-2% base rates and a macro average over a part set that varies by split, add
PR-AUC, calibration, and decision-curve analysis."

WHY RAW OUTPUTS CANNOT BE USED AS PROBABILITIES.  BPNet-Linear is trained with a positive-class
weight of negatives/positives computed separately for each site, so its output at site s is
inflated by about log(neg_s/pos_s) on the logit scale: a different amount at every site.  That
does not touch macro AUC, which is computed within site, but it makes the raw output useless as
a probability and distorts any metric that pools sites.  CB-long carries one global weight.
Every probability-scale number below is therefore reported for three versions of a model:
  raw              as trained
  offset removed   the known weight subtracted on the logit scale (no data used)
  recalibrated     logit(p) = a_site + b * logit(raw), fitted on the HOLD season only (the last
                   training season, which the model did not train on) and applied to validation.
                   One slope shared by all sites, one intercept per site.
The unweighted GLM of Task A never had a weight and is reported as fitted.  The reference with
no skill is each site's training base rate.

INPUT SETS.  "all 145" is the paper's.  "pre-game 35" removes the 110 columns that describe the
target game (feature_timing.json).  A decision can only be taken on information available when
it is taken, so decision curves are read from the pre-game set; the all-145 curves are printed
beside them and are contaminated by the outcome wherever an injury happened during the game.
Decision curves are for y_next only: y_pre marks the last game before an absence, which is known
only afterwards, so there is no decision that label could inform.

UNITS.  A cell is one (player-game, site).  Site "Other" is excluded from every number here: it
has 0 to 7 positive cells per training window and is never in macro AUC.  The decision curve is
also given per player-game, for "an absence at any site within seven days".

EXPECTED VALUES, written before the first run
  C1 determinism.  Training BPNet-Linear twice with the same seed gives identical validation
     predictions, which is what lets hold-season predictions be taken from a second call.
  C2 raw BPNet-Linear predicts a mean probability above 0.2 where the observed rate is about
     0.4%, and has a worse Brier score than the base-rate reference.
  C3 after recalibration on hold, mean predicted over observed is between 0.75 and 1.33 on every
     validation season for BPNet-Linear and CB-long (y_next), and the calibration slope is
     between 0.8 and 1.2.
  C4 the unweighted GLM, with no recalibration, has a ratio between 0.75 and 1.33 and a slope
     between 0.7 and 1.1 (a slope under 1 is the signature of overfitting).
  C5 Brier skill against the site base rate is between 0.000 and 0.030 for every calibrated arm
     on y_next: at a 0.4% base rate even a useful ranking moves the Brier score very little.
  C6 macro PR-AUC is between 2 and 8 times the prevalence for the all-145 arms.
  C7 with pre-game inputs, net benefit per cell exceeds both "act on everyone" and "act on no
     one" at thresholds from 0.5% to 2%, and the advantage is gone by 5%.

LABEL (added 2026-10-19).  --label episode swaps both targets for the episode-aware label of
episode_label.py before anything is fitted (the per-player-game decision curve then reads "an
episode starting at any site within seven days").  Own result file and store (calibration_ep).
The printed BPNet-Linear control compares with no_same_game_ep.json's "all 145" fits instead of
the paper's stored values.  C1-C7 keep their statements on that label; they were written for the
raw label and are not separately predicted for it.

Run (WSL):  python3 -u calibration.py           everything
            python3 -u calibration.py --quick   last split, one seed
            python3 -u calibration_ep.py        the same on the episode label
"""
import gc as pygc
import hashlib
import io
import json
import os
import shutil
import sys
import time

import fresh_process

fresh_process.supervise()   # from here on this is a worker process: see fresh_process.py

import numpy as np  # noqa: E402
from scipy.stats import rankdata  # noqa: E402

import stackdump  # noqa: E402,F401  (kill -USR1 <pid> prints where the run is)
from pred_store import PredStore, atomic_json, code_covers, code_id  # noqa: E402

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
sys.path.insert(0, HERE)
import glm_core as gc  # noqa: E402
import episode_label  # noqa: E402

ROOT = '/mnt/c/Users/Mithran/Desktop/Claude_Projects/NBA_Game_Scraper'
DATA = os.path.expanduser('~/nba_data')
OUT = os.path.join(DATA, 'revision')
os.makedirs(OUT, exist_ok=True)
os.environ.setdefault('BPNET_DATA_DIR', DATA)
os.environ['BPNET_OUTPUT_DIR'] = os.path.join(OUT, 'harness_scratch')
os.environ.setdefault('TQDM_DISABLE', '1')
# REVISION_REPLICATE=B in the environment: a second, independent run of the same fits, with its
# own result file and prediction store, to be compared with the first bit for bit
# (compare_replicates.py).  Nothing else about the run changes.
REP = os.environ.get('REVISION_REPLICATE', '')
NAME = 'calibration' + ('_ep' if EPISODE else '') + ('_' + LABELS_SRC if D6 else '') + ('_rep' + REP if REP else '')
TAG = NAME + '_quick' if QUICK else NAME
THRESHOLDS = [0.001, 0.002, 0.005, 0.01, 0.02, 0.03, 0.05]
ALIAS_TOL = 2e-3          # the same as glm_refit.py, so the GLM arm here is the same fit as Task A's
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
assert int(G['y_next'].sum()) == 12835 and int(G['y_season'].sum()) == 5123
if D6:
    import d6_labels                                    # asserts C1-C3, then rebinds labels and history
    _D6 = d6_labels.apply(G, d6_labels.PATHS[LABELS_SRC])
    if EPISODE:
        G['y_next'], G['y_season'] = _D6['episode']
    EP_COUNTS = _D6['counts']
else:
    EP_COUNTS = episode_label.apply(G) if EPISODE else None     # asserts E1-E3, then rebinds both labels

games, N = G['games'], G['N_LABELS']
TABN = list(G['feature_cols'])
n_games = len(games)
LABELS = {'y_next': G['y_next'], 'y_season': G['y_season']}
NICE = {'y_next': 'y_next', 'y_season': 'y_pre'}
LABS = list(LABELS)
assert n_games == 175349 and n_games * N == 3156282 and G['TAB_DIM'] == 145
if not D6:
    assert (int(LABELS['y_next'].sum()), int(LABELS['y_season'].sum())) == ((9573, 3564) if EPISODE else (12835, 5123))
OTHER = G['BODY_PART_TO_ID']['Other']
SITES17 = np.array([i for i in range(N) if i != OTHER])
TAB_FULL = G['tab_X'].copy()
tab64 = TAB_FULL.astype(np.float64)
ic64, dl64 = G['inj_count_log'].astype(np.float64), G['days_log'].astype(np.float64)
TIMING = json.load(io.open(os.path.join(HERE, 'feature_timing.json')))
assert TIMING['bytes'] == os.path.getsize(os.path.join(DATA, 'game_level_stats_2015_2025.csv'))
pre_idx = np.array(sorted(TABN.index(c) for c in TIMING['pre_game']))
assert len(pre_idx) == 35
FEATURE_SETS = {'all 145': np.arange(145), 'pre-game 35': pre_idx}
V70 = json.load(io.open(ROOT + '/repo/reference/v70_table2.json'))['results']
if EPISODE:   # the same fits on the episode label are no_same_game_ep's "all 145" arm, same layout
    _ep = os.path.join(OUT, 'no_same_game_ep.json')
    V70 = {'BPNet-Linear': json.load(open(_ep))['runs']['BPNet-Linear | all 145']} if os.path.exists(_ep) else {}
if D6:        # no stored reference fit on the corrected labels for the all-145 arm
    V70 = {}

SPLITS = []
for sp in G['VAL_SCHEDULE']:
    inner, hold, vl = G['split_idx'](sp)
    SPLITS.append({'name': sp['name'], 'inner': inner, 'hold': hold, 'val': vl})
if QUICK:
    SPLITS = SPLITS[-1:]
SEEDS_N = G['SEEDS_NEURAL'][:1] if QUICK else G['SEEDS_NEURAL']
SEEDS_T = G['SEEDS_TREE'][:1] if QUICK else G['SEEDS_TREE']
print('CONTROL panel 175,349 games; every number below is over the 17 sites other than "Other" '
      '(cells per validation season = rows x 17)  %s' % stamp(), flush=True)


# ------------------------------------------------------------------ helpers
def logit(p):
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-7, 1 - 1e-7)
    return np.log(p) - np.log1p(-p)


def expit(z):
    return 0.5 * (1.0 + np.tanh(0.5 * z))


def site_pos_weight(y):
    return (len(y) - y.sum(0)) / np.maximum(y.sum(0), 1)


def auc_rank(y, s):
    pos = y > 0
    n1, n0 = int(pos.sum()), int((~pos).sum())
    if n1 == 0 or n0 == 0:
        return np.nan
    return (rankdata(s)[pos].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0)


def average_precision(y, s):
    order = np.argsort(-s, kind='mergesort')
    hit = (y[order] > 0).astype(np.float64)
    tp = np.cumsum(hit)
    # ties: evaluate precision only at the last cell of each run of equal scores
    last = np.r_[s[order][1:] != s[order][:-1], True]
    tp_l, n_l = tp[last], (np.arange(len(y)) + 1)[last]
    gained = np.diff(np.r_[0.0, tp_l])
    return float((gained * tp_l / n_l).sum() / max(hit.sum(), 1))


def recalibrate(z_hold, y_hold, z_val):
    """logit(p) = a_site + b * z, fitted on hold cells of the 17 scored sites.  "Other" is given
    weight zero so its cells cannot move the shared slope: its raw logits include dozens at the
    clip, because one prior injury there is fifty standard deviations of its history input.  A
    site with no intercept (Other, or any site with no hold events) keeps its input z."""
    w = np.ones(y_hold.shape)
    w[:, OTHER] = 0.0
    res = gc.fit(np.zeros((len(z_hold), 0)), z_hold[:, :, None], y_hold, w=w)
    assert res['converged'] and not res['active'][OTHER]
    out = gc.linpred(np.zeros((len(z_val), 0)), z_val[:, :, None], res['beta'], res['active'])
    out[:, ~res['active']] = z_val[:, ~res['active']]
    return out, float(res['beta'][0])


def slope_intercept(y, z):
    """Logistic recalibration of the pooled cells: intercept and slope of logit(P(y)) on z."""
    b = np.array([logit(y.mean()), 0.0])
    X = np.column_stack([np.ones(len(z)), z])

    def ll(v):
        return float((y * (X @ v) - np.logaddexp(0.0, X @ v)).sum())

    # The events sit in the few percent of cells with a prior injury, so a full Newton step from
    # slope 0 overshoots several-fold and the plain iteration diverges on some seasons.  Each
    # step is halved until the log-likelihood does not fall.
    for _ in range(100):
        mu = expit(X @ b)
        step = np.linalg.solve((X * (mu * (1 - mu))[:, None]).T @ X, X.T @ (y - mu))
        t, cur = 1.0, ll(b)
        while t > 1e-8 and ll(b + t * step) < cur:
            t *= 0.5
        b = b + t * step
        if np.abs(t * step).max() < 1e-10:
            break
    else:
        raise RuntimeError('slope_intercept did not converge')
    return float(b[0]), float(b[1])


def metrics(y, z, base_logit, sites_auc, with_curve):
    """All probability-scale metrics for one score matrix z (logits) on the 17 sites."""
    y17, z17, b17 = y[:, SITES17].astype(np.float64), z[:, SITES17], base_logit[SITES17]
    p = expit(z17)
    yf, pf = y17.reshape(-1), p.reshape(-1)
    prev = yf.mean()
    ref = np.tile(expit(b17), (len(y17), 1)).reshape(-1)
    brier, brier_ref = float(((pf - yf) ** 2).mean()), float(((ref - yf) ** 2).mean())
    edges = np.quantile(pf, np.linspace(0, 1, 11))
    which = np.clip(np.searchsorted(edges, pf, side='right') - 1, 0, 9)
    table, rel, res_ = [], 0.0, 0.0
    for k in range(10):
        m = which == k
        if not m.any():
            continue
        table.append({'n': int(m.sum()), 'mean_predicted': float(pf[m].mean()), 'observed': float(yf[m].mean())})
        rel += m.mean() * (pf[m].mean() - yf[m].mean()) ** 2
        res_ += m.mean() * (yf[m].mean() - prev) ** 2
    top = pf >= np.quantile(pf, 0.99)
    a, b = slope_intercept(yf, logit(pf))
    ap = [average_precision(y[:, i], z[:, i]) for i in sites_auc]
    lift = [average_precision(y[:, i], z[:, i]) / y[:, i].mean() for i in sites_auc]
    out = {'cells': int(len(yf)), 'positives': int(yf.sum()), 'prevalence': float(prev),
           'mean_predicted': float(pf.mean()), 'predicted_over_observed': float(pf.mean() / prev),
           'calibration_intercept': a, 'calibration_slope': b,
           'brier': brier, 'brier_reference': brier_ref, 'brier_skill': 1.0 - brier / brier_ref,
           'reliability': float(rel), 'resolution': float(res_), 'uncertainty': float(prev * (1 - prev)),
           'deciles': table,
           'top_1pct': {'n': int(top.sum()), 'mean_predicted': float(pf[top].mean()), 'observed': float(yf[top].mean())},
           'macro_auc': float(np.mean([auc_rank(y[:, i], z[:, i]) for i in sites_auc])),
           'macro_pr_auc': float(np.mean(ap)), 'macro_pr_auc_over_prevalence': float(np.mean(lift)),
           'n_sites': len(sites_auc)}
    if with_curve:
        any_y = (y17.sum(1) > 0).astype(np.float64)
        any_p = 1.0 - np.prod(1.0 - p, axis=1)
        out['net_benefit'] = {}
        for unit, yy, pp in (('cell', yf, pf), ('player_game_any_site', any_y, any_p)):
            rows = []
            for t in THRESHOLDS:
                act = pp >= t
                w = t / (1 - t)
                rows.append({'threshold': t, 'model': float((yy[act].sum() - w * (act.sum() - yy[act].sum())) / len(yy)),
                             'act_on_all': float(yy.mean() - w * (1 - yy.mean())), 'share_acted_on': float(act.mean())})
            out['net_benefit'][unit] = rows
    return out


def average(list_of_metrics):
    """Mean over seeds of every scalar; tables are averaged entry by entry.  Each seed's own value
    of every scalar is kept beside the mean under 'per_seed' (with, where there is a decision
    curve, its net benefit at each threshold): the verdicts at the end test bounds on the seed
    mean, and a mean of three seeds near a bound says little without the three."""
    def merge(vals):
        v0 = vals[0]
        if isinstance(v0, dict):
            return {k: merge([v[k] for v in vals]) for k in v0}
        if isinstance(v0, list):
            return [merge([v[i] for v in vals]) for i in range(len(v0))] if all(len(v) == len(v0) for v in vals) else v0
        return float(np.mean(vals))
    out = merge(list_of_metrics)
    out['per_seed'] = []
    for m in list_of_metrics:
        one = {k: v for k, v in m.items() if isinstance(v, (int, float))}
        if 'net_benefit' in m:
            one['net_benefit_model'] = {unit: [row['model'] for row in rows] for unit, rows in m['net_benefit'].items()}
        out['per_seed'].append(one)
    return out


R = {'meta': {'script': 'revision/calibration.py', 'quick': QUICK, 'frozen_injuries_sha256': frozen,
              'splits': [s['name'] for s in SPLITS], 'seeds_neural': list(SEEDS_N), 'seeds_tree': list(SEEDS_T),
              'sites': '17 (Other excluded)', 'thresholds': THRESHOLDS,
              'recalibration': 'logit(p) = a_site + b*logit(raw), fitted on the hold season, applied to validation'},
     'results': {}, 'expectations': {}}


def save():
    atomic_json(os.path.join(OUT, TAG + '.json'), R, indent=1, default=float)


# ------------------------------------------------------------------ C1: determinism of the trainer
s0 = SPLITS[-1]
_a = G['train_neural_one'](SEEDS_N[0], s0['inner'], s0['hold'], s0['val'], 'linear')
_b = G['train_neural_one'](SEEDS_N[0], s0['inner'], s0['hold'], s0['val'], 'linear')
DETERMINISM = float(max(np.abs(_a[0] - _b[0]).max(), np.abs(_a[1] - _b[1]).max()))
print('CONTROL two identical BPNet-Linear trainings differ by at most %.1e in any prediction  %s'
      % (DETERMINISM, stamp()), flush=True)
del _a, _b

# ================================================================== the fits, one process per block
# WHY THIS IS NOT ONE LOOP.  A block is one input set in one validation season: BPNet-Linear
# trained twice per seed (to predict validation and hold) and CB-long once per seed and label.
# On 13 October the smoke test hung once in three passes at the first CB-long fit of its SECOND
# block: one thread of CatBoost's pool busy, the main thread asleep, the GPU idle, while the same
# fit alone takes nine seconds.  The harness's neural trainer starts two data-loader worker
# processes per pass over the data, so from the second block on every BPNet training forks a
# process that already holds CatBoost's thread pool; forking a process with live threads is a
# standard source of hangs that come and go.  That is a suspicion, not a finding (no stack was
# ever seen), so neither the harness nor any setting is changed.  What changes is where the
# process boundaries are, which cannot move a number: every fit's predictions are kept as they
# are made (pred_store.py), and after a block's fits this worker process ends and its supervisor
# starts a fresh one (fresh_process.py).  The next process finds that block stored and fits the
# next one; the last finds them all stored, trains nothing, and computes everything below from
# the files.
# A fit is replaced by a stored file only when the fingerprint is the same (harness file, model,
# seeds, the three row sets, and every input and label array as it stands in the harness at
# that moment).  A smoke test empties its own store first, so it always tests the fits.
CONTINUED = '--continued' in sys.argv
KEEP = PredStore(OUT, NAME, QUICK, sha(ROOT + '/repo/reference/v70_run.py'))
if QUICK and not CONTINUED:
    shutil.rmtree(KEEP.dir, ignore_errors=True)
BEFORE = fresh_process.processes_before()
# THE PROPERTY THE CHAIN EXISTS FOR, stated so that it cannot be lost by reordering: within one
# process no BPNet training (which forks data-loader workers) may follow a CatBoost fit (which
# leaves a thread pool behind).  fits_of_block raises rather than do it.
TRAINED = {'catboost': False}
HANDED_OVER = os.path.join(KEEP.dir, 'handed_over.txt')


def fits_of_block(fs, s):
    """(bp_val, bp_hold, cb_val, cb_hold, made): each of the first four a list with one
    (y_next, y_pre) pair per seed; `made` says whether anything had to be fitted here.  The
    harness must already hold this input set's columns."""
    name, inner, hold, vl = s['name'], s['inner'], s['hold'], s['val']
    made = False
    # BPNet-Linear: the same model called twice, once to predict validation and once hold
    out = []
    for what, rows in (('validation', vl), ('hold', hold)):
        arm = 'BPNet-Linear | %s | %s' % (fs, what)
        fit_id = KEEP.fit_id(G, 'linear', SEEDS_N, inner, hold, rows, extra=FIT_CODE)
        got = KEEP.get(arm, name, rows, fit_id)
        if got is None:
            if TRAINED['catboost']:
                raise RuntimeError('a BPNet training would follow a CatBoost fit in the same process (%s, %s, %s): '
                                   'that is the configuration that hung on 13 October; each block is meant to be '
                                   'fitted by its own worker process' % (fs, name, what))
            got = [G['train_neural_one'](seed, inner, hold, rows, 'linear') for seed in SEEDS_N]
            KEEP.put(arm, name, rows, got, seeds=SEEDS_N, fit=fit_id)
            made = True
        out.append(got)
    bp_val, bp_hold = out
    # CB-long: one fit predicts both seasons, so the two stored files carry one fingerprint and
    # are used only together
    cb_fit_id = KEEP.fit_id(G, 'CB-long', SEEDS_T, inner, hold, vl, extra=FIT_CODE)
    cb_val = KEEP.get('CB-long | %s | validation' % fs, name, vl, cb_fit_id)
    cb_hold = KEEP.get('CB-long | %s | hold' % fs, name, hold, cb_fit_id)
    if cb_val is None or cb_hold is None:
        TRAINED['catboost'] = True
        Xin, Xho, Xvl = G['long_X'](inner), G['long_X'](hold), G['long_X'](vl)
        sw = np.repeat(G['sample_weights'][inner], N)
        cb_val, cb_hold = [], []
        for seed in SEEDS_T:
            pv, ph = [], []
            for Y in LABELS.values():
                clf = G['cb_fit'](Xin, Y[inner].reshape(-1), sw, Xho, Y[hold].reshape(-1), seed)
                pv.append(clf.predict_proba(Xvl)[:, 1].reshape(len(vl), N))
                ph.append(clf.predict_proba(Xho)[:, 1].reshape(len(hold), N))
            cb_val.append(pv)
            cb_hold.append(ph)
        del Xin, Xho, Xvl, sw
        pygc.collect()
        KEEP.put('CB-long | %s | validation' % fs, name, vl, cb_val, seeds=SEEDS_T, fit=cb_fit_id)
        KEEP.put('CB-long | %s | hold' % fs, name, hold, cb_hold, seeds=SEEDS_T, fit=cb_fit_id)
        made = True
    return bp_val, bp_hold, cb_val, cb_hold, made


# how the fits are assembled is this script's doing, so it is part of every fingerprint: an edit
# to fits_of_block (or to a function of this script it calls, or a constant it reads) is answered
# with new fits, never with files the old code wrote.  What the hash did and did not cover goes
# into the result file.
R['meta']['fit_code_covers'] = code_covers(fits_of_block)     # taken first: FIT_CODE is not yet a name it can see
FIT_CODE = code_id(fits_of_block)


def block_is_stored(fs, s):
    return all(KEEP.has('%s | %s | %s' % (m, fs, what), s['name']) for m in ('BPNet-Linear', 'CB-long')
               for what in ('validation', 'hold'))


for fs, cols in FEATURE_SETS.items():
    G['tab_X'] = np.ascontiguousarray(TAB_FULL[:, cols])
    G['TAB_DIM'] = len(cols)
    try:
        for s in SPLITS:
            failed_writes = len(KEEP.not_kept)
            made = fits_of_block(fs, s)[-1]
            if not made:
                continue
            here = '%s | %s' % (fs, s['name'])
            if len(KEEP.not_kept) > failed_writes or not block_is_stored(fs, s):
                # Here, and only here, keeping the predictions is not an extra: the next process
                # needs the files.  Carrying on in this process would mean a BPNet training after
                # a CatBoost fit, which fits_of_block refuses.  So stop, and say why.
                raise RuntimeError('the fits of %s were made but could not all be written to %s (see PREDICTIONS NOT '
                                   'KEPT above); nothing already stored is lost, and starting the script again '
                                   'continues from the last block that was written' % (here, KEEP.dir))
            if CONTINUED and os.path.exists(HANDED_OVER) and io.open(HANDED_OVER).read() == here:
                # the worker before this one stored exactly this block and handed over; if its files
                # do not carry the fingerprint computed here, fingerprints differ between processes
                # and the chain would refit the same block for ever
                raise RuntimeError('the block the previous worker stored (%s) was fitted again: the fingerprint is '
                                   'not the same in two processes' % here)
            print('  fitted and stored: %s  %s' % (here, stamp()), flush=True)
            print('  a fresh process takes over from here (%d before it)' % (BEFORE + 1), flush=True)
            with io.open(HANDED_OVER, 'w') as f:
                f.write(here)
            fresh_process.hand_over()
    finally:
        G['tab_X'], G['TAB_DIM'] = TAB_FULL, 145
print('CONTROL the fits of every block are in hand; processes before this one: %d  %s' % (BEFORE, stamp()),
      flush=True)

# ================================================================== main loop
for fs, cols in FEATURE_SETS.items():
    G['tab_X'] = np.ascontiguousarray(TAB_FULL[:, cols])
    G['TAB_DIM'] = len(cols)
    R['results'][fs] = {}
    try:
        for s in SPLITS:
            name, inner, hold, vl = s['name'], s['inner'], s['hold'], s['val']
            banner('%s   %s   %s' % (fs, name, stamp()))
            bp_val, bp_hold, cb_val, cb_hold, made = fits_of_block(fs, s)
            if made:
                print('  (fitted in this process: no stored file carried the fingerprint)', flush=True)
            if fs == 'all 145' and not QUICK and 'BPNet-Linear' in V70:
                dev = max(abs(G['macro_auc'](Y[vl], v[k]) - V70['BPNet-Linear'][name]['per_seed'][j][lab])
                          for j, v in enumerate(bp_val) for k, (lab, Y) in enumerate(LABELS.items()))
                print('  BPNet-Linear against %s: largest difference %.1e'
                      % ('no_same_game_ep.json (same fits)' if EPISODE else "the paper's stored per-seed values", dev))
            # unweighted GLM on the same inner rows
            Tz, _, _ = gc.standardise(tab64[inner][:, cols], tab64[:, cols])
            kept, _, _ = gc.aliased_columns(tab64[inner][:, cols], [TABN[j] for j in cols], tol=ALIAS_TOL)
            H = np.empty((n_games, N, 2))
            for k, raw in enumerate((ic64, dl64)):
                m_, s_ = raw[inner].mean(0), raw[inner].std(0)
                H[:, :, k] = (raw - m_) / np.where(s_ > 0, s_, 1.0)
            print('  models trained %s' % stamp(), flush=True)

            for li, (lab, Y) in enumerate(LABELS.items()):
                yv, yh = Y[vl], Y[hold]
                sites_auc = [i for i in SITES17 if G['MIN_VAL_SUPPORT'] <= yv[:, i].sum() < len(yv)]
                base = logit(np.clip(Y[inner].mean(0), 1e-7, None))
                curve = lab == 'y_next'
                arms = {'site base rate (no inputs)': metrics(yv, np.tile(base, (len(vl), 1)), base, sites_auc, curve)}

                off_site = np.log(site_pos_weight(Y[inner]))
                raw, off, rec, slopes = [], [], [], []
                for v, h in zip(bp_val, bp_hold):
                    zv, zh = logit(v[li]), logit(h[li])
                    raw.append(metrics(yv, zv, base, sites_auc, curve))
                    off.append(metrics(yv, zv - off_site, base, sites_auc, curve))
                    zc, b = recalibrate(zh, yh, zv)
                    rec.append(metrics(yv, zc, base, sites_auc, curve))
                    slopes.append(b)
                arms['BPNet-Linear, raw'] = average(raw)
                arms['BPNet-Linear, offset removed'] = average(off)
                arms['BPNet-Linear, recalibrated on hold'] = average(rec)
                arms['BPNet-Linear, recalibrated on hold']['recalibration_slope'] = float(np.mean(slopes))

                yi = Y[inner].reshape(-1)
                off_global = np.log((len(yi) - yi.sum()) / max(yi.sum(), 1))
                raw, off, rec, slopes = [], [], [], []
                for v, h in zip(cb_val, cb_hold):
                    zv, zh = logit(v[li]), logit(h[li])
                    raw.append(metrics(yv, zv, base, sites_auc, curve))
                    off.append(metrics(yv, zv - off_global, base, sites_auc, curve))
                    zc, b = recalibrate(zh, yh, zv)
                    rec.append(metrics(yv, zc, base, sites_auc, curve))
                    slopes.append(b)
                arms['CB-long, raw'] = average(raw)
                arms['CB-long, offset removed'] = average(off)
                arms['CB-long, recalibrated on hold'] = average(rec)
                arms['CB-long, recalibrated on hold']['recalibration_slope'] = float(np.mean(slopes))

                res, used, removed = gc.fit_estimable(Tz[inner][:, kept], H[inner], Y[inner],
                                                      [TABN[cols[j]] for j in kept])
                eta = gc.linpred(Tz[vl][:, kept][:, used], H[vl], res['beta'], res['active'])
                eta[:, ~res['active']] -= 30.0
                arms['GLM unweighted, as fitted'] = metrics(yv, eta, base, sites_auc, curve)
                arms['GLM unweighted, as fitted']['not_estimable'] = [r['name'] for r in removed]

                R['results'][fs].setdefault(name, {})[lab] = arms
                print('  %-6s %-36s %7s %8s %7s %9s %8s %8s %8s' % (NICE[lab], 'arm', 'pred/obs', 'slope',
                                                                    'Brier', 'skill', 'ROC AUC', 'PR AUC', 'x prev'))
                for arm, m in arms.items():
                    print('  %-6s %-36s %7.2f %8.2f %7.4f %+9.4f %8.4f %8.4f %8.1f'
                          % ('', arm, m['predicted_over_observed'], m['calibration_slope'], m['brier'],
                             m['brier_skill'], m['macro_auc'], m['macro_pr_auc'], m['macro_pr_auc_over_prevalence']),
                          flush=True)
            save()
            del bp_val, bp_hold, cb_val, cb_hold, Tz, H
            pygc.collect()
    finally:
        G['tab_X'], G['TAB_DIM'] = TAB_FULL, 145


# ================================================================== summaries
def mean_over_splits(fs, lab, arm, key):
    return float(np.mean([R['results'][fs][s['name']][lab][arm][key] for s in SPLITS]))


ARMS = list(R['results']['all 145'][SPLITS[0]['name']]['y_next'])
for fs in FEATURE_SETS:
    for lab in LABS:
        banner('%s   %s   mean over %d validation seasons' % (fs, NICE[lab], len(SPLITS)))
        print('  %-36s %8s %8s %8s %9s %8s %8s %8s' % ('arm', 'pred/obs', 'slope', 'Brier', 'skill', 'ROC AUC',
                                                        'PR AUC', 'x prev'))
        for arm in ARMS:
            v = [mean_over_splits(fs, lab, arm, k) for k in ('predicted_over_observed', 'calibration_slope', 'brier',
                                                             'brier_skill', 'macro_auc', 'macro_pr_auc',
                                                             'macro_pr_auc_over_prevalence')]
            print('  %-36s %8.2f %8.2f %8.4f %+9.4f %8.4f %8.4f %8.1f' % (arm, *v), flush=True)

for fs in FEATURE_SETS:
    for unit in ('cell', 'player_game_any_site'):
        banner('NET BENEFIT x 1000, y_next, %s, unit = %s   (model minus the better of act-on-all and act-on-none)'
               % (fs, unit))
        print('  %-36s %s' % ('arm', ' '.join('%8.1f%%' % (100 * t) for t in THRESHOLDS)))
        for arm in ARMS:
            adv = []
            for k in range(len(THRESHOLDS)):
                nb = np.mean([R['results'][fs][s['name']]['y_next'][arm]['net_benefit'][unit][k]['model'] for s in SPLITS])
                al = np.mean([R['results'][fs][s['name']]['y_next'][arm]['net_benefit'][unit][k]['act_on_all']
                              for s in SPLITS])
                adv.append(1000 * (nb - max(al, 0.0)))
            print('  %-36s %s' % (arm, ' '.join('%+9.3f' % x for x in adv)), flush=True)

# ================================================================== expected against measured
banner('EXPECTED AGAINST MEASURED')


def verdict(key, expected, measured, ok):
    R['expectations'][key] = {'expected': expected, 'measured': measured, 'as_expected': bool(ok)}
    print('  %-3s %-13s expected %s\n      %13s measured %s' % (key, 'AS EXPECTED' if ok else 'NOT EXPECTED',
                                                               expected, '', measured), flush=True)


def per_split(fs, lab, arm, key):
    return [R['results'][fs][s['name']][lab][arm][key] for s in SPLITS]


A = 'all 145'
verdict('C1', 'two identical trainings give identical predictions', 'largest difference %.1e' % DETERMINISM,
        DETERMINISM == 0.0)
raw_mean = mean_over_splits(A, 'y_next', 'BPNet-Linear, raw', 'mean_predicted')
raw_skill = mean_over_splits(A, 'y_next', 'BPNet-Linear, raw', 'brier_skill')
verdict('C2', 'raw BPNet-Linear mean prediction above 0.2 and Brier worse than the base rate',
        'mean prediction %.3f, Brier skill %+.3f' % (raw_mean, raw_skill), raw_mean > 0.2 and raw_skill < 0)
c3 = {arm: (per_split(A, 'y_next', arm, 'predicted_over_observed'), per_split(A, 'y_next', arm, 'calibration_slope'))
      for arm in ('BPNet-Linear, recalibrated on hold', 'CB-long, recalibrated on hold')}
verdict('C3', 'recalibrated on hold: predicted/observed in [0.75, 1.33] every season, slope in [0.8, 1.2]',
        '; '.join('%s ratio %s slope %s' % (arm.split(',')[0], ' '.join('%.2f' % x for x in r),
                                             ' '.join('%.2f' % x for x in sl)) for arm, (r, sl) in c3.items()),
        all(0.75 <= x <= 1.33 for r, _ in c3.values() for x in r)
        and all(0.8 <= x <= 1.2 for _, sl in c3.values() for x in sl))
g = (per_split(A, 'y_next', 'GLM unweighted, as fitted', 'predicted_over_observed'),
     per_split(A, 'y_next', 'GLM unweighted, as fitted', 'calibration_slope'))
verdict('C4', 'unweighted GLM as fitted: predicted/observed in [0.75, 1.33], slope in [0.7, 1.1]',
        'ratio %s; slope %s' % (' '.join('%.2f' % x for x in g[0]), ' '.join('%.2f' % x for x in g[1])),
        all(0.75 <= x <= 1.33 for x in g[0]) and all(0.7 <= x <= 1.1 for x in g[1]))
cal = ['BPNet-Linear, recalibrated on hold', 'CB-long, recalibrated on hold', 'GLM unweighted, as fitted']
sk = {arm: mean_over_splits(A, 'y_next', arm, 'brier_skill') for arm in cal}
verdict('C5', 'Brier skill of every calibrated arm between 0.000 and 0.030 on y_next',
        '; '.join('%s %+.4f' % (k.split(',')[0], v) for k, v in sk.items()), all(0.0 <= v <= 0.03 for v in sk.values()))
lf = {arm: mean_over_splits(A, 'y_next', arm, 'macro_pr_auc_over_prevalence') for arm in cal}
verdict('C6', 'macro PR-AUC between 2 and 8 times prevalence (all 145, y_next)',
        '; '.join('%s %.1f' % (k.split(',')[0], v) for k, v in lf.items()), all(2 <= v <= 8 for v in lf.values()))
P = 'pre-game 35'
adv = {}
for arm in cal:
    row = []
    for k, t in enumerate(THRESHOLDS):
        nb = np.mean([R['results'][P][s['name']]['y_next'][arm]['net_benefit']['cell'][k]['model'] for s in SPLITS])
        al = np.mean([R['results'][P][s['name']]['y_next'][arm]['net_benefit']['cell'][k]['act_on_all'] for s in SPLITS])
        row.append(nb - max(al, 0.0))
    adv[arm] = row
mid = [k for k, t in enumerate(THRESHOLDS) if 0.005 <= t <= 0.02]
verdict('C7', 'pre-game inputs: net benefit beats both defaults from 0.5% to 2%, and not at 5%',
        '; '.join('%s %s' % (a.split(',')[0], ' '.join('%+.4f' % (1000 * x) for x in r)) for a, r in adv.items())
        + '  (x1000, thresholds %s)' % ' '.join('%g%%' % (100 * t) for t in THRESHOLDS),
        all(adv[a][k] > 0 for a in cal for k in mid) and all(adv[a][-1] <= 1e-6 for a in cal))
save()
print('\nwrote %s/%s.json  %s' % (OUT, TAG, stamp()), flush=True)
R['predictions'] = KEEP.report()
R['predictions']['files_in_the_store'] = len([f for f in os.listdir(KEEP.dir) if f.endswith('.npz')]) if os.path.isdir(KEEP.dir) else 0
R['predictions']['note'] = ('the counts above are those of this, the last process of the chain, which fits nothing and reads '
                            'every block twice; each block was fitted and written by an earlier process (%d before this one)' % BEFORE)
save()
