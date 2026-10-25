"""Convergence revision, Referee 2 item 2(c): a partial-pooling model between full sharing and
fully separate per-site models.

Referee 2: "Ideally but not necessarily: Add a partial-pooling model ... a hierarchical
(mixed-effects) logistic regression in which body-part-specific effects are shrunk towards a
common value.  It would test the 'borrowing strength' argument directly."  Item 2(b): the shared
workload effect is an assumption; this model is also the direct test of it.

THE MODEL.  Pooled logistic regression on (player-game g, site s) cells, unweighted:
    eta[g, s] = a_s + T[g] u + H[g, s] v  +  Z[g] d_s  +  H[g, s] n_s
  T  the 35 pre-game columns (feature_timing.json), standardised on the training rows
  H  the two injury-history inputs, log1p(count) and log1p(min(days, 730)), on ONE common scale
     (standardised over all training cells; the harness's per-site scaling is not used)
  Z  a workload block, J = 6 of the T columns: MIN_L10, MIN_L28_DAYS, GAMES_L7_DAYS,
     ACWR_min_7_28, DAYS_REST, AGE
  d_s, n_s  site-specific DEVIATIONS from the shared slopes, penalised by lam_z/2 |d|^2 and
     lam_h/2 |n|^2.  This is the ridge (penalised-likelihood) form of a random-slopes GLMM: the
     penalty is a Gaussian prior on the deviations, and lam = 1 / prior variance.
  lam = inf drops the deviations: the shared model (BPNet-Linear's form fitted as a GLM).
  lam -> 0 leaves them almost free: separate slopes per site for that block.
The grid is lam_h, lam_z in {1e-2, 1, 1e2, 1e4, inf}.  Each fit uses the inner training seasons;
the lam pair is chosen on the HOLD season's log-likelihood (the harness protocol: never the
validation season), and the validation season is scored once.  Four rolling splits; both labels
(raw and episode-aware, episode_label.py); both horizons.

WHY PRE-GAME ONLY.  The revision's headline comparison uses information available before tip-off
(R2-M1), so the pooling question is asked there.

EXPECTED VALUES, written before the first run
  PP1 control.  At (inf, inf) this script's Newton fit equals glm_core.fit on the same design,
      largest coefficient difference below 1e-6, every split and target.
  PP2 unpooled is worse than chosen.  The near-unpooled pair (1e-2, 1e-2) has a lower
      VALIDATION log-likelihood than the hold-chosen pair in at least 3 of 4 splits for every
      target: rare sites over-fit their own slopes.
  PP3 size.  The hold-chosen model's validation macro AUC is within 0.005 of the shared model's
      on average over splits, for every target (the deviations are small next to the shared
      history effect).
  NOT PREDICTED, reported either way: which lam pair the hold season picks; whether partial
  pooling beats full sharing on the paper's criterion (+0.005 on 3 of 4 splits); how much the
  per-site workload slopes vary at the chosen lam_z (their SD across sites, beside the shared
  slope).

Run (WSL):  python3 -u partial_pooling.py           everything (both labels)
            python3 -u partial_pooling.py --quick   last split, 3 x 3 grid, episode y_next only
"""
import hashlib
import io
import json
import os
import sys
import time

import numpy as np
from scipy import linalg

import stackdump  # noqa: F401  (kill -USR1 <pid> prints where the run is)
from pred_store import atomic_json

QUICK = '--quick' in sys.argv
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import episode_label  # noqa: E402
import glm_core as gc  # noqa: E402

ROOT = '/mnt/c/Users/Mithran/Desktop/Claude_Projects/NBA_Game_Scraper'
DATA = os.path.expanduser('~/nba_data')
OUT = os.path.join(DATA, 'revision')
os.makedirs(OUT, exist_ok=True)
os.environ.setdefault('BPNET_DATA_DIR', DATA)
os.environ['BPNET_OUTPUT_DIR'] = os.path.join(OUT, 'harness_scratch')
os.environ.setdefault('TQDM_DISABLE', '1')
# REVISION_REPLICATE=B: a second, independent run into its own result file (compare_replicates.py)
REP = os.environ.get('REVISION_REPLICATE', '')
# --labels d6keep|d6 (added 10-23): labels AND history from the copy-forward-corrected file (d6_labels.py)
LABELS_SRC = sys.argv[sys.argv.index('--labels') + 1] if '--labels' in sys.argv else 'v1'
assert LABELS_SRC in ('v1', 'd6', 'd6keep'), LABELS_SRC
D6 = LABELS_SRC != 'v1'
NAME = 'partial_pooling' + ('_' + LABELS_SRC if D6 else '') + ('_rep' + REP if REP else '')
TAG = NAME + '_quick' if QUICK else NAME
RESULT = os.path.join(OUT, TAG + '.json')
Z_NAMES = ['MIN_L10', 'MIN_L28_DAYS', 'GAMES_L7_DAYS', 'ACWR_min_7_28', 'DAYS_REST', 'AGE']
INF = float('inf')
GRID = [1e-2, 1.0, 1e2, 1e4, INF] if not QUICK else [1e-2, 1e2, INF]
ALIAS_TOL = 2e-3          # as glm_refit.py and calibration.py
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
    import d6_labels                                            # C1-C3 asserted, then labels and history rebound
    _D6 = d6_labels.apply(G, d6_labels.PATHS[LABELS_SRC])
    EP_NEXT, EP_SEASON = _D6['episode']
    EP_COUNTS = _D6['counts']
else:
    EP_NEXT, EP_SEASON, EP_COUNTS = episode_label.build(G)   # E1-E3 asserted; G keeps the raw labels
TARGETS = {'raw y_next': G['y_next'], 'raw y_pre': G['y_season'],
           'episode y_next': EP_NEXT, 'episode y_pre': EP_SEASON}
if QUICK:
    TARGETS = {'episode y_next': EP_NEXT}
TIMING = json.load(io.open(os.path.join(HERE, 'feature_timing.json')))
assert TIMING['bytes'] == os.path.getsize(os.path.join(DATA, 'game_level_stats_2015_2025.csv'))
PRE = sorted(TABN.index(c) for c in TIMING['pre_game'])
assert len(PRE) == 35 and all(z in TIMING['pre_game'] for z in Z_NAMES)
TAB64 = G['tab_X'].astype(np.float64)
HIST = np.stack([G['inj_count_log'], G['days_log']], axis=2).astype(np.float64)   # (n, 18, 2)
SPLITS = [s for s in G['VAL_SCHEDULE']]
if QUICK:
    SPLITS = SPLITS[-1:]


def sigmoid(x):
    return 0.5 * (1.0 + np.tanh(0.5 * x))


class Design:
    """Index map of [u (p_t), v (2), a (active sites), d (active x J), n (active x 2)]; d or n is
    absent when its lambda is infinite."""
    def __init__(self, p_t, J, active, lam_h, lam_z):
        self.p_t, self.J, self.active = p_t, J, np.flatnonzero(active)
        self.S = len(self.active)
        self.use_d, self.use_n = lam_z < INF, lam_h < INF
        self.lam_h, self.lam_z = lam_h, lam_z
        k = p_t + 2
        self.a0 = k
        k += self.S
        self.d0 = k
        k += self.S * J if self.use_d else 0
        self.n0 = k
        k += self.S * 2 if self.use_n else 0
        self.p = k
        pen = np.zeros(k)
        if self.use_d:
            pen[self.d0:self.n0] = lam_z
        if self.use_n:
            pen[self.n0:k] = lam_h
        self.pen = pen

    def index(self, j):
        """Global indices of site position j's columns [T, H, 1, Z, H]."""
        idx = list(range(self.p_t + 2)) + [self.a0 + j]
        if self.use_d:
            idx += list(range(self.d0 + j * self.J, self.d0 + (j + 1) * self.J))
        if self.use_n:
            idx += [self.n0 + 2 * j, self.n0 + 2 * j + 1]
        return np.array(idx)

    def local(self, T, Hs, Z):
        cols = [T, Hs, np.ones((T.shape[0], 1))]
        if self.use_d:
            cols.append(Z)
        if self.use_n:
            cols.append(Hs)
        return np.hstack(cols)


def eta_all(D, beta, T, H, Z):
    """(n, 18) linear predictor; inactive sites get 0 (they carry no ranking that matters here)."""
    eta = np.zeros((T.shape[0], H.shape[1]))
    for j, s in enumerate(D.active):
        X = D.local(T, H[:, s, :], Z)
        eta[:, s] = X @ beta[D.index(j)]
    return eta


def objective(D, beta, T, H, Z, Y):
    eta = eta_all(D, beta, T, H, Z)[:, D.active]
    y = Y[:, D.active]
    return float((y * eta - np.logaddexp(0.0, eta)).sum()) - 0.5 * float(D.pen @ (beta * beta))


def grad_info(D, beta, T, H, Z, Y):
    g = -D.pen * beta
    info = np.diag(D.pen.copy())
    for j, s in enumerate(D.active):
        X = D.local(T, H[:, s, :], Z)
        idx = D.index(j)
        mu = sigmoid(X @ beta[idx])
        g[idx] += X.T @ (Y[:, s] - mu)
        info[np.ix_(idx, idx)] += (X * (mu * (1.0 - mu))[:, None]).T @ X
    return g, info


def fit_pp(D, T, H, Z, Y, start=None, tol=1e-9, max_iter=60, max_step=10.0):
    """Newton with glm_core.fit's guards: step cap, step halving, Levenberg damping."""
    pos = Y[:, D.active].sum(0)
    beta = np.zeros(D.p)
    beta[D.a0:D.a0 + D.S] = np.log(pos / (Y.shape[0] - pos))
    if start is not None and len(start) == D.p:
        beta = start.copy()
    obj = objective(D, beta, T, H, Z, Y)
    damp, status, n_iter, dec = 0.0, 'max_iter', 0, np.inf
    for n_iter in range(1, max_iter + 1):
        g, info = grad_info(D, beta, T, H, Z, Y)
        diag = np.diag(info)
        moved = False
        while damp <= 1e8:
            try:
                lifted = info if damp == 0.0 else info + np.diag(damp * (diag + diag.mean()))
                step = linalg.cho_solve(linalg.cho_factor(lifted), g)
            except linalg.LinAlgError:
                damp = max(10.0 * damp, 1e-8)
                continue
            dec = 0.5 * float(g @ step)
            if dec < max(tol, 1e-13 * abs(obj)):
                break
            big = float(np.abs(step).max())
            if big > max_step:
                step = step * (max_step / big)
            t = 1.0
            for _ in range(30):
                cand = beta + t * step
                cobj = objective(D, cand, T, H, Z, Y)
                if cobj >= obj - 1e-12 * abs(obj):
                    moved = True
                    break
                t *= 0.5
            if moved:
                beta, obj = cand, cobj
                damp = damp / 10.0 if damp > 1e-9 else 0.0
                break
            damp = max(10.0 * damp, 1e-8)
        if not moved:
            status = 'converged' if dec < max(tol, 1e-13 * abs(obj)) else 'stalled'
            break
    return beta, {'status': status, 'n_iter': n_iter, 'decrement': float(dec), 'objective': obj}


def site_ll(D, beta, T, H, Z, Y):
    """Unpenalised log-likelihood over the active sites' cells."""
    eta = eta_all(D, beta, T, H, Z)[:, D.active]
    y = Y[:, D.active]
    return float((y * eta - np.logaddexp(0.0, eta)).sum())


R = json.load(open(RESULT)) if os.path.exists(RESULT) else {}
ME = sha(os.path.abspath(__file__)) + sha(os.path.join(HERE, 'feature_timing.json'))
if D6:
    ME += sha(os.path.join(HERE, 'd6_labels.py')) + sha(os.path.join(HERE, 'd6', 'injuries_derived_%s.csv' % LABELS_SRC))
assert not R or R.get('meta', {}).get('script_sha256') == ME, RESULT + ' was written by another version of this script'
R.setdefault('fits', {})
R['meta'] = {'script': 'revision/partial_pooling.py', 'script_sha256': ME, 'quick': QUICK,
             'frozen_injuries_sha256': frozen, 'grid': [str(x) for x in GRID], 'z_names': Z_NAMES,
             'episode_counts': EP_COUNTS, 'selection': 'hold-season log-likelihood',
             'inputs': '35 pre-game columns + 2 history inputs on one common scale; unweighted'}


def key(lh, lz):
    return 'lam_h=%s lam_z=%s' % (lh, lz)


for split in SPLITS:
    name = split['name']
    inner, hold, vl = G['split_idx'](split)
    raw_T = TAB64[:, PRE]
    names = [TABN[c] for c in PRE]
    kept, dropped, _ = gc.aliased_columns(raw_T[inner], names, tol=ALIAS_TOL)
    Tz, _, _ = gc.standardise(raw_T[inner][:, kept], raw_T[:, kept])
    knames = [names[i] for i in kept]
    zi = [knames.index(z) for z in Z_NAMES if z in knames]
    Zz = Tz[:, zi]
    hm = HIST[inner].reshape(-1, 2).mean(0)
    hs = HIST[inner].reshape(-1, 2).std(0)
    Hz = (HIST - hm) / hs
    for tname, Yall in TARGETS.items():
        cell = R['fits'].setdefault(tname, {}).setdefault(name, {})
        Y = Yall.astype(np.float64)
        active = (Y[inner].sum(0) > 0) & (Y[inner].sum(0) < len(inner))
        done_all = all(key(lh, lz) in cell for lh in GRID for lz in GRID) and 'control' in cell
        if done_all:
            print('=== %s %s: already done ===' % (tname, name), flush=True)
            continue
        banner('%s   %s   %d pre-game columns kept (%s dropped), J = %d   %s'
               % (tname, name, len(kept), ','.join(d[0] if isinstance(d, (list, tuple)) else str(d) for d in dropped) or 'none',
                  len(zi), stamp()))
        Ti, Hi, Zi_, Yi = Tz[inner], Hz[inner], Zz[inner], Y[inner]
        # PP1 control: the shared model against glm_core.fit on the same design
        if 'control' not in cell:
            D0 = Design(Tz.shape[1], len(zi), active, INF, INF)
            b0, info0 = fit_pp(D0, Ti, Hi, Zi_, Yi)
            ref = gc.fit(Ti, Hi, Yi)
            assert np.array_equal(ref['active'], active)
            cell['control'] = {'largest_coef_difference': float(np.abs(b0[:D0.a0 + D0.S] - ref['beta']).max()),
                               'status': info0['status'], 'glm_core_status': ref['status']}
            print('  PP1 control: largest coefficient difference against glm_core.fit %.2e'
                  % cell['control']['largest_coef_difference'], flush=True)
        prev = {}
        for lh in GRID:
            for lz in GRID:
                k = key(lh, lz)
                if k in cell:
                    continue
                D = Design(Tz.shape[1], len(zi), active, lh, lz)
                start = prev.get((D.use_d, D.use_n))
                beta, info = fit_pp(D, Ti, Hi, Zi_, Yi, start=start)
                prev[(D.use_d, D.use_n)] = beta
                eta_h = eta_all(D, beta, Tz[hold], Hz[hold], Zz[hold])
                eta_v = eta_all(D, beta, Tz[vl], Hz[vl], Zz[vl])
                rec = {'hold_ll': site_ll(D, beta, Tz[hold], Hz[hold], Zz[hold], Y[hold]),
                       'val_ll': site_ll(D, beta, Tz[vl], Hz[vl], Zz[vl], Y[vl]),
                       'hold_macro_auc': G['macro_auc'](Yall[hold], sigmoid(eta_h)),
                       'val_macro_auc': G['macro_auc'](Yall[vl], sigmoid(eta_v)),
                       'status': info['status'], 'n_iter': info['n_iter']}
                u = beta[:D.p_t]
                if D.use_d:
                    d = beta[D.d0:D.n0].reshape(D.S, D.J)
                    rec['workload_shared_slope'] = {Z_NAMES[i]: float(u[zi[i]]) for i in range(len(zi))}
                    rec['workload_site_slope_sd'] = {Z_NAMES[i]: float((u[zi[i]] + d[:, i]).std()) for i in range(len(zi))}
                if D.use_n:
                    nn = beta[D.n0:D.p].reshape(D.S, 2)
                    v = beta[D.p_t:D.p_t + 2]
                    rec['history_shared_slope'] = [float(v[0]), float(v[1])]
                    rec['history_site_slope_sd'] = [float((v[0] + nn[:, 0]).std()), float((v[1] + nn[:, 1]).std())]
                cell[k] = rec
                print('  %-28s hold ll %14.2f  val ll %14.2f  val macro AUC %.4f  (%s, %d it)  %s'
                      % (k, rec['hold_ll'], rec['val_ll'], rec['val_macro_auc'], rec['status'], rec['n_iter'], stamp()),
                      flush=True)
                atomic_json(RESULT, R, indent=1, default=float)
        atomic_json(RESULT, R, indent=1, default=float)

# ================================================================== summary
SHARED, UNPOOLED = key(INF, INF), key(GRID[0], GRID[0])
summary = {}
for tname in TARGETS:
    rows = []
    for split in SPLITS:
        cell = R['fits'][tname][split['name']]
        combos = [key(lh, lz) for lh in GRID for lz in GRID]
        chosen = max(combos, key=lambda c: cell[c]['hold_ll'])
        rows.append({'split': split['name'], 'chosen': chosen,
                     'auc_shared': cell[SHARED]['val_macro_auc'], 'auc_chosen': cell[chosen]['val_macro_auc'],
                     'auc_unpooled': cell[UNPOOLED]['val_macro_auc'],
                     'll_chosen': cell[chosen]['val_ll'], 'll_unpooled': cell[UNPOOLED]['val_ll'],
                     'll_shared': cell[SHARED]['val_ll'], 'control': cell['control']['largest_coef_difference'],
                     'workload_site_slope_sd': cell[chosen].get('workload_site_slope_sd'),
                     'workload_shared_slope': cell[chosen].get('workload_shared_slope')})
    summary[tname] = rows
R['summary'] = summary
banner('PARTIAL POOLING: hold-chosen lambdas against full sharing and near-unpooled (validation)')
for tname, rows in summary.items():
    print('  %s' % tname)
    for r in rows:
        print('    %s  chosen %-28s  AUC shared %.4f  chosen %.4f (%+.4f)  unpooled %.4f   val ll chosen-unpooled %+.1f'
              % (r['split'], r['chosen'], r['auc_shared'], r['auc_chosen'], r['auc_chosen'] - r['auc_shared'],
                 r['auc_unpooled'], r['ll_chosen'] - r['ll_unpooled']), flush=True)

banner('EXPECTED AGAINST MEASURED')
R['expectations'] = {}


def verdict(k, expected, measured, ok):
    R['expectations'][k] = {'expected': expected, 'measured': measured, 'as_expected': bool(ok)}
    print('  %-3s %-13s expected %s\n      %13s measured %s' % (k, 'AS EXPECTED' if ok else 'NOT EXPECTED',
                                                               expected, '', measured), flush=True)


ctl = max(r['control'] for rows in summary.values() for r in rows)
verdict('PP1', 'shared fit equals glm_core.fit (largest coefficient difference < 1e-6)', '%.2e' % ctl, ctl < 1e-6)
if not QUICK:
    wins = {t: sum(r['ll_chosen'] > r['ll_unpooled'] for r in rows) for t, rows in summary.items()}
    verdict('PP2', 'near-unpooled has lower validation log-likelihood than the chosen pair in >= 3 of 4 splits, every target',
            '; '.join('%s %d/4' % kv for kv in wins.items()), all(v >= 3 for v in wins.values()))
    gaps = {t: float(np.mean([r['auc_chosen'] - r['auc_shared'] for r in rows])) for t, rows in summary.items()}
    verdict('PP3', 'chosen within 0.005 of shared on mean validation macro AUC, every target',
            '; '.join('%s %+.4f' % kv for kv in gaps.items()), all(abs(v) <= 0.005 for v in gaps.values()))
    crit = {t: sum(r['auc_chosen'] - r['auc_shared'] >= 0.005 for r in rows) for t, rows in summary.items()}
    print('  NOT PREDICTED: splits where partial pooling beats full sharing by >= +0.005: %s'
          % '; '.join('%s %d/4' % kv for kv in crit.items()), flush=True)
atomic_json(RESULT, R, indent=1, default=float)
print('\nwrote %s  %s' % (RESULT, stamp()), flush=True)
