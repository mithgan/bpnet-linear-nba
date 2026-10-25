"""Convergence revision: the pooled logistic regression (GLM) on PRE-GAME inputs, on both labels.

WHY.  Referee 2 item 2 (and Adam's list, 20 Oct) asks for the model to be described and fitted as a
GLM.  glm_refit.py does that for the model AS SUBMITTED: all 145 game columns, original label.  The
revised headline uses only information available before tip-off (R2-M1) and reports the
episode-aware label beside the original one (R1-M7), so the GLM a reader is shown must be fitted on
those inputs and labels.  glm_refit.py's pre-game fit stores a log-likelihood and one block test and
nothing else; this script gives the coefficient table, the tests and the held-out effect sizes.

THE MODEL.  For player-game g and site s, unweighted maximum likelihood:
    logit P(y[g, s] = 1) = a_s + T[g]'u + H[g, s]'v
  T    the 35 pre-game columns (feature_timing.json), standardised on the fitting rows, minus any
       that are numerically aliased (glm_core.aliased_columns, tol 2e-3) or have no finite maximum
       (glm_core.fit_estimable); every removal is named
  H    log1p(prior injuries at s) and log1p(min(days since the last one, 730)) on ONE common scale
       for all sites.  The harness standardises each site's history by that site's own spread, so
       one shared coefficient means a different raw change at each site; the per-site version is
       kept as one held-out arm for comparison
  a_s  one intercept per site (a site with no event in the fitting rows has none)
Targets: raw y_next, raw y_pre, episode y_next, episode y_pre (episode_label.py, the one definition).

PART A, inference, on all 175,349 player-games of 2017-18 to 2023-24 (the modelled window):
  coefficients with model-based and player-clustered standard errors; odds ratios per SD for the
  game columns; odds ratios of concrete histories against "never injured at this site"; the
  history pair's joint clustered Wald test; the pre-game block given history (clustered score test
  with a sign-flip reference, glm_refit.py's headline test); the six workload-and-age columns given
  everything else.
PART B, held out, the rolling-origin protocol: fit on each split's inner seasons, score the
  validation season once, macro AUC computed as glm_refit.py computes it.  No seeds: the fit is
  deterministic.  Arms:
    history only | pre-game 35 only (no history) | history + pre-game 35 (THE MODEL) |
    THE MODEL without the six workload-and-age columns | THE MODEL with per-site history scaling |
    on the raw targets, glm_refit.py's own design (the control GP1)

EXPECTED VALUES, written 2026-10-20 before the first run
  GP1 control.  On the raw targets, glm_refit.py's design rebuilt here (aliasing checked over all
      145 columns, per-site history scaling) reproduces its stored arm "GLM history + pre-game 35
      (inner)" macro AUC to within 1e-6 in every split, both horizons.  Skipped, and said so, when
      glm_refit.json is absent.
  GP2 positive control.  The history pair's joint clustered Wald test has log10 p below -10 on all
      four targets.
  GP3 direction.  More prior injuries raise risk and a longer time since the last lowers it: count
      coefficient > 0 and days coefficient < 0 on all four targets.
  GP4 history carries the signal.  History-only minus pre-game-only, mean held-out macro AUC over
      the seasons: above +0.10 on both raw targets and above +0.04 on both episode targets.
  GP5 game context adds little given history.  THE MODEL minus history-only: within
      [-0.010, +0.020] on every target.
  GP6 workload.  THE MODEL minus the same model without MIN_L10, MIN_L28_DAYS, GAMES_L7_DAYS,
      ACWR_min_7_28, DAYS_REST, AGE: absolute mean below 0.005 on every target.
  NOT PREDICTED, reported either way: the pre-game block test; which columns have the largest |z|;
  the size of the odds ratios; in how many seasons THE MODEL beats history-only by +0.005.

Run (WSL):  python3 -u glm_pregame.py           everything
            python3 -u glm_pregame.py --quick   last split, raw and episode y_next, 9,999 sign flips
REVISION_REPLICATE=B writes an independent copy (glm_pregame_repB.json) for compare_replicates.py.
--labels d6 (10-22) refits everything on revision/d6/injuries_derived_d6.csv (d6_labels.py): labels and history
inputs from the copy-forward-corrected file; results go to glm_pregame_d6[_rep*].json.  GP1 is skipped and GP2-GP6
are printed against the v1 thresholds for reference only.
"""
import csv
import hashlib
import io
import json
import os
import sys
import time

import numpy as np
from scipy import stats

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
REP = os.environ.get('REVISION_REPLICATE', '')
# --labels d6 (added 10-22): labels AND history inputs rebuilt from the copy-forward-corrected file
LABELS_SRC = sys.argv[sys.argv.index('--labels') + 1] if '--labels' in sys.argv else 'v1'
assert LABELS_SRC in ('v1', 'd6', 'd6keep'), LABELS_SRC
D6 = LABELS_SRC != 'v1'
NAME = 'glm_pregame' + ('_' + LABELS_SRC if D6 else '') + ('_rep' + REP if REP else '')
TAG = NAME + '_quick' if QUICK else NAME
RESULT = os.path.join(OUT, TAG + '.json')
N_FLIP = 9999 if QUICK else 99999
ALIAS_TOL = 2e-3          # as glm_refit.py, calibration.py and partial_pooling.py
WORKLOAD = ['MIN_L10', 'MIN_L28_DAYS', 'GAMES_L7_DAYS', 'ACWR_min_7_28', 'DAYS_REST', 'AGE']
CONTRASTS = {'1 prior injury, 30 days ago': (1, 30), '1 prior injury, 365 days ago': (1, 365),
             '1 prior injury, 730+ days ago': (1, 730), '3 prior injuries, 30 days ago': (3, 30)}
MODEL = 'history + pre-game 35'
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


# ------------------------------------------------------------------ harness and frozen inputs
frozen = sha(ROOT + '/injury_data/injuries_derived.csv')
assert frozen == sha(os.path.join(DATA, 'injuries_derived.csv')), 'the harness would not read the frozen v1 build'
SRC = io.open(ROOT + '/repo/reference/v70_run.py', encoding='utf-8').read()
CUT = SRC.index("PART = os.path.join(OUTPUT_DIR, 'v70_partial.json')")
G = {'__name__': '__main__', '__file__': ROOT + '/repo/reference/v70_run.py'}
exec(compile(SRC[:CUT], 'v70_definitions', 'exec'), G)

games = G['games']
N = G['N_LABELS']
TABN = list(G['feature_cols'])
n_games = len(games)
assert n_games == 175349 and n_games * N == 3156282 and len(TABN) == 145
assert int(G['y_next'].sum()) == 12835 and int(G['y_season'].sum()) == 5123
if D6:
    import d6_labels                                            # C1-C3 asserted, then G's labels and history are rebound
    D6_INFO = d6_labels.apply(G, d6_labels.PATHS[LABELS_SRC])
    EP_NEXT, EP_SEASON = D6_INFO['episode']
    EP_COUNTS = D6_INFO['counts']
else:
    EP_NEXT, EP_SEASON, EP_COUNTS = episode_label.build(G)   # E1-E3 asserted; G keeps the raw labels
TARGETS = {'raw y_next': G['y_next'], 'raw y_pre': G['y_season'],
           'episode y_next': EP_NEXT, 'episode y_pre': EP_SEASON}
if QUICK:
    TARGETS = {'raw y_next': G['y_next'], 'episode y_next': EP_NEXT}
GLMREF_KEY = {'raw y_next': 'y_next', 'raw y_pre': 'y_season'}
TIMING = json.load(io.open(os.path.join(HERE, 'feature_timing.json')))
assert TIMING['bytes'] == os.path.getsize(os.path.join(DATA, 'game_level_stats_2015_2025.csv'))
PRE = sorted(TABN.index(c) for c in TIMING['pre_game'])
PRE_SET = set(PRE)
assert len(PRE) == 35 and all(w in TIMING['pre_game'] for w in WORKLOAD)
TAB64 = G['tab_X'].astype(np.float64)
IC = G['inj_count_log'].astype(np.float64)
DL = G['days_log'].astype(np.float64)
never = np.unique(DL[IC == 0])
assert len(never) == 1, 'cells with no prior injury carry more than one days value: %s' % never[:5]
NEVER_DAYS = float(never[0])
print('CONTROL a cell with no prior injury at its site has days input %.6f (log1p(730) = %.6f)'
      % (NEVER_DAYS, np.log1p(730)), flush=True)
player = games['PLAYER_ID'].values.astype(np.int64)

SPLITS = []
for sp in G['VAL_SCHEDULE']:
    inner, hold, vl = G['split_idx'](sp)
    assert not set(inner) & set(vl) and not set(hold) & set(vl)
    assert (games['SEASON'].values[vl] == sp['name']).all()
    SPLITS.append({'name': sp['name'], 'inner': inner, 'val': vl})
if QUICK:
    SPLITS = SPLITS[-1:]


def history(fit_rows, scaling):
    """(n, 18, 2), as glm_refit.py.  'site' standardises each site's column by that site's own mean
    and SD over the fitting rows (the harness); 'common' uses one mean and SD for all sites."""
    out = np.empty((n_games, N, 2))
    for k, raw in enumerate((IC, DL)):
        if scaling == 'site':
            mean, sd = raw[fit_rows].mean(0), raw[fit_rows].std(0)
        else:
            mean, sd = raw[fit_rows].mean(), raw[fit_rows].std()
        out[:, :, k] = (raw - mean) / np.where(sd > 0, sd, 1.0)
    return out


H_NONE = np.zeros((n_games, N, 0))


def mle(T, H, Y, rows, cols, names):
    """Maximum likelihood on `rows` with columns `cols` of T, minus any without a finite maximum."""
    res, used, removed = gc.fit_estimable(T[rows][:, cols], H[rows], Y[rows], [names[j] for j in cols])
    assert res['converged']
    return res, np.asarray(cols, dtype=int)[used], removed


def eta_for(res, T, H, rows):
    eta = gc.linpred(T[rows], H[rows], res['beta'], res['active'])
    eta[:, ~res['active']] -= 30.0
    return eta


def auc_rank(y, s):
    pos = y > 0
    n1 = int(pos.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    return (stats.rankdata(s)[pos].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0)


def supported(y):
    return [i for i in range(N) if G['MIN_VAL_SUPPORT'] <= y[:, i].sum() < len(y)]


def macro(y, s, sites):
    return float(np.nanmean([auc_rank(y[:, i], s[:, i]) for i in sites])) if sites else np.nan


R = json.load(open(RESULT)) if os.path.exists(RESULT) else {}
ME = ''.join(sha(os.path.join(HERE, f)) for f in
             (os.path.basename(__file__), 'feature_timing.json', 'episode_label.py', 'glm_core.py')
             + (('d6_labels.py', os.path.join('d6', 'injuries_derived_%s.csv' % LABELS_SRC)) if D6 else ()))
assert not R or R.get('meta', {}).get('script_sha256') == ME, RESULT + ' was written by another version of this script'
R.setdefault('heldout', {})
R.setdefault('inference', {})
R['meta'] = {'script': 'revision/glm_pregame.py', 'script_sha256': ME, 'quick': QUICK,
             'frozen_injuries_sha256': frozen, 'episode_counts': EP_COUNTS, 'n_flip': N_FLIP,
             'workload_columns': WORKLOAD, 'never_injured_days_input': NEVER_DAYS,
             'inputs': '35 pre-game columns (feature_timing.json) + 2 history inputs on one common scale; unweighted'}

# ================================================================== PART B: held out
banner('PART B  held-out macro AUC, fitted on the inner seasons, validation season scored once')
GLMREF = None
if D6:
    print('GP1 control skipped: it compares with glm_refit.json, which is on the v1 labels', flush=True)
elif os.path.exists(os.path.join(OUT, 'glm_refit.json')):
    GLMREF = json.load(open(os.path.join(OUT, 'glm_refit.json')))['protocol']
else:
    print('GP1 control skipped: glm_refit.json is absent', flush=True)
pre_raw = TAB64[:, PRE]
pre_names = [TABN[c] for c in PRE]
for sp in SPLITS:
    name, inner, vl = sp['name'], sp['inner'], sp['val']
    todo = [t for t in TARGETS if 'arms' not in R['heldout'].get(t, {}).get(name, {})]
    if not todo:
        print('--- %s: already done' % name, flush=True)
        continue
    kept, dropped, _ = gc.aliased_columns(pre_raw[inner], pre_names, tol=ALIAS_TOL)
    Tz, _, _ = gc.standardise(pre_raw[inner][:, kept], pre_raw[:, kept])
    knames = [pre_names[i] for i in kept]
    allk = list(range(len(kept)))
    no_wl = [i for i, c in enumerate(knames) if c not in WORKLOAD]
    assert len(allk) - len(no_wl) == len([w for w in WORKLOAD if w in knames])
    H_cm, H_site = history(inner, 'common'), history(inner, 'site')
    ctl = None
    if GLMREF is not None and any(t in GLMREF_KEY for t in todo):
        kept145, _, _ = gc.aliased_columns(TAB64[inner], TABN, tol=ALIAS_TOL, near=10 * ALIAS_TOL)
        ctl = (gc.standardise(TAB64[inner], TAB64)[0], [j for j in kept145 if j in PRE_SET])
    print('\n--- %s: %d of 35 pre-game columns kept on the inner rows (aliased: %s)  %s'
          % (name, len(kept), ', '.join(d['name'] if isinstance(d, dict) else str(d) for d in dropped) or 'none',
             stamp()), flush=True)
    for tname in todo:
        Yall = TARGETS[tname]
        yv = Yall[vl]
        sites = supported(yv)
        arms = {}
        specs = [('history only', Tz, H_cm, [], knames),
                 ('pre-game 35 only (no history)', Tz, H_NONE, allk, knames),
                 (MODEL, Tz, H_cm, allk, knames),
                 (MODEL + ', without the six workload-and-age columns', Tz, H_cm, no_wl, knames),
                 (MODEL + ', per-site history scaling (the harness)', Tz, H_site, allk, knames)]
        if ctl is not None and tname in GLMREF_KEY:
            specs.append(('control: glm_refit.py design', ctl[0], H_site, ctl[1], TABN))
        for arm, T_, H_, cols, nm in specs:
            res, used, removed = mle(T_, H_, Yall, inner, cols, nm)
            eta = eta_for(res, T_[:, used], H_, vl)
            p_h = H_.shape[2]
            arms[arm] = {'macro_auc': macro(yv, eta, sites), 'n_game_coef': int(len(used)),
                         'not_estimable': [r['name'] for r in removed], 'events': res['n_events'],
                         'hist_coef': [float(x) for x in res['beta'][len(used):len(used) + p_h]]}
        if 'control: glm_refit.py design' in arms:
            stored = GLMREF[name]['arms'][GLMREF_KEY[tname]]['GLM history + pre-game 35 (inner)']['macro_auc']
            arms['control: glm_refit.py design']['stored_glm_refit'] = float(stored)
            arms['control: glm_refit.py design']['abs_difference'] = float(
                abs(arms['control: glm_refit.py design']['macro_auc'] - stored))
        R['heldout'].setdefault(tname, {})[name] = {'n_sites_scored': len(sites), 'kept_columns': knames,
                                                    'arms': arms}
        print('  %-15s %s' % (tname, '  '.join('%s %.4f' % (a.split(',')[0] if a != MODEL else 'MODEL', v['macro_auc'])
                                                 for a, v in arms.items())), flush=True)
        atomic_json(RESULT, R, indent=1, default=float)

# ================================================================== PART A: inference on the window
banner('PART A  inference on all %s player-games, player-clustered' % format(n_games, ','))
ALL = np.arange(n_games)
kept, dropped, _ = gc.aliased_columns(pre_raw, pre_names, tol=ALIAS_TOL)
TzA, mean_a, sd_a = gc.standardise(pre_raw[:, kept], pre_raw[:, kept])
names_a = [pre_names[i] for i in kept]
HA = history(ALL, 'common')
SD_C, SD_D = IC.std(), DL.std()          # the scale history() used on ALL rows
for tname, Yall in TARGETS.items():
    if tname in R['inference']:
        print('--- %s: already done' % tname, flush=True)
        continue
    full, used, removed = mle(TzA, HA, Yall, ALL, list(range(len(names_a))), names_a)
    q = len(used)
    T = TzA[:, used]
    cn = [names_a[j] for j in used]
    beta = full['beta']
    cov_c, n_cl = gc.cov_cluster(full, gc.game_scores(T, HA, Yall, full), player)
    cov_m = gc.cov_model(full)
    se_c, se_m = np.sqrt(np.diag(cov_c)), np.sqrt(np.diag(cov_m))
    coefs = []
    for i in range(q + 2):
        nm = cn[i] if i < q else ('history: log1p(prior injuries at site)', 'history: log1p(days since last, cap 730)')[i - q]
        raw_sd = float(sd_a[used[i]]) if i < q else float((SD_C, SD_D)[i - q])
        coefs.append({'name': nm, 'beta_per_sd': float(beta[i]), 'se_model': float(se_m[i]),
                      'se_clustered': float(se_c[i]), 'z_clustered': float(beta[i] / se_c[i]),
                      'odds_ratio_per_sd': float(np.exp(beta[i])),
                      'or_ci95_clustered': [float(np.exp(beta[i] - 1.96 * se_c[i])), float(np.exp(beta[i] + 1.96 * se_c[i]))],
                      'raw_sd': raw_sd, 'workload_and_age': nm in WORKLOAD})
    hist = gc.fit(T[:, :0], HA, Yall)
    assert hist['converged'] and np.array_equal(hist['active'], full['active'])
    wl_idx = [i for i in range(q) if cn[i] in WORKLOAD]
    other = [i for i in range(q) if cn[i] not in WORKLOAD]
    res_nw = gc.fit(T[:, other], HA, Yall)
    assert res_nw['converged']
    tests = {
        'history pair (2 df), clustered Wald': gc.wald(beta, cov_c, [q, q + 1], n_clusters=n_cl),
        'pre-game block | history: clustered score, sign-flip  [as glm_refit.py headline]':
            gc.cluster_score_test(T, HA, Yall, hist, [], player, n_flip=N_FLIP, seed=2),
        'workload-and-age six | history + other pre-game: clustered Wald F': gc.wald(beta, cov_c, wl_idx, n_clusters=n_cl),
        'workload-and-age six | history + other pre-game: clustered score, sign-flip (ANTI-CONSERVATIVE: game columns in the null)':
            gc.cluster_score_test(T, HA, Yall, res_nw, other, player, n_flip=N_FLIP, seed=3)}
    v, V = beta[q:q + 2], cov_c[q:q + 2, q:q + 2]
    contrasts = {}
    for what, (n_prior, days) in CONTRASTS.items():
        cvec = np.array([np.log1p(n_prior) / SD_C, (np.log1p(min(days, 730)) - NEVER_DAYS) / SD_D])
        est, se = float(cvec @ v), float(np.sqrt(cvec @ V @ cvec))
        contrasts[what] = {'log_odds': est, 'se_clustered': se, 'odds_ratio': float(np.exp(est)),
                           'ci95': [float(np.exp(est - 1.96 * se)), float(np.exp(est + 1.96 * se))]}
    order = np.argsort(-np.abs(beta[:q] / se_c[:q]))[:8]
    R['inference'][tname] = {
        'n_cells': full['n_cells'], 'events': full['n_events'], 'n_clusters': int(n_cl),
        'sites_without_events': int((~full['active']).sum()), 'n_game_columns_fitted': q,
        'aliased': [d['name'] if isinstance(d, dict) else str(d) for d in dropped],
        'not_estimable': [r['name'] for r in removed],
        'loglik': {'model': full['ll'], 'history_only': hist['ll'], 'without_workload_and_age': res_nw['ll']},
        'coefficients': coefs, 'tests': tests, 'history_contrasts_vs_never_injured_at_site': contrasts,
        'history_coefficient_correlation_clustered': float(V[0, 1] / np.sqrt(V[0, 0] * V[1, 1])),
        'largest_abs_z_game_columns': [{'name': cn[i], 'z_clustered': float(beta[i] / se_c[i]),
                                        'odds_ratio_per_sd': float(np.exp(beta[i]))} for i in order]}
    with io.open(os.path.join(OUT, '%s_coefficients_%s.csv' % (TAG, tname.replace(' ', '_'))), 'w',
                 newline='', encoding='utf-8') as f:
        wr = csv.writer(f)
        wr.writerow(['name', 'beta_per_sd', 'se_clustered', 'z_clustered', 'odds_ratio_per_sd', 'or_lo95', 'or_hi95', 'raw_sd'])
        for c in coefs:
            wr.writerow([c['name'], '%.6f' % c['beta_per_sd'], '%.6f' % c['se_clustered'], '%.3f' % c['z_clustered'],
                         '%.4f' % c['odds_ratio_per_sd'], '%.4f' % c['or_ci95_clustered'][0],
                         '%.4f' % c['or_ci95_clustered'][1], '%.6g' % c['raw_sd']])
    print('\n--- %s: %s cells, %s events, %d clusters, %d game columns fitted (not estimable: %s)  %s'
          % (tname, format(full['n_cells'], ','), format(int(full['n_events']), ','), n_cl, q,
             ', '.join(r['name'] for r in removed) or 'none', stamp()), flush=True)
    for c in coefs[q:]:
        print('    %-45s beta %+.4f  clustered z %+7.2f' % (c['name'], c['beta_per_sd'], c['z_clustered']), flush=True)
    for what, c in contrasts.items():
        print('    OR %-32s %7.2f  (%.2f to %.2f)' % (what, c['odds_ratio'], c['ci95'][0], c['ci95'][1]), flush=True)
    for k, t in tests.items():
        p_txt = ('flip %.5f' % t['p_flip']) if 'p_flip' in t else ('log10 p %.1f' % t.get('log10p_F', t['log10p_chi2']))
        print('    %-100s %10.1f  df %3d  %s' % (k, t['stat'], t['df'], p_txt), flush=True)
    atomic_json(RESULT, R, indent=1, default=float)

# ================================================================== summary and expectations
banner('SUMMARY  mean held-out macro AUC over seasons, and differences against THE MODEL')
summary = {}
for tname in TARGETS:
    cells = R['heldout'][tname]
    seasons = [sp['name'] for sp in SPLITS]
    arms = list(cells[seasons[0]]['arms'])
    mean = {a: float(np.mean([cells[s]['arms'][a]['macro_auc'] for s in seasons])) for a in arms}

    def diff(a, b):
        d = [cells[s]['arms'][a]['macro_auc'] - cells[s]['arms'][b]['macro_auc'] for s in seasons]
        return {'mean': float(np.mean(d)), 'per_season': [float(x) for x in d],
                'seasons_at_or_above_0.005': int(sum(x >= 0.005 for x in d))}
    summary[tname] = {
        'mean_macro_auc': mean,
        'history_only_minus_pregame_only': diff('history only', 'pre-game 35 only (no history)'),
        'model_minus_history_only': diff(MODEL, 'history only'),
        'model_minus_without_workload_and_age': diff(MODEL, MODEL + ', without the six workload-and-age columns'),
        'per_site_scaling_minus_model': diff(MODEL + ', per-site history scaling (the harness)', MODEL)}
    print('  %s' % tname)
    for a, m in mean.items():
        print('    %-75s %.4f' % (a, m), flush=True)
    for k in ('history_only_minus_pregame_only', 'model_minus_history_only', 'model_minus_without_workload_and_age',
              'per_site_scaling_minus_model'):
        d = summary[tname][k]
        print('    %-45s %+.4f  (%d of %d seasons >= +0.005)' % (k, d['mean'], d['seasons_at_or_above_0.005'], len(seasons)),
              flush=True)
R['summary'] = summary

banner('EXPECTED AGAINST MEASURED')
R['expectations'] = {}


def verdict(k, expected, measured, ok):
    R['expectations'][k] = {'expected': expected, 'measured': measured, 'as_expected': bool(ok)}
    print('  %-3s %-13s expected %s\n      %13s measured %s' % (k, 'AS EXPECTED' if ok else 'NOT EXPECTED', expected, '', measured),
          flush=True)


ctl_d = [c['arms']['control: glm_refit.py design']['abs_difference'] for t in TARGETS if t in GLMREF_KEY
         for c in R['heldout'][t].values() if 'control: glm_refit.py design' in c['arms']]
if ctl_d:
    verdict('GP1', "glm_refit.py's pre-game arm reproduced to within 1e-6 macro AUC, every split and raw target",
            'largest difference %.2e over %d cells' % (max(ctl_d), len(ctl_d)), max(ctl_d) <= 1e-6)
else:
    print('  GP1 skipped: no control cells (glm_refit.json absent)', flush=True)
lp = {t: R['inference'][t]['tests']['history pair (2 df), clustered Wald'].get('log10p_F',
      R['inference'][t]['tests']['history pair (2 df), clustered Wald']['log10p_chi2']) for t in TARGETS}
verdict('GP2', 'history pair clustered Wald log10 p < -10 on every target', '; '.join('%s %.1f' % kv for kv in lp.items()),
        all(x < -10 for x in lp.values()))
sg = {t: (R['inference'][t]['coefficients'][-2]['beta_per_sd'], R['inference'][t]['coefficients'][-1]['beta_per_sd']) for t in TARGETS}
verdict('GP3', 'count coefficient > 0 and days coefficient < 0 on every target',
        '; '.join('%s %+.3f / %+.3f' % (t, a, b) for t, (a, b) in sg.items()), all(a > 0 and b < 0 for a, b in sg.values()))
g4 = {t: summary[t]['history_only_minus_pregame_only']['mean'] for t in TARGETS}
verdict('GP4', 'history-only minus pre-game-only > +0.10 (raw targets) and > +0.04 (episode targets)',
        '; '.join('%s %+.4f' % kv for kv in g4.items()),
        all(v > (0.10 if t.startswith('raw') else 0.04) for t, v in g4.items()))
g5 = {t: summary[t]['model_minus_history_only']['mean'] for t in TARGETS}
verdict('GP5', 'THE MODEL minus history-only within [-0.010, +0.020] on every target',
        '; '.join('%s %+.4f' % kv for kv in g5.items()), all(-0.010 <= v <= 0.020 for v in g5.values()))
g6 = {t: summary[t]['model_minus_without_workload_and_age']['mean'] for t in TARGETS}
verdict('GP6', '|THE MODEL minus the model without the six workload-and-age columns| < 0.005 on every target',
        '; '.join('%s %+.4f' % kv for kv in g6.items()), all(abs(v) < 0.005 for v in g6.values()))
if QUICK:
    print('  (quick run: one season, two targets; GP4-GP6 are read on that season only)', flush=True)
atomic_json(RESULT, R, indent=1, default=float)
print('\nwrote %s  %s' % (RESULT, stamp()), flush=True)
