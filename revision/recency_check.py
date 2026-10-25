"""Convergence revision: is the "recency vanishes on the episode label" result real or built in?

WHY.  glm_pregame.py (10-20) found that on the episode label the days-since-last-injury
coefficient is near zero (clustered z -1.3 / -0.5), against a strong recency effect on the raw label
(odds ratio 14.1 at 30 days, 1.8 at 730+).  A GLM-first paper would lead with that.  But the
history input counts days since the last injury at the site STARTED (v70_run.py:161), and the
episode label merges a same-site absence that begins within 30 days of the previous one's return.
A player who is playing again shortly after an injury is therefore, for a while, barely able to have
an episode start at that site: short delays are suppressed BY DEFINITION.  A single log-linear days
term cannot separate that suppression from a genuine absence of recency, so this script replaces it
with delay bands.

THE MODEL.  Per cell (player-game g, site s), unweighted maximum likelihood on all 175,349
player-games of the modelled window, player-clustered standard errors:
    logit P(y[g, s] = 1) = a_s + c * log1p(prior injuries at s) + sum_b d_b * 1[delay band b]
  delay = days since the last injury at s began; bands (0,30], (30,60], (60,90], (90,180],
  (180,365], (365,730], >730; reference: never injured at s.  No game columns: this asks what the
  history inputs carry, as glm_pregame.py's history-only arm does.
Targets: raw and episode y_next and y_pre (episode_label.py).  Also printed, with no model: events,
cells and the pooled positive rate per band.

EXPECTED VALUES, written 2026-10-21 before the first run
  RC1 partition.  The bands plus "never injured at s" partition all 3,156,282 cells, every target.
  RC2 built-in suppression.  Episode y_next: the (0,30] odds ratio is BELOW the (90,180] odds ratio.
  RC3 raw recency.  Raw y_next: the band odds ratios fall from (0,30] to (365,730] (each band at or
      below the one before, allowing one exception).
  NOT PREDICTED, the substantive question: on the episode label, beyond the merge window, do the
  odds ratios fall from (90,180] to (365,730]?  Reported with intervals either way.

Run (WSL):  python3 -u recency_check.py           all four targets
            python3 -u recency_check.py --quick   raw and episode y_next only
REVISION_REPLICATE=B writes an independent copy for compare_replicates.py.
--labels d6 (10-22): labels and history from revision/d6/injuries_derived_d6.csv (d6_labels.py), into recency_check_d6*.json.
"""
import hashlib
import io
import json
import os
import sys
import time

import numpy as np

import stackdump  # noqa: F401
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
NAME = 'recency_check' + ('_' + LABELS_SRC if D6 else '') + ('_rep' + REP if REP else '')
TAG = NAME + '_quick' if QUICK else NAME
RESULT = os.path.join(OUT, TAG + '.json')
BANDS = [(0, 30), (30, 60), (60, 90), (90, 180), (180, 365), (365, 730), (730, None)]
t0 = time.time()


def stamp():
    return '[%.1f min]' % ((time.time() - t0) / 60)


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def band_name(lo, hi):
    return '(%d,%d]' % (lo, hi) if hi is not None else '>%d' % lo


frozen = sha(ROOT + '/injury_data/injuries_derived.csv')
assert frozen == sha(os.path.join(DATA, 'injuries_derived.csv')), 'the harness would not read the frozen v1 build'
SRC = io.open(ROOT + '/repo/reference/v70_run.py', encoding='utf-8').read()
CUT = SRC.index("PART = os.path.join(OUTPUT_DIR, 'v70_partial.json')")
G = {'__name__': '__main__', '__file__': ROOT + '/repo/reference/v70_run.py'}
exec(compile(SRC[:CUT], 'v70_definitions', 'exec'), G)

games = G['games']
N = G['N_LABELS']
n_games = len(games)
assert n_games == 175349 and n_games * N == 3156282
assert int(G['y_next'].sum()) == 12835 and int(G['y_season'].sum()) == 5123
if D6:
    import d6_labels
    D6_INFO = d6_labels.apply(G, d6_labels.PATHS[LABELS_SRC])
    EP_NEXT, EP_SEASON = D6_INFO['episode']
    EP_COUNTS = D6_INFO['counts']
else:
    EP_NEXT, EP_SEASON, EP_COUNTS = episode_label.build(G)
TARGETS = {'raw y_next': G['y_next'], 'raw y_pre': G['y_season'],
           'episode y_next': EP_NEXT, 'episode y_pre': EP_SEASON}
if QUICK:
    TARGETS = {'raw y_next': G['y_next'], 'episode y_next': EP_NEXT}
player = games['PLAYER_ID'].values.astype(np.int64)

count = G['inj_count_raw'].astype(np.float64)                 # (n, 18) prior injuries at the site
days = G['days_since_raw'].astype(np.float64)                  # 9999 where there is none
never = count == 0
assert np.array_equal(never, days >= 9999), 'count and days disagree about "never injured at this site"'
masks = []
for lo, hi in BANDS:
    m = ~never & (days > lo) & ((days <= hi) if hi is not None else True)
    masks.append(m)
cover = never.astype(int) + sum(m.astype(int) for m in masks)
RC1 = bool((cover == 1).all())
print('RC1 partition: every cell in exactly one of never + %d bands: %s  (%s cells)' % (len(BANDS), RC1, format(cover.size, ',')),
      flush=True)
assert RC1
H = np.stack([np.log1p(count)] + [m.astype(np.float64) for m in masks], axis=2)    # (n, 18, 1 + bands)
T0 = np.zeros((n_games, 0))
names = ['log1p(prior injuries at site)'] + ['delay ' + band_name(lo, hi) for lo, hi in BANDS]

R = json.load(open(RESULT)) if os.path.exists(RESULT) else {}
ME = ''.join(sha(os.path.join(HERE, f)) for f in (os.path.basename(__file__), 'episode_label.py', 'glm_core.py')
             + (('d6_labels.py', os.path.join('d6', 'injuries_derived_%s.csv' % LABELS_SRC)) if D6 else ()))
assert not R or R.get('meta', {}).get('script_sha256') == ME, RESULT + ' was written by another version of this script'
R.setdefault('fits', {})
R['meta'] = {'script': 'revision/recency_check.py', 'script_sha256': ME, 'quick': QUICK, 'frozen_injuries_sha256': frozen,
             'episode_counts': EP_COUNTS, 'bands_days_since_last_injury_start': [band_name(*b) for b in BANDS]}

for tname, Yall in TARGETS.items():
    if tname in R['fits']:
        print('--- %s: already done' % tname, flush=True)
        continue
    Y = np.asarray(Yall, dtype=np.float64)
    desc = {'never injured at site': {'cells': int(never.sum()), 'events': int(Y[never].sum()),
                                      'rate': float(Y[never].mean())}}
    for (lo, hi), m in zip(BANDS, masks):
        desc[band_name(lo, hi)] = {'cells': int(m.sum()), 'events': int(Y[m].sum()),
                                   'rate': float(Y[m].mean()) if m.any() else float('nan')}
    res = gc.fit(T0, H, Y)
    assert res['converged'], res['status']
    cov, n_cl = gc.cov_cluster(res, gc.game_scores(T0, H, Y, res), player)
    b, se = res['beta'], np.sqrt(np.diag(cov))
    coefs = {}
    for k, nm in enumerate(names):
        coefs[nm] = {'beta': float(b[k]), 'se_clustered': float(se[k]), 'odds_ratio': float(np.exp(b[k])),
                     'ci95': [float(np.exp(b[k] - 1.96 * se[k])), float(np.exp(b[k] + 1.96 * se[k]))]}
    R['fits'][tname] = {'events': res['n_events'], 'n_clusters': int(n_cl), 'loglik': res['ll'],
                        'descriptive': desc, 'coefficients': coefs}
    print('\n--- %s: %s events, %d clusters  %s' % (tname, format(int(res['n_events']), ','), n_cl, stamp()), flush=True)
    print('    %-28s %10s %8s %9s   %s' % ('band (days since last start)', 'cells', 'events', 'rate', 'odds ratio vs never, count held fixed'))
    print('    %-28s %10s %8d %9.5f' % ('never injured at site', format(desc['never injured at site']['cells'], ','),
                                       desc['never injured at site']['events'], desc['never injured at site']['rate']))
    for lo, hi in BANDS:
        nm, d = band_name(lo, hi), desc[band_name(lo, hi)]
        c = coefs['delay ' + nm]
        print('    %-28s %10s %8d %9.5f   %6.2f (%.2f to %.2f)' % (nm, format(d['cells'], ','), d['events'], d['rate'],
                                                                   c['odds_ratio'], c['ci95'][0], c['ci95'][1]), flush=True)
    c = coefs[names[0]]
    print('    log1p(count) odds ratio per unit %.2f (%.2f to %.2f)' % (c['odds_ratio'], c['ci95'][0], c['ci95'][1]), flush=True)
    atomic_json(RESULT, R, indent=1, default=float)

print('\nEXPECTED AGAINST MEASURED', flush=True)
R['expectations'] = {'RC1': {'expected': 'bands + never partition every cell', 'measured': RC1, 'as_expected': RC1}}


def orr(t, band):
    return R['fits'][t]['coefficients']['delay ' + band]['odds_ratio']


e = orr('episode y_next', '(0,30]'), orr('episode y_next', '(90,180]')
ok2 = e[0] < e[1]
R['expectations']['RC2'] = {'expected': 'episode y_next: OR (0,30] below OR (90,180]', 'measured': '%.2f vs %.2f' % e,
                            'as_expected': bool(ok2)}
seq = [orr('raw y_next', band_name(lo, hi)) for lo, hi in BANDS[:-1]]
rises = sum(seq[i + 1] > seq[i] for i in range(len(seq) - 1))
ok3 = rises <= 1
R['expectations']['RC3'] = {'expected': 'raw y_next: ORs fall from (0,30] to (365,730], at most one exception',
                            'measured': ' > '.join('%.2f' % x for x in seq), 'as_expected': bool(ok3)}
for k, v in R['expectations'].items():
    print('  %-3s %-13s expected %s\n      %13s measured %s' % (k, 'AS EXPECTED' if v['as_expected'] else 'NOT EXPECTED',
                                                               v['expected'], '', v['measured']), flush=True)
for t in TARGETS:
    if t.startswith('episode'):
        print('  NOT PREDICTED  %s beyond the merge window: (90,180] %.2f, (180,365] %.2f, (365,730] %.2f, >730 %.2f'
              % (t, orr(t, '(90,180]'), orr(t, '(180,365]'), orr(t, '(365,730]'), orr(t, '>730')), flush=True)
atomic_json(RESULT, R, indent=1, default=float)
print('\nwrote %s  %s' % (RESULT, stamp()), flush=True)
