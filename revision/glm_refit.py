"""Convergence revision, Tasks A and C: BPNet-Linear refitted as a pooled logistic regression.

Referee 2, item 2: "The proposed model is essentially a pooled logistic regression ... Describe
and fit it as a GLM ... This would give standard errors and formal tests, for example a test of
whether the 145 game features add anything as a group."
Referee 1: "A pooled long-format logistic regression with body-part one-hot and identical
features is essentially the proposed model, and a history-only model would directly test the
'signal is concentrated' claim."

INPUTS.  The frozen v1 build only, through the shared harness (repo/reference/v70_run.py), with
the raw labels the referees read: y_next (7-day) and y_season (the paper's y-pre).  Nothing is
written outside ~/nba_data/revision/.

WHAT IS FITTED.  For each label, logit(cell g,s) = a_s + T_g'u + H_gs'v with 18 site intercepts,
no global intercept, the 145 game-log columns T and the 2 injury-history inputs H.  Unweighted
maximum likelihood by explicit Newton-Raphson (glm_core.py); statsmodels is not installed in the
environment the paper's numbers came from and is deliberately not added to it.  Game columns
that are linear combinations of earlier ones are dropped and named, and so is any column whose
coefficient has no finite maximum (quasi-complete separation), with the reason.

DENOMINATORS AND PARTITION, asserted below before anything is fitted
  games 175,349; coded injuries 7,032; cells 175,349 x 18 = 3,156,282
  positive cells y_next 12,835 and y_season 5,123
  inner, hold and val rows of every split are disjoint and val is one whole season

EXPECTED VALUES, written before the first run.  Each is printed next to what was measured.
  E1 collapse.  An affine function of the 165 inputs, fitted to BPNet-Linear's output logits on
     half of the validation cells, reproduces the other half with R^2 >= 0.99999.  If it does
     not, the claim that the network is a logistic regression is wrong.
  E2 control arm.  BPNet-Linear retrained here averages within 0.005 of the paper's 0.7478
     (y_next) and 0.8085 (y_pre).
  E3 same function class, different estimator.  Unpenalised GLM minus BPNet-Linear, 4-split mean
     macro AUC: y_next in [-0.010, +0.005], y_pre in [-0.020, +0.005].  The GLM is expected to
     be the lower one because BPNet-Linear is regularised (dropout 0.5, weight decay, at most 12
     epochs) and the first split has under ten events per coefficient on y_pre.  A ridge GLM
     with its penalty chosen on the hold season is expected within 0.005 of BPNet-Linear.
  E4 positive control.  The two history coefficients have clustered |z| above 10.
  E5 the referee's test.  The game block is REJECTED at the smallest attainable sign-flip
     p-value for both labels.  A rejection contradicts "the game features add nothing"; it does
     not contradict "nearly all the signal is in two features", which is an effect-size claim
     and is answered by E8.
  E6 negative control with no mechanism.  Blocks of 10 simulated columns that persist within
     player but are unrelated to anything are rejected at the 5% level no more than 8.5% of the
     time (upper binomial bound for a true 5% at 200 blocks).
  E7 wrong-player placebo.  With every player's game rows replaced by another player's, the
     real score statistic exceeds every placebo statistic, and the placebo fit does not beat the
     history-only fit out of sample (difference at most +0.002).
  E8 effect size.  Full GLM minus history-only GLM, held-out macro AUC: y_next between +0.005
     and +0.030; y_pre between +0.040 and +0.100 and larger than y_next, because the game block
     contains the box score of the very game the label is attached to.
  E9 top-of-ranking footing.  Removing the per-site class-weight offset from BPNet-Linear leaves
     its macro AUC unchanged (to 1e-6) and raises its pooled P@1%; the unweighted GLM is also
     above BPNet-Linear as trained.  Whether either reaches CB-long is not predicted.

WHAT TWO SMOKE TESTS CHANGED.  One split, one seed, two placebo swaps each, run to shake out the
code and not reported anywhere.  E1 to E9 stand exactly as written above.
  (a) The unpenalised maximum does not exist for the full design.  LOOSE_BALLS equals
      LOOSE_BALLS_OFF + LOOSE_BALLS_DEF except on four games (in 2017-18 and 2018-19, so in the
      training rows of every split), none of which precedes an injury, so that combination's
      coefficient runs to infinity.
      Fits now go through fit_estimable(), which removes such a column and reports the rows
      involved.  PACE_PER40 is PACE rescaled to within rounding (0.04% of its spread is its
      own) and ADV_NET_RATING is offensive minus defensive rating to within rounding (0.14%);
      the aliasing tolerance is now 0.2%, which drops and names both.
  (b) The wrong-player placebo is noisy at two swaps and nothing should be read from it yet.
      The first smoke test put it 0.009 ABOVE history-only and I wrote down a mechanism for
      that (the swap keeps roughly where in a season a game falls).  The second, after (a) was
      fixed, put the same placebo 0.008 BELOW.  A sign change between two runs is a spread, not
      an effect, and the mechanism is withdrawn.  The full run uses ten swaps and prints their
      standard deviation.  Two further placebos are kept because they separate things E7 cannot:
  E7b another player's games from a RANDOM position in that player's career (no player, no
      calendar): expected not above history-only by more than +0.002, and never reaching the
      real score statistic.  Same expectation as E7; a difference between E7 and E7b would be
      the calendar effect that was claimed too early.
  E7c another player's game on the SAME DATE (calendar and game-day context kept, the player's
      own game removed): NO direction is predicted.  It is reported as a decomposition of the
      full model's gain over history-only into "what day it is" and "what this player did".
  (c) On that one split the GLM fitted with BPNet-Linear's own class and season weights matched
      BPNet-Linear's macro AUC to 0.0003, which would make the gap between the two a matter of
      loss weighting rather than of regularisation as E3 supposes.  But the two rankings agreed
      only 0.55 within site, lower than the unweighted GLM's 0.81, so equal AUC is not yet
      evidence of an equal model.  Both arms and both correlations are reported for all splits.

WHAT AN INDEPENDENT CODE REVIEW CHANGED, also before the full run.
  - E7 and E7b compare a mean over a finite number of swaps with +0.002.  The clause is now read
    as "the gap less two standard errors over swaps is at most +0.002", each season draws its
    own swaps, and the bare mean and its standard error are both printed.
  - The last-game and earlier-window y_next scores were averaged over different site lists.
    They and the y_next figure beside them now share one list per season.
  - "Largest game coefficient" was a maximum over every fitted column, so it picked the noisiest
    estimate.  The ratio that carries an interval now uses the largest coefficient with
    clustered |z| above 2 and keeps that one column fixed through the bootstrap.
  - The seven columns first called "schedule" are mostly the player's own appearance pattern
    (his games-played count, the gap since his last appearance), and are named that.
  - E6's noise blocks were tested given the full fitted model.  With 130-odd game columns in the
    null the score test over-rejects in simulation, so that control could fail with nothing
    wrong.  The blocks are now tested given history only, which is the headline's own null.
  - For the same reason the two conditional block tests (same-game given pre-game, and the
    reverse) are printed with a warning: their sign-flip p-values are anti-conservative.

WHAT THE FIRST FULL RUN CHANGED.  It stopped in the second season.  With history standardised
per site, a cell at site "Other" with one prior injury there has a z-score near 40, so the
shared history coefficient moves its logit by about 13; the fit including the hold season has
four events at that site, and plain Newton overshot the site's intercept until the information
was no longer positive definite.  The maximum is finite.  The solver now damps such steps, and
fit_estimable raises instead of deleting game columns when the weak direction belongs to a site
intercept or to history.  No expectation was touched.  The z-score of 40 is itself a property of
the model as the paper trains it and is reported with the common-scale fit beside it.

WHAT THE SECOND FULL RUN CHANGED.  It stopped in the third season, in a penalised fit, at the same
site.  The line search, on failing to find any fraction of a step that helped, took the step
anyway, and the "Other" intercept left for minus one billion.  A refused step is now refused: the
system is damped and tried again, and no coefficient moves more than ten units in one iteration.
All ten penalties of that season now converge to the same intercept (about -34).  That intercept
is printed with the base-rate log-odds beside it (about -10): the fit gives the site's real events
a probability near zero in order to cancel the +34 that per-site scaling hands a prior injury
there.  "Other" has four to seven positive cells and is never in a macro AUC, so no reported AUC
depends on it; it is kept in the likelihood because it is in the model the paper trains.

WHAT THE THIRD FULL RUN CHANGED.  It was not a fault of the script: the machine it ran on was shut
down 86 minutes in, with Part 1 (all four seasons) and Part 2 for the 7-day label finished and
saved.  --resume continues from those files instead of repeating them.  It refuses unless the
saved run's settings are identical, reloads the validation predictions, checks that they
reproduce the saved macro AUCs, then does Part 3 first (it needs only those predictions), then
Part 2 for whatever label is missing.  Nothing in Part 1 or Part 2 was edited to add it; the copy
that ran is kept as glm_refit_as_run_1013_0921.py.  One difference from an uninterrupted run is
known and measured: the GLM linear predictors were saved in single precision, so a resumed Part 3
ranks values rounded to about seven digits (the control line in Part 3 prints what that moves when
an uninterrupted result exists to compare with).

Run (WSL):  python3 -u glm_refit.py              full run
            python3 -u glm_refit.py --quick      smoke test: last split, one seed, tiny controls
            python3 -u glm_refit.py --no-cblong  skip the CatBoost arm
"""
import gc as pygc
import hashlib
import io
import json
import os
import sys
import time

import numpy as np
from scipy import stats

QUICK = '--quick' in sys.argv
NO_TREE = '--no-cblong' in sys.argv
RESUME = '--resume' in sys.argv      # continue an interrupted run of THIS version from its own files

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import glm_core as gc  # noqa: E402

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
# v1-specific controls (stored per-seed values, v1 label counts) are skipped or reported for reference only.
LABELS_SRC = sys.argv[sys.argv.index('--labels') + 1] if '--labels' in sys.argv else 'v1'
assert LABELS_SRC in ('v1', 'd6', 'd6keep'), LABELS_SRC
D6 = LABELS_SRC != 'v1'
NAME = 'glm_refit' + ('_' + LABELS_SRC if D6 else '') + ('_rep' + REP if REP else '')
TAG = NAME + '_quick' if QUICK else NAME

N_FLIP = 9999 if QUICK else 99999
NOISE_K, NOISE_Q = (20, 10) if QUICK else (200, 10)
PLACEBO_K = 20 if QUICK else 200
PLACEBO_AUC_K = 2 if QUICK else 10
BOOT_COEF = 20 if QUICK else 300
BOOT_AUC = 40 if QUICK else 400
RIDGE_GRID = [0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0, 3000.0]
# A game column is dropped as numerically aliased when under 0.2% of its spread is its own.  At
# that level the columns that go are exact identities, PACE_PER40 (PACE rescaled, 0.04%) and
# ADV_NET_RATING (offensive minus defensive rating up to 0.05-point rounding, 0.14%); left in,
# the last one gives three coefficients whose standard errors are several units per SD.
ALIAS_TOL = 2e-3
PAPER = {'y_next': 0.7478, 'y_season': 0.8085}
NICE = {'y_next': 'y_next', 'y_season': 'y_pre'}
SAME_GAME = 'same-game box score (post-hoc)'
# Pre-game columns built from the player's OWN appearances: GAME_NUMBER_IN_SEASON is his count
# of games played (it equals the team's schedule ordinal on only 27% of rows), DAYS_REST is the
# gap since his previous appearance.  They fall behind the calendar whenever he misses a game,
# so they are partly a record of recent absence, not a schedule.  HOME_AWAY is the one true
# schedule column here.
APPEARANCE = ['HOME_AWAY', 'GAME_NUMBER_IN_SEASON', 'STD_GAMES_PLAYED', 'DAYS_REST', 'IS_BACK_TO_BACK',
              'GAMES_L7_DAYS', 'GAMES_L14_DAYS']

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
loaded = sha(os.path.join(DATA, 'injuries_derived.csv'))
print('frozen v1 injuries_derived.csv  sha256 %s' % frozen[:16])
print('copy the harness reads          sha256 %s' % loaded[:16], flush=True)
assert frozen == loaded, 'the harness would not be reading the frozen v1 build'

SRC = io.open(ROOT + '/repo/reference/v70_run.py', encoding='utf-8').read()
CUT = SRC.index("PART = os.path.join(OUTPUT_DIR, 'v70_partial.json')")
G = {'__name__': '__main__', '__file__': ROOT + '/repo/reference/v70_run.py'}
exec(compile(SRC[:CUT], 'v70_definitions', 'exec'), G)
if D6:
    import d6_labels                                            # C1-C3 asserted, then labels and history rebound
    D6_COUNTS = d6_labels.apply(G, d6_labels.PATHS[LABELS_SRC])['counts']

games = G['games']
N = G['N_LABELS']
TABN = list(G['feature_cols'])
LABELS = {'y_next': G['y_next'], 'y_season': G['y_season']}
n_games = len(games)
assert n_games == 175349 and N == 18 and G['TAB_DIM'] == 145 == len(TABN)
assert n_games * N == 3156282
if not D6:
    assert int(LABELS['y_next'].sum()) == 12835 and int(LABELS['y_season'].sum()) == 5123
player = games['PLAYER_ID'].values.astype(np.int64)
uniq_players, pinv = np.unique(player, return_inverse=True)
n_players = len(uniq_players)
PLAYER_ROWS = [np.where(pinv == k)[0] for k in range(n_players)]
_, dinv = np.unique(games['GAME_DATE'].values, return_inverse=True)
DATE_ROWS = [np.where(dinv == k)[0] for k in range(int(dinv.max()) + 1)]
ID2BP = {v: k for k, v in G['BODY_PART_TO_ID'].items()}
SITES = [ID2BP[k] for k in range(N)]
print('CONTROL panel %s games x %d sites = %s cells; %s players; positive cells y_next %s, y_pre %s  %s'
      % (format(n_games, ','), N, format(n_games * N, ','), format(n_players, ','),
         format(int(LABELS['y_next'].sum()), ','), format(int(LABELS['y_season'].sum()), ','),
         stamp()), flush=True)

tab64 = G['tab_X'].astype(np.float64)
ic64 = G['inj_count_log'].astype(np.float64)
dl64 = G['days_log'].astype(np.float64)

# the paper's own per-seed BPNet-Linear numbers, to check that this process is on the same
# random stream as the run that produced Table 5
V70 = json.load(io.open(ROOT + '/repo/reference/v70_table2.json'))['results']['BPNet-Linear']
LAST_GAME = (LABELS['y_next'] > 0) & (LABELS['y_season'] > 0)     # the positive is the last game played
if not D6:
    assert int(LAST_GAME.sum()) == 5025 and int(((LABELS['y_next'] > 0) & ~LAST_GAME).sum()) == 7810
print('CONTROL y_next positive cells: 5,025 on the last game before the absence + 7,810 on earlier games '
      'in the 7-day window = 12,835', flush=True)

# One definition of which game columns describe the target game: feature_timing.json, written
# by check_feature_timing.py from a recomputation of every engineered column.  It is NOT the
# "same-game box score (post-hoc)" group of freeze/features.json, which holds 13 columns that
# are known before tip-off; that group is read here only to print the difference.
TIMING = json.load(io.open(os.path.join(HERE, 'feature_timing.json')))
assert TIMING['bytes'] == os.path.getsize(os.path.join(DATA, 'game_level_stats_2015_2025.csv')), \
    'feature_timing.json was computed on a different game table'
assert not TIMING['unresolved']
same_set = {TABN.index(c) for c in TIMING['same_game']}
other_set = {TABN.index(c) for c in TIMING['pre_game']}
assert len(same_set) == 110 and len(other_set) == 35 and not same_set & other_set
assert same_set | other_set == set(range(145))
GROUPS = json.load(io.open(os.path.join(DATA, 'freeze', 'features.json')))['groups']
frozen_group = {TABN.index(c) for c in GROUPS[SAME_GAME]}
assert same_set <= frozen_group and len(frozen_group - same_set) == 13
appearance_set = {TABN.index(c) for c in APPEARANCE}
assert appearance_set <= other_set
print('CONTROL the 145 game columns partition into %d same-game + %d pre-game; the features.json '
      '"post-hoc" group has %d, of which %d are pre-game'
      % (len(same_set), len(other_set), len(frozen_group), len(frozen_group - same_set)), flush=True)

SPLITS = []
for sp in G['VAL_SCHEDULE']:
    inner, hold, vl = G['split_idx'](sp)
    assert not set(inner) & set(hold) and not set(inner) & set(vl) and not set(hold) & set(vl)
    assert (games['SEASON'].values[vl] == sp['name']).all()
    SPLITS.append({'name': sp['name'], 'inner': inner, 'hold': hold, 'val': vl})
    print('  split %s  inner %s  hold %s  val %s rows' % (sp['name'], format(len(inner), ','),
                                                         format(len(hold), ','),
                                                         format(len(vl), ',')), flush=True)
if QUICK:
    SPLITS = SPLITS[-1:]
SEEDS = G['SEEDS_NEURAL'][:1] if QUICK else G['SEEDS_NEURAL']
TREE_SEEDS = G['SEEDS_TREE'][:1] if QUICK else G['SEEDS_TREE']
NO_T = np.array([], dtype=int)


# ------------------------------------------------------------------ helpers
def history(fit_rows, scaling):
    """(n, 18, 2).  'site' reproduces the harness: each site's history column is standardised by
    that site's own mean and sd over the fitting rows.  'common' uses one mean and sd for all
    sites, so one coefficient means the same raw change at every site."""
    out = np.empty((n_games, N, 2))
    for k, raw in enumerate((ic64, dl64)):
        if scaling == 'site':
            mean, sd = raw[fit_rows].mean(0), raw[fit_rows].std(0)
        else:
            mean, sd = raw[fit_rows].mean(), raw[fit_rows].std()
        out[:, :, k] = (raw - mean) / np.where(sd > 0, sd, 1.0)
    return out


def design(fit_rows, scaling='site'):
    Tz, _, _ = gc.standardise(tab64[fit_rows], tab64)
    # run on the raw columns so a dropped column is described in its own units (the check centres
    # and scales each column itself, so the kept set is the same as on the standardised ones)
    kept, dropped, near = gc.aliased_columns(tab64[fit_rows], TABN, tol=ALIAS_TOL, near=10 * ALIAS_TOL)
    return {'T': Tz, 'H': history(fit_rows, scaling), 'kept': kept, 'dropped': dropped, 'near': near}


def mle(T, H, Y, rows, cols, w=None):
    """Maximum likelihood on `rows` using game columns `cols` of T, minus any that have no
    finite maximum.  Returns the fit, the columns actually used and what was removed."""
    res, used, removed = gc.fit_estimable(T[rows][:, cols], H[rows], Y[rows], [TABN[j] for j in cols], w=w)
    assert res['converged']
    return res, np.asarray(cols)[used], removed


def eta_for(res, T, H, rows):
    """Linear predictor on `rows`.  A site with no events in the fit has no finite intercept; it
    keeps its within-site ordering and is pushed to the bottom of any pooled ranking."""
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


def macro(y, s, sites=None):
    sites = supported(y) if sites is None else sites
    return float(np.nanmean([auc_rank(y[:, i], s[:, i]) for i in sites])) if sites else np.nan


def macro_subset(y, keep_pos, s, sites):
    """Macro AUC of a subset of the positives against ALL negatives, over the given sites."""
    vals = []
    for i in sites:
        pos = keep_pos[:, i]
        rows = pos | (y[:, i] == 0)
        vals.append(auc_rank(pos[rows], s[rows, i]))
    return float(np.mean(vals)) if vals else float('nan')


def both_kinds_sites(y, last):
    """Sites where the last-game positives AND the earlier-window positives each reach the
    minimum support, so the two can be compared with each other and with y_next on one list."""
    k = G['MIN_VAL_SUPPORT']
    return [i for i in range(N) if last[:, i].sum() >= k and ((y[:, i] > 0) & ~last[:, i]).sum() >= k]


def top_share(s, k_pct=0.01):
    """Share of cells the harness's precision_at_topk actually selects.  It takes every cell
    tied with the threshold, so a model with few distinct scores selects far more than 1%."""
    flat = np.asarray(s).reshape(-1)
    return float((flat >= np.sort(flat)[-max(1, int(len(flat) * k_pct))]).mean())


def site_pos_weight(y_fit):
    return (len(y_fit) - y_fit.sum(0)) / np.maximum(y_fit.sum(0), 1)


def logit(p):
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-7, 1 - 1e-7)
    return np.log(p) - np.log1p(-p)


def wrong_player_rows(rng, random_offset):
    """Row map giving each player another player's games.  Players are put in a random cycle
    and each takes the next one's rows, so nobody keeps their own; a donor with fewer games is
    cycled through.  With `random_offset` the donor's games start from a random point in the
    donor's career, which destroys any alignment in calendar time; without it game k maps to
    the donor's game k, which roughly preserves where in a season the game falls."""
    order = rng.permutation(n_players)
    out = np.empty(n_games, dtype=np.int64)
    for a, b in zip(order, np.roll(order, -1)):
        mine, donor = PLAYER_ROWS[a], PLAYER_ROWS[b]
        start = int(rng.integers(len(donor))) if random_offset else 0
        out[mine] = donor[(np.arange(len(mine)) + start) % len(donor)]
    return out


def same_date_rows(rng):
    """Row map giving each game the row of a different player who played on the same date."""
    out = np.arange(n_games)
    for rows in DATE_ROWS:
        if len(rows) > 1:
            perm = rng.permutation(rows)
            out[perm] = np.roll(perm, -1)
    return out


PLACEBOS = {
    'wrong player, random career position': lambda rng: wrong_player_rows(rng, True),
    'wrong player, same career position': lambda rng: wrong_player_rows(rng, False),
    'another player, same date': same_date_rows,
}

_y = LABELS['y_next'][SPLITS[-1]['val']]
_s = np.random.default_rng(0).random(_y.shape)
assert abs(macro(_y, _s) - G['macro_auc'](_y, _s)) < 1e-12, 'local macro AUC disagrees with the harness'
for _name, _make in PLACEBOS.items():
    _swap = _make(np.random.default_rng(0))
    _own = float((player[_swap] == player).mean())
    assert _own < 1e-3, (_name, _own)
_swap = same_date_rows(np.random.default_rng(0))
assert (games['GAME_DATE'].values[_swap] == games['GAME_DATE'].values).all()
print('CONTROL local macro AUC equals the harness macro_auc; every placebo gives a row another '
      'player\'s game; the same-date placebo keeps every date', flush=True)

R = {'meta': {'script': 'revision/glm_refit.py', 'quick': QUICK,
              'frozen_injuries_sha256': frozen,
              'harness_sha256': sha(ROOT + '/repo/reference/v70_run.py'),
              'n_games': n_games, 'n_cells': n_games * N, 'n_players': n_players,
              'positive_cells': {k: int(v.sum()) for k, v in LABELS.items()},
              'seeds_neural': list(SEEDS), 'seeds_tree': list(TREE_SEEDS),
              'splits': [s['name'] for s in SPLITS], 'n_flip': N_FLIP, 'alias_tolerance': ALIAS_TOL,
              'feature_timing_from': 'revision/feature_timing.json (110 same-game, 35 pre-game)',
              'numpy': np.__version__},
     'protocol': {}, 'inference': {}, 'paired': {}, 'expectations': {}}


def save():
    with open(os.path.join(OUT, TAG + '.json'), 'w') as f:
        json.dump(R, f, indent=1, default=float)


def load_saved():
    """Part 1 (and any finished label of Part 2) of an interrupted run of this script.

    Results come from its JSON and the validation predictions from its npz.  The run must have
    been made under identical settings (the whole meta block is compared) and must have finished
    Part 1.  GLM linear predictors were stored in single precision, so a resumed Part 3 ranks
    values rounded to about seven digits; the check below and the one in part3() show what that
    is worth."""
    jp, zp = os.path.join(OUT, TAG + '.json'), os.path.join(OUT, TAG + '_val_predictions.npz')
    assert os.path.exists(jp) and os.path.exists(zp), 'nothing to resume from in ' + OUT
    S = json.load(open(jp))
    now = json.loads(json.dumps(R['meta'], default=float))
    assert S['meta'] == now, 'the saved run was made under different settings: %s' % sorted(
        k for k in set(S['meta']) | set(now) if S['meta'].get(k) != now.get(k))
    assert list(S['protocol']) == [s['name'] for s in SPLITS], 'the saved run did not finish Part 1'
    z = np.load(zp)
    pred = {}
    for s in SPLITS:
        n = s['name']
        assert np.array_equal(z['%s__rows' % n], s['val']), 'saved predictions are for other rows'
        pred[n] = {'val_rows': s['val'],
                   'bpnet': [tuple(z['%s__bpnet_%s_seed%d' % (n, lab, k)] for lab in LABELS) for k in range(len(SEEDS))],
                   'cblong': [tuple(z['%s__cblong_%s_seed%d' % (n, lab, k)] for lab in LABELS)
                              for k in range(0 if NO_TREE else len(TREE_SEEDS))],
                   'eta': {lab: {key[len('%s__eta_%s__' % (n, lab)):]: z[key].astype(np.float64)
                                 for key in z.files if key.startswith('%s__eta_%s__' % (n, lab))} for lab in LABELS}}
    # the predictions must be the ones the stored scores were computed from
    worst = 0.0
    for s in SPLITS:
        for li, (lab, Y) in enumerate(LABELS.items()):
            yv = Y[s['val']]
            sites = supported(yv)
            stored = S['protocol'][s['name']]['arms'][lab]
            got = {'BPNet-Linear': np.mean([macro(yv, v[li], sites) for v in pred[s['name']]['bpnet']])}
            for arm, eta in pred[s['name']]['eta'][lab].items():
                got[arm] = macro(yv, eta, sites)
            worst = max([worst] + [abs(got[a] - stored[a]['macro_auc']) for a in got if 'macro_auc' in stored.get(a, {})])
    assert worst < 1e-5, 'saved predictions do not reproduce the saved scores (largest difference %.1e)' % worst
    print('RESUMED from %s (written %s): Part 1 for %d seasons, Part 2 for %s.  Macro AUC recomputed from the saved '
          'predictions differs from the stored values by at most %.1e'
          % (jp, time.strftime('%m-%d %H:%M', time.localtime(os.path.getmtime(jp))), len(S['protocol']),
             ', '.join(NICE[k] for k in S.get('inference', {}) if k in LABELS) or 'no label', worst), flush=True)
    return {'protocol': S['protocol'], 'inference': S.get('inference', {}), 'paired': S.get('paired', {}), 'pred': pred}


# ================================================================== PART 1: the standard protocol
banner('PART 1  held-out macro AUC and pooled P@1% under the rolling-origin protocol')
PRED = {}
SAVED = load_saved() if RESUME else None
if SAVED is not None:
    R['protocol'], PRED = SAVED['protocol'], SAVED['pred']
    R['inference'] = {k: v for k, v in SAVED['inference'].items() if k in LABELS}
for si, sp in enumerate(SPLITS if SAVED is None else []):
    name, inner, hold, vl = sp['name'], sp['inner'], sp['hold'], sp['val']
    tr = np.concatenate([inner, hold])
    d_in, d_tr = design(inner), design(tr)
    H_cm = history(inner, 'common')
    out = {'rows': {'inner': len(inner), 'hold': len(hold), 'val': len(vl)},
           'aliased_on_inner': [x['name'] for x in d_in['dropped']], 'arms': {}}
    print('\n--- split %s: %d of 145 game columns aliased on the inner rows: %s  %s'
          % (name, len(d_in['dropped']), ', '.join(x['name'] for x in d_in['dropped']), stamp()), flush=True)

    # BPNet-Linear retrained here as the control arm: harness code, harness seeds
    bp = [G['train_neural_one'](seed, inner, hold, vl, 'linear') for seed in SEEDS]
    dev = [abs(G['macro_auc'](Y[vl], v[li]) - V70[name]['per_seed'][G['SEEDS_NEURAL'].index(seed)][lab])
           for seed, v in zip(SEEDS, bp) for li, (lab, Y) in enumerate(LABELS.items())]
    out['control_vs_v70_table2_max_abs_dev'] = float(max(dev))
    print('    BPNet-Linear trained, %d seeds; per-seed macro AUC against the paper\'s stored values: '
          'largest difference %.1e %s' % (len(bp), max(dev), stamp()), flush=True)

    # the same trainer with the game block replaced by a constant: history-only, BPNet-Linear's estimator
    full_tab, full_dim = G['tab_X'], G['TAB_DIM']
    G['tab_X'], G['TAB_DIM'] = np.zeros((n_games, 1), dtype=np.float32), 1
    try:
        bp_hist = [G['train_neural_one'](seed, inner, hold, vl, 'linear') for seed in SEEDS]
    finally:
        G['tab_X'], G['TAB_DIM'] = full_tab, full_dim
    print('    BPNet-Linear with no game inputs trained %s' % stamp(), flush=True)

    cb = []
    if not NO_TREE:
        Xin, Xho, Xvl = G['long_X'](inner), G['long_X'](hold), G['long_X'](vl)
        swin = np.repeat(G['sample_weights'][inner], N)
        for seed in TREE_SEEDS:
            pr = []
            for Y in LABELS.values():
                clf = G['cb_fit'](Xin, Y[inner].reshape(-1), swin, Xho, Y[hold].reshape(-1), seed)
                pr.append(clf.predict_proba(Xvl)[:, 1].reshape(len(vl), N))
            cb.append(tuple(pr))
        del Xin, Xho, Xvl, swin
        pygc.collect()
        print('    CB-long trained, %d seeds %s' % (len(cb), stamp()), flush=True)

    PRED[name] = {'val_rows': vl, 'bpnet': bp, 'cblong': cb, 'eta': {}}
    for li, (lab, Y) in enumerate(LABELS.items()):
        yv = Y[vl]
        sites = supported(yv)
        arms = {}

        def score(s):
            sc = {'macro_auc': macro(yv, s, sites), 'p_at_1pct': G['precision_at_topk'](yv, s, 0.01),
                  'p_at_1pct_share_selected': top_share(s)}
            if lab == 'y_next':
                last = LAST_GAME[vl]
                common = both_kinds_sites(yv, last)
                sc['n_sites_both_kinds'] = len(common)
                sc['macro_auc_same_sites'] = macro(yv, s, common)
                sc['macro_auc_last_game_positives'] = macro_subset(yv, last, s, common)
                sc['macro_auc_earlier_positives'] = macro_subset(yv, (yv > 0) & ~last, s, common)
            return sc

        def seed_mean(scores):
            m = {k: float(np.mean([x[k] for x in scores])) for k in scores[0]}
            m['per_seed_macro_auc'] = [x['macro_auc'] for x in scores]
            return m

        base_rate = np.clip(Y[inner].mean(0), 1e-7, None)
        arms['site intercepts only (no inputs)'] = score(np.tile(logit(base_rate), (len(vl), 1)))
        arms['BPNet-Linear'] = seed_mean([score(v[li]) for v in bp])
        arms['BPNet-Linear, no game inputs (harness trainer)'] = seed_mean([score(v[li]) for v in bp_hist])
        off = np.log(site_pos_weight(Y[inner]))
        arms['BPNet-Linear, offset removed'] = seed_mean([score(logit(v[li]) - off[None, :]) for v in bp])
        arms['BPNet-Linear, offset removed']['macro_auc_change'] = float(
            arms['BPNet-Linear, offset removed']['macro_auc'] - arms['BPNet-Linear']['macro_auc'])
        if cb:
            arms['CB-long'] = seed_mean([score(v[li]) for v in cb])

        # E1: is the trained network an affine function of its 165 inputs?
        X = np.hstack([np.repeat(d_in['T'][vl], N, axis=0), d_in['H'][vl].reshape(-1, 2),
                       np.tile(np.eye(N), (len(vl), 1))])
        z = logit(bp[0][li]).reshape(-1)
        half = np.random.default_rng(0).permutation(len(vl))
        a_rows = (half[:len(vl) // 2, None] * N + np.arange(N)).reshape(-1)
        b_rows = (half[len(vl) // 2:, None] * N + np.arange(N)).reshape(-1)
        coef = np.linalg.lstsq(X[a_rows], z[a_rows], rcond=None)[0]
        resid = z[b_rows] - X[b_rows] @ coef
        arms['collapse_check'] = {'r2_held_out_half': float(1 - resid.var() / z[b_rows].var()),
                                  'max_abs_residual_logit': float(np.abs(resid).max()),
                                  'effective_coef_hist_count': float(coef[145]),
                                  'effective_coef_hist_days': float(coef[146])}
        del X
        pygc.collect()

        etas = {}
        kin, ktr = d_in['kept'], d_tr['kept']
        bp_w = G['sample_weights'][inner].astype(np.float64)[:, None] * np.where(
            Y[inner] > 0, site_pos_weight(Y[inner])[None, :], 1.0)
        for arm, T_, H_, rows, cols, w in [
                ('GLM full (inner)', d_in['T'], d_in['H'], inner, kin, None),
                ('GLM full (inner+hold)', d_tr['T'], d_tr['H'], tr, ktr, None),
                ('GLM history-only (inner)', d_in['T'], d_in['H'], inner, NO_T, None),
                ('GLM history-only (inner+hold)', d_tr['T'], d_tr['H'], tr, NO_T, None),
                ('GLM history + own appearance pattern (inner)', d_in['T'], d_in['H'], inner,
                 np.array([j for j in kin if j in appearance_set]), None),
                ('GLM history + pre-game 35 (inner)', d_in['T'], d_in['H'], inner,
                 np.array([j for j in kin if j in other_set]), None),
                ('GLM full, common history scale (inner)', d_in['T'], H_cm, inner, kin, None),
                ('GLM full, BPNet loss weights (inner)', d_in['T'], d_in['H'], inner, kin, bp_w)]:
            res, used, removed = mle(T_, H_, Y, rows, cols, w=w)
            etas[arm] = eta_for(res, T_[:, used], H_, vl)
            arms[arm] = score(etas[arm])
            arms[arm].update({'n_cells': res['n_cells'], 'events': res['n_events'],
                              'n_game_coef': int(len(used)), 'iterations': res['n_iter'],
                              'hist_coef': [float(x) for x in res['beta'][len(used):len(used) + 2]],
                              'not_estimable': removed,
                              'sites_without_events': [SITES[i] for i in np.where(~res['active'])[0]]})
            if arm == 'GLM full (inner)':
                full_used, full_res = used, res

        # ridge GLM, penalty chosen on the hold season the way the harness chooses an epoch;
        # the unpenalised fit above is the zero-penalty candidate
        Tc = d_in['T'][:, kin]
        best = (macro(Y[hold], eta_for(full_res, d_in['T'][:, full_used], d_in['H'], hold)), 0.0, None)
        for lam in RIDGE_GRID:
            res = gc.fit(Tc[inner], d_in['H'][inner], Y[inner], ridge=lam)
            assert res['converged']
            h_auc = macro(Y[hold], eta_for(res, Tc, d_in['H'], hold))
            if h_auc > best[0]:
                best = (h_auc, lam, res)
        arm = 'GLM ridge (inner, penalty chosen on hold)'
        etas[arm] = etas['GLM full (inner)'] if best[2] is None else eta_for(best[2], Tc, d_in['H'], vl)
        arms[arm] = score(etas[arm])
        arms[arm].update({'ridge': best[1], 'hold_macro_auc': best[0]})

        # E7, E7b, E7c out of sample: fitted and scored on swapped game rows
        for pi, (pname, make) in enumerate(PLACEBOS.items()):
            # a different set of swaps in every season, so the four seasons are separate draws
            rng = np.random.default_rng(1000 + 100 * si + 10 * li + pi)
            pl = []
            for _ in range(PLACEBO_AUC_K):
                Ts = Tc[make(rng)]
                res, used, _ = gc.fit_estimable(Ts[inner], d_in['H'][inner], Y[inner], [TABN[j] for j in kin])
                pl.append(macro(yv, eta_for(res, Ts[:, used], d_in['H'], vl), sites))
                del Ts
            arms['GLM placebo: ' + pname] = {
                'macro_auc': float(np.mean(pl)), 'sd_over_swaps': float(np.std(pl)), 'n_swaps': len(pl),
                'p_at_1pct': float('nan')}
        del Tc
        pygc.collect()

        mean_logit = np.mean([logit(v[li]) for v in bp], axis=0)
        within = [stats.spearmanr(etas['GLM full (inner)'][:, i], mean_logit[:, i])[0] for i in range(N)]
        within_w = [stats.spearmanr(etas['GLM full, BPNet loss weights (inner)'][:, i], mean_logit[:, i])[0]
                    for i in range(N)]
        seed_pair = [stats.spearmanr(logit(bp[0][li])[:, i], logit(bp[1][li])[:, i])[0] for i in range(N)] \
            if len(bp) > 1 else [np.nan]
        arms['agreement_with_BPNet-Linear'] = {
            'spearman_within_site_mean': float(np.nanmean(within)),
            'spearman_within_site_min': float(np.nanmin(within)),
            'spearman_within_site_mean_weighted_glm': float(np.nanmean(within_w)),
            'spearman_within_site_mean_two_bpnet_seeds': float(np.nanmean(seed_pair)),
            'pearson_pooled_logit': float(np.corrcoef(etas['GLM full (inner)'].reshape(-1),
                                                      mean_logit.reshape(-1))[0, 1]),
            'note': 'the pooled figure is inflated by site intercepts and history; read the within-site ones'}

        PRED[name]['eta'][lab] = etas
        out['arms'][lab] = arms
        print('  %-7s %-46s %9s %8s' % (NICE[lab], 'arm', 'macro AUC', 'P@1%'), flush=True)
        for arm, v in arms.items():
            if 'macro_auc' in v:
                print('  %-7s %-46s %9.4f %8.4f' % ('', arm, v['macro_auc'], v['p_at_1pct']), flush=True)
        for rm in arms['GLM full (inner)']['not_estimable']:
            print('          not estimable: %s (direction %s; departs from its usual value on %d games, '
                  '%d of them with an event)'
                  % (rm['name'], ', '.join('%+.2f %s' % (c, k) for k, c in rm['loadings'].items()),
                     rm['rows_where_direction_departs'], rm['event_games_among_them']), flush=True)
        c = arms['collapse_check']
        print('          E1 affine fit to BPNet-Linear logits: held-out R^2 %.8f, max |residual| %.1e;'
              ' effective history coefficients %+.3f / %+.3f'
              % (c['r2_held_out_half'], c['max_abs_residual_logit'], c['effective_coef_hist_count'],
                 c['effective_coef_hist_days']), flush=True)
        a = arms['agreement_with_BPNet-Linear']
        print('          ranking agreement with BPNet-Linear, Spearman within site: GLM %.3f (min %.3f); '
              'GLM with its loss weights %.3f'
              % (a['spearman_within_site_mean'], a['spearman_within_site_min'],
                 a['spearman_within_site_mean_weighted_glm']), flush=True)
    R['protocol'][name] = out
    save()
    del d_in, d_tr, H_cm
    pygc.collect()

if SAVED is None:
    np.savez_compressed(
        os.path.join(OUT, TAG + '_val_predictions.npz'),
        **{'%s__rows' % n: p['val_rows'] for n, p in PRED.items()},
        **{'%s__bpnet_%s_seed%d' % (n, lab, k): v[li] for n, p in PRED.items()
           for k, v in enumerate(p['bpnet']) for li, lab in enumerate(LABELS)},
        **{'%s__cblong_%s_seed%d' % (n, lab, k): v[li] for n, p in PRED.items()
           for k, v in enumerate(p['cblong']) for li, lab in enumerate(LABELS)},
        **{'%s__eta_%s__%s' % (n, lab, arm): e.astype(np.float32) for n, p in PRED.items()
           for lab, d in p['eta'].items() for arm, e in d.items()})


def rolling(arm, lab, key='macro_auc'):
    return np.array([R['protocol'][s['name']]['arms'][lab][arm].get(key, np.nan) for s in SPLITS])


banner('PART 1 summary  mean over %d validation seasons (per-season values in the JSON)' % len(SPLITS))
ARMS = [a for a in R['protocol'][SPLITS[0]['name']]['arms']['y_next']
        if 'macro_auc' in R['protocol'][SPLITS[0]['name']]['arms']['y_next'][a]]
print('  y_next is also scored on two kinds of positive separately, each against all negatives:')
print('  "last" = the positive row is the last game before the absence; "earlier" = an earlier game in the window.')
print('  Those two and "both" (all y_next positives) share ONE site list per season: the sites where each kind')
print('  has at least ten positives (%s sites by season), fewer than the y_next column\'s own list.'
      % '/'.join(str(R['protocol'][s['name']]['arms']['y_next']['BPNet-Linear']['n_sites_both_kinds']) for s in SPLITS))
print('  %-46s %8s %8s | %8s %8s %8s | %9s %9s' % ('arm', 'y_next', 'y_pre', 'both', 'last', 'earlier', 'P@1% next',
                                                   'selected'))
for arm in ARMS:
    print('  %-46s %8.4f %8.4f | %8.4f %8.4f %8.4f | %9.4f %8.1f%%'
          % (arm, rolling(arm, 'y_next').mean(), rolling(arm, 'y_season').mean(),
             rolling(arm, 'y_next', 'macro_auc_same_sites').mean(),
             rolling(arm, 'y_next', 'macro_auc_last_game_positives').mean(),
             rolling(arm, 'y_next', 'macro_auc_earlier_positives').mean(),
             rolling(arm, 'y_next', 'p_at_1pct').mean(),
             100 * rolling(arm, 'y_next', 'p_at_1pct_share_selected').mean()), flush=True)
print('  largest difference between BPNet-Linear per-seed macro AUCs here and the paper\'s stored values: %.1e'
      % max(R['protocol'][s['name']]['control_vs_v70_table2_max_abs_dev'] for s in SPLITS), flush=True)

# ================================================================== PART 3: paired spread of the deltas
# (a function so that a resumed run can do it before Part 2; it needs only the Part 1 predictions)
def part3():
    banner('PART 3  held-out differences with a player bootstrap shared across the validation seasons')
    PAIRS = [('GLM full (inner)', 'GLM history-only (inner)'),
             ('GLM history + pre-game 35 (inner)', 'GLM history-only (inner)'),
             ('GLM full (inner)', 'GLM history + pre-game 35 (inner)'),
             ('GLM history + own appearance pattern (inner)', 'GLM history-only (inner)'),
             ('GLM full (inner)', 'BPNet-Linear'),
             ('GLM full, BPNet loss weights (inner)', 'BPNet-Linear'),
             ('GLM ridge (inner, penalty chosen on hold)', 'BPNet-Linear'),
             ('GLM full (inner+hold)', 'GLM full (inner)')]
    NEEDED = sorted({arm for pair in PAIRS for arm in pair})
    val_players = np.unique(np.concatenate([player[s['val']] for s in SPLITS]))
    pos_in_val = [{p: np.where(player[s['val']] == p)[0] for p in np.unique(player[s['val']])} for s in SPLITS]


    def arm_scores(name, lab, li, arm):
        """One score matrix per seed (a single matrix for the deterministic GLM arms)."""
        if arm == 'BPNet-Linear':
            return [v[li] for v in PRED[name]['bpnet']]
        return [PRED[name]['eta'][lab][arm]]


    for li, (lab, Y) in enumerate(LABELS.items()):
        R['paired'][lab] = {}
        rng = np.random.default_rng(31337 + li)
        draws = [rng.choice(val_players, len(val_players)) for _ in range(BOOT_AUC)]
        point = {arm: np.zeros(len(SPLITS)) for arm in NEEDED}
        boots = {arm: np.zeros((BOOT_AUC, len(SPLITS))) for arm in NEEDED}
        for si, s in enumerate(SPLITS):
            yv = Y[s['val']]
            sites = supported(yv)
            resampled = [np.concatenate([pos_in_val[si][p] for p in draw if p in pos_in_val[si]]) for draw in draws]
            for arm in NEEDED:
                mats = arm_scores(s['name'], lab, li, arm)
                point[arm][si] = np.mean([macro(yv, x, sites) for x in mats])
                for r, rows in enumerate(resampled):
                    yr = yv[rows]
                    boots[arm][r, si] = np.mean([macro(yr, x[rows], sites) for x in mats])
            print('    %s split %s resampled %s' % (NICE[lab], s['name'], stamp()), flush=True)
        for a, b in PAIRS:
            delta = point[a] - point[b]
            mean_boot = (boots[a] - boots[b]).mean(1)
            R['paired'][lab]['%s  minus  %s' % (a, b)] = {
                'per_split': [float(x) for x in delta], 'mean': float(delta.mean()),
                'splits_at_or_above_0.005': int(np.sum(delta >= 0.005)),
                'splits_at_or_below_-0.005': int(np.sum(delta <= -0.005)),
                'boot_ci95_mean': [float(np.percentile(mean_boot, 2.5)), float(np.percentile(mean_boot, 97.5))],
                'boot_sd_mean': float(mean_boot.std(ddof=1)), 'n_boot': BOOT_AUC}
            v = R['paired'][lab]['%s  minus  %s' % (a, b)]
            print('  %-6s %-42s minus %-34s %+.4f  [%+.4f, %+.4f]   per season %s'
                  % (NICE[lab], a, b, v['mean'], v['boot_ci95_mean'][0], v['boot_ci95_mean'][1],
                     ' '.join('%+.4f' % x for x in v['per_split'])), flush=True)
        old = (SAVED or {}).get('paired', {}).get(lab)
        if old:
            keys = [k for k in old if k in R['paired'][lab]]
            print('    CONTROL resumed against uninterrupted: largest difference in a mean %.1e, in an interval limit %.1e'
                  % (max(abs(R['paired'][lab][k]['mean'] - old[k]['mean']) for k in keys),
                     max(abs(x - y) for k in keys for x, y in zip(R['paired'][lab][k]['boot_ci95_mean'],
                                                                 old[k]['boot_ci95_mean']))), flush=True)
        save()


if RESUME:
    part3()

# ================================================================== PART 2: inference on all cells
banner('PART 2  coefficients, standard errors and group tests on all 3,156,282 cells')
ALL = np.arange(n_games)
d_all = design(ALL)
H = d_all['H']
print('game columns: 145 in the design, %d dropped as linear combinations of earlier columns or of the '
      'site intercepts (tolerance: under %.1f%% of the column\'s spread is its own)'
      % (len(d_all['dropped']), 100 * ALIAS_TOL))
for x in d_all['dropped']:
    terms = ' + '.join('%.4g*%s' % (c, k) for k, c in sorted(x['terms'].items(), key=lambda kv: -abs(kv[1]))[:4])
    print('    dropped %-24s %s%s' % (x['name'], x['reason'], (': ' + terms) if terms else ''))
R['inference']['design'] = {'aliased': d_all['dropped'], 'near_aliased': d_all['near'],
                            'history_scaling': 'per-site z-score, as the harness trains BPNet-Linear'}
H_common = history(ALL, 'common')

for lab, Y in LABELS.items():
    if lab in R['inference']:                 # only possible in a resumed run: finished and saved before the interruption
        print('\n--- %s: Part 2 was finished by the interrupted run and is read from its result file' % NICE[lab],
              flush=True)
        continue
    inf = {}
    full, kept, removed = mle(d_all['T'], H, Y, ALL, d_all['kept'])
    T = d_all['T'][:, kept]
    q = len(kept)
    pre_k = np.array([i for i, j in enumerate(kept) if j in other_set], dtype=int)
    same_k = np.array([i for i, j in enumerate(kept) if j in same_set], dtype=int)
    inf['not_estimable'] = removed
    inf['n_game_columns_fitted'] = q
    hist = gc.fit(T[:, :0], H, Y)
    assert hist['converged']
    inactive = int((~full['active']).sum())
    assert full['n_cells'] == n_games * (N - inactive), 'cells do not partition'
    print('\n--- %s: %s cells in the likelihood (%d sites x %s games), %s events, %d sites without events; '
          '%d game columns fitted (%d pre-game, %d same-game)'
          % (NICE[lab], format(full['n_cells'], ','), N - inactive, format(n_games, ','),
             format(int(full['n_events']), ','), inactive, q, len(pre_k), len(same_k)), flush=True)
    for rm in removed:
        print('    not estimable: %s (direction %s; departs from its usual value on %d games, %d with an event)'
              % (rm['name'], ', '.join('%+.2f %s' % (c, k) for k, c in rm['loadings'].items()),
                 rm['rows_where_direction_departs'], rm['event_games_among_them']), flush=True)
    # What per-site standardisation does at the rarest site, stated so it is not mistaken for a
    # finding: one prior injury at "Other" is dozens of standard deviations, the shared history
    # coefficients turn that into a huge logit, and the site's intercept goes far negative to
    # compensate, which gives the site's actual events a fitted probability near zero.
    oth = G['BODY_PART_TO_ID']['Other']
    if full['active'][oth]:
        a_oth = float(full['beta'][q + 2 + int(full['active'][:oth].sum())])
        inf['site_other_under_per_site_scaling'] = {
            'events': int(Y[:, oth].sum()), 'intercept': a_oth, 'log_odds_of_site_base_rate':
                float(np.log(Y[:, oth].mean() / (1 - Y[:, oth].mean()))),
            'largest_history_z_count': float(H[:, oth, 0].max()), 'smallest_history_z_days': float(H[:, oth, 1].min())}
        o = inf['site_other_under_per_site_scaling']
        print('    site "Other": %d events; one prior injury there is z = %.0f on the count input; fitted intercept '
              '%.1f against a base-rate log-odds of %.1f' % (o['events'], o['largest_history_z_count'], o['intercept'],
                                                           o['log_odds_of_site_base_rate']), flush=True)

    scores = gc.game_scores(T, H, Y, full)
    cov_m = gc.cov_model(full)
    cov_c, n_cl = gc.cov_cluster(full, scores, player)
    names = [TABN[j] for j in kept] + ['hist_count', 'hist_days'] + \
            ['site:' + SITES[i] for i in np.where(full['active'])[0]]
    se_m, se_c = np.sqrt(np.diag(cov_m)), np.sqrt(np.diag(cov_c))

    # player bootstrap of the whole fit: a check on the sandwich that needs no formula
    rng = np.random.default_rng(77 + len(lab))
    # A resample can lose the few event rows that identify some sparse combination of game
    # columns; that column is then removed for that resample only (its coefficient is missing
    # there) and the resample is kept, so the history coefficients are not conditioned on it.
    boot = np.full((BOOT_COEF, len(full['beta'])), np.nan)
    boot_removed = np.zeros(BOOT_COEF, dtype=int)
    for b in range(BOOT_COEF):
        mult = np.bincount(rng.integers(0, n_players, n_players), minlength=n_players)[pinv]
        wb = np.repeat(mult[:, None].astype(np.float64), N, axis=1)
        try:
            rb, cols_b, rem_b = gc.fit_estimable(T, H, Y, [TABN[j] for j in kept], w=wb, start=full['beta'],
                                                 max_drop=8)
        except np.linalg.LinAlgError:
            continue
        finally:
            del wb
        if np.array_equal(rb['active'], full['active']):
            boot[b, cols_b] = rb['beta'][:len(cols_b)]
            boot[b, q:] = rb['beta'][len(cols_b):]
            boot_removed[b] = len(rem_b)
    clean = np.isfinite(boot[:, q])
    se_b = np.nanstd(boot[clean], axis=0, ddof=1)
    lo, hi = np.nanpercentile(boot[clean], [2.5, 97.5], axis=0)
    inf['bootstrap'] = {'resamples': BOOT_COEF, 'usable': int(clean.sum()),
                        'usable_with_a_game_column_removed': int((boot_removed[clean] > 0).sum())}
    print('    player bootstrap: %d of %d resamples usable, %d of them after removing a game column that the '
          'resample could not estimate %s' % (clean.sum(), BOOT_COEF, (boot_removed[clean] > 0).sum(), stamp()),
          flush=True)

    inf['coefficients'] = [
        {'name': nm, 'beta_per_sd': float(full['beta'][i]), 'odds_ratio_per_sd': float(np.exp(full['beta'][i])),
         'se_model': float(se_m[i]), 'se_player_clustered': float(se_c[i]), 'se_player_bootstrap': float(se_b[i]),
         'z_clustered': float(full['beta'][i] / se_c[i]), 'boot_ci95': [float(lo[i]), float(hi[i])],
         'group': ('history' if q <= i < q + 2 else 'site intercept' if i >= q + 2
                   else 'same-game' if kept[i] in same_set else 'pre-game')}
        for i, nm in enumerate(names)]

    game_abs = np.abs(full['beta'][:q])
    top = int(np.argmax(game_abs))
    ratio = np.abs(boot[clean, q]) / np.nanmax(np.abs(boot[clean, :q]), axis=1)
    order_z = np.argsort(-np.abs(full['beta'][:q] / se_c[:q]))[:8]
    # The largest coefficient outright is whichever weakly identified column has the noisiest
    # estimate, so its ratio is printed only to show that.  The usable comparison takes the
    # largest coefficient among those distinguishable from zero, fixes that column, and carries
    # the SAME column through the bootstrap.  It is still a maximum over about 130 estimates, so
    # it overstates the largest true game effect and the ratio is a lower bound in that sense.
    sig = np.where(np.abs(full['beta'][:q] / se_c[:q]) > 2)[0]
    top_sig = int(sig[np.argmax(game_abs[sig])]) if len(sig) else top
    ratio_sig = np.abs(boot[clean, q]) / np.abs(boot[clean, top_sig])
    inf['history_vs_largest_game_coefficient'] = {
        'largest_game_with_abs_z_above_2': names[top_sig], 'its_beta': float(full['beta'][top_sig]),
        'its_se_clustered': float(se_c[top_sig]),
        'ratio_hist_count_to_it': float(abs(full['beta'][q]) / game_abs[top_sig]),
        'ratio_hist_count_to_it_boot_ci95': [float(np.nanpercentile(ratio_sig, 2.5)),
                                             float(np.nanpercentile(ratio_sig, 97.5))],
        'largest_se_clustered_among_game_columns': float(se_c[:q].max()),
        'median_se_clustered_among_game_columns': float(np.median(se_c[:q])),
        'hist_count': float(full['beta'][q]), 'hist_days': float(full['beta'][q + 1]),
        'largest_game': names[top], 'largest_game_beta': float(full['beta'][top]),
        'largest_game_se_clustered': float(se_c[top]),
        'ratio_hist_count_to_largest_game': float(abs(full['beta'][q]) / game_abs[top]),
        'ratio_boot_ci95': [float(np.percentile(ratio, 2.5)), float(np.percentile(ratio, 97.5))],
        'game_coefficients_with_abs_z_above_2': int((np.abs(full['beta'][:q] / se_c[:q]) > 2).sum()),
        'largest_abs_z_game_columns': [{'name': names[i], 'beta': float(full['beta'][i]),
                                        'z_clustered': float(full['beta'][i] / se_c[i])} for i in order_z],
        'paper_claim': 'injury-history weights exceed the largest game-context weight eightfold'}

    res_pre = gc.fit(T[:, pre_k], H, Y)
    res_same = gc.fit(T[:, same_k], H, Y, raise_on_singular=False)
    assert res_pre['converged'] and res_same['converged']
    inf['tests'] = {
        'history (2 df), clustered Wald': gc.wald(full['beta'], cov_c, [q, q + 1], n_clusters=n_cl),
        'game block | history: naive LRT (cells treated as independent; MISCALIBRATED)':
            gc.lrt(full['ll'], hist['ll'], q),
        'game block | history: model-based Wald (MISCALIBRATED)': gc.wald(full['beta'], cov_m, np.arange(q)),
        'game block | history: clustered Wald (MISCALIBRATED at this many restrictions)':
            gc.wald(full['beta'], cov_c, np.arange(q), n_clusters=n_cl),
        'game block | history: clustered score, sign-flip  [HEADLINE]':
            gc.cluster_score_test(T, H, Y, hist, [], player, n_flip=N_FLIP, seed=1),
        'pre-game block | history: clustered score, sign-flip':
            gc.cluster_score_test(T[:, pre_k], H, Y, hist, [], player, n_flip=N_FLIP, seed=2),
        # When the null model itself contains fitted game columns the sign-flip reference is no
        # longer conservative: simulated at these sizes a true null is rejected about 10-13% of
        # the time at a nominal 5%.  These two are printed with that warning attached.
        'same-game block | history + pre-game: clustered score, sign-flip (ANTI-CONSERVATIVE: game columns in the null)':
            gc.cluster_score_test(T, H, Y, res_pre, pre_k, player, n_flip=N_FLIP, seed=3),
        'pre-game block | history + same-game: clustered score, sign-flip (ANTI-CONSERVATIVE: game columns in the null)':
            gc.cluster_score_test(T, H, Y, res_same, same_k, player, n_flip=N_FLIP, seed=4)}
    inf['loglik'] = {'full': full['ll'], 'history_only': hist['ll'], 'history_plus_pre_game': res_pre['ll'],
                     'n_clusters': n_cl}

    # E6: simulated columns with player persistence and no mechanism.  The control has to sit in
    # the regime of the test it vouches for, so the blocks are tested given HISTORY ONLY, exactly
    # as the headline is.  The same blocks given the full fitted model are stored beside it
    # without a verdict: with 130-odd game columns in the null that test is known to over-reject.
    rng = np.random.default_rng(5150 + len(lab))
    noise_p, noise_p_full = [], []
    for k in range(NOISE_K):
        zc = (np.sqrt(0.5) * rng.normal(size=(n_players, NOISE_Q))[pinv]
              + np.sqrt(0.5) * rng.normal(size=(n_games, NOISE_Q)))
        noise_p.append(gc.cluster_score_test(zc, H, Y, hist, [], player, n_flip=999, seed=k)['p_flip'])
        if k < NOISE_K // 4:
            noise_p_full.append(gc.cluster_score_test(np.hstack([T, zc]), H, Y, full, np.arange(q), player,
                                                      n_flip=999, seed=k)['p_flip'])
    inf['noise_block_control'] = {'n_blocks': NOISE_K, 'columns_per_block': NOISE_Q, 'null_model': 'history only',
                                  'reject_rate_at_0.05': float(np.mean(np.array(noise_p) < 0.05)),
                                  'p_flip_quartiles': [float(x) for x in np.percentile(noise_p, [25, 50, 75])],
                                  'given_full_model_no_verdict': {
                                      'n_blocks': len(noise_p_full),
                                      'reject_rate_at_0.05': float(np.mean(np.array(noise_p_full) < 0.05))}}
    print('    noise-block control done %s' % stamp(), flush=True)

    # E7, E7b, E7c: the same score statistic with every row given another player's game
    real = inf['tests']['game block | history: clustered score, sign-flip  [HEADLINE]']
    inf['placebo'] = {}
    for pi, (pname, make) in enumerate(PLACEBOS.items()):
        rng = np.random.default_rng(8086 + 10 * len(lab) + pi)
        st_all = []
        for k in range(PLACEBO_K):
            try:
                st_all.append(gc.cluster_score_test(T[make(rng)], H, Y, hist, [], player, n_flip=999, seed=k))
            except np.linalg.LinAlgError:
                pass                                  # a swap that leaves the block rank-deficient is not used
        stat = np.array([s['stat'] for s in st_all])
        inf['placebo'][pname] = {
            'n_swaps': len(st_all), 'swaps_skipped_as_rank_deficient': PLACEBO_K - len(st_all),
            'real_stat': real['stat'], 'df': real['df'],
            'placebo_stat_mean': float(stat.mean()), 'placebo_stat_sd': float(stat.std()),
            'placebo_stat_max': float(stat.max()), 'placebo_reaching_real': int((stat >= real['stat']).sum()),
            'placebo_reject_rate_at_0.05': float(np.mean([s['p_flip'] < 0.05 for s in st_all]))}
        print('    placebo "%s" done %s' % (pname, stamp()), flush=True)

    # the same model with one history scale for all sites: same parameter count, not nested
    cm = gc.fit(T, H_common, Y, raise_on_singular=False)
    assert cm['converged']
    inf['common_history_scale'] = {'loglik': cm['ll'], 'loglik_minus_site_scaled': cm['ll'] - full['ll'],
                                   'hist_count': float(cm['beta'][q]), 'hist_days': float(cm['beta'][q + 1])}

    # The two history coefficients are only interpretable together (their inputs are correlated
    # and "never injured" shares its days value with "injured 730+ days ago"), so report what a
    # reader can use: the odds ratio of a concrete history against none, same at every site
    # because this fit uses one history scale, with a player-clustered interval.
    cov_cm, _ = gc.cov_cluster(cm, gc.game_scores(T, H_common, Y, cm), player)
    v_cm, V_cm = cm['beta'][q:q + 2], cov_cm[q:q + 2, q:q + 2]
    sd_c, sd_d = ic64.std(), dl64.std()
    inf['history_contrasts_vs_never_injured_at_site'] = {}
    for what, (n_prior, days) in {'1 prior injury, 30 days ago': (1, 30), '1 prior injury, 365 days ago': (1, 365),
                                  '1 prior injury, 730+ days ago': (1, 730),
                                  '3 prior injuries, 30 days ago': (3, 30)}.items():
        cvec = np.array([np.log1p(n_prior) / sd_c, (np.log1p(min(days, 730)) - np.log1p(730)) / sd_d])
        est, se = float(cvec @ v_cm), float(np.sqrt(cvec @ V_cm @ cvec))
        inf['history_contrasts_vs_never_injured_at_site'][what] = {
            'log_odds': est, 'se_clustered': se, 'odds_ratio': float(np.exp(est)),
            'ci95': [float(np.exp(est - 1.96 * se)), float(np.exp(est + 1.96 * se))]}
    inf['history_coefficient_correlation_clustered'] = float(
        cov_c[q, q + 1] / np.sqrt(cov_c[q, q] * cov_c[q + 1, q + 1]))

    print('    %-112s %10s %5s %12s' % ('test', 'statistic', 'df', 'p'))
    for nm, t in inf['tests'].items():
        if 'p_flip' in t:
            p_txt = 'flip %.5f' % t['p_flip']
        elif 'p_F' in t:
            p_txt = 'F 1e%.0f' % t['log10p_F'] if t['p_F'] < 1e-4 else 'F %.4f' % t['p_F']
        else:
            p_txt = '1e%.0f' % t['log10p_chi2'] if t['p_chi2'] < 1e-4 else '%.4f' % t['p_chi2']
        print('    %-112s %10.1f %5d %12s' % (nm, t['stat'], t['df'], p_txt))
    h = inf['history_vs_largest_game_coefficient']
    for k in (0, 1):
        c = inf['coefficients'][q + k]
        print('    %-11s %+.4f  SE model %.4f, clustered %.4f, bootstrap %.4f   z %.1f   odds ratio per SD %.3f'
              % (c['name'], c['beta_per_sd'], c['se_model'], c['se_player_clustered'], c['se_player_bootstrap'],
                 c['z_clustered'], c['odds_ratio_per_sd']))
    print('    game-coefficient standard errors per SD (clustered): median %.3f, largest %.3f'
          % (h['median_se_clustered_among_game_columns'], h['largest_se_clustered_among_game_columns']))
    print('    largest game coefficient outright: %s %+.4f (SE %.4f), i.e. the noisiest estimate; hist_count is %.1fx it'
          % (h['largest_game'], h['largest_game_beta'], h['largest_game_se_clustered'],
             h['ratio_hist_count_to_largest_game']))
    print('    largest game coefficient with clustered |z| above 2: %s %+.4f (SE %.4f); hist_count is %.1fx it, '
          'bootstrap 95%% %.1f to %.1f for that column'
          % (h['largest_game_with_abs_z_above_2'], h['its_beta'], h['its_se_clustered'], h['ratio_hist_count_to_it'],
             *h['ratio_hist_count_to_it_boot_ci95']))
    print('    game coefficients with clustered |z| above 2: %d of %d; the largest: %s'
          % (h['game_coefficients_with_abs_z_above_2'], q,
             ', '.join('%s %.1f' % (x['name'], x['z_clustered']) for x in h['largest_abs_z_game_columns'][:5])))
    print('    the two history estimates are correlated %.2f; odds ratios against never injured at the site:'
          % inf['history_coefficient_correlation_clustered'])
    for what, c in inf['history_contrasts_vs_never_injured_at_site'].items():
        print('      %-32s %6.2f  (%.2f to %.2f)' % (what, c['odds_ratio'], *c['ci95']))
    nb = inf['noise_block_control']
    print('    E6 noise blocks rejected at 5%%: %.3f of %d' % (nb['reject_rate_at_0.05'], nb['n_blocks']))
    for pname, w in inf['placebo'].items():
        print('    real score statistic %.1f on %d df; placebo "%s": mean %.1f, max %.1f, %d of %d reach it, '
              '%.3f rejected at 5%%' % (w['real_stat'], w['df'], pname, w['placebo_stat_mean'],
                                       w['placebo_stat_max'], w['placebo_reaching_real'], w['n_swaps'],
                                       w['placebo_reject_rate_at_0.05']), flush=True)
    R['inference'][lab] = inf
    save()
    with open(os.path.join(OUT, '%s_coefficients_%s.csv' % (TAG, NICE[lab])), 'w') as f:
        f.write('name,group,beta_per_sd,odds_ratio_per_sd,se_model,se_player_clustered,se_player_bootstrap,'
                'z_clustered,boot_lo95,boot_hi95\n')
        for c in inf['coefficients']:
            f.write('%s,%s,%.6g,%.6g,%.6g,%.6g,%.6g,%.4g,%.6g,%.6g\n'
                    % (c['name'], c['group'], c['beta_per_sd'], c['odds_ratio_per_sd'], c['se_model'],
                       c['se_player_clustered'], c['se_player_bootstrap'], c['z_clustered'], *c['boot_ci95']))
    del scores, boot, T
    pygc.collect()

if not RESUME:
    part3()

# ================================================================== expected against measured
banner('EXPECTED AGAINST MEASURED')


def verdict(key, expected, measured, ok):
    """ok=None marks a quantity that was registered with no predicted direction."""
    R['expectations'][key] = {'expected': expected, 'measured': measured,
                              'as_expected': None if ok is None else bool(ok)}
    tag = 'NO PREDICTION' if ok is None else 'AS EXPECTED' if ok else 'NOT EXPECTED'
    print('  %-4s %-13s expected %s\n       %13s measured %s' % (key, tag, expected, '', measured), flush=True)


def prot(lab, arm, key='macro_auc'):
    return float(rolling(arm, lab, key).mean())


def paired(lab, a, b):
    return R['paired'][lab]['%s  minus  %s' % (a, b)]['mean']


r2 = min(R['protocol'][s['name']]['arms'][lab]['collapse_check']['r2_held_out_half']
         for s in SPLITS for lab in LABELS)
verdict('E1', 'held-out R^2 of an affine fit to BPNet-Linear logits >= 0.99999', 'minimum %.8f' % r2,
        r2 >= 0.99999)
d2 = {lab: prot(lab, 'BPNet-Linear') - PAPER[lab] for lab in LABELS}
verdict('E2', 'control arm within 0.005 of the paper (0.7478 / 0.8085)',
        '%.4f / %.4f (difference %+.4f / %+.4f)' % (prot('y_next', 'BPNet-Linear'), prot('y_season', 'BPNet-Linear'),
                                                    d2['y_next'], d2['y_season']),
        all(abs(v) <= 0.005 for v in d2.values()) and not QUICK)
d3 = {lab: paired(lab, 'GLM full (inner)', 'BPNet-Linear') for lab in LABELS}
d3r = {lab: paired(lab, 'GLM ridge (inner, penalty chosen on hold)', 'BPNet-Linear') for lab in LABELS}
d3w = {lab: paired(lab, 'GLM full, BPNet loss weights (inner)', 'BPNet-Linear') for lab in LABELS}
verdict('E3', 'GLM minus BPNet-Linear in [-0.010, +0.005] (y_next) and [-0.020, +0.005] (y_pre); ridge GLM within 0.005',
        'GLM %+.4f / %+.4f; ridge GLM %+.4f / %+.4f; GLM with BPNet loss weights %+.4f / %+.4f'
        % (d3['y_next'], d3['y_season'], d3r['y_next'], d3r['y_season'], d3w['y_next'], d3w['y_season']),
        -0.010 <= d3['y_next'] <= 0.005 and -0.020 <= d3['y_season'] <= 0.005
        and all(abs(v) <= 0.005 for v in d3r.values()))


def hist_z(lab):
    c = R['inference'][lab]['coefficients']
    k = R['inference'][lab]['n_game_columns_fitted']
    return [c[k]['z_clustered'], c[k + 1]['z_clustered']]


z4 = {lab: hist_z(lab) for lab in LABELS}
verdict('E4', 'both history coefficients have clustered |z| > 10 on both labels',
        'y_next %+.1f, %+.1f; y_pre %+.1f, %+.1f' % (*z4['y_next'], *z4['y_season']),
        all(abs(z) > 10 for v in z4.values() for z in v))
HEAD = 'game block | history: clustered score, sign-flip  [HEADLINE]'
p5 = {lab: R['inference'][lab]['tests'][HEAD]['p_flip'] for lab in LABELS}
verdict('E5', 'game block rejected at the smallest attainable sign-flip p (%.1e) on both labels' % (1 / (N_FLIP + 1)),
        'p %.1e / %.1e' % (p5['y_next'], p5['y_season']),
        all(abs(p - 1 / (N_FLIP + 1)) < 1e-12 for p in p5.values()))
r6 = {lab: R['inference'][lab]['noise_block_control']['reject_rate_at_0.05'] for lab in LABELS}
verdict('E6', 'noise blocks rejected at 5% no more than 8.5% of the time',
        '%.3f / %.3f of %d blocks' % (r6['y_next'], r6['y_season'], NOISE_K), all(v <= 0.085 for v in r6.values()))


def placebo_summary(pname):
    """Placebo minus history-only held-out AUC, with the standard error of that mean over the
    independent swaps (each season has its own swaps; the history-only model has no spread)."""
    reach = {lab: R['inference'][lab]['placebo'][pname]['placebo_reaching_real'] for lab in LABELS}
    gap = {lab: prot(lab, 'GLM placebo: ' + pname) - prot(lab, 'GLM history-only (inner)') for lab in LABELS}
    se = {lab: float(np.sqrt(np.sum(rolling('GLM placebo: ' + pname, lab, 'sd_over_swaps') ** 2 / PLACEBO_AUC_K))
                     / len(SPLITS)) for lab in LABELS}
    return reach, gap, se


# The registered threshold for E7 and E7b is +0.002.  A mean over a finite number of swaps has
# its own error, so the clause is read as: the gap less two standard errors is at most +0.002.
for key, pname, text in (('E7', 'wrong player, same career position', 'same-career-position placebo'),
                         ('E7b', 'wrong player, random career position', 'random-position placebo (true null)')):
    reach, gap, se = placebo_summary(pname)
    verdict(key, '%s: none reaches the real statistic; held-out AUC minus history-only, less two standard errors '
                 'over swaps, <= +0.002' % text,
            '%d / %d reach it; AUC difference %+.4f (se %.4f) / %+.4f (se %.4f)'
            % (reach['y_next'], reach['y_season'], gap['y_next'], se['y_next'], gap['y_season'], se['y_season']),
            all(v == 0 for v in reach.values()) and all(gap[lab] - 2 * se[lab] <= 0.002 for lab in LABELS))
reach, gap, se = placebo_summary('another player, same date')
share = {lab: gap[lab] / paired(lab, 'GLM full (inner)', 'GLM history-only (inner)') for lab in LABELS}
verdict('E7c', 'same-date placebo against history-only: no direction registered; reported as a decomposition',
        'AUC difference %+.4f (se %.4f) / %+.4f (se %.4f), which is %.0f%% / %.0f%% of the full model\'s gain; '
        '%d / %d reach the real statistic'
        % (gap['y_next'], se['y_next'], gap['y_season'], se['y_season'], 100 * share['y_next'],
           100 * share['y_season'], reach['y_next'], reach['y_season']), None)
d8 = {lab: paired(lab, 'GLM full (inner)', 'GLM history-only (inner)') for lab in LABELS}
verdict('E8', 'full minus history-only: y_next in [+0.005, +0.030]; y_pre in [+0.040, +0.100] and above y_next',
        '%+.4f / %+.4f' % (d8['y_next'], d8['y_season']),
        0.005 <= d8['y_next'] <= 0.030 and 0.040 <= d8['y_season'] <= 0.100 and d8['y_season'] > d8['y_next'])
ch = max(abs(R['protocol'][s['name']]['arms'][lab]['BPNet-Linear, offset removed']['macro_auc_change'])
         for s in SPLITS for lab in LABELS)
p9 = {a: prot('y_next', a, 'p_at_1pct') for a in ARMS if not a.startswith('GLM placebo')}
verdict('E9', 'offset removal leaves macro AUC unchanged (1e-6) and raises P@1%; unweighted GLM also above BPNet-Linear',
        'max AUC change %.1e; P@1%% BPNet-Linear %.4f, offset removed %.4f, GLM %.4f, CB-long %s'
        % (ch, p9['BPNet-Linear'], p9['BPNet-Linear, offset removed'], p9['GLM full (inner)'],
           ('%.4f' % p9['CB-long']) if 'CB-long' in p9 else 'not run'),
        ch <= 1e-6 and p9['BPNet-Linear, offset removed'] > p9['BPNet-Linear']
        and p9['GLM full (inner)'] > p9['BPNet-Linear'])
save()
print('\nwrote %s/%s.json, coefficient CSVs and validation predictions  %s' % (OUT, TAG, stamp()), flush=True)
