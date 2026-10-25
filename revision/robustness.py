"""Convergence revision, Task D: the robustness battery, on the model the paper proposes.

Referee 2, item 3: "Table 6 tests BPNet-MLP and CatBoost, not the proposed BPNet-Linear.  Please
rerun it for BPNet-Linear.  For the player-holdout test, please also report performance on the
held-out players only."
Referee 2, item 4: "Table 6 uses a single season ... every number supporting a main claim should
come from the single protocol described in Section 2.6."
Referee 1: "82% of validation players appear in training ... unseen-player performance is
predicted to fall to the T0 level (0.57)."  "A label shuffle cannot detect this [leakage]."

WHAT THE PRINTED TABLE 6 WAS.  Its two columns were not the paper's models: they were BPNet-MLP
and CB-long with 13 extra workload features and 3 recurrence features per body part (158 inputs),
on 2023-24 only, scored on seed-averaged predictions.  So a BPNet-Linear column cannot be put
beside them.  This script reruns every check for BPNet-Linear, BPNet-MLP and CB-long on the
paper's 145 inputs, under the Section 2.6 protocol: four validation seasons, three seeds, mean
of per-seed macro AUC.  Frozen v1 build, raw labels, harness code and seeds unmodified.

EVERY COMPARISON IS ON THE SAME ROWS AND THE SAME SITES.  Macro AUC only averages sites with at
least ten positives in the rows being scored, so a subset changes which sites are averaged.  A
subset is therefore always compared with the full model scored on that subset's own rows and
site list, and the site count is printed beside every number.

THE CHECKS
  healthy-only     rows more than 30 days after the ONSET of any coded absence (the paper's
                   definition, stated literally: a player back from a 40-day absence counts as
                   healthy, and uncoded absences do not count at all).  Sensitivity: more than 30
                   days after the END of any absence, coded or not.
  new-onset        per site, rows more than 30 days after an onset at THAT site (y_next only).
  player-holdout   (i) the paper's draw: 237 of 1,187 players removed from training and from the
                   stopping season, scored on their rows only.  (ii) five player folds, so every
                   validation row is scored by a model that never saw that player and the full
                   site list survives.  Each is paired with the standard model on the same rows
                   and with a SIZE-MATCHED control that removes the same number of training rows
                   at random while keeping every player; the player effect is (held out) minus
                   (size-matched).
  unseen players   validation rows of players with no row in the training seasons, against
                   players who have, standard model, same sites.  No retraining.
  label-shuffle    labels permuted across rows within season BEFORE training, features left
                   intact, scored on the true labels.  The printed table permuted validation
                   labels against fixed predictions, which can only return 0.5; that version is
                   reported too, as 200 permutations.

EXPECTED VALUES, written before the first run
  D1 counts.  Healthy rows 150,827 panel-wide and 19,175 / 21,844 / 21,787 / 22,323 by validation
     season; the paper's player draw gives 237 players, 119,231 training rows and 4,819 scored
     rows in 2023-24.
  D2 control arm.  BPNet-Linear's per-seed macro AUCs equal the paper's stored values exactly.
  D3 healthy-only.  Below the same model on all rows by 0.03 to 0.05 (y_next) and 0.05 to 0.07
     (y_pre), same sites.  A random subset of the same size differs by under 0.002 on average.
     BPNet-Linear's fall is within 0.005 of BPNet-MLP's.
  D4 player-holdout.  Size-matched control minus standard model: within 0.005 of zero.  Held out
     minus size-matched: between -0.010 and 0.000 on y_next.  Reasoning: the history inputs
     travel with the player and need no player identity, so not having seen a player should
     cost little once training-set size is accounted for.
  D5 unseen players.  Lower than seen players by 0.05 to 0.12 on y_next over the same sites, and
     well above the 0.57 Referee 1 predicts.  Reasoning: an unseen player is not a player with
     no history (two earlier seasons feed the history inputs), but his history is shorter.
  D6 label-shuffle.  Trained on shuffled labels: macro AUC within 0.02 of 0.50 on both labels.
     Permuting validation labels: mean within 0.002 of 0.50 with a 95% range of about 0.48 to 0.52.

WHAT A SMOKE TEST AND A CODE REVIEW CHANGED, before the full run.  The smoke test was one
season and one seed and is not reported.  D1, D2 and D4 stand as written above.
  D3  The random-subset control compared a mean with 0.002.  A random subset has the same
      expected AUC as the whole, so that mean is zero by construction and checked nothing.  The
      clause is now: the healthy-only fall is more than three times the spread of a random
      subset of the same size.
  D5  "Well above 0.57" compared an AUC over the four to eight most common sites on unseen
      players' rows with a figure the referee quoted for all rows and all sites.  The clause is
      now: on the SAME unseen rows and sites the full model is at least 0.03 above a
      BPNet-Linear trained with no history inputs.  The 0.05-0.12 gap to seen players stands.
  D6  WRONG AS WRITTEN, and the reason is worth more than the check.  The smoke test's one fit
      on shuffled labels scored 0.28 and 0.23 on the true labels, nowhere near 0.50.  Those are
      about one minus the history-only model's AUC (0.72 and 0.76).  A fit to noise labels has
      a few small coefficients of arbitrary sign; scored on the true labels its ranking within
      a site is decided almost entirely by whichever sign the history coefficients happened to
      take, so a single fit lands near AUC_history or near 1 - AUC_history, not near 0.5.  The
      null distribution of this check is wide and probably two-humped.  So every fit now gets
      its own shuffle (48 for BPNet-Linear), and D6 is: the MEAN over fits is within two
      standard errors of 0.50.
  D7  the mechanism just described, stated as a prediction so it can fail: across fits the
      correlation between a fit's AUC on the true labels and the agreement of its scores with
      the standard model's is above 0.9, and the spread over fits is at least 0.05.  If it
      holds, the paper's single shuffled value of 0.48 was one draw from a wide distribution
      and showed nothing, and so would any single train-time shuffle.
  The "healthy by absence end" sensitivity now excludes game rows that fall inside a recorded
  absence (v1 records some absences for a team the player had left) and prints how many.

Run (WSL):  python3 -u robustness.py             everything
            python3 -u robustness.py --quick     last split, one seed, BPNet-Linear only
"""
import gc as pygc
import hashlib
import io
import json
import os
import sys
import time

import numpy as np
import pandas as pd
from scipy.stats import rankdata

import stackdump  # noqa: F401  (kill -USR1 <pid> prints where the run is)
from pred_store import PredStore, atomic_json, code_covers, code_id

QUICK = '--quick' in sys.argv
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
# --labels d6keep|d6 and --sets pre-game_35 (added 10-23): the paper's primary labels and inputs from 10-23.
# v1-specific controls (stored per-seed values, v1 label counts) are skipped or reported for reference only.
LABELS_SRC = sys.argv[sys.argv.index('--labels') + 1] if '--labels' in sys.argv else 'v1'
assert LABELS_SRC in ('v1', 'd6', 'd6keep'), LABELS_SRC
D6 = LABELS_SRC != 'v1'
PREGAME = '--sets' in sys.argv and sys.argv[sys.argv.index('--sets') + 1] == 'pre-game_35'
NAME = ('robustness' + ('_' + LABELS_SRC if D6 else '') + ('_pregame' if PREGAME else '')
        + ('_rep' + REP if REP else ''))
TAG = NAME + '_quick' if QUICK else NAME
N_FOLDS = 5
N_PERM = 20 if QUICK else 200
N_RANDOM = 20 if QUICK else 200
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
if D6:
    import d6_labels                                            # C1-C3 asserted, then labels and history rebound
    D6_COUNTS = d6_labels.apply(G, d6_labels.PATHS[LABELS_SRC])['counts']

games, N = G['games'], G['N_LABELS']
n_games = len(games)
TRUE = {'y_next': G['y_next'].copy(), 'y_season': G['y_season'].copy()}
NICE = {'y_next': 'y_next', 'y_season': 'y_pre'}
LABS = list(TRUE)
assert n_games == 175349 and n_games * N == 3156282 and G['TAB_DIM'] == 145
if not D6:
    assert int(TRUE['y_next'].sum()) == 12835 and int(TRUE['y_season'].sum()) == 5123
if PREGAME:
    _t = json.load(io.open(os.path.join(HERE, 'feature_timing.json')))
    _pre = np.array(sorted(list(G['feature_cols']).index(c) for c in _t['pre_game']))
    assert len(_pre) == 35
    G['tab_X'] = np.ascontiguousarray(G['tab_X'][:, _pre], dtype=np.float32)
    G['TAB_DIM'] = 35
player = games['PLAYER_ID'].values.astype(np.int64)
season = games['SEASON'].values
dates = games['GAME_DATE'].values.astype('datetime64[D]')
all_players = np.unique(player)
dsr = G['days_since_raw']
ID2BP = {v: k for k, v in G['BODY_PART_TO_ID'].items()}
V70 = json.load(io.open(ROOT + '/repo/reference/v70_table2.json'))['results']

healthy = dsr.min(1) > 30
if LABELS_SRC != 'd6':   # the keep bound has v1's coded rows and dates, so the onset rule gives the same rows
    assert int(healthy.sum()) == 150827, int(healthy.sum())

# Sensitivity definition: more than 30 days after the END of every absence in the frozen file
# (coded or not) that started before the game.  A game that falls INSIDE a recorded absence is
# therefore not healthy.  Such rows exist because v1 records some absences for a team the player
# had already left; their number is printed, since the rule excludes them.
inj_all = pd.read_csv(ROOT + '/injury_data/injuries_derived.csv', usecols=['player_id', 'absence_start', 'absence_end'])
inj_all['absence_start'] = pd.to_datetime(inj_all['absence_start'])
inj_all['absence_end'] = pd.to_datetime(inj_all['absence_end']).fillna(inj_all['absence_start'])
since_end = np.full(n_games, 9999.0)
for p, g in inj_all.sort_values('absence_start').groupby('player_id'):
    rows = np.where(player == int(p))[0]
    if not len(rows):
        continue
    starts = g['absence_start'].values.astype('datetime64[D]')
    latest_end = np.maximum.accumulate(g['absence_end'].values.astype('datetime64[D]').astype(np.int64))
    k = np.searchsorted(starts, dates[rows], side='left') - 1          # absences that started before the game
    ok = k >= 0
    since_end[rows[ok]] = dates[rows[ok]].astype(np.int64) - latest_end[k[ok]]
healthy_end = since_end > 30
INSIDE_ABSENCE = since_end <= 0
del inj_all

SPLITS = []
for sp in G['VAL_SCHEDULE']:
    inner, hold, vl = G['split_idx'](sp)
    SPLITS.append({'name': sp['name'], 'inner': inner, 'hold': hold, 'val': vl})
if not QUICK and LABELS_SRC != 'd6':
    assert [int(healthy[s['val']].sum()) for s in SPLITS] == [19175, 21844, 21787, 22323]
if QUICK:
    SPLITS = SPLITS[-1:]
SEEDS_N = G['SEEDS_NEURAL'][:1] if QUICK else G['SEEDS_NEURAL']
SEEDS_T = G['SEEDS_TREE'][:1] if QUICK else G['SEEDS_TREE']
MODELS = ['BPNet-Linear'] if QUICK else ['BPNet-Linear', 'BPNet-MLP', 'CB-long']
MODE = {'BPNet-Linear': 'linear', 'BPNet-MLP': 'mlp'}

ho_set = np.random.RandomState(42).choice(all_players, int(len(all_players) * 0.20), replace=False)
HELD = np.isin(player, ho_set)
_last = [s for s in SPLITS if s['name'] == '2023-24'][0]
assert len(ho_set) == 237 and int(HELD[_last['val']].sum()) == 4819
assert int((~HELD[_last['inner']]).sum() + (~HELD[_last['hold']]).sum()) == 119231
fold_of_player = dict(zip(np.random.RandomState(2026).permutation(all_players), np.arange(len(all_players)) % N_FOLDS))
FOLD = np.array([fold_of_player[p] for p in player])
print('CONTROL 175,349 games; healthy rows 150,827; the paper\'s player draw: 237 players, 119,231 training '
      'rows and 4,819 scored rows in 2023-24  %s' % stamp(), flush=True)
print('        healthy by the sensitivity definition (30 days after the END of every earlier absence): %s rows; '
      '%s game rows fall inside a recorded absence and are excluded by it (by validation season: %s)'
      % (format(int(healthy_end.sum()), ','), format(int(INSIDE_ABSENCE.sum()), ','),
         ' / '.join(format(int(INSIDE_ABSENCE[s['val']].sum()), ',') for s in SPLITS)), flush=True)


# ------------------------------------------------------------------ scoring
def auc_rank(y, s):
    pos = y > 0
    n1, n0 = int(pos.sum()), int((~pos).sum())
    if n1 == 0 or n0 == 0:
        return np.nan
    return (rankdata(s)[pos].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0)


def site_list(y):
    return [i for i in range(N) if G['MIN_VAL_SUPPORT'] <= y[:, i].sum() < len(y)]


def macro_on(y, s, sites):
    return float(np.mean([auc_rank(y[:, i], s[:, i]) for i in sites])) if sites else float('nan')


def pair_weighted(y, s, sites=None):
    """One AUC over the given sites (default all), comparing only cells of the same site: each
    site's AUC weighted by its number of positive-negative pairs.  Usable when too few sites
    reach ten positives."""
    num = den = 0.0
    for i in (range(N) if sites is None else sites):
        n1 = float(y[:, i].sum())
        n0 = len(y) - n1
        if n1 > 0 and n0 > 0:
            num += auc_rank(y[:, i], s[:, i]) * n1 * n0
            den += n1 * n0
    return num / den if den else float('nan')


def seed_mean(y, preds, sites):
    return float(np.mean([macro_on(y, p, sites) for p in preds]))


_y, _s = TRUE['y_next'][SPLITS[-1]['val']], np.random.default_rng(0).random((len(SPLITS[-1]['val']), N))
assert abs(macro_on(_y, _s, site_list(_y)) - G['macro_auc'](_y, _s)) < 1e-12


# ------------------------------------------------------------------ training
KEEP = PredStore(OUT, NAME, QUICK, sha(ROOT + '/repo/reference/v70_run.py'))


def train(model, inner, hold, vl, seeds=None, arm=None, season=None):
    """Per-seed validation predictions [(y_next, y_pre), ...] from unmodified harness trainers.

    With `arm` given the predictions are also kept on disk (pred_store.py).  This script takes
    hours and its result file cannot be resumed, so a full run that finds a stored file carrying
    the same fingerprint (same harness file, model, seeds, rows, inputs and labels as they stand
    in the harness at this moment) uses it in place of the fit: after an interruption only the
    fits that had not finished are trained again.  A smoke test always fits."""
    use = list(seeds or (SEEDS_N if model in MODE else SEEDS_T))
    fit = KEEP.fit_id(G, model, use, inner, hold, vl, extra=FIT_CODE) if arm else None
    got = None if (QUICK or not arm) else KEEP.get(arm, season, vl, fit)
    if got is not None:
        print('    %s, %s: stored predictions with the same fingerprint used in place of a fit' % (arm, season), flush=True)
        return got
    out = fit_now(model, inner, hold, vl, use)
    if arm:
        KEEP.put(arm, season, vl, out, seeds=use, fit=fit)
    return out


def fit_now(model, inner, hold, vl, seeds):
    if model in MODE:
        out = [G['train_neural_one'](seed, inner, hold, vl, MODE[model]) for seed in seeds]
        assert all(o is not None for o in out), 'the stopping season had no site with ten positives'
        return out
    Xin, Xho, Xvl = G['long_X'](inner), G['long_X'](hold), G['long_X'](vl)
    sw = np.repeat(G['sample_weights'][inner], N)
    out = []
    for seed in seeds:
        pr = []
        for lab in LABS:
            y = G[lab]
            clf = G['cb_fit'](Xin, y[inner].reshape(-1), sw, Xho, y[hold].reshape(-1), seed)
            pr.append(clf.predict_proba(Xvl)[:, 1].reshape(len(vl), N))
        out.append(tuple(pr))
    del Xin, Xho, Xvl, sw
    pygc.collect()
    return out


# What a model name MEANS is decided here, not in the harness (which mode it is, which rows stop
# CatBoost early, how its cell weights are built), so this code is part of every fingerprint: an
# edit to fit_now or MODE is answered with new fits, never with files the old code wrote.
FIT_CODE = code_id(fit_now, sorted(MODE.items()))

R = {'meta': {'script': 'revision/robustness.py', 'quick': QUICK, 'frozen_injuries_sha256': frozen,
              'splits': [s['name'] for s in SPLITS], 'seeds_neural': list(SEEDS_N), 'seeds_tree': list(SEEDS_T),
              'models': MODELS, 'aggregation': 'mean over validation seasons of the mean of per-seed macro AUC',
              'inputs': 'the paper\'s 145 game-log columns, 2 history inputs, 18 site indicators'},
     'standard': {}, 'healthy': {}, 'new_onset': {}, 'holdout_paper_draw': {}, 'holdout_folds': {},
     'unseen_players': {}, 'label_shuffle': {}, 'expectations': {}}


# what FIT_CODE did and did not cover, for whoever reads the result file
R['meta']['fit_code_covers'] = code_covers(fit_now)
# Each player-holdout prediction file holds EVERY validation row; the rows that were scored are
# those of the players held out for that file's group, so the draw itself is recorded here.
R['meta']['player_holdout'] = {
    'paper_draw_player_ids': sorted(int(p) for p in ho_set),
    'fold_of_player': {str(int(p)): int(f) for p, f in fold_of_player.items()},
    'note': 'a holdout prediction file holds every validation row; the scored rows are those whose player is in '
            'paper_draw_player_ids (paper draw) or has fold_of_player equal to the file\'s group number (5 folds)'}


def save():
    atomic_json(os.path.join(OUT, TAG + '.json'), R, indent=1, default=float)


def li(lab):
    return LABS.index(lab)


# ================================================================== a model with no injury history at all
# Referee 1 predicts that players the model has never seen fall to the no-history level.  That
# is only testable against a no-history model scored on the very same rows and sites, so one
# is trained here: BPNet-Linear with both history inputs held constant (the harness then
# standardises them to zero), everything else unchanged.
banner('BPNet-Linear WITH NO HISTORY INPUTS (comparator for the unseen-player check)')
NOHIST = {}
_hist = (G['inj_count_log'], G['days_log'])
G['inj_count_log'], G['days_log'] = np.zeros_like(_hist[0]), np.zeros_like(_hist[1])
try:
    for s in SPLITS:
        NOHIST[s['name']] = train('BPNet-Linear', s['inner'], s['hold'], s['val'],
                                  arm='BPNet-Linear | no history inputs', season=s['name'])
        print('  no-history BPNet-Linear %s trained %s' % (s['name'], stamp()), flush=True)
finally:
    G['inj_count_log'], G['days_log'] = _hist
assert G['inj_count_log'] is _hist[0] and float(G['inj_count_log'].sum()) > 0

# ================================================================== standard models, all checks that need no retraining
banner('STANDARD MODELS and the checks that only re-score them')
STD = {}
for model in MODELS:
    STD[model] = {}
    for s in SPLITS:
        STD[model][s['name']] = train(model, s['inner'], s['hold'], s['val'], arm='%s | standard' % model, season=s['name'])
        print('  %s %s trained %s' % (model, s['name'], stamp()), flush=True)
    for key in ('standard', 'healthy', 'new_onset', 'unseen_players'):
        R[key][model] = {}

    dev = 0.0
    for s in SPLITS:
        vl, preds = s['val'], STD[model][s['name']]
        for lab in LABS:
            y, p = TRUE[lab][vl], [x[li(lab)] for x in preds]
            sites = site_list(y)
            entry = {'macro_auc': seed_mean(y, p, sites), 'n_sites': len(sites), 'rows': len(vl),
                     'positives': int(y.sum())}
            R['standard'][model].setdefault(s['name'], {})[lab] = entry
            dev = max(dev, max(abs(G['macro_auc'](y, q) - V70[model][s['name']]['per_seed'][k][lab])
                               for k, q in enumerate(p)) if not QUICK and not D6 and not PREGAME else 0.0)

            # healthy-only, both definitions, against the same model on the same sites, plus random subsets
            for tag, mask in (('onset', healthy[vl]), ('end_of_any_absence', healthy_end[vl])):
                ys = y[mask]
                common = [i for i in site_list(ys) if i in sites]
                sub = seed_mean(ys, [q[mask] for q in p], common)
                full_same = seed_mean(y, p, common)
                # How far a subset of this SIZE moves the number when it is chosen at random: the
                # yardstick for the healthy-only fall.  Its mean is zero by construction and is
                # not a check on anything; its spread is what is used.
                rng = np.random.default_rng(99)
                rand = []
                for _ in range(N_RANDOM if tag == 'onset' else 0):
                    pick = np.sort(rng.choice(len(vl), int(mask.sum()), replace=False))
                    rand.append(seed_mean(y[pick], [q[pick] for q in p], common) - full_same)
                R['healthy'][model].setdefault(s['name'], {}).setdefault(lab, {})[tag] = {
                    'rows': int(mask.sum()), 'positives': int(ys.sum()), 'n_sites_common': len(common),
                    'subset_macro_auc': sub, 'all_rows_macro_auc_same_sites': full_same,
                    'difference': sub - full_same,
                    'random_subset_difference_sd': float(np.std(rand)) if rand else None,
                    'sites_dropped': [ID2BP[i] for i in sites if i not in common]}

            # new-onset: per site, rows more than 30 days after an onset at that site
            if lab == 'y_next':
                per_seed, per_seed_all, used = [], [], []
                for q in p:
                    a_sub, a_all, used = [], [], []
                    for i in range(N):
                        keep = dsr[vl][:, i] > 30
                        yt = y[keep, i]
                        if yt.sum() < G['MIN_VAL_SUPPORT'] or yt.sum() == keep.sum() or i not in sites:
                            continue
                        a_sub.append(auc_rank(yt, q[keep, i]))
                        a_all.append(auc_rank(y[:, i], q[:, i]))
                        used.append(i)
                    per_seed.append(np.mean(a_sub))
                    per_seed_all.append(np.mean(a_all))
                R['new_onset'][model][s['name']] = {
                    'n_sites': len(used), 'subset_macro_auc': float(np.mean(per_seed)),
                    'all_rows_macro_auc_same_sites': float(np.mean(per_seed_all)),
                    'difference': float(np.mean(per_seed) - np.mean(per_seed_all))}

            # players with no row in the training seasons, against players with one, same sites
            seen = np.isin(player[vl], np.unique(player[np.concatenate([s['inner'], s['hold']])]))
            common = [i for i in site_list(y[~seen]) if i in site_list(y[seen])]
            entry = {
                'unseen_players': int(len(np.unique(player[vl][~seen]))), 'unseen_rows': int((~seen).sum()),
                'unseen_positives': int(y[~seen].sum()), 'n_sites_common': len(common),
                'sites_common': [ID2BP[i] for i in common],
                'unseen_macro_auc': seed_mean(y[~seen], [q[~seen] for q in p], common),
                'seen_macro_auc': seed_mean(y[seen], [q[seen] for q in p], common),
                'unseen_pair_weighted_auc': float(np.mean([pair_weighted(y[~seen], q[~seen], common) for q in p])),
                'seen_pair_weighted_auc': float(np.mean([pair_weighted(y[seen], q[seen], common) for q in p])),
                'unseen_rows_with_any_history': int((G['inj_count_log'][vl][~seen].sum(1) > 0).sum())}
            if model == 'BPNet-Linear':
                nh = [x[li(lab)] for x in NOHIST[s['name']]]
                entry['unseen_macro_auc_no_history_model'] = seed_mean(y[~seen], [q[~seen] for q in nh], common)
                entry['seen_macro_auc_no_history_model'] = seed_mean(y[seen], [q[seen] for q in nh], common)
                entry['all_rows_macro_auc_no_history_model'] = seed_mean(y, nh, sites)
            R['unseen_players'][model].setdefault(s['name'], {})[lab] = entry
    R['standard'][model]['max_abs_dev_from_paper_per_seed'] = dev
    print('  %s: largest difference from the paper\'s stored per-seed values %.1e' % (model, dev), flush=True)
    save()

# evaluation-time permutation (what the printed table did), as a distribution
for model in MODELS:
    R['label_shuffle'][model] = {}
    for lab in LABS:
        vals = []
        rng = np.random.default_rng(7)
        for s in SPLITS:
            y, p = TRUE[lab][s['val']], STD[model][s['name']][0][li(lab)]
            sites = site_list(y)
            vals.append([macro_on(y[rng.permutation(len(y))], p, sites) for _ in range(N_PERM)])
        v = np.mean(vals, axis=0)
        R['label_shuffle'][model][lab] = {'validation_label_permutation': {
            'n': N_PERM, 'mean': float(v.mean()), 'sd': float(v.std()),
            'range95': [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]}}
save()

# ================================================================== label shuffle before training
banner('LABEL SHUFFLE BEFORE TRAINING (features intact, scored on the true labels)')
# Every fit gets its OWN permutation, so the values below are separate draws from the null and
# their spread can be read.  Each is also compared with the standard model of the same season
# and seed: "agreement" is the within-site rank correlation of the two sets of scores, averaged
# over sites.  A model fitted to noise can still land far from 0.5 on the true labels if its
# few noise coefficients happen to point along (or against) the history inputs; agreement says
# which way it pointed.
SHUFFLE_DRAWS = {'BPNet-Linear': 1 if QUICK else 4, 'BPNet-MLP': 1}
for model in [m for m in MODELS if m in MODE]:
    draws = []
    for si, s in enumerate(SPLITS):
        for d in range(SHUFFLE_DRAWS[model]):
            for ki, seed in enumerate(SEEDS_N):
                rng = np.random.default_rng([2718, si, d, int(seed)])
                shuffled = {lab: TRUE[lab].copy() for lab in LABS}
                for ssn in np.unique(season):
                    rows = np.where(season == ssn)[0]
                    perm = rng.permutation(rows)
                    for lab in LABS:
                        shuffled[lab][rows] = TRUE[lab][perm]
                assert all(int(shuffled[lab].sum()) == int(TRUE[lab].sum()) for lab in LABS)
                G['y_next'], G['y_season'] = shuffled['y_next'], shuffled['y_season']
                try:
                    pred = train(model, s['inner'], s['hold'], s['val'], seeds=[seed], season=s['name'],
                                 arm='%s | labels shuffled before training | draw %d | seed %d' % (model, d, int(seed)))[0]
                finally:
                    G['y_next'], G['y_season'] = TRUE['y_next'], TRUE['y_season']
                one = {'split': s['name'], 'draw': d, 'seed': int(seed)}
                for lab in LABS:
                    y, p = TRUE[lab][s['val']], pred[li(lab)]
                    ref = STD[model][s['name']][ki][li(lab)]
                    agree = [np.corrcoef(rankdata(p[:, i]), rankdata(ref[:, i]))[0, 1] for i in range(N)
                             if np.ptp(p[:, i]) > 0]
                    one[lab] = {'macro_auc': macro_on(y, p, site_list(y)),
                                'agreement_with_standard_model': float(np.mean(agree)) if agree else float('nan')}
                draws.append(one)
                del shuffled
        print('  %-13s %s: %d fits on shuffled labels so far  %s' % (model, s['name'], len(draws), stamp()),
              flush=True)
    for lab in LABS:
        auc = np.array([x[lab]['macro_auc'] for x in draws])
        agr = np.array([x[lab]['agreement_with_standard_model'] for x in draws])
        R['label_shuffle'][model][lab]['trained_on_shuffled_labels'] = {
            'n_fits': len(draws), 'mean': float(auc.mean()), 'sd': float(auc.std(ddof=1)) if len(auc) > 1 else None,
            'min': float(auc.min()), 'max': float(auc.max()), 'share_above_half': float((auc > 0.5).mean()),
            'correlation_of_auc_with_agreement': float(np.corrcoef(auc, agr)[0, 1]) if len(auc) > 2 else None,
            'fits': [{'split': x['split'], 'draw': x['draw'], 'seed': x['seed'], **x[lab]} for x in draws]}
    save()
assert G['y_next'] is TRUE['y_next'] and (D6 or int(G['y_next'].sum()) == 12835)


# ================================================================== player holdout
def remove_random(rows, n_remove, rng):
    return np.sort(rng.choice(rows, len(rows) - n_remove, replace=False))


def holdout_block(model, name, held_mask_fn, n_groups, key):
    """For each group of held-out players: (a) train without them, (c) train without the same
    number of rows chosen at random; collect predictions for the held-out players' validation
    rows from each, and compare both with the standard model on exactly those rows."""
    R[key].setdefault(model, {})
    for s in SPLITS:
        vl = s['val']
        seeds = SEEDS_N if model in MODE else SEEDS_T
        a = [[np.full((len(vl), N), np.nan), np.full((len(vl), N), np.nan)] for _ in seeds]
        c = [[np.full((len(vl), N), np.nan), np.full((len(vl), N), np.nan)] for _ in seeds]
        scored = np.zeros(len(vl), dtype=bool)
        train_rows = []
        for g in range(n_groups):
            held = held_mask_fn(g)
            inner_a, hold_a = s['inner'][~held[s['inner']]], s['hold'][~held[s['hold']]]
            assert not np.intersect1d(player[np.concatenate([inner_a, hold_a])], player[vl][held[vl]]).size
            rng = np.random.default_rng(1000 + g)
            inner_c = remove_random(s['inner'], len(s['inner']) - len(inner_a), rng)
            hold_c = remove_random(s['hold'], len(s['hold']) - len(hold_a), rng)
            assert len(inner_c) == len(inner_a) and len(hold_c) == len(hold_a)
            rows = np.where(held[vl])[0]
            for store, (inn, hol), what in ((a, (inner_a, hold_a), 'players held out'),
                                            (c, (inner_c, hold_c), 'size-matched control')):
                preds = train(model, inn, hol, vl, season=s['name'],
                              arm='%s | player holdout, %s | group %d | %s' % (model, name, g, what))
                for k, pr in enumerate(preds):
                    for j in (0, 1):
                        store[k][j][rows] = pr[j][rows]
            scored[rows] = True
            train_rows.append(len(inner_a) + len(hold_a))
        entry = {'scored_rows': int(scored.sum()), 'validation_rows': len(vl),
                 'training_rows_per_group': train_rows}
        for lab in LABS:
            y = TRUE[lab][vl][scored]
            sites = site_list(y)
            std = [x[li(lab)][scored] for x in STD[model][s['name']]]
            pa = [x[li(lab)][scored] for x in a]
            pc = [x[li(lab)][scored] for x in c]
            assert not np.isnan(pa[0]).any() and not np.isnan(pc[0]).any()
            entry[lab] = {
                'positives': int(y.sum()), 'n_sites': len(sites), 'sites': [ID2BP[i] for i in sites],
                'standard_model': seed_mean(y, std, sites), 'players_held_out': seed_mean(y, pa, sites),
                'size_matched_control': seed_mean(y, pc, sites),
                'pair_weighted': {'standard_model': float(np.mean([pair_weighted(y, q) for q in std])),
                                  'players_held_out': float(np.mean([pair_weighted(y, q) for q in pa])),
                                  'size_matched_control': float(np.mean([pair_weighted(y, q) for q in pc]))}}
        R[key][model][s['name']] = entry
        print('  %-13s %s %s: %s rows scored  %s' % (model, name, s['name'], format(entry['scored_rows'], ','),
                                                    stamp()), flush=True)
        save()


banner('PLAYER HOLDOUT, the paper\'s draw (237 players), scored on those players only')
for model in MODELS:
    holdout_block(model, 'paper draw', lambda g: HELD, 1, 'holdout_paper_draw')

banner('PLAYER HOLDOUT, five player folds: every validation row scored by a model that never saw the player')
holdout_block('BPNet-Linear', '5 folds', lambda g: FOLD == g, N_FOLDS, 'holdout_folds')


# ================================================================== tables
def avg(d, *path):
    vals = []
    for s in SPLITS:
        x = d[s['name']]
        for k in path:
            x = x[k]
        vals.append(x)
    return float(np.mean(vals))


banner('RESULTS  mean over %d validation seasons; every difference is on the same rows and sites' % len(SPLITS))
print('  %-13s %-28s %-19s %-19s' % ('model', 'check', 'y_next', 'y_pre'))
for model in MODELS:
    st = R['standard'][model]
    print('  %-13s %-28s %.4f              %.4f' % (model, 'all rows', avg(st, 'y_next', 'macro_auc'),
                                                   avg(st, 'y_season', 'macro_auc')))
    for tag, nm in (('onset', 'healthy-only'), ('end_of_any_absence', 'healthy-only (absence end)')):
        h = R['healthy'][model]
        print('  %-13s %-28s %.4f (%+.4f)    %.4f (%+.4f)'
              % ('', nm, avg(h, 'y_next', tag, 'subset_macro_auc'), avg(h, 'y_next', tag, 'difference'),
                 avg(h, 'y_season', tag, 'subset_macro_auc'), avg(h, 'y_season', tag, 'difference')))
    h = R['healthy'][model]
    print('  %-13s %-28s (sd %.4f)          (sd %.4f)   spread of a random subset of the same size'
          % ('', '  size-only yardstick', avg(h, 'y_next', 'onset', 'random_subset_difference_sd'),
             avg(h, 'y_season', 'onset', 'random_subset_difference_sd')))
    no = R['new_onset'][model]
    print('  %-13s %-28s %.4f (%+.4f)' % ('', 'new-onset', avg(no, 'subset_macro_auc'), avg(no, 'difference')))
    u = R['unseen_players'][model]
    ns = ['%d/%d' % (u[s['name']]['y_next']['n_sites_common'], u[s['name']]['y_season']['n_sites_common'])
          for s in SPLITS]
    print('  %-13s %-28s %.4f vs %.4f    %.4f vs %.4f   unseen vs seen players, same sites (%s by season)'
          % ('', 'unseen players', avg(u, 'y_next', 'unseen_macro_auc'), avg(u, 'y_next', 'seen_macro_auc'),
             avg(u, 'y_season', 'unseen_macro_auc'), avg(u, 'y_season', 'seen_macro_auc'), ' '.join(ns)))
    if model == 'BPNet-Linear':
        print('  %-13s %-28s %.4f vs %.4f    %.4f vs %.4f   the same rows and sites, model with no history inputs'
              % ('', '  no-history model', avg(u, 'y_next', 'unseen_macro_auc_no_history_model'),
                 avg(u, 'y_next', 'seen_macro_auc_no_history_model'),
                 avg(u, 'y_season', 'unseen_macro_auc_no_history_model'),
                 avg(u, 'y_season', 'seen_macro_auc_no_history_model')))
    ls = R['label_shuffle'][model]
    if 'trained_on_shuffled_labels' in ls['y_next']:
        t = [ls[lab]['trained_on_shuffled_labels'] for lab in LABS]
        print('  %-13s %-28s %.4f (sd %.3f)     %.4f (sd %.3f)    %d fits, each on its own shuffle; range '
              '%.3f-%.3f / %.3f-%.3f' % ('', 'trained on shuffled labels', t[0]['mean'], t[0]['sd'] or 0, t[1]['mean'],
                                         t[1]['sd'] or 0, t[0]['n_fits'], t[0]['min'], t[0]['max'], t[1]['min'],
                                         t[1]['max']))
    v = [ls[lab]['validation_label_permutation'] for lab in LABS]
    print('  %-13s %-28s %.4f [%.3f, %.3f]  %.4f [%.3f, %.3f]   %d permutations'
          % ('', 'validation labels permuted', v[0]['mean'], *v[0]['range95'], v[1]['mean'], *v[1]['range95'], N_PERM))
    sys.stdout.flush()

for key, title in (('holdout_paper_draw', 'PLAYER HOLDOUT, paper draw, held-out players\' rows only'),
                   ('holdout_folds', 'PLAYER HOLDOUT, five folds, all validation rows')):
    banner(title)
    print('  %-13s %-7s %9s %9s %9s %11s %11s   sites' % ('model', 'label', 'standard', 'held out', 'size-match',
                                                         'size effect', 'player eff.'))
    for model in R[key]:
        for lab in LABS:
            d = R[key][model]
            st, ho, sm = (avg(d, lab, k) for k in ('standard_model', 'players_held_out', 'size_matched_control'))
            ns = [d[s['name']][lab]['n_sites'] for s in SPLITS]
            print('  %-13s %-7s %9.4f %9.4f %9.4f %+11.4f %+11.4f   %s'
                  % (model, NICE[lab], st, ho, sm, sm - st, ho - sm, '/'.join(str(x) for x in ns)), flush=True)
            pw = [avg(d, lab, 'pair_weighted', k) for k in ('standard_model', 'players_held_out',
                                                            'size_matched_control')]
            print('  %-13s %-7s %9.4f %9.4f %9.4f %+11.4f %+11.4f   all sites, pair-weighted'
                  % ('', '', pw[0], pw[1], pw[2], pw[2] - pw[0], pw[1] - pw[2]), flush=True)

# ================================================================== expected against measured
banner('EXPECTED AGAINST MEASURED')


def verdict(key, expected, measured, ok):
    R['expectations'][key] = {'expected': expected, 'measured': measured, 'as_expected': bool(ok)}
    print('  %-3s %-13s expected %s\n      %13s measured %s' % (key, 'AS EXPECTED' if ok else 'NOT EXPECTED',
                                                               expected, '', measured), flush=True)


verdict('D1', 'healthy rows and the paper\'s player draw reproduce the stored counts', 'asserted at start-up', True)
dv = R['standard']['BPNet-Linear']['max_abs_dev_from_paper_per_seed']
verdict('D2', "BPNet-Linear per-seed macro AUCs equal the paper's stored values",
        ('largest difference %.1e' % dv) if not (D6 or PREGAME) else 'skipped: no stored values for these labels or inputs',
        (dv < 1e-9 and not QUICK) or D6 or PREGAME)
h = R['healthy']['BPNet-Linear']
d3 = [avg(h, lab, 'onset', 'difference') for lab in LABS]
r3 = [avg(h, lab, 'onset', 'random_subset_difference_sd') for lab in LABS]
gap = [abs(avg(R['healthy']['BPNet-Linear'], lab, 'onset', 'difference')
           - avg(R['healthy'][m], lab, 'onset', 'difference')) for lab in LABS
       for m in MODELS if m == 'BPNet-MLP']
verdict('D3', 'healthy-only falls 0.03-0.05 (y_next) and 0.05-0.07 (y_pre), more than three times the spread of a '
              'random subset of the same size; BPNet-Linear within 0.005 of BPNet-MLP',
        'falls %+.4f / %+.4f; random-subset sd %.4f / %.4f; gap to BPNet-MLP %s'
        % (d3[0], d3[1], r3[0], r3[1], ' / '.join('%.4f' % x for x in gap) if gap else 'not run'),
        -0.05 <= d3[0] <= -0.03 and -0.07 <= d3[1] <= -0.05 and all(abs(d3[i]) > 3 * r3[i] for i in (0, 1))
        and all(x <= 0.005 for x in gap))
d = R['holdout_folds']['BPNet-Linear']
size = [avg(d, lab, 'size_matched_control') - avg(d, lab, 'standard_model') for lab in LABS]
plyr = [avg(d, lab, 'players_held_out') - avg(d, lab, 'size_matched_control') for lab in LABS]
verdict('D4', 'five folds: size-matched minus standard within 0.005 of zero; held out minus size-matched in '
              '[-0.010, 0.000] on y_next',
        'size effect %+.4f / %+.4f; player effect %+.4f / %+.4f' % (size[0], size[1], plyr[0], plyr[1]),
        all(abs(x) <= 0.005 for x in size) and -0.010 <= plyr[0] <= 0.0)
u = R['unseen_players']['BPNet-Linear']
du = avg(u, 'y_next', 'unseen_macro_auc') - avg(u, 'y_next', 'seen_macro_auc')
over_nohist = avg(u, 'y_next', 'unseen_macro_auc') - avg(u, 'y_next', 'unseen_macro_auc_no_history_model')
verdict('D5', 'unseen players 0.05-0.12 below seen players on y_next, and at least 0.03 above a model with no '
              'history inputs scored on the same unseen rows and sites',
        'unseen %.4f, seen %.4f (difference %+.4f); no-history model on the unseen rows %.4f (the full model is '
        '%+.4f above it)' % (avg(u, 'y_next', 'unseen_macro_auc'), avg(u, 'y_next', 'seen_macro_auc'), du,
                             avg(u, 'y_next', 'unseen_macro_auc_no_history_model'), over_nohist),
        -0.12 <= du <= -0.05 and over_nohist >= 0.03)
ls = R['label_shuffle']['BPNet-Linear']
tr = [ls[lab]['trained_on_shuffled_labels'] for lab in LABS]
ev = [ls[lab]['validation_label_permutation'] for lab in LABS]
se = [(t['sd'] or float('inf')) / np.sqrt(t['n_fits']) for t in tr]
verdict('D6', 'trained on shuffled labels: the mean over fits is within two standard errors of 0.50 on both labels; '
              'permuted validation labels: mean within three standard errors of 0.50',
        'trained mean %.4f (se %.4f, range %.3f-%.3f) / %.4f (se %.4f, range %.3f-%.3f); permuted mean %.4f / %.4f'
        % (tr[0]['mean'], se[0], tr[0]['min'], tr[0]['max'], tr[1]['mean'], se[1], tr[1]['min'], tr[1]['max'],
           ev[0]['mean'], ev[1]['mean']),
        all(abs(t['mean'] - 0.5) <= 2 * s_ for t, s_ in zip(tr, se))
        and all(abs(x['mean'] - 0.5) <= 3 * x['sd'] / np.sqrt(x['n']) for x in ev))
c6 = [t['correlation_of_auc_with_agreement'] for t in tr]
if all(c is not None for c in c6):
    verdict('D7', 'a fit on shuffled labels lands above or below 0.5 according to whether its scores happen to '
                  'agree with the standard model\'s: correlation of AUC with agreement above 0.9, and a spread over '
                  'fits of at least 0.05',
            'correlation %.3f / %.3f; sd over fits %.3f / %.3f; share of fits above 0.5: %.2f / %.2f'
            % (c6[0], c6[1], tr[0]['sd'], tr[1]['sd'], tr[0]['share_above_half'], tr[1]['share_above_half']),
            all(c > 0.9 for c in c6) and all(t['sd'] >= 0.05 for t in tr))
save()
print('\nwrote %s/%s.json  %s' % (OUT, TAG, stamp()), flush=True)
R['predictions'] = KEEP.report()
save()
