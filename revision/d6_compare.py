"""D6: how much do the paper's numbers move when the copy-forward body parts are corrected?

Reads, from ~/nba_data/revision, each v1 result next to its D6 twin (labels AND history inputs from
revision/d6/injuries_derived_d6.csv), and prints both with the difference.  A D6 number is quoted
only when its two copies agree, as every other number in the revision.
  glm_pregame.json      vs glm_pregame_d6.json       the GLM and its held-out arms, both labels
  recency_check.json    vs recency_check_d6.json     risk by delay band, count held fixed
  no_same_game[_ep]_repB.json vs no_same_game[_ep]_d6.json   BPNet-Linear and CB-long, pre-game 35

EXPECTED VALUES, written 2026-10-22 before any D6 model was fitted
  DG1 counts.  Corrected labels have fewer positives: raw y_pre falls from 5,123 to at most 4,046
      (the retained window injuries left after the fix); raw y_next falls by 15% to 30%.
  DG2 the history signal shrinks.  A copied-forward body part is a false same-site repeat, so on the
      raw label history-only minus pre-game-only (v1: +0.179 / +0.175) is SMALLER on D6, at both
      horizons.
  DG3 the GLM ranks less well on the raw label: held-out macro AUC of the GLM falls at both horizons.
  DG4 the ordering survives.  On D6, CB-long minus BPNet-Linear (pre-game 35) keeps the sign it has
      on v1 on both labels and both horizons.
  NOT PREDICTED, reported either way: the size of any change; the episode-label changes (the fix
  removes many continuations' false sites as well as new injuries' false sites); the delay-band
  odds ratios.

Run (WSL):  python3 d6_compare.py
"""
import json
import os
import sys

OUT = os.path.expanduser('~/nba_data/revision')
SP = ['2020-21', '2021-22', '2022-23', '2023-24']


def load(name):
    p = os.path.join(OUT, name + '.json')
    return json.load(open(p)) if os.path.exists(p) else None


def same(a, b, tol=1e-9):
    if a is None or b is None:
        return a is None and b is None                # a JSON null in both copies is agreement
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k], tol) for k in a if k not in ('meta', 'expectations'))
    if isinstance(a, list):
        return len(a) == len(b) and all(same(x, y, tol) for x, y in zip(a, b))
    if isinstance(a, float) and isinstance(b, float) and a != a and b != b:
        return True                                   # NaN in both copies
    if isinstance(a, float) or isinstance(b, float):
        return a == b or abs(a - b) <= tol            # a == b first: -inf minus -inf is NaN
    return a == b


def status(name):
    a, b = load(name), load(name + '_repB')
    if a is None:
        return None, 'missing'
    if b is None:
        return a, 'ONE COPY'
    return a, ('two copies agree' if same(a, b) else 'COPIES DIFFER')


R = {}
E = {}
v1 = load('glm_pregame')
keep, kst = status('glm_pregame_d6keep')
print('GLM on pre-game inputs   [d6keep, the keep bound: %s]' % kst)
if keep is not None:
    for t in ('raw y_next', 'raw y_pre', 'episode y_next', 'episode y_pre'):
        a, b = v1['summary'][t], keep['summary'][t]
        m = 'history + pre-game 35'
        print('  %-15s GLM v1 %.4f  keep %.4f  (%+.4f)   history minus pre-game v1 %+.4f  keep %+.4f'
              % (t, a['mean_macro_auc'][m], b['mean_macro_auc'][m], b['mean_macro_auc'][m] - a['mean_macro_auc'][m],
                 a['history_only_minus_pregame_only']['mean'], b['history_only_minus_pregame_only']['mean']))
        R.setdefault('keep', {})[t] = b
d6, st = status('glm_pregame_d6')
print('GLM on pre-game inputs   [d6, the strict bound: %s]' % st)
if d6 is not None:
    for t in ('raw y_next', 'raw y_pre', 'episode y_next', 'episode y_pre'):
        a, b = v1['summary'][t], d6['summary'][t]
        print('  %s' % t)
        for arm in ('history + pre-game 35', 'history only', 'pre-game 35 only (no history)'):
            print('    %-34s v1 %.4f   D6 %.4f   (%+.4f)' % (arm, a['mean_macro_auc'][arm], b['mean_macro_auc'][arm],
                                                         b['mean_macro_auc'][arm] - a['mean_macro_auc'][arm]))
        for k in ('history_only_minus_pregame_only', 'model_minus_history_only', 'model_minus_without_workload_and_age'):
            print('    %-34s v1 %+.4f  D6 %+.4f   (%+.4f)' % (k, a[k]['mean'], b[k]['mean'], b[k]['mean'] - a[k]['mean']))
        R[t] = {'v1': a, 'd6': b}
    c = d6['meta']['episode_counts']
    E['DG1'] = (c['raw_y_season_d6'] <= 4046 and 0.15 <= 1 - c['raw_y_next_d6'] / 12835 <= 0.30,
                'y_pre <= 4,046 and y_next down 15-30%%', 'y_pre %d, y_next %d (%.1f%% down)'
                % (c['raw_y_season_d6'], c['raw_y_next_d6'], 100 * (1 - c['raw_y_next_d6'] / 12835)))
    h = [(v1['summary'][t]['history_only_minus_pregame_only']['mean'], d6['summary'][t]['history_only_minus_pregame_only']['mean'])
         for t in ('raw y_next', 'raw y_pre')]
    E['DG2'] = (all(b < a for a, b in h), 'history minus pre-game smaller on D6 (raw, both horizons)',
                '; '.join('%+.4f -> %+.4f' % ab for ab in h))
    g = [(v1['summary'][t]['mean_macro_auc']['history + pre-game 35'], d6['summary'][t]['mean_macro_auc']['history + pre-game 35'])
         for t in ('raw y_next', 'raw y_pre')]
    E['DG3'] = (all(b < a for a, b in g), 'GLM AUC lower on D6 (raw, both horizons)', '; '.join('%.4f -> %.4f' % ab for ab in g))

rv1 = load('recency_check')
for VAR in ('d6keep', 'd6'):
    rd6, rst = status('recency_check_' + VAR)
    print('\nDELAY BANDS, odds ratio vs never injured at the site, count held fixed   [%s: %s]' % (VAR, rst))
    if rd6 is None:
        continue
    for t in rd6['fits']:
        a, b = rv1['fits'][t]['coefficients'], rd6['fits'][t]['coefficients']
        print('  %-15s %s' % (t, '  '.join('%s %.2f->%.2f' % (k.replace('delay ', ''), a[k]['odds_ratio'], b[k]['odds_ratio'])
                                           for k in a)))

print('\nBPNet-Linear and CB-long, pre-game 35 inputs')
pairs = {}
for lab, v1n, d6n in (('raw', 'no_same_game_repB', 'no_same_game_d6'), ('episode', 'no_same_game_ep', 'no_same_game_ep_d6')):
    A = (load(v1n) or {}).get('runs', {})
    B, bst = status(d6n)
    B = (B or {}).get('runs', {})
    print('  %s label   [D6: %s]' % (lab, bst))
    for m in ('BPNet-Linear', 'CB-long'):
        k = m + ' | pre-game 35'
        if k in A and k in B and all(s in B[k] for s in SP):
            for hz in ('y_next', 'y_season'):
                a = sum(A[k][s]['mean_auc'][hz] for s in SP) / 4
                b = sum(B[k][s]['mean_auc'][hz] for s in SP) / 4
                pairs[(lab, m, hz)] = (a, b)
                print('    %-13s %-8s v1 %.4f   D6 %.4f   (%+.4f)' % (m, hz, a, b, b - a))
signs = []
for lab in ('raw', 'episode'):
    for hz in ('y_next', 'y_season'):
        if (lab, 'CB-long', hz) in pairs and (lab, 'BPNet-Linear', hz) in pairs:
            d1 = pairs[(lab, 'CB-long', hz)][0] - pairs[(lab, 'BPNet-Linear', hz)][0]
            d2 = pairs[(lab, 'CB-long', hz)][1] - pairs[(lab, 'BPNet-Linear', hz)][1]
            signs.append((lab, hz, d1, d2))
if len(signs) == 4:
    E['DG4'] = (all((a > 0) == (b > 0) for _, _, a, b in signs), 'CB-long minus BPNet-Linear keeps its sign',
                '; '.join('%s %s %+.4f -> %+.4f' % s for s in signs))

print('\nEXPECTED AGAINST MEASURED')
for k, (ok, exp, meas) in E.items():
    print('  %-4s %-13s expected %s\n       %13s measured %s' % (k, 'AS EXPECTED' if ok else 'NOT EXPECTED', exp, '', meas))
json.dump({'glm': R, 'expectations': {k: {'as_expected': bool(v[0]), 'expected': v[1], 'measured': v[2]} for k, v in E.items()}},
          open(os.path.join(OUT, 'd6_compare.json'), 'w'), indent=1, default=float)
