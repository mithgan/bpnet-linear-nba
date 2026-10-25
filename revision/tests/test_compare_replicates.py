"""Does compare_replicates.py see what it must see, and nothing else?  Runs anywhere with numpy.

EXPECTED, written before running
  R1 two identical replicates (same numbers, same predictions, different bookkeeping under meta
     and a different 'written' time in every prediction file): IDENTICAL, exit 0.
  R2 one number in the result file differs in its last bit: reported with its path, exit 1.
  R3 one cell of one prediction array differs in its last bit: reported with arm, season, seed
     slot and label, 1 of N cells, exit 1.
  R4 a whole array differs (a different model): reported, all cells, exit 1.
  R5 a prediction file missing from A (an arm fitted before predictions were kept): not a
     difference in itself; the verdict says how many files have no twin; exit 0 when the numbers
     agree.
  R6 a number present in only one result file: reported, exit 1.
  R7 NaN against NaN is equal; NaN against a number is a difference; a truncated prediction file
     is reported as unreadable, exit 1.
  R8 a missing result file: exit 2.

Run:  python test_compare_replicates.py
"""
import copy
import io
import json
import os
import shutil
import sys
import tempfile
from contextlib import redirect_stdout

import numpy as np

import compare_replicates as cr
from pred_store import PredStore

tmp = tempfile.mkdtemp(prefix='replicates_test_')
rng = np.random.default_rng(3)
n, N = 400, 18
rows = np.arange(1000, 1000 + n)
ARMS = ['CB-long | all 145', 'BPNet-Linear | pre-game 35']
SEASONS = ['2022-23', '2023-24']
PRED = {(a, s): [(rng.random((n, N)), rng.random((n, N))) for _ in range(3)] for a in ARMS for s in SEASONS}
RES = {'meta': {'when': 'A'}, 'runs': {a: {s: {'per_seed': [{'y_next': float(p[0].mean()), 'y_season': float(p[1].mean())} for p in PRED[(a, s)]],
                                              'mean_auc': {'y_next': 0.75, 'y_season': float('nan')}} for s in SEASONS} for a in ARMS},
       'predictions': {'files_written': 4}, 'expectations': {'B1': {'measured': 'text that may differ'}}}
ok_all = True


def make(name, res, pred, drop=()):
    d = os.path.join(tmp, name)
    os.makedirs(d)
    json.dump(res, open(os.path.join(d, 'r.json'), 'w'))
    st = PredStore(d, 'script')
    with redirect_stdout(io.StringIO()):
        for (a, s), per_seed in pred.items():
            if (a, s) not in drop:
                st.put(a, s, rows, per_seed, seeds=[42, 1, 2], fit='F')
    return os.path.join(d, 'r.json'), st.dir


def run(a, b):
    buf = io.StringIO()
    with redirect_stdout(buf):
        rc = cr.main(['x', 'script', a[0], a[1], b[0], b[1]])
    return rc, buf.getvalue()


def verdict(key, text, ok, got):
    global ok_all
    ok_all &= bool(ok)
    print('  %-3s %-13s expected %s\n      %13s measured %s' % (key, 'AS EXPECTED' if ok else 'NOT EXPECTED', text, '', got))


print('EXPECTED AGAINST MEASURED')
A = make('A', RES, PRED)
resB = copy.deepcopy(RES)
resB['meta']['when'] = 'B'
resB['predictions']['files_written'] = 0
resB['expectations']['B1']['measured'] = 'other text'
rc, out = run(A, make('B1', resB, PRED))
verdict('R1', 'identical replicates with different bookkeeping: IDENTICAL, exit 0', rc == 0 and 'VERDICT  IDENTICAL: every number' in out,
        'exit %d; %s' % (rc, out.strip().splitlines()[-1]))

r2 = copy.deepcopy(resB)
v = r2['runs'][ARMS[0]]['2022-23']['per_seed'][1]['y_next']
r2['runs'][ARMS[0]]['2022-23']['per_seed'][1]['y_next'] = float(np.nextafter(v, 1.0))
rc, out = run(A, make('B2', r2, PRED))
verdict('R2', 'one number differing in its last bit is reported with its path, exit 1',
        rc == 1 and 'runs / CB-long | all 145 / 2022-23 / per_seed / [1] / y_next' in out and '1 differ' in out, 'exit %d' % rc)

p3 = {k: [(a.copy(), b.copy()) for a, b in v] for k, v in PRED.items()}
p3[(ARMS[1], '2023-24')][2][1][17, 5] = np.nextafter(p3[(ARMS[1], '2023-24')][2][1][17, 5], 1.0)
rc, out = run(A, make('B3', resB, p3))
verdict('R3', 'one cell differing in its last bit: arm, season, seed slot 2, y_season, 1 of %d cells, exit 1' % (n * N),
        rc == 1 and 'BPNet-Linear | pre-game 35 | 2023-24 : seed slot 2 y_season  1 of %d cells' % (n * N) in out, 'exit %d' % rc)

p4 = {k: [(a.copy(), b.copy()) for a, b in v] for k, v in PRED.items()}
p4[(ARMS[0], '2022-23')][1] = (rng.random((n, N)), p4[(ARMS[0], '2022-23')][1][1])
rc, out = run(A, make('B4', resB, p4))
verdict('R4', 'a whole array differing: all %d cells, exit 1' % (n * N),
        rc == 1 and 'CB-long | all 145 | 2022-23 : seed slot 1 y_next  %d of %d cells' % (n * N, n * N) in out, 'exit %d' % rc)

A5 = make('A5', RES, PRED, drop={(ARMS[0], '2022-23'), (ARMS[0], '2023-24')})
rc, out = run(A5, make('B5', resB, PRED))
verdict('R5', 'prediction files missing from A are counted as having no twin, not as differences; exit 0',
        rc == 0 and '2 prediction files have no twin' in out and 'ONLY IN B (2)' in out, 'exit %d; %s' % (rc, out.strip().splitlines()[-1][:90]))

r6 = copy.deepcopy(resB)
r6['runs']['XGBoost | all 145'] = {'2023-24': {'mean_auc': {'y_next': 0.7}}}
rc, out = run(A, make('B6', r6, PRED))
verdict('R6', 'a number present in only one result file is reported, exit 1', rc == 1 and 'ONLY IN B  runs / XGBoost | all 145' in out, 'exit %d' % rc)

r7 = copy.deepcopy(resB)
r7['runs'][ARMS[1]]['2022-23']['mean_auc']['y_season'] = 0.5          # NaN in A, a number in B
B7 = make('B7', r7, PRED)
victim = [f for f in os.listdir(B7[1]) if f.startswith('CB-long_all_145_2023-24')][0]
with open(os.path.join(B7[1], victim), 'r+b') as f:
    f.truncate(os.path.getsize(os.path.join(B7[1], victim)) // 2)
rc, out = run(A, B7)
nan_equal = 'mean_auc / y_season' not in run(A, make('B7b', resB, PRED))[1]
verdict('R7', 'NaN equals NaN; NaN against a number differs; a truncated prediction file is unreadable; exit 1',
        rc == 1 and nan_equal and 'BPNet-Linear | pre-game 35 / 2022-23 / mean_auc / y_season' in out and 'UNREADABLE' in out,
        'exit %d; NaN equal to NaN: %s; unreadable reported: %s' % (rc, nan_equal, 'UNREADABLE' in out))

rc, out = run((os.path.join(tmp, 'nowhere.json'), A[1]), A)
verdict('R8', 'a missing result file: exit 2', rc == 2 and 'CANNOT COMPARE' in out, 'exit %d' % rc)
shutil.rmtree(tmp, ignore_errors=True)
print('\nALL AS EXPECTED' if ok_all else '\nSOMETHING WAS NOT AS EXPECTED')
sys.exit(0 if ok_all else 1)
