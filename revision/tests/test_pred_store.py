"""Does pred_store.py do the two things it promises?  Runs anywhere numpy is installed.

EXPECTED, written before running
  P1 a file read back equals what was put, bit for bit, for float32 and float64 predictions and
     for a prediction matrix holding NaN; the dtype is kept.
  P2 a model fitted once and replicated across three seed slots is stored once and comes back as
     three slots; three different fits are stored three times.
  P3 put() never raises: wrong number of rows, an empty list, a directory that cannot be created,
     a pair that is not a pair.  Each is counted and no partial file is left behind.
  P4 get() returns None for a wrong fingerprint, wrong rows, another harness sha, no fingerprint,
     a truncated file, and a missing file; and the stored predictions when all three match.
  P5 the fingerprint is stable under recomputation and under copying the arrays, and changes when
     any one of these changes: each of the six arrays (one element), each row set, the model, the
     seeds, the harness sha, a training setting, the dataset class, `extra`.
  P6 two arm names that differ only in punctuation get different files.
  P7 keep_harness_scores (the only path no_same_game.py and feature_tiers.py store through): the
     wrapped scorer returns exactly what the original returns; nothing is written while no arm is
     named; a fit replicated across three seed slots is stored once; the file is named after the
     right season for the full schedule AND for a schedule cut to its last season; a row set that
     is no season gets a fallback name; a failure inside the wrapper is counted and does not reach
     the caller; and the original scorer is called exactly once per call.
  P8 a smoke-test store writes under predictions_quick/ and a real one under predictions/.
  P9 fit_id() returns None and does not raise when the harness namespace lacks an array.
  P10 a put that fails over an existing good file leaves the good file readable and unchanged; and
      put() does not raise even when printing its own message raises.
  P11 the fingerprint changes with the device and with a library version.
  P12 code_id: unchanged by comments, blank lines, a docstring edit and by a second interpreter
      (different hash seed); changed by a different constant, a different operation, a different
      name, and by a different value passed beside the function.
  P13 code_id reaches what the function reaches.  A script with a fitting function that calls a
      helper, which calls a second helper, and reads a list, a dict with array values and an
      array from module level: the id changes when the first helper changes, when the second
      helper changes, when the list changes, and when the dict's keys change order; it does NOT
      change when the array's contents change, when an unrelated function or constant changes, or
      in another interpreter; and code_covers() names both helpers and the list and the dict as
      hashed and the array and the numpy module as read but not hashed.

Run:  python test_pred_store.py
"""
import os
import shutil
import sys
import tempfile

import numpy as np

import subprocess

import pred_store
from pred_store import PredStore, code_covers, code_id, fingerprint, keep_harness_scores, load, _same

rng = np.random.default_rng(0)
tmp = tempfile.mkdtemp(prefix='pred_store_test_')
ok_all = True


def verdict(key, text, ok, got):
    global ok_all
    ok_all &= bool(ok)
    print('  %-3s %-13s expected %s\n      %13s measured %s' % (key, 'AS EXPECTED' if ok else 'NOT EXPECTED', text, '', got))


n, N = 500, 18
rows = np.sort(rng.choice(100000, n, replace=False)).astype(np.int64)
f32 = [(rng.random((n, N), dtype=np.float32), rng.random((n, N), dtype=np.float32)) for _ in range(3)]
f64 = [(rng.random((n, N)), rng.random((n, N))) for _ in range(3)]
nan = [(np.where(rng.random((n, N)) < 0.3, np.nan, rng.random((n, N))), rng.random((n, N)))]

print('EXPECTED AGAINST MEASURED')
S = PredStore(tmp, 'unit', harness_sha='H')
res = []
for name, per_seed in (('float32', f32), ('float64', f64), ('with NaN', nan)):
    assert S.put(name, '2023-24', rows, per_seed, seeds=[42, 1, 2][:len(per_seed)], fit='F')
    meta, r, back = load(S.file(name, '2023-24'))
    res.append(_same(r, rows) and len(back) == len(per_seed)
               and all(_same(a[0], b[0]) and _same(a[1], b[1]) for a, b in zip(back, per_seed)))
verdict('P1', 'bitwise round trip for float32, float64 and NaN-holding predictions', all(res), str(res))

one = f32[0]
S.put('replicated', '2023-24', rows, [one, one, (one[0].copy(), one[1].copy())])
m_rep, _, back_rep = load(S.file('replicated', '2023-24'))
m_dif, _, back_dif = load(S.file('float32', '2023-24'))
verdict('P2', 'replicated fit stored once and returned as three slots; three fits stored three times',
        m_rep['n_stored'] == 1 and len(back_rep) == 3 and m_rep['slot'] == [0, 0, 0] and m_dif['n_stored'] == 3
        and m_dif['slot'] == [0, 1, 2] and all(_same(b[0], one[0]) for b in back_rep),
        'replicated: stored %d, slots %s; distinct: stored %d, slots %s' % (m_rep['n_stored'], m_rep['slot'], m_dif['n_stored'], m_dif['slot']))

before = len(S.not_kept)
blocked = os.path.join(tmp, 'a_file')
open(blocked, 'w').close()
B = PredStore(blocked, 'unit')          # its directory would have to be created under a regular file
outcomes = [S.put('short', '2023-24', rows, [(f32[0][0][:10], f32[0][1])]),
            S.put('empty', '2023-24', rows, []),
            S.put('not a pair', '2023-24', rows, [f32[0][0]]),
            S.put('none', '2023-24', rows, None),
            B.put('blocked', '2023-24', rows, f32)]
leftovers = [f for f in os.listdir(S.dir) if f.endswith('.tmp')]
verdict('P3', 'five bad puts: none raises, all return False, all counted, no partial file',
        outcomes == [False] * 5 and len(S.not_kept) - before == 4 and len(B.not_kept) == 1 and not leftovers
        and not any(S.has(a, '2023-24') for a in ('short', 'empty', 'not a pair', 'none')),
        'returned %s; counted %d + %d; leftover temporary files %d' % (outcomes, len(S.not_kept) - before, len(B.not_kept), len(leftovers)))

good = S.get('float32', '2023-24', rows, 'F')
other = rows.copy()
other[0] += 1
truncated = S.file('truncated', '2023-24')
S.put('truncated', '2023-24', rows, f32, fit='F')
with open(truncated, 'r+b') as f:
    f.truncate(os.path.getsize(truncated) // 2)
misses = [S.get('float32', '2023-24', rows, 'G'), S.get('float32', '2023-24', other, 'F'),
          PredStore(tmp, 'unit', harness_sha='other').get('float32', '2023-24', rows, 'F'),
          S.get('float32', '2023-24', rows, None), S.get('truncated', '2023-24', rows, 'F'),
          S.get('never written', '2023-24', rows, 'F'), S.get('float32', '2022-23', rows, 'F')]
verdict('P4', 'seven mismatches return None; the matching call returns the stored predictions',
        all(m is None for m in misses) and good is not None and all(_same(a[0], b[0]) and _same(a[1], b[1]) for a, b in zip(good, f32))
        and len(S.reused) == 1,
        'misses that returned None: %d of 7; hit identical: %s; reuse counted %d'
        % (sum(m is None for m in misses), good is not None and all(_same(a[0], b[0]) for a, b in zip(good, f32)), len(S.reused)))


class AnatDS:
    pass


class Masked(AnatDS):
    pass


def harness():
    g = np.random.default_rng(1)
    return {'tab_X': g.random((300, 7), dtype=np.float32), 'inj_count_log': g.random((300, N), dtype=np.float32),
            'days_log': g.random((300, N), dtype=np.float32), 'sample_weights': np.ones(300, dtype=np.float32),
            'y_next': (g.random((300, N)) < 0.05).astype(np.int64), 'y_season': (g.random((300, N)) < 0.02).astype(np.int64),
            'TAB_DIM': 7, 'N_LABELS': N, 'TRAIN_CFG': {'default': {'epochs': 30, 'lr': 1e-3}}, 'CB_PARAMS': {'depth': 5},
            'XGB_PARAMS': {'max_depth': 4}, 'AnatDS': AnatDS}


inner, hold, vl = np.arange(0, 200), np.arange(200, 250), np.arange(250, 300)
base = fingerprint(harness(), 'linear', [42, 1, 2], inner, hold, vl, 'H')
G2 = harness()
G2 = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in G2.items()}
stable = base == fingerprint(harness(), 'linear', [42, 1, 2], inner, hold, vl, 'H') == fingerprint(G2, 'linear', [42, 1, 2], inner.copy(), hold, vl, 'H')
changed = {}
for name in ('tab_X', 'inj_count_log', 'days_log', 'sample_weights', 'y_next', 'y_season'):
    g = harness()
    g[name] = g[name].copy()
    g[name].flat[g[name].size // 2] += 1
    changed[name] = fingerprint(g, 'linear', [42, 1, 2], inner, hold, vl, 'H')
g = harness()
g['tab_X'] = np.ascontiguousarray(g['tab_X'][:, :5])
changed['fewer columns'] = fingerprint(g, 'linear', [42, 1, 2], inner, hold, vl, 'H')
changed['inner rows'] = fingerprint(harness(), 'linear', [42, 1, 2], inner[:-1], hold, vl, 'H')
changed['hold rows'] = fingerprint(harness(), 'linear', [42, 1, 2], inner, hold[1:], vl, 'H')
changed['validation rows'] = fingerprint(harness(), 'linear', [42, 1, 2], inner, hold, vl[::-1], 'H')
changed['rows moved from inner to hold'] = fingerprint(harness(), 'linear', [42, 1, 2], inner[:-1], np.r_[inner[-1:], hold], vl, 'H')
changed['model'] = fingerprint(harness(), 'mlp', [42, 1, 2], inner, hold, vl, 'H')
changed['seeds'] = fingerprint(harness(), 'linear', [42], inner, hold, vl, 'H')
changed['seed order'] = fingerprint(harness(), 'linear', [1, 42, 2], inner, hold, vl, 'H')
changed['harness'] = fingerprint(harness(), 'linear', [42, 1, 2], inner, hold, vl, 'H2')
changed['extra'] = fingerprint(harness(), 'linear', [42, 1, 2], inner, hold, vl, 'H', extra='x')
g = harness()
g['TRAIN_CFG'] = {'default': {'epochs': 31, 'lr': 1e-3}}
changed['training setting'] = fingerprint(g, 'linear', [42, 1, 2], inner, hold, vl, 'H')
g = harness()
g['XGB_PARAMS'] = {'max_depth': 5}
changed['tree setting'] = fingerprint(g, 'linear', [42, 1, 2], inner, hold, vl, 'H')
g = harness()
g['AnatDS'] = Masked
changed['dataset class'] = fingerprint(g, 'linear', [42, 1, 2], inner, hold, vl, 'H')
same_as_base = [k for k, v in changed.items() if v == base]
verdict('P5', 'fingerprint stable under recomputation and copying; each of %d single changes alters it' % len(changed),
        stable and not same_as_base and len(set(changed.values())) == len(changed),
        'stable %s; changes that left it unchanged: %s; distinct values %d of %d'
        % (stable, same_as_base or 'none', len(set(changed.values())), len(changed)))

names = ['BPNet-Linear | pre-game 35', 'BPNet-Linear / pre-game 35', 'BPNet-Linear_pre-game_35', 'BPNet-Linear | pre-game 35 ']
files = {S.file(a, '2023-24') for a in names} | {S.file(names[0], '2022-23')}
verdict('P6', 'names differing only in punctuation, and the same name in another season, get different files',
        len(files) == len(names) + 1, '%d distinct files for %d names' % (len(files), len(names) + 1))

# ---------------------------------------------------------------- P7: the scorer wrapper
SEASON = np.repeat(np.array(['2021-22', '2022-23', '2023-24']), [40, 50, 60])


def fake_harness(schedule):
    calls = []

    def score_seeds(vl, vps):
        calls.append(len(vl))
        return {'mean_auc': float(np.mean([v[0].mean() for v in vps])), 'n': len(vps)}

    def split_idx(sp):
        v = np.where(SEASON == sp['name'])[0]
        return v[:0], v[:0], v

    return {'score_seeds': score_seeds, 'split_idx': split_idx, 'VAL_SCHEDULE': [{'name': x} for x in schedule]}, calls


def preds(k, dtype=np.float32, seed=0):
    g = np.random.default_rng(100 + k + 1000 * seed)
    return g.random((k, N)).astype(dtype), g.random((k, N)).astype(dtype)


W = PredStore(tmp, 'wrapper', harness_sha='H')
Gf, calls = fake_harness(['2021-22', '2022-23', '2023-24'])
plain = Gf['score_seeds']
current = {'arm': None}
returned_original = keep_harness_scores(Gf, W, current)
v23, v24 = np.where(SEASON == '2022-23')[0], np.where(SEASON == '2023-24')[0]
three = [preds(len(v24), seed=k) for k in (1, 2, 3)]
checks = {}
out_none = Gf['score_seeds'](v24, three)
checks['same scores'] = out_none == plain(v24, three) and returned_original is plain
checks['nothing written while no arm is named'] = not os.path.isdir(W.dir) or not os.listdir(W.dir)
current['arm'] = 'CB-long | all 145'
Gf['score_seeds'](v24, three)
Gf['score_seeds'](v23, [preds(len(v23))] * 1)
one = preds(len(v24), np.float64)
current['arm'] = 'LogisticRegression | all 145'
Gf['score_seeds'](v24, [one, one, one])
m_lr, r_lr, back_lr = load(W.file('LogisticRegression | all 145', '2023-24'))
checks['replicated fit stored once, dtype kept'] = (m_lr['n_stored'] == 1 and m_lr['slot'] == [0, 0, 0] and len(back_lr) == 3
                                                    and back_lr[0][0].dtype == np.float64 and _same(r_lr, v24))
checks['season names, full schedule'] = W.has('CB-long | all 145', '2023-24') and W.has('CB-long | all 145', '2022-23')
m3, _, back3 = load(W.file('CB-long | all 145', '2023-24'))
checks['three distinct fits kept in order'] = m3['slot'] == [0, 1, 2] and all(_same(a[0], b[0]) and _same(a[1], b[1]) for a, b in zip(back3, three))
current['arm'] = 'subset'
Gf['score_seeds'](v24[:7], [preds(7)])
checks['fallback name for a row set that is no season'] = W.has('subset', 'rows %d to %d (7)' % (v24[0], v24[6]))
Gq, _ = fake_harness(['2023-24'])                      # a schedule cut to its last season, as under --quick
Wq = PredStore(tmp, 'wrapper_cut', harness_sha='H')
keep_harness_scores(Gq, Wq, {'arm': 'BPNet-Linear | T2'})
Gq['score_seeds'](v24, [preds(len(v24))])
checks['season name, cut schedule'] = Wq.has('BPNet-Linear | T2', '2023-24')
before_calls, before_bad = len(calls), len(W.not_kept)
current['arm'] = 'empty rows'
out_bad = Gf['score_seeds'](v24[:0], [(np.zeros((0, N)), np.zeros((0, N)))])
checks['wrapper failure counted, caller unharmed'] = out_bad['n'] == 1 and len(W.not_kept) == before_bad + 1
# six calls through the wrapper and one made directly above, to compare the returned scores
checks['original scorer called once per call'] = len(calls) == 7 and len(calls) - before_calls == 1
verdict('P7', 'the scorer wrapper: %d properties' % len(checks), all(checks.values()),
        'failed: %s' % ([k for k, ok in checks.items() if not ok] or 'none'))

# ---------------------------------------------------------------- P8 to P11
Q, F = PredStore(tmp, 'routing', quick=True), PredStore(tmp, 'routing', quick=False)
Q.put('a', '2023-24', rows, f32)
F.put('a', '2023-24', rows, f32)
verdict('P8', 'smoke-test files under predictions_quick/, real ones under predictions/',
        os.sep + 'predictions_quick' + os.sep in Q.file('a', 'x') and os.sep + 'predictions' + os.sep in F.file('a', 'x')
        and Q.has('a', '2023-24') and F.has('a', '2023-24') and Q.dir != F.dir,
        '%s | %s' % (os.path.relpath(Q.dir, tmp), os.path.relpath(F.dir, tmp)))

broken = harness()
del broken['days_log']
fid = S.fit_id(broken, 'linear', [42], inner, hold, vl)
verdict('P9', 'fit_id() on a namespace lacking an array returns None without raising', fid is None
        and isinstance(S.fit_id(harness(), 'linear', [42], inner, hold, vl), str), repr(fid))

S.put('overwrite', '2023-24', rows, f32, fit='GOOD')
size_before = os.path.getsize(S.file('overwrite', '2023-24'))
ok_bad = S.put('overwrite', '2023-24', rows, [(f32[0][0][:3], f32[0][1])], fit='BAD')
still = S.get('overwrite', '2023-24', rows, 'GOOD')
real_print = pred_store.print if hasattr(pred_store, 'print') else None


def broken_print(*a, **k):
    raise OSError(28, 'No space left on device')


pred_store.print = broken_print
try:
    raised = False
    try:
        r_noprint = S.put('print fails', '2023-24', rows, [])
    except Exception:
        raised, r_noprint = True, None
finally:
    del pred_store.print
verdict('P10', 'a failed put leaves the good file as it was; put() does not raise when its own message cannot be printed',
        ok_bad is False and still is not None and _same(still[0][0], f32[0][0]) and os.path.getsize(S.file('overwrite', '2023-24')) == size_before
        and not raised and r_noprint is False and not [f for f in os.listdir(S.dir) if f.endswith('.tmp')],
        'bad put returned %s; good file intact %s; raised with a broken print: %s' % (ok_bad, still is not None, raised))

g = harness()
g['DEVICE'] = 'cuda'
h2 = harness()
h2['DEVICE'] = 'cpu'
f_cuda, f_cpu = fingerprint(g, 'linear', [42], inner, hold, vl, 'H'), fingerprint(h2, 'linear', [42], inner, hold, vl, 'H')
real_version = np.__version__
np.__version__ = real_version + '.other'
try:
    f_ver = fingerprint(g, 'linear', [42], inner, hold, vl, 'H')
finally:
    np.__version__ = real_version
verdict('P11', 'fingerprint changes with the device and with a library version',
        f_cuda != f_cpu and f_ver != f_cuda and f_cuda == fingerprint(g, 'linear', [42], inner, hold, vl, 'H'),
        'device changes it: %s; version changes it: %s' % (f_cuda != f_cpu, f_ver != f_cuda))

# ---------------------------------------------------------------- P12: code_id
BASE = """
def fit(X, y, seed):
    \"\"\"the fit\"\"\"
    w = [1.0 * v for v in y]
    if seed in {'a', 'b', 'c', 'd'}:
        w = w[::-1]
    return sum(w) + len(X) * 2
"""
VARIANTS = {
    'comments and blank lines': BASE.replace("    w = [1.0", "    # a comment\n\n    w = [1.0"),
    'docstring': BASE.replace('the fit', 'the fit, reworded'),
    'constant': BASE.replace('* 2', '* 3'),
    'operation': BASE.replace('sum(w) +', 'sum(w) -'),
    'name': BASE.replace('len(X)', 'len(y)'),
    'set member': BASE.replace("'d'}", "'e'}"),
}


def cid(src, *extra):
    ns = {}
    exec(compile(src, 'variant', 'exec'), ns)
    return code_id(ns['fit'], *extra)


base_id = cid(BASE)
same = [k for k in ('comments and blank lines', 'docstring') if cid(VARIANTS[k]) == base_id]
differ = [k for k in ('constant', 'operation', 'name', 'set member') if cid(VARIANTS[k]) != base_id]
other = []
for seed in ('1', '2', '3'):
    r = subprocess.run([sys.executable, '-c', 'import sys; sys.path.insert(0, %r); from pred_store import code_id; ns = {}; '
                        'exec(compile(%r, "variant", "exec"), ns); print(code_id(ns["fit"]))' % (os.path.dirname(os.path.abspath(pred_store.__file__)), BASE)],
                       capture_output=True, text=True, env=dict(os.environ, PYTHONHASHSEED=seed))
    other.append(r.stdout.strip())
verdict('P12', 'code_id: 2 edits that change nothing leave it, 4 that change behaviour alter it, 3 other interpreters agree, a value passed beside the function counts',
        len(same) == 2 and len(differ) == 4 and all(o == base_id for o in other) and cid(BASE, [('a', 1)]) != cid(BASE, [('a', 2)])
        and cid(BASE, [('a', 1)]) == cid(BASE, [('a', 1)]),
        'unchanged by %s; changed by %s; other interpreters agreeing: %d of 3' % (same, differ, sum(o == base_id for o in other)))

# ---------------------------------------------------------------- P13: what code_id reaches
SCRIPT = """
import numpy as np
LABS = ['y_next', 'y_season']
LABELS = {'y_next': np.zeros(3), 'y_season': np.ones(3)}
WEIGHTS = np.array([0.5, 0.65, 0.8])
UNRELATED = [1, 2, 3]
def scale(w):
    return w * 2.0
def cell_weights(rows):
    return scale(WEIGHTS[rows])
def unrelated(x):
    return x + 1
def fit_now(rows, seed):
    sw = cell_weights(rows)
    return [(lab, float(np.sum(sw)) + seed) for lab in LABS], list(LABELS)
"""
EDITS = {
    'first helper': ("return scale(WEIGHTS[rows])", "return scale(WEIGHTS[rows]) + 1.0", True),
    'second helper': ("return w * 2.0", "return w * 3.0", True),
    'list read by the function': ("LABS = ['y_next', 'y_season']", "LABS = ['y_season', 'y_next']", True),
    'key order of the dict': ("LABELS = {'y_next': np.zeros(3), 'y_season': np.ones(3)}",
                              "LABELS = {'y_season': np.ones(3), 'y_next': np.zeros(3)}", True),
    'contents of the array': ("WEIGHTS = np.array([0.5, 0.65, 0.8])", "WEIGHTS = np.array([9.0, 9.0, 9.0])", False),
    'unrelated function': ("return x + 1", "return x + 2", False),
    'unrelated constant': ("UNRELATED = [1, 2, 3]", "UNRELATED = [4]", False),
}


def script_id(src):
    ns = {}
    exec(compile(src, 'script', 'exec'), ns)
    return code_id(ns['fit_now']), code_covers(ns['fit_now'])


id0, cov0 = script_id(SCRIPT)
wrong = []
for name, (old, new, should_change) in EDITS.items():
    assert SCRIPT.count(old) == 1, name
    if (script_id(SCRIPT.replace(old, new))[0] != id0) != should_change:
        wrong.append(name)
elsewhere = []
for seed in ('1', '2', '3'):
    r = subprocess.run([sys.executable, '-c', 'import sys; sys.path.insert(0, %r); from pred_store import code_id; ns = {}; '
                        'exec(compile(%r, "script", "exec"), ns); print(code_id(ns["fit_now"]))'
                        % (os.path.dirname(os.path.abspath(pred_store.__file__)), SCRIPT)],
                       capture_output=True, text=True, env=dict(os.environ, PYTHONHASHSEED=seed))
    elsewhere.append(r.stdout.strip())
hashed_ok = all(x in cov0['hashed'] for x in ('function fit_now', 'function cell_weights', 'function scale', 'value LABS', 'value LABELS'))
unhashed_ok = (any(x.startswith('WEIGHTS (') for x in cov0['read_but_not_hashed']) and any(x.startswith('np (') for x in cov0['read_but_not_hashed'])
               and 'function unrelated' not in cov0['hashed'] and 'value UNRELATED' not in cov0['hashed'])
verdict('P13', 'code_id reaches helpers and module constants: 4 edits change it, 3 do not, 3 other interpreters agree, and code_covers says what was hashed',
        not wrong and all(e == id0 for e in elsewhere) and hashed_ok and unhashed_ok,
        'edits that behaved the wrong way: %s; other interpreters agreeing: %d of 3; hashed %s; read but not hashed %s'
        % (wrong or 'none', sum(e == id0 for e in elsewhere), cov0['hashed'], cov0['read_but_not_hashed']))

S.report()
shutil.rmtree(tmp, ignore_errors=True)
print('\nALL AS EXPECTED' if ok_all else '\nSOMETHING WAS NOT AS EXPECTED')
sys.exit(0 if ok_all else 1)
