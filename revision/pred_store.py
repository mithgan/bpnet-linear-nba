"""Keep every arm's validation predictions, so a paired comparison asked for later needs no new fit.

WHY.  On 13 October four comparisons were asked for after the scripts had been written.  Each
could be answered only because glm_refit.py happened to keep its predictions; the fifth (BPNet-MLP
against BPNet-Linear on the pre-game columns) cost new fits, because no_same_game.py kept scores
only.  The next such request will come from a referee.

WHAT IS KEPT.  One file per (script, arm, validation season):
    ~/nba_data/revision/predictions/<script>/<arm>_<season>__<8 hex of the exact names>.npz
        rows            panel row index of every validation row, in order
        y_next__<k>     predicted probabilities for the 7-day label, one row per validation row
        y_season__<k>   the same for the pre-injury label
        meta            JSON: script, arm, season, seeds, slot (which stored pair each seed slot
                        uses; a model fitted once and replicated across seed slots is stored once),
                        fit (see rule 2), harness sha256, when
    Arrays keep the dtype they were produced in, so a score recomputed from a file equals the
    score its script printed.  Smoke tests write to predictions_quick/.

TWO RULES
  1. Keeping predictions is an extra output and must never cost a run.  put() catches everything,
     says so in one line and counts it; each script prints the count and stores it in its result
     file.  Every file is read back before it replaces an older one and compared, byte for byte,
     with what was meant to be written.
  2. A stored prediction stands in for a fit only when its fingerprint matches.  fingerprint()
     hashes every array the harness trainers read (the game-log matrix, both history inputs, the
     season weights, both labels), the three row sets, the model, the seeds, the training
     configuration, the device and library versions, and the harness file.  Training is
     deterministic, so equal fingerprints mean equal predictions.  Anything a script varies that
     is not in that list has to be passed in `extra`, or the script must not call get().  That
     includes the script's OWN code wherever the script, not the harness, assembles the fit (which
     rows stop CatBoost early, how cell weights are built, which mode a model name means):
     pass extra=code_id(<the function that fits>), or an edit to that function would be answered
     with files written by the old one.

Read a file back:   meta, rows, per_seed = pred_store.load(path)     per_seed[k] = (y_next, y_season)
List a directory:   python pred_store.py <directory>
"""
import hashlib
import json
import os
import re
import sys
import time

import numpy as np

ARRAYS = ('tab_X', 'inj_count_log', 'days_log', 'sample_weights', 'y_next', 'y_season')
CONFIG = ('TAB_DIM', 'N_LABELS', 'TRAIN_CFG', 'CB_PARAMS', 'CB_EARLY_STOP', 'XGB_PARAMS', 'XGB_EARLY_STOP',
          'LR_MAX_ITER', 'MIN_TRAIN_POS', 'MIN_VAL_SUPPORT')


def _say(text):
    """Print, and never raise: the log may be on the disk that has just filled."""
    try:
        print(text, flush=True)
    except Exception:
        pass


_PLAIN = (str, bytes, int, float, bool, type(None))


def _plain(v, depth=0):
    """A stable description of a small piece of plain data (text, numbers, and short lists,
    tuples, sets and dicts of them), or None if v is anything else.  A dict whose values are not
    plain is still described by the order of its keys, which code may rely on."""
    if isinstance(v, _PLAIN):
        return repr(v)
    if depth >= 3 or not isinstance(v, (list, tuple, set, frozenset, dict)) or len(v) > 64:
        return None
    if isinstance(v, dict):
        keys = [_plain(k, depth + 1) for k in v]
        if any(k is None for k in keys):
            return None
        vals = [_plain(x, depth + 1) for x in v.values()]
        return ('dict', tuple(keys), tuple('?' if x is None else x for x in vals))
    items = [_plain(x, depth + 1) for x in v]
    if any(i is None for i in items):
        return None
    if isinstance(v, (set, frozenset)):
        items = sorted(items, key=repr)
    return (type(v).__name__, tuple(items))


def _code(c, doc):
    def const(k):
        if hasattr(k, 'co_code'):
            return _code(k, None)
        if isinstance(k, frozenset):
            return ('frozenset', tuple(sorted(repr(x) for x in k)))
        return repr(k)

    consts = c.co_consts
    if doc is not None and consts and consts[0] == doc:
        consts = consts[1:]
    return (c.co_code, c.co_names, c.co_varnames, c.co_freevars, c.co_argcount, tuple(const(k) for k in consts))


def _names(c):
    out = set(c.co_names)
    for k in c.co_consts:
        if hasattr(k, 'co_code'):
            out |= _names(k)
    return out


def _closure(things):
    parts, covered, not_covered, done = [], [], [], set()

    def visit(fn):
        if fn.__code__ in done:
            return
        done.add(fn.__code__)
        parts.append(('function', fn.__name__, _code(fn.__code__, fn.__doc__)))
        covered.append('function %s' % fn.__name__)
        g = fn.__globals__
        for name in sorted(_names(fn.__code__)):
            if name not in g:
                continue                      # an attribute, a builtin, or a name not bound yet
            v = g[name]
            if isinstance(v, type(visit)):
                if v.__globals__ is g:
                    visit(v)                  # defined in the same script: part of what the fit does
                else:
                    not_covered.append('%s (a function from %s)' % (name, getattr(v, '__module__', '?')))
                continue
            d = _plain(v)
            if d is None:
                not_covered.append('%s (%s)' % (name, type(v).__name__))
            else:
                parts.append(('value', name, d))
                covered.append('value %s' % name)

    for t in things:
        if isinstance(t, type(visit)):
            visit(t)
        else:
            d = _plain(t)
            parts.append(('given', repr(t) if d is None else d))
            covered.append('a value given beside the functions')
    return parts, covered, sorted(set(not_covered))


def code_id(*things):
    """Identity of what the given functions DO: a hash of their compiled code, of the code of every
    function of the SAME script they call (and those call, and so on), of the small plain values
    (numbers, text, short lists and dicts) they read from the script's module level, and of
    anything else passed beside them.  Comments, blank lines, the functions' own docstrings and
    edits elsewhere in the file do not change it; an edit to what the function, a helper it calls
    or a constant it reads does.

    NOT covered, and listed by code_covers(): functions from other modules (the harness's are
    covered by the harness sha), and module-level objects that are not small plain data (arrays,
    the harness namespace, the store).  Compute it once, at module level, straight after the
    function is defined: a name the function reads that is bound LATER is not seen."""
    return hashlib.sha1(repr(_closure(things)[0]).encode('utf-8')).hexdigest()


def code_covers(*things):
    """What code_id(*things) hashed and what it saw but did not hash, for the result file."""
    _, covered, not_covered = _closure(things)
    return {'hashed': covered, 'read_but_not_hashed': not_covered}


def _same(a, b):
    """Bitwise equality: same dtype, same shape, same bytes (so NaN equals NaN and -0.0 differs from 0.0)."""
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


def fingerprint(G, model, seeds, inner, hold, vl, harness_sha, extra=None):
    """Hash of everything a harness fit depends on.  G is the harness namespace as it stands at the
    moment of the fit, so a script that swaps an array in before training gets a different value."""
    h = hashlib.sha1()

    def text(x):
        h.update(repr(x).encode('utf-8') + b'\0')

    env = [G.get('DEVICE')] + [getattr(sys.modules.get(m), '__version__', None)
                               for m in ('torch', 'catboost', 'xgboost', 'sklearn', 'numpy')]
    text(('pred_store fingerprint v2', harness_sha, model, [int(s) for s in seeds], extra, env))
    for name in CONFIG:
        text((name, json.dumps(G.get(name), sort_keys=True, default=str)))
    text(('AnatDS', getattr(G.get('AnatDS'), '__qualname__', None)))
    for name, a in (('inner', inner), ('hold', hold), ('val', vl)) + tuple((n, G[n]) for n in ARRAYS):
        a = np.ascontiguousarray(a)
        text((name, a.dtype.str, a.shape))
        if a.size:
            h.update(memoryview(a).cast('B'))
    return h.hexdigest()


def load(path):
    """(meta, rows, per_seed) with per_seed[k] = (y_next, y_season) for the k-th seed slot."""
    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(z['meta'].item())
        rows = z['rows']
        stored = [(z['y_next__%d' % k], z['y_season__%d' % k]) for k in range(meta['n_stored'])]
    return meta, rows, [stored[j] for j in meta['slot']]


class PredStore:
    def __init__(self, out_dir, script, quick=False, harness_sha=None):
        self.script = script
        self.harness_sha = harness_sha
        self.dir = os.path.join(out_dir, 'predictions_quick' if quick else 'predictions', script)
        self.kept, self.reused, self.not_kept = [], [], []

    def file(self, arm, season):
        exact = '%s\n%s' % (arm, season)
        nice = re.sub(r'[^A-Za-z0-9.+-]+', '_', '%s__%s' % (arm, season)).strip('_')[:120]
        return os.path.join(self.dir, '%s__%s.npz' % (nice, hashlib.sha1(exact.encode('utf-8')).hexdigest()[:8]))

    def put(self, arm, season, rows, per_seed, seeds=None, fit=None):
        """Write one arm's validation predictions for one season.  per_seed is a list with one
        (y_next, y_season) pair per seed slot.  Never raises; returns whether the file is on disk."""
        tmp = None
        try:
            rows = np.asarray(rows)
            stored, slot = [], []
            for pair in per_seed:
                pn, ps = np.asarray(pair[0]), np.asarray(pair[1])
                if pn.shape[0] != len(rows) or ps.shape[0] != len(rows):
                    raise ValueError('predictions have %d and %d rows, the validation set has %d'
                                     % (pn.shape[0], ps.shape[0], len(rows)))
                for j, (qn, qs) in enumerate(stored):
                    if (pn is qn or _same(pn, qn)) and (ps is qs or _same(ps, qs)):
                        slot.append(j)
                        break
                else:
                    slot.append(len(stored))
                    stored.append((pn, ps))
            if not stored:
                raise ValueError('no predictions were given')
            meta = {'script': self.script, 'arm': arm, 'season': season, 'n_rows': int(len(rows)),
                    'seeds': None if seeds is None else [int(s) for s in seeds], 'slot': slot,
                    'n_stored': len(stored), 'fit': fit, 'harness_sha256': self.harness_sha,
                    'written': time.strftime('%Y-%m-%d %H:%M:%S')}
            arrays = {'rows': rows, 'meta': np.array(json.dumps(meta))}
            for k, (pn, ps) in enumerate(stored):
                arrays['y_next__%d' % k], arrays['y_season__%d' % k] = pn, ps
            os.makedirs(self.dir, exist_ok=True)
            path = self.file(arm, season)
            tmp = path + '.tmp'
            with open(tmp, 'wb') as f:
                np.savez_compressed(f, **arrays)
                f.flush()
                os.fsync(f.fileno())      # a kernel panic is a power cut for the disk: get the bytes down first
            with np.load(tmp, allow_pickle=False) as z:
                back = json.loads(z['meta'].item()) == meta and _same(z['rows'], rows) and all(
                    _same(z['y_next__%d' % k], pn) and _same(z['y_season__%d' % k], ps)
                    for k, (pn, ps) in enumerate(stored))
            if not back:
                raise IOError('the file read back differs from what was written')
            os.replace(tmp, path)
            self.kept.append({'arm': arm, 'season': season, 'file': os.path.basename(path)})
            return True
        except Exception as e:  # rule 1: this is an extra output
            try:
                if tmp and os.path.exists(tmp):
                    os.remove(tmp)
            except Exception:
                pass
            try:
                self.not_kept.append({'arm': arm, 'season': season, 'error': '%s: %s' % (type(e).__name__, e)})
            except Exception:
                pass
            _say('    PREDICTIONS NOT KEPT for %s, %s: %s: %s' % (arm, season, type(e).__name__, e))
            return False

    def get(self, arm, season, rows, fit):
        """The stored per-seed predictions if a file for this arm and season carries exactly this
        fingerprint and these rows; otherwise None.  Never raises."""
        try:
            path = self.file(arm, season)
            if not fit or not os.path.exists(path):
                return None
            meta, r, per_seed = load(path)
            if meta.get('fit') != fit or meta.get('harness_sha256') != self.harness_sha or not _same(r, np.asarray(rows)):
                return None
            self.reused.append({'arm': arm, 'season': season, 'file': os.path.basename(path)})
            return per_seed
        except Exception as e:
            _say('    stored predictions for %s, %s could not be read (%s: %s); fitting instead'
                 % (arm, season, type(e).__name__, e))
            return None

    def fit_id(self, G, model, seeds, inner, hold, vl, extra=None):
        """fingerprint(), or None if it cannot be computed (then nothing is reused and the file
        carries no fingerprint).  Never raises."""
        try:
            return fingerprint(G, model, seeds, inner, hold, vl, self.harness_sha, extra)
        except Exception as e:
            _say('    no fingerprint for this fit (%s: %s); stored predictions will not be reused for it'
                 % (type(e).__name__, e))
            return None

    def has(self, arm, season):
        return os.path.exists(self.file(arm, season))

    def summary(self):
        return {'directory': self.dir, 'files_written': len(self.kept), 'fits_replaced_by_a_stored_file': len(self.reused),
                'not_kept': self.not_kept}

    def report(self):
        s = self.summary()
        print('\npredictions kept: %d files written to %s; %d fits replaced by a stored file; %d NOT kept'
              % (s['files_written'], s['directory'], s['fits_replaced_by_a_stored_file'], len(s['not_kept'])), flush=True)
        for x in s['not_kept']:
            print('    not kept: %s, %s: %s' % (x['arm'], x['season'], x['error']), flush=True)
        return s


def atomic_json(path, obj, **kw):
    """Write a result file so that a stop of the machine cannot leave it cut short: the text goes
    to a temporary file beside it, is flushed to disk, and only then takes the real name."""
    tmp = path + '.writing'
    with open(tmp, 'w') as f:
        json.dump(obj, f, **kw)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def keep_harness_scores(G, store, current):
    """Wrap the harness scorer, through which run_neural, run_cblong, run_perbp and run_ebbs all
    pass their per-seed validation predictions once per season, so that those predictions are
    kept under the name in current['arm'] (nothing is kept while that is None).  The scores the
    scorer returns are untouched, and a failure to keep a file never reaches the caller."""
    scorer = G['score_seeds']
    names = {}

    def season_of(vl):
        if not names:
            for sp in G['VAL_SCHEDULE']:
                v = G['split_idx'](sp)[2]
                names[(len(v), int(v[0]), int(v[-1]))] = sp['name']
        return names.get((len(vl), int(vl[0]), int(vl[-1])), 'rows %d to %d (%d)' % (int(vl[0]), int(vl[-1]), len(vl)))

    def score_seeds(vl, vps):
        sc = scorer(vl, vps)
        try:
            if current.get('arm'):
                store.put(current['arm'], season_of(vl), vl, vps)
        except Exception as e:
            try:
                store.not_kept.append({'arm': current.get('arm'), 'season': None, 'error': '%s: %s' % (type(e).__name__, e)})
            except Exception:
                pass
            _say('    PREDICTIONS NOT KEPT (%s: %s)' % (type(e).__name__, e))
        return sc

    G['score_seeds'] = score_seeds
    return scorer


if __name__ == '__main__':
    total = n = 0
    for folder, _, names in sorted(os.walk(sys.argv[1])):
        for name in sorted(names):
            if not name.endswith('.npz'):
                continue
            path = os.path.join(folder, name)
            try:
                meta, rows, per_seed = load(path)
            except Exception as e:
                print('%-60s UNREADABLE (%s: %s)' % (os.path.relpath(path, sys.argv[1])[:60], type(e).__name__, e))
                continue
            size = os.path.getsize(path)
            total += size
            n += 1
            print('%-22s %-46s %-10s rows %6d  seed slots %d (stored %d)  %s  %5.1f MB  fit %s'
                  % (meta['script'][:22], meta['arm'][:46], meta['season'], len(rows), len(per_seed), meta['n_stored'],
                     per_seed[0][0].dtype, size / 1e6, (meta.get('fit') or '-')[:10]))
    print('%d files, %.1f MB' % (n, total / 1e6))
