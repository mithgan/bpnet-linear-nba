"""Do two independent runs of one script agree, bit for bit?

WHY.  On 13 October the WSL machine's kernel panicked three times, and one CatBoost fit made half
an hour before the third panic came out as a different model from three independent copies of the
same fit (integrity_across_machines.py): a plausible score, no error, nothing in any log.  Training
here is deterministic (seeded torch, seeded CatBoost; 70-odd fits reproduce stored values to
1e-16), so two runs of a script must give IDENTICAL numbers and IDENTICAL predictions.  From that
day no number from this machine is quoted until two independent fits of it agree.

WHAT IS COMPARED, replicate A against replicate B:
  1. every number in the two result files (JSON), leaf by leaf, except bookkeeping (meta, the
     prediction-store summary, anything under a key named in IGNORE);
  2. every prediction file of the two stores (pred_store.py): same arms and seasons present, same
     rows, and every per-seed array identical in every cell.
A difference is listed with where it is and how large.  Exit status 0 if nothing differs, 1 if
something does, 2 if the comparison could not be made.

Usage:  python3 compare_replicates.py <script name> <A result json> <A predictions dir> <B result json> <B predictions dir> [report.json] [--partial]
        (a predictions dir that does not exist is treated as an empty store and said so)
        --partial : B repeats only some of A's arms; numbers and files that are only in A are counted, not listed, and are not a difference
"""
import json
import os
import sys

import numpy as np

import pred_store

IGNORE = {'meta', 'predictions', 'predictions_not_kept', 'expectations', 'fit_code_covers'}


def leaves(x, path=()):
    """(path, value) for every scalar under x; dict keys in IGNORE are skipped at any depth."""
    if isinstance(x, dict):
        for k in x:
            if k in IGNORE:
                continue
            for item in leaves(x[k], path + (str(k),)):
                yield item
    elif isinstance(x, (list, tuple)):
        for i, v in enumerate(x):
            for item in leaves(v, path + ('[%d]' % i,)):
                yield item
    else:
        yield path, x


def same_scalar(a, b):
    if isinstance(a, bool) or isinstance(b, bool) or a is None or b is None or isinstance(a, str) or isinstance(b, str):
        return a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return a == b or (a != a and b != b)          # NaN equals NaN
    return a == b


def compare_json(pa, pb):
    A, B = json.load(open(pa)), json.load(open(pb))
    la, lb = dict(leaves(A)), dict(leaves(B))
    only_a, only_b = sorted(set(la) - set(lb)), sorted(set(lb) - set(la))
    differ = []
    for k in sorted(set(la) & set(lb)):
        if not same_scalar(la[k], lb[k]):
            gap = abs(la[k] - lb[k]) if isinstance(la[k], (int, float)) and isinstance(lb[k], (int, float)) else None
            differ.append({'where': ' / '.join(k), 'A': la[k], 'B': lb[k], 'difference': gap})
    return {'numbers_in_A': len(la), 'numbers_in_B': len(lb), 'numbers_compared': len(set(la) & set(lb)),
            'only_in_A': [' / '.join(k) for k in only_a], 'only_in_B': [' / '.join(k) for k in only_b], 'differ': differ}


def store_index(d):
    out = {}
    if not os.path.isdir(d):
        return out
    for name in sorted(os.listdir(d)):
        if name.endswith('.npz'):
            try:
                meta, rows, per_seed = pred_store.load(os.path.join(d, name))
            except Exception as e:
                out[('UNREADABLE', name)] = (os.path.join(d, name), '%s: %s' % (type(e).__name__, e))
                continue
            out[(meta['arm'], meta['season'])] = (os.path.join(d, name), None)
    return out


def compare_stores(da, db):
    ia, ib = store_index(da), store_index(db)
    res = {'A_exists': os.path.isdir(da), 'B_exists': os.path.isdir(db), 'files_in_A': len(ia), 'files_in_B': len(ib),
           'only_in_A': ['%s | %s' % k for k in sorted(set(ia) - set(ib))], 'only_in_B': ['%s | %s' % k for k in sorted(set(ib) - set(ia))],
           'unreadable': ['%s: %s' % (v[0], v[1]) for k, v in list(ia.items()) + list(ib.items()) if v[1]],
           'files_compared': 0, 'arrays_compared': 0, 'identical_files': 0, 'differ': []}
    for key in sorted(set(ia) & set(ib)):
        if ia[key][1] or ib[key][1]:
            continue
        ma, ra, sa = pred_store.load(ia[key][0])
        mb, rb, sb = pred_store.load(ib[key][0])
        res['files_compared'] += 1
        bad = []
        if not (ra.shape == rb.shape and (ra == rb).all()):
            bad.append({'what': 'validation rows differ'})
        if len(sa) != len(sb):
            bad.append({'what': 'seed slots %d against %d' % (len(sa), len(sb))})
        for k in range(min(len(sa), len(sb))):
            for j, lab in enumerate(('y_next', 'y_season')):
                a, b = np.asarray(sa[k][j]), np.asarray(sb[k][j])
                res['arrays_compared'] += 1
                if a.shape != b.shape or a.dtype != b.dtype:
                    bad.append({'what': 'seed slot %d %s: shape or dtype %s %s against %s %s' % (k, lab, a.shape, a.dtype, b.shape, b.dtype)})
                elif a.tobytes() != b.tobytes():
                    d = np.abs(a.astype(np.float64) - b.astype(np.float64))
                    bad.append({'what': 'seed slot %d %s' % (k, lab), 'cells_differing': int((a != b).sum()), 'cells': int(a.size),
                                'largest_difference': float(np.nanmax(d))})
        if bad:
            res['differ'].append({'arm': key[0], 'season': key[1], 'differences': bad})
        else:
            res['identical_files'] += 1
    return res


def main(argv):
    partial = '--partial' in argv
    argv = [a for a in argv if a != '--partial']
    script, ja, da, jb, db = argv[1:6]
    report = argv[6] if len(argv) > 6 else None
    print('REPLICATES OF %s' % script)
    print('  A: %s  |  %s' % (ja, da))
    print('  B: %s  |  %s' % (jb, db))
    if not (os.path.exists(ja) and os.path.exists(jb)):
        print('  CANNOT COMPARE: a result file is missing (A %s, B %s)' % (os.path.exists(ja), os.path.exists(jb)))
        return 2
    J = compare_json(ja, jb)
    S = compare_stores(da, db)
    if partial:
        print('\nPARTIAL REPLICATE: %d numbers and %d prediction files exist only in A (arms B did not repeat); they are not compared'
              % (len(J['only_in_A']), len(S['only_in_A'])))
        J['not_repeated_in_B'], J['only_in_A'] = len(J['only_in_A']), []
        S['not_repeated_in_B'], S['only_in_A'] = len(S['only_in_A']), []
    print('\nRESULT FILES: %d numbers compared; %d differ; %d only in A, %d only in B'
          % (J['numbers_compared'], len(J['differ']), len(J['only_in_A']), len(J['only_in_B'])))
    for x in J['differ'][:60]:
        print('    DIFFERS  %s :  A %r  B %r%s' % (x['where'], x['A'], x['B'], '' if x['difference'] is None else '  (%.3g)' % x['difference']))
    if len(J['differ']) > 60:
        print('    ... and %d more' % (len(J['differ']) - 60))
    for side in ('only_in_A', 'only_in_B'):
        for w in J[side][:20]:
            print('    %s  %s' % (side.upper().replace('_', ' '), w))
    print('\nPREDICTION STORES: A has %d files%s, B has %d%s; %d compared (%d arrays): %d identical, %d differ'
          % (S['files_in_A'], '' if S['A_exists'] else ' (no such folder)', S['files_in_B'], '' if S['B_exists'] else ' (no such folder)',
             S['files_compared'], S['arrays_compared'], S['identical_files'], len(S['differ'])))
    for x in S['differ']:
        for dd in x['differences']:
            print('    DIFFERS  %s | %s : %s%s' % (x['arm'], x['season'], dd['what'],
                  '' if 'cells' not in dd else '  %d of %d cells, largest %.3g' % (dd['cells_differing'], dd['cells'], dd['largest_difference'])))
    for side in ('only_in_A', 'only_in_B'):
        if S[side]:
            print('    %s (%d): %s%s' % (side.upper().replace('_', ' '), len(S[side]), '; '.join(S[side][:12]), ' ...' if len(S[side]) > 12 else ''))
    for u in S['unreadable']:
        print('    UNREADABLE  %s' % u)
    clean = not J['differ'] and not S['differ'] and not S['unreadable'] and not J['only_in_A'] and not J['only_in_B']
    unpaired = len(S['only_in_A']) + len(S['only_in_B'])
    verdict = ('IDENTICAL: every number and every prediction agrees' if clean and not unpaired else
               'IDENTICAL where both exist; %d prediction files have no twin (their numbers were still compared in the result files)' % unpaired
               if clean else 'DIFFERENT: see above; the arms listed must be fitted a third time')
    print('\nVERDICT  %s' % verdict)
    if report:
        with open(report, 'w') as f:
            json.dump({'script': script, 'A': [ja, da], 'B': [jb, db], 'result_files': J, 'prediction_stores': S, 'identical': bool(clean),
                       'prediction_files_without_a_twin': unpaired, 'verdict': verdict}, f, indent=1, default=str)
    return 0 if clean else 1


if __name__ == '__main__':
    sys.exit(main(sys.argv))
