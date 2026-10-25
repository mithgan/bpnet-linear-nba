"""Synthetic checks of partial_pooling.py's fitting code (no harness, no data; runs on Windows).

  P1  at lam = (inf, inf) fit_pp equals glm_core.fit to 1e-8
  P2  the analytic gradient of the penalised objective matches a finite difference at a random
      point with finite lambdas
  P3  with true site-specific slopes, small lambda recovers them better than the shared fit, and
      a huge finite lambda reproduces the shared fit
  P4  when the truth has NO site differences, the hold-chosen lambda is large (>= 1e2)
Run:  python -I revision/test_partial_pooling.py
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import glm_core as gc  # noqa: E402

src = open(os.path.join(HERE, 'partial_pooling.py'), encoding='utf-8').read()
a, b = src.index('def sigmoid(x):'), src.index('R = json.load(open(RESULT))')
NS = {'np': np, 'INF': float('inf'), '__name__': 'pp_core'}
exec('from scipy import linalg\n' + src[a:b], NS)
Design, fit_pp, objective, grad_info, site_ll = (NS[k] for k in ('Design', 'fit_pp', 'objective', 'grad_info', 'site_ll'))
INF = float('inf')
rng = np.random.default_rng(7)


def make(n, S, slope_sd, seed):
    r = np.random.default_rng(seed)
    T = r.standard_normal((n, 6))
    Z = T[:, :2]
    H = np.abs(r.standard_normal((n, S, 2)))
    a = r.normal(-4.0, 0.7, S)
    u = r.normal(0, 0.3, 6)
    v = np.array([0.8, -0.5])
    d = r.normal(0, slope_sd, (S, 2))
    nn = r.normal(0, slope_sd, (S, 2))
    eta = a[None, :] + (T @ u)[:, None] + H @ v + Z @ d.T + np.einsum('gsk,sk->gs', H, nn)
    Y = (r.random((n, S)) < 1 / (1 + np.exp(-eta))).astype(float)
    return T, H, Z, Y, (u, v, d, nn)


ok = True
T, H, Z, Y, truth = make(40000, 6, 0.0, 1)
active = (Y.sum(0) > 0) & (Y.sum(0) < len(Y))
D = Design(6, 2, active, INF, INF)
b0, _ = fit_pp(D, T, H, Z, Y)
ref = gc.fit(T, H, Y)
diff = float(np.abs(b0 - ref['beta']).max())
print('P1 shared fit vs glm_core.fit: %.2e  %s' % (diff, 'OK' if diff < 1e-8 else 'FAIL'))
ok &= diff < 1e-8

D2 = Design(6, 2, active, 3.0, 5.0)
beta = rng.normal(0, 0.1, D2.p)
beta[D2.a0:D2.a0 + D2.S] = -4.0
g, _ = grad_info(D2, beta, T, H, Z, Y)
num = np.zeros_like(beta)
for i in range(D2.p):
    e = np.zeros_like(beta)
    e[i] = 1e-5
    num[i] = (objective(D2, beta + e, T, H, Z, Y) - objective(D2, beta - e, T, H, Z, Y)) / 2e-5
rel = float(np.abs(g - num).max() / max(1.0, np.abs(num).max()))
print('P2 gradient vs finite difference: relative %.2e  %s' % (rel, 'OK' if rel < 1e-5 else 'FAIL'))
ok &= rel < 1e-5

T, H, Z, Y, (u, v, d, nn) = make(60000, 6, 0.5, 2)
active = (Y.sum(0) > 0) & (Y.sum(0) < len(Y))
true_slopes = u[:2][None, :] + d
errs = {}
for lam in (1e-2, 1.0, 1e8):
    D3 = Design(6, 2, active, lam, lam)
    bb, info = fit_pp(D3, T, H, Z, Y)
    est = bb[:2][None, :] + bb[D3.d0:D3.n0].reshape(D3.S, 2)
    errs[lam] = float(np.abs(est - true_slopes[D3.active]).mean())
Ds = Design(6, 2, active, INF, INF)
bs, _ = fit_pp(Ds, T, H, Z, Y)
shared_err = float(np.abs(bs[:2][None, :] - true_slopes[Ds.active]).mean())
D8 = Design(6, 2, active, 1e8, 1e8)
b8, _ = fit_pp(D8, T, H, Z, Y)
close = float(np.abs(b8[:D8.a0 + D8.S] - bs).max())
print('P3 slope error: lam 1e-2 %.3f, 1 %.3f, shared %.3f; lam 1e8 vs shared coefficients %.2e  %s'
      % (errs[1e-2], errs[1.0], shared_err, close, 'OK' if errs[1e-2] < shared_err and close < 1e-3 else 'FAIL'))
ok &= errs[1e-2] < shared_err and close < 1e-3

T, H, Z, Y, _ = make(60000, 6, 0.0, 3)
Th, Hh, Zh, Yh, _ = make(30000, 6, 0.0, 3)     # same truth (same seed) for a hold set
active = (Y.sum(0) > 0) & (Y.sum(0) < len(Y))
best = None
for lam in (1e-2, 1.0, 1e2, 1e4, INF):
    D4 = Design(6, 2, active, lam, lam)
    bb, _ = fit_pp(D4, T, H, Z, Y)
    ll = site_ll(D4, bb, Th, Hh, Zh, Yh)
    if best is None or ll > best[1]:
        best = (lam, ll)
print('P4 no true site differences: hold-chosen lambda %s  %s' % (best[0], 'OK' if best[0] >= 1e2 else 'FAIL'))
ok &= best[0] >= 1e2
print('ALL OK' if ok else 'SOME CHECKS FAILED')
sys.exit(0 if ok else 1)
