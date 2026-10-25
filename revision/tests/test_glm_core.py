"""Checks for glm_core on synthetic data only.  No project data is read.

Part 1 compares every collapsed sum against the same quantity computed the slow, obvious way on
an explicit long design, and the coefficients against sklearn's unpenalised logistic regression.

Part 2 is the control on the TEST rather than on the code.  It simulates panels in which the
game features have NO effect on the outcome but, as in the real panel, cells are correlated
within game and within player.  Expected, stated here before the first run: the naive
likelihood-ratio test and the model-based Wald test reject a true null far more often than 5%;
the cluster-robust Wald with the adjusted F reference rejects at roughly 5%; the cluster-robust
chi-square version sits in between and gets worse as the number of restrictions grows relative
to the clusters.

What the first run showed (300 reps, 150 players): the adjusted-F expectation was WRONG.  It
rejected 8.3% of true nulls with 6 restrictions and 47.3% with 40.  The sandwich covariance is
biased downward when the restrictions are many next to the clusters, and the F reference does
not repair it.  The real problem has about 140 restrictions on about 1,190 players, a ratio
between those two rows, so the cluster-robust Wald cannot be the headline test.  The sign-flip
score test was added in response; its columns are the last two.  Expected for those, stated
before running them: the sign-flip column near 5% in every row.

What the second run showed: the sign-flip test never exceeded 5.3%, so it is valid, but "near
5%" was too generous a description.  It is CONSERVATIVE when restrictions are many: 2.3% at 18
restrictions and 2.0% at 40, against 5.3% at 6.  The same run showed the cluster-robust Wald
failing even with independent cells (63.7% chi-square, 10.3% adjusted F at 40 restrictions), so
its failure is about the number of restrictions, not about the clustering it was meant to fix.
At the real problem's ratio of restrictions to clusters (the 18-restriction row) the adjusted F
rejects 18% of true nulls and the sign-flip test 2.3%.

Run:  python3 test_glm_core.py [n_reps]
"""
import sys
import warnings

import numpy as np
from sklearn.linear_model import LogisticRegression

import glm_core as gc


def long_design(T, H):
    n, S, p_h = H.shape
    return np.hstack([np.repeat(T, S, axis=0), H.reshape(n * S, p_h), np.tile(np.eye(S), (n, 1))])


def sklearn_mle(X, y, w=None):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        try:
            m = LogisticRegression(penalty=None, fit_intercept=False, tol=1e-12, max_iter=20000)
        except TypeError:
            m = LogisticRegression(C=np.inf, fit_intercept=False, tol=1e-12, max_iter=20000)
        m.fit(X, y, sample_weight=w)
    return m.coef_.ravel()


def simulate(rng, n_players, games_per, S, p_t, u, v, player_sd, feat_player_share):
    """Player random intercept on risk, and game features that persist within player."""
    n = n_players * games_per
    player = np.repeat(np.arange(n_players), games_per)
    T = (np.sqrt(feat_player_share) * rng.normal(size=(n_players, p_t))[player]
         + np.sqrt(1 - feat_player_share) * rng.normal(size=(n, p_t)))
    H = rng.normal(size=(n, S, 2))
    a = rng.normal(-3.0, 0.4, size=S)
    frailty = player_sd * rng.normal(size=n_players)[player]
    eta = a[None, :] + (T @ u)[:, None] + H @ v + frailty[:, None]
    Y = (rng.random((n, S)) < 1 / (1 + np.exp(-eta))).astype(np.float64)
    return T, H, Y, player


def part1():
    rng = np.random.default_rng(7)
    S, p_t = 5, 6
    u = np.array([0.4, -0.3, 0.0, 0.2, 0.0, -0.1])
    v = np.array([0.8, -0.5])
    T, H, Y, player = simulate(rng, 60, 30, S, p_t, u, v, 0.0, 0.3)
    n = len(T)
    X, y = long_design(T, H), Y.reshape(-1)
    worst = {}

    res = gc.fit(T, H, Y)
    assert res['converged'] and res['active'].all()
    worst['coef vs sklearn'] = np.abs(res['beta'] - sklearn_mle(X, y)).max()

    mu = 1 / (1 + np.exp(-(X @ res['beta'])))
    worst['information vs X\'WX'] = np.abs(res['info'] - (X * (mu * (1 - mu))[:, None]).T @ X).max()
    eta = gc.linpred(T, H, res['beta'], res['active'])
    worst['eta vs X beta'] = np.abs(eta.reshape(-1) - X @ res['beta']).max()

    sc = gc.game_scores(T, H, Y, res)
    brute = (X * (y - mu)[:, None]).reshape(n, S, -1).sum(1)
    worst['game scores'] = np.abs(sc - brute).max()
    worst['score sums to zero'] = np.abs(sc.sum(0)).max()

    cov, G = gc.cov_cluster(res, sc, player)
    tot = np.zeros((G, X.shape[1]))
    for c in range(G):
        tot[c] = brute[player == c].sum(0)
    N, p = n * S, X.shape[1]
    bread = np.linalg.inv((X * (mu * (1 - mu))[:, None]).T @ X)
    brute_cov = bread @ (tot.T @ tot * G / (G - 1) * (N - 1) / (N - p)) @ bread
    worst['cluster covariance'] = np.abs(cov - brute_cov).max() / np.abs(brute_cov).max()

    # score test of columns 2..5 given columns 0..1, against the explicit computation
    null_cols = [0, 1]
    res_n = gc.fit(T[:, null_cols], H, Y)
    st = gc.cluster_score_test(T, H, Y, res_n, null_cols, player, n_flip=499)
    beta0 = np.zeros(p)
    beta0[null_cols] = res_n['beta'][:2]
    beta0[p_t:] = res_n['beta'][2:]
    mu0 = 1 / (1 + np.exp(-(X @ beta0)))
    info0 = (X * (mu0 * (1 - mu0))[:, None]).T @ X
    sc0 = (X * (y - mu0)[:, None]).reshape(n, S, -1).sum(1)
    tot0 = np.array([sc0[player == c].sum(0) for c in range(G)])
    tested = np.array([2, 3, 4, 5])
    nuis = np.setdiff1d(np.arange(p), tested)
    eff = tot0[:, tested] - tot0[:, nuis] @ np.linalg.solve(info0[np.ix_(nuis, nuis)],
                                                           info0[np.ix_(nuis, tested)])
    e = eff.sum(0)
    lm = float(e @ np.linalg.solve(eff.T @ eff, e))
    worst['score test statistic'] = abs(st['stat'] - lm) / lm
    assert st['df'] == 4 and st['n_clusters'] == G and st['nuisance_score_max'] < 1e-6

    w = rng.uniform(0.5, 3.0, size=Y.shape)
    res_w = gc.fit(T, H, Y, w=w)
    worst['weighted coef vs sklearn'] = np.abs(res_w['beta'] - sklearn_mle(X, y, w.reshape(-1))).max()

    res_h = gc.fit(np.zeros((n, 0)), H, Y)
    Xh = X[:, p_t:]
    worst['history-only coef vs sklearn'] = np.abs(res_h['beta'] - sklearn_mle(Xh, y)).max()

    res_r = gc.fit(T, H, Y, ridge=5.0)
    assert res_r['converged'] and res_r['grad_max'] < 1e-6
    assert np.linalg.norm(res_r['beta'][:p_t + 2]) < np.linalg.norm(res['beta'][:p_t + 2])

    # a site with no events gets no intercept and weight 0, and the rest of the fit is unchanged
    Y0 = Y.copy()
    Y0[:, 2] = 0
    res0 = gc.fit(T, H, Y0)
    assert list(res0['active']) == [True, True, False, True, True] and res0['converged']
    keep = [0, 1, 3, 4]
    ref = gc.fit(T, H[:, keep], Y0[:, keep])
    worst['empty site excluded'] = np.abs(res0['beta'] - ref['beta']).max()
    assert res0['n_cells'] == n * 4

    # aliasing: one exact combination, one constant, found and described
    Ta = np.column_stack([T, 2 * T[:, 0] + T[:, 1] + 3.0, np.full(n, 4.0)])
    names = ['c%d' % i for i in range(p_t)] + ['combo', 'const_col']
    kept, dropped, near = gc.aliased_columns(Ta, names)
    assert list(kept) == list(range(p_t)), kept
    assert [d['name'] for d in dropped] == ['combo', 'const_col']
    assert dropped[0]['reason'] == 'linear combination' and dropped[1]['reason'] == 'constant'
    terms = dropped[0]['terms']
    assert set(terms) == {'c0', 'c1'} and abs(terms['c0'] - 2) < 1e-8 and abs(terms['c1'] - 1) < 1e-8
    assert near == []
    try:
        gc.fit(Ta, H, Y)
    except np.linalg.LinAlgError:
        pass
    else:
        raise AssertionError('a singular design must raise, not be pseudo-inverted')

    # quasi-complete separation: a column that is non-zero on six games, none with an event.
    # Its coefficient has no finite maximum; fit_estimable must find it, say why, and return
    # exactly the fit that never had the column.
    quiet = np.where(Y.sum(1) == 0)[0][:6]
    sparse = np.zeros(n)
    sparse[quiet] = [1.0, 2.0, 1.0, 3.0, 1.0, 2.0]
    Ts = np.column_stack([T, sparse])
    res_e, cols_e, removed = gc.fit_estimable(Ts, H, Y, ['c%d' % i for i in range(p_t)] + ['sparse'])
    assert list(cols_e) == list(range(p_t)) and [r['name'] for r in removed] == ['sparse'], removed
    assert removed[0]['rows_where_direction_departs'] == 6 and removed[0]['event_games_among_them'] == 0
    worst['separated column removed'] = np.abs(res_e['beta'] - res['beta']).max()
    res_ok, cols_ok, removed_ok = gc.fit_estimable(T, H, Y, ['c%d' % i for i in range(p_t)])
    assert removed_ok == [] and len(cols_ok) == p_t, 'an estimable design must be left alone'

    # A rare site whose few events all sit on cells with an extreme history value, as happens
    # when history is standardised per site: the maximum is finite, but plain Newton overshoots
    # that site's intercept until every fitted probability there is zero and the information
    # stops being positive definite.  The damped iteration must get through and agree with
    # sklearn, and fit_estimable must not answer by deleting game columns.
    rng2 = np.random.default_rng(11)
    Tr = rng2.normal(size=(3000, 4))
    Hr = rng2.normal(size=(3000, 3, 2))
    Hr[:, 2, :] = 0.0
    hot = rng2.choice(3000, 8, replace=False)
    Hr[hot, 2, 0] = 40.0
    eta_r = np.array([-3.0, -3.0, -9.0])[None, :] + (Tr @ np.array([0.3, -0.2, 0.0, 0.1]))[:, None] \
        + Hr @ np.array([0.33, -0.2])
    Yr = (rng2.random((3000, 3)) < 1 / (1 + np.exp(-eta_r))).astype(np.float64)
    Yr[:, 2] = 0.0
    Yr[hot[:5], 2] = 1.0
    res_r, cols_r, removed_r = gc.fit_estimable(Tr, Hr, Yr, ['g%d' % i for i in range(4)])
    assert res_r['converged'] and removed_r == [] and len(cols_r) == 4 and res_r['active'].all()
    worst['rare site with extreme history'] = np.abs(
        res_r['beta'] - sklearn_mle(long_design(Tr, Hr), Yr.reshape(-1))).max()

    print('PART 1  collapsed sums against the explicit long design (max abs difference)')
    for k, val in worst.items():
        print('  %-30s %.2e' % (k, val))
        assert val < 1e-5, (k, val)
    print('  all within 1e-5; singular design raises; empty site excluded; aliases named\n')


def part2(n_reps):
    print('PART 2  rejection rate of a TRUE null (game features have no effect), nominal 5%')
    print('  expected: naive LRT and model-based Wald well above 5% under frailty; scoreFlip near')
    print('  5% in every row.  clustF was expected near 5% and is not (see the module docstring)\n')
    print('  %-36s %8s %9s %9s %7s %9s %9s' % ('design', 'naiveLRT', 'modelWald', 'clustChi2',
                                              'clustF', 'scoreChi2', 'scoreFlip'))
    for label, n_players, games_per, p_t, player_sd in [
            ('G=150 players, q=6,   frailty 1.0', 150, 40, 6, 1.0),
            ('G=150 players, q=18,  frailty 1.0', 150, 40, 18, 1.0),
            ('G=150 players, q=40,  frailty 1.0', 150, 40, 40, 1.0),
            ('G=150 players, q=6,   no frailty ', 150, 40, 6, 0.0),
            ('G=150 players, q=40,  no frailty ', 150, 40, 40, 0.0)]:
        rng = np.random.default_rng(2026)
        S = 4
        rej = np.zeros(6)
        for rep in range(n_reps):
            T, H, Y, player = simulate(rng, n_players, games_per, S, p_t, np.zeros(p_t),
                                       np.array([0.8, -0.5]), player_sd, 0.5)
            full = gc.fit(T, H, Y)
            reduced = gc.fit(np.zeros((len(T), 0)), H, Y)
            idx = np.arange(p_t)
            cov_c, G = gc.cov_cluster(full, gc.game_scores(T, H, Y, full), player)
            wc = gc.wald(full['beta'], cov_c, idx, n_clusters=G)
            st = gc.cluster_score_test(T, H, Y, reduced, [], player, n_flip=499, seed=rep)
            rej += [gc.lrt(full['ll'], reduced['ll'], p_t)['p_chi2'] < 0.05,
                    gc.wald(full['beta'], gc.cov_model(full), idx)['p_chi2'] < 0.05,
                    wc['p_chi2'] < 0.05, wc['p_F'] < 0.05,
                    st['p_chi2'] < 0.05, st['p_flip'] < 0.05]
        r = rej / n_reps
        print('  %-36s %8.3f %9.3f %9.3f %7.3f %9.3f %9.3f' % (label, *r))
    print('\n  Monte Carlo standard error at a true 5%%: %.3f' % np.sqrt(0.05 * 0.95 / n_reps))
    print('  the no-frailty rows are the control on the control: with independent cells the')
    print('  model-based tests are valid, so a gap there belongs to the test, not the clustering.')


if __name__ == '__main__':
    part1()
    part2(int(sys.argv[1]) if len(sys.argv) > 1 else 300)
