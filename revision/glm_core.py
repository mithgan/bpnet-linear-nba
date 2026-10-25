"""Pooled long-format logistic regression on the (game, site) panel.

Cell (g, s) has linear predictor

    eta[g, s] = a[s] + T[g] @ u + H[g, s] @ v

T is the game-level block, identical across the sites of a game; H is the per-cell block
(the two injury-history inputs); a holds one intercept per site and there is no global
intercept.  Parameter order is [u (p_t), v (p_h), a (active sites)].

Nothing here materialises the long design.  Every sum over cells is collapsed to a sum over
games first, so a fit on 175,349 games x 18 sites costs a handful of n x p_t products.  All
arithmetic is float64.

A singular information matrix raises instead of being pseudo-inverted: aliased columns have to
be found and named by the caller (see `aliased_columns`), never absorbed silently.
"""
import numpy as np
from scipy import linalg, stats

LOG10 = np.log(10.0)


def _sigmoid(x):
    return 0.5 * (1.0 + np.tanh(0.5 * x))


def _cell_weights(Y, w):
    """Float64 cell weights and the sites that have a finite intercept.

    A site whose weighted outcome is all 0 or all 1 has its MLE intercept at +/- infinity, so its
    cells are given weight 0 and it gets no parameter.  The caller is told which sites those are.
    """
    Y = np.asarray(Y, dtype=np.float64)
    w_eff = np.ones_like(Y) if w is None else np.array(w, dtype=np.float64)
    pos = (Y * w_eff).sum(0)
    tot = w_eff.sum(0)
    active = (pos > 0) & (pos < tot)
    w_eff[:, ~active] = 0.0
    return Y, w_eff, active


def linpred(T, H, beta, active):
    """eta (n, S).  Inactive sites get intercept 0, so their eta is a ranking score only."""
    p_t, p_h = T.shape[1], H.shape[2]
    u, v, a = beta[:p_t], beta[p_t:p_t + p_h], beta[p_t + p_h:]
    eta = H @ v
    if p_t:
        eta = eta + (T @ u)[:, None]
    a_full = np.zeros(H.shape[1])
    a_full[active] = a
    return eta + a_full[None, :]


def loglik(eta, Y, w_eff):
    return float(((Y * eta - np.logaddexp(0.0, eta)) * w_eff).sum())


def _grad_info(T, H, Y, w_eff, eta, active):
    mu = _sigmoid(eta)
    r = (Y - mu) * w_eff
    om = mu * (1.0 - mu) * w_eff
    grad = np.concatenate([T.T @ r.sum(1), np.einsum('gs,gsk->k', r, H), r.sum(0)[active]])
    huu = T.T @ (T * om.sum(1)[:, None])
    huv = T.T @ np.einsum('gs,gsk->gk', om, H)
    hua = (T.T @ om)[:, active]
    hvv = np.einsum('gs,gsk,gsl->kl', om, H, H)
    hva = np.einsum('gs,gsk->ks', om, H)[:, active]
    haa = np.diag(om.sum(0)[active])
    info = np.block([[huu, huv, hua], [huv.T, hvv, hva], [hua.T, hva.T, haa]])
    return grad, info


def weakest_direction(info, p_slopes):
    """Smallest eigenvalue of the information after scaling it to unit diagonal, and the
    coefficient direction it belongs to, scaled so its largest slope loading is 1."""
    d = np.sqrt(np.diag(info))
    d = np.where(d > 0, d, 1.0)
    ev, vec = np.linalg.eigh(info / np.outer(d, d))
    v = vec[:, 0] / d
    top = np.abs(v[:p_slopes]).max() if p_slopes else 0.0
    return float(ev[0]), (v / top if top > 0 else v)


def fit(T, H, Y, w=None, ridge=0.0, tol=1e-10, max_iter=100, start=None, raise_on_singular=True,
        max_step=10.0):
    """Newton-Raphson with step halving, a per-coefficient step cap and Levenberg damping.

    T (n, p_t), H (n, S, p_h), Y (n, S) in {0, 1}, w (n, S) cell weights or None.
    `ridge` penalises the slopes (u and v) only, never the site intercepts; 0 gives the MLE.
    Convergence is declared on the Newton decrement g' I^-1 g / 2 < tol.
    `start` is an optional starting vector, used only if it has the right length.

    A converged fit is not proof that the MLE exists: with a separated direction the decrement
    can fall below tolerance while one coefficient is still walking to infinity.  Use
    fit_estimable() when the design has not already been shown to be estimable.
    """
    T = np.ascontiguousarray(T, dtype=np.float64)
    H = np.ascontiguousarray(H, dtype=np.float64)
    Y, w_eff, active = _cell_weights(Y, w)
    p_t, p_h = T.shape[1], H.shape[2]
    p_s = p_t + p_h
    pos, tot = (Y * w_eff).sum(0)[active], w_eff.sum(0)[active]
    beta = np.concatenate([np.zeros(p_s), np.log(pos / (tot - pos))])
    if start is not None and len(start) == len(beta):
        beta = np.array(start, dtype=np.float64)
    pen = np.concatenate([np.full(p_s, float(ridge)), np.zeros(int(active.sum()))])

    def objective(b):
        return loglik(linpred(T, H, b, active), Y, w_eff) - 0.5 * float(pen @ (b * b))

    obj = objective(beta)
    converged, n_iter, dec, status, damp, retried = False, 0, np.inf, 'max_iter', 0.0, False

    def small(d):
        # the decrement is the gain a full Newton step would buy; below this it is rounding noise
        # in an objective of this size (a weighted fit can have a log-likelihood in the millions)
        return d < max(tol, 1e-13 * abs(obj))

    for n_iter in range(1, max_iter + 1):
        grad, info = _grad_info(T, H, Y, w_eff, linpred(T, H, beta, active), active)
        grad = grad - pen * beta
        info = info + np.diag(pen)
        diag = np.diag(info)
        # Newton with three guards, none of which changes where a well-posed fit ends up.
        # (1) No single coefficient moves more than `max_step` in one iteration.  (2) A step is
        # taken only if it does not lower the objective; if no fraction of it qualifies the
        # step is refused, never taken anyway.  (3) When the information is not positive
        # definite, or a step is refused, the system is damped (Levenberg) and tried again.
        # A site with a handful of events is what needs these: one overshoot of its intercept
        # sends every fitted probability there to zero, the information for it vanishes, and an
        # unguarded Newton step then throws the intercept out by many orders of magnitude.
        moved = False
        while damp <= 1e8:
            try:
                lifted = info if damp == 0.0 else info + np.diag(damp * (diag + diag.mean()))
                step = linalg.cho_solve(linalg.cho_factor(lifted), grad)
            except linalg.LinAlgError:
                damp = max(10.0 * damp, 1e-8)
                continue
            dec = 0.5 * float(grad @ step)
            if small(dec):
                break
            biggest = float(np.abs(step).max())
            if biggest > max_step:
                step = step * (max_step / biggest)
            t = 1.0
            for _ in range(30):
                cand = beta + t * step
                cand_obj = objective(cand)
                if cand_obj >= obj - 1e-12 * abs(obj):
                    moved = True
                    break
                t *= 0.5
            if moved:
                beta, obj = cand, cand_obj
                damp = damp / 10.0 if damp > 1e-9 else 0.0
                break
            damp = max(10.0 * damp, 1e-8)
        if moved:
            retried = False
            continue
        # No step was taken.  Whether this is the maximum is asked of the UNDAMPED system: damping
        # only helps reach a stationary point, it must not decide what is found there.
        try:
            dec = 0.5 * float(grad @ linalg.cho_solve(linalg.cho_factor(info), grad))
        except linalg.LinAlgError:
            status = 'singular'
            break
        if small(dec):
            converged, status = True, 'converged'
            break
        if damp == 0.0 or damp > 1e8 or retried:
            status = 'stalled'           # a step exists on paper but no fraction of it helps
            break
        damp, retried = 0.0, True        # damping found nothing; give the undamped step one try
    grad, info = _grad_info(T, H, Y, w_eff, linpred(T, H, beta, active), active)
    if status == 'singular' and raise_on_singular:
        raise linalg.LinAlgError(
            'information matrix is not positive definite at the stationary point: the design has '
            'aliased columns or a separated direction; use aliased_columns() and fit_estimable()')
    return {
        'beta': beta, 'active': active, 'p_t': p_t, 'p_h': p_h,
        'll': loglik(linpred(T, H, beta, active), Y, w_eff),
        'info': info + np.diag(pen), 'info_unpenalised': info,
        'grad_max': float(np.abs(grad - pen * beta).max()),
        'decrement': dec, 'n_iter': n_iter, 'converged': converged, 'status': status,
        'n_cells': int((w_eff > 0).sum()), 'n_events': float((Y * (w_eff > 0)).sum()),
        'ridge': float(ridge),
    }


def flat_direction(T, H, Y, res, w=None, move=5.0):
    """Is the likelihood flat along the fit's weakest direction?

    Moves `move` units (in the largest-loading slope) each way along the direction of least
    information and reports the smaller loss of log-likelihood.  An identified direction loses
    0.5 * information * move^2; a separated one loses nothing however far it is pushed.  The
    threshold is 1e-6 log-likelihood units, scaled up for objectives above 1e5 in size.
    """
    T = np.asarray(T, dtype=np.float64)
    H = np.asarray(H, dtype=np.float64)
    Yc, w_eff, active = _cell_weights(Y, w)
    p = res['p_t'] + res['p_h']
    info = res['info']
    # two candidates: the most collinear direction (unit-diagonal scaling) and the direction
    # with least information outright once the site intercepts are profiled out.  A separated
    # combination of near-collinear columns shows up in the first, a separated sparse column
    # that is collinear with nothing only in the second.
    candidates = [weakest_direction(info, p)]
    if p:
        back = linalg.solve(info[p:, p:], info[p:, :p], assume_a='pos')
        ev, vec = np.linalg.eigh(info[:p, :p] - info[:p, p:] @ back)
        v = np.concatenate([vec[:, 0], -back @ vec[:, 0]])
        candidates.append((float(ev[0]), v / np.abs(v[:p]).max()))
    base = loglik(linpred(T, H, res['beta'], active), Yc, w_eff)
    best = None
    for min_eig, v in candidates:
        loss = min(base - loglik(linpred(T, H, res['beta'] + s * move * v, active), Yc, w_eff)
                   for s in (1.0, -1.0))
        if best is None or loss < best[3]:
            best = (loss < 1e-6 * max(1.0, abs(base) / 1e5), v, min_eig, float(loss))
    return best


def fit_estimable(T, H, Y, names, w=None, max_drop=12, **kw):
    """Maximum likelihood on the game columns for which a maximum exists.

    Fits; if the information goes singular, or the fit converges while the likelihood is still
    flat along its weakest direction (quasi-complete separation: some combination of columns is
    non-constant only on rows without an event, so its coefficient runs to infinity), the game
    column loading most heavily on that direction is removed and the fit repeated.  Every
    removal is returned with the direction it came from and the number of rows on which that
    direction departs from its usual value, so the reader can see what was not estimable and why.

    Only a GAME column is ever removed.  If the weak direction belongs to a site intercept or to
    the history inputs, deleting game columns would not repair it and would quietly change the
    model, so that case raises and names the parameter.

    Returns (fit, kept column positions, list of removals).
    """
    T = np.ascontiguousarray(T, dtype=np.float64)
    cols = np.arange(T.shape[1])
    event_game = np.asarray(Y).sum(1) > 0
    removed = []
    while True:
        res = fit(T[:, cols], H, Y, w=w, raise_on_singular=False, **kw)
        n_slopes = len(cols) + res['p_h']
        if res['status'] == 'converged':
            flat, v, min_eig, loss = flat_direction(T[:, cols], H, Y, res, w=w)
            if not flat:
                return res, cols, removed
        else:
            min_eig, v = weakest_direction(res['info'], n_slopes)
            loss = float('nan')
        # which parameter owns the direction: compare loadings on a common footing
        d = np.sqrt(np.diag(res['info']))
        raw = np.linalg.eigh(res['info'] / np.outer(np.where(d > 0, d, 1.0), np.where(d > 0, d, 1.0)))[1][:, 0]
        owner = int(np.argmax(np.abs(raw))) if res['status'] != 'converged' else int(np.argmax(np.abs(v[:n_slopes])))
        if owner >= len(cols):
            what = ('history input %d' % (owner - len(cols)) if owner < n_slopes
                    else 'the intercept of site %d' % np.where(res['active'])[0][owner - n_slopes])
            raise linalg.LinAlgError('the fit is not estimable along %s (fit status %s); removing game columns '
                                     'cannot repair that' % (what, res['status']))
        if len(cols) == 0 or len(removed) >= max_drop:
            raise linalg.LinAlgError('no estimable design found after %d removals' % len(removed))
        load = np.abs(v[:len(cols)])
        j = int(np.argmax(load))
        z = T[:, cols] @ v[:len(cols)]
        z = z - np.median(z)
        departs = np.abs(z) > 1e-6 * max(1.0, float(np.abs(z).max()))
        removed.append({
            'name': names[cols[j]], 'index': int(cols[j]), 'fit_status': res['status'],
            'min_scaled_eigenvalue': min_eig, 'loglik_lost_moving_5_units': loss,
            'loadings': {names[cols[k]]: float(v[k]) for k in np.argsort(-load)[:4]},
            'rows_where_direction_departs': int(departs.sum()),
            'event_games_among_them': int(event_game[departs].sum())})
        cols = np.delete(cols, j)


def _scores_at(T, H, Y, w_eff, beta, active):
    r = (Y - _sigmoid(linpred(T, H, beta, active))) * w_eff
    return np.hstack([T * r.sum(1)[:, None], np.einsum('gs,gsk->gk', r, H), r[:, active]])


def game_scores(T, H, Y, res, w=None):
    """Per-game score contributions (n, p): the sum over a game's cells of x * (y - mu) * w."""
    T = np.asarray(T, dtype=np.float64)
    H = np.asarray(H, dtype=np.float64)
    Y, w_eff, active = _cell_weights(Y, w)
    if not np.array_equal(active, res['active']):
        raise ValueError('active sites differ from the fit these scores are meant for')
    return _scores_at(T, H, Y, w_eff, res['beta'], active)


def _cluster_totals(scores, cluster):
    _, inv = np.unique(np.asarray(cluster), return_inverse=True)
    tot = np.zeros((int(inv.max()) + 1, scores.shape[1]))
    np.add.at(tot, inv, scores)
    return tot


def cluster_score_test(T, H, Y, res_null, null_cols, cluster, w=None, n_flip=9999, seed=0):
    """Cluster-robust score test that the T columns NOT in `null_cols` have zero coefficients,
    with a sign-flip reference distribution.

    `res_null` is the fit on T[:, null_cols] (which may have no columns at all).  Scores and
    information of the FULL model are evaluated at that restricted estimate, the tested block is
    projected off the nuisance block to give one efficient score vector e_c per cluster, and

        LM = (sum_c e_c)' [sum_c e_c e_c']^-1 (sum_c e_c).

    Two references are returned.  `p_chi2` is the asymptotic chi-square on q degrees of freedom.
    `p_flip` multiplies every cluster's e_c by an independent random sign and recomputes LM:
    under the null a cluster's efficient score is as likely to point one way as the other, so
    this needs no chi-square approximation and does not degrade when q is large next to the
    number of clusters, which is where the Wald test fails (see test_glm_core.py, part 2).
    """
    T = np.ascontiguousarray(T, dtype=np.float64)
    H = np.ascontiguousarray(H, dtype=np.float64)
    Y, w_eff, active = _cell_weights(Y, w)
    if not np.array_equal(active, res_null['active']):
        raise ValueError('active sites differ from the restricted fit')
    p_t, p_h = T.shape[1], H.shape[2]
    null_cols = np.asarray(null_cols, dtype=int)
    tested = np.setdiff1d(np.arange(p_t), null_cols)
    if len(null_cols) != res_null['p_t']:
        raise ValueError('null_cols does not match the restricted fit')
    beta = np.zeros(p_t + p_h + int(active.sum()))
    beta[null_cols] = res_null['beta'][:len(null_cols)]
    beta[p_t:] = res_null['beta'][len(null_cols):]
    _, info = _grad_info(T, H, Y, w_eff, linpred(T, H, beta, active), active)
    tot = _cluster_totals(_scores_at(T, H, Y, w_eff, beta, active), cluster)
    nuis = np.setdiff1d(np.arange(len(beta)), tested)
    proj = linalg.solve(info[np.ix_(nuis, nuis)], info[np.ix_(nuis, tested)], assume_a='pos')
    eff = tot[:, tested] - tot[:, nuis] @ proj
    n_clusters, q = eff.shape
    gram = eff.T @ eff
    scale = np.sqrt(np.diag(gram))
    if (scale == 0).any() or np.linalg.eigvalsh(gram / np.outer(scale, scale))[0] < 1e-10:
        raise linalg.LinAlgError('the tested block is rank-deficient given the nuisance block: a tested column '
                                 'is constant or a combination of the others on these rows')
    chol = linalg.cholesky(gram, lower=True)
    z = linalg.solve_triangular(chol, eff.T, lower=True).T
    stat = float(((z.sum(0)) ** 2).sum())
    rng = np.random.default_rng(seed)
    exceed, done = 0, 0
    while done < n_flip:
        m = min(2000, n_flip - done)
        signs = rng.integers(0, 2, size=(m, n_clusters)).astype(np.float64) * 2.0 - 1.0
        exceed += int((((signs @ z) ** 2).sum(1) >= stat).sum())
        done += m
    return {'stat': stat, 'df': int(q), 'n_clusters': int(n_clusters),
            'p_chi2': float(stats.chi2.sf(stat, q)),
            'log10p_chi2': float(stats.chi2.logsf(stat, q) / LOG10),
            'p_flip': (1.0 + exceed) / (n_flip + 1.0), 'n_flip': int(n_flip),
            'nuisance_score_max': float(np.abs(tot[:, nuis].sum(0)).max())}


def cov_model(res):
    """Inverse information.  Only meaningful for an unweighted, unpenalised fit."""
    return linalg.inv(res['info'])


def cov_cluster(res, scores, cluster):
    """Cluster-robust sandwich, bread = inverse information, meat = sum of outer products of
    per-cluster score totals, with the usual G/(G-1) * (N-1)/(N-p) finite-sample factor."""
    tot = _cluster_totals(scores, cluster)
    n_clusters, p = tot.shape
    n = res['n_cells']
    meat = (tot.T @ tot) * (n_clusters / (n_clusters - 1.0)) * ((n - 1.0) / (n - p))
    bread = linalg.inv(res['info'])
    return bread @ meat @ bread, n_clusters


def wald(beta, cov, idx, n_clusters=None):
    """Joint test that beta[idx] = 0.

    Always returns the chi-square version.  With `n_clusters` it also returns the adjusted Wald
    F of Korn and Graubard, F = W/q * (G - q)/(G - 1) on (q, G - q) degrees of freedom, which is
    the one to read when q is not small next to the number of clusters: a cluster-robust
    covariance has at most G - 1 degrees of freedom and the chi-square reference ignores that.
    """
    idx = np.asarray(idx)
    b = beta[idx]
    stat = float(b @ linalg.solve(cov[np.ix_(idx, idx)], b, assume_a='pos'))
    q = int(len(idx))
    out = {'stat': stat, 'df': q, 'p_chi2': float(stats.chi2.sf(stat, q)),
           'log10p_chi2': float(stats.chi2.logsf(stat, q) / LOG10)}
    if n_clusters is not None and n_clusters > q:
        f_stat = stat / q * (n_clusters - q) / (n_clusters - 1.0)
        out.update({'F': float(f_stat), 'df1': q, 'df2': int(n_clusters - q),
                    'p_F': float(stats.f.sf(f_stat, q, n_clusters - q)),
                    'log10p_F': float(stats.f.logsf(f_stat, q, n_clusters - q) / LOG10)})
    return out


def lrt(ll_full, ll_reduced, df):
    stat = 2.0 * (ll_full - ll_reduced)
    return {'stat': float(stat), 'df': int(df), 'p_chi2': float(stats.chi2.sf(stat, df)),
            'log10p_chi2': float(stats.chi2.logsf(stat, df) / LOG10)}


def standardise(T_fit, T_all):
    """Centre and scale by the fitting rows, ddof 0, constant columns left unscaled: the same
    convention as sklearn's StandardScaler, in float64."""
    T_fit = np.asarray(T_fit, dtype=np.float64)
    mean, sd = T_fit.mean(0), T_fit.std(0)
    sd = np.where(sd > 0, sd, 1.0)
    return (np.asarray(T_all, dtype=np.float64) - mean) / sd, mean, sd


def aliased_columns(T, names, tol=1e-6, near=1e-3):
    """Sequential rank check of the game block against the site intercepts.

    Walks the columns in the order given and keeps a column only if, after centring, it is not
    in the span of the columns already kept.  Earlier columns therefore win, the outcome is
    deterministic, and each dropped column is reported with the exact combination that
    reproduces it.  Centring is what makes a constant column count as aliased, since the site
    intercepts already span the constant.

    Returns (kept_idx, dropped, near_aliased).  `near_aliased` lists kept columns whose
    unexplained share of standard deviation is below `near`: identified, but barely.
    """
    T = np.asarray(T, dtype=np.float64)
    n, p = T.shape
    X = T - T.mean(0)
    norm = np.sqrt((X * X).sum(0))
    basis = np.zeros((n, 0))
    kept, dropped, near_aliased = [], [], []
    for j in range(p):
        if norm[j] <= tol * max(1.0, np.abs(T[:, j]).max()) * np.sqrt(n):
            dropped.append({'name': names[j], 'index': j, 'reason': 'constant', 'terms': {},
                            'unexplained': 0.0})
            continue
        x = X[:, j] / norm[j]
        resid = x - basis @ (basis.T @ x)
        resid = resid - basis @ (basis.T @ resid)
        share = float(np.sqrt(resid @ resid))
        if share < tol:
            design = np.column_stack([np.ones(n), T[:, kept]])
            coef = linalg.lstsq(design, T[:, j])[0]
            scale = np.concatenate([[1.0], T[:, kept].std(0)]) / max(T[:, j].std(), 1e-300)
            terms = {('const' if k == 0 else names[kept[k - 1]]): float(c)
                     for k, c in enumerate(coef) if k > 0 and abs(c * scale[k]) > 1e-6}
            dropped.append({'name': names[j], 'index': j, 'reason': 'linear combination',
                            'terms': terms, 'unexplained': share})
            continue
        if share < near:
            near_aliased.append({'name': names[j], 'index': j, 'unexplained': share})
        basis = np.column_stack([basis, resid / share])
        kept.append(j)
    return np.array(kept, dtype=int), dropped, near_aliased
