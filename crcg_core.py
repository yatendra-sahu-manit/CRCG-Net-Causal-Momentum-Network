"""crcg_core.py - data-independent functions of CRCG-Net v3.

Everything here is pure (no notebook globals), so it can run in parallel worker
processes (joblib/loky) on Windows, Linux and Kaggle.
"""
import math
import numpy as np
import torch
from scipy import stats as sstats
from scipy.special import logsumexp

ANN = 52.0


# ----------------------------------------------------------------- statistics helpers
def sharpe(r):
    r = np.asarray(r, dtype=float)
    return float(r.mean() / (r.std() + 1e-12) * np.sqrt(ANN)) if len(r) > 2 else float("nan")


def bh_reject(p, q=0.05):
    """Benjamini-Hochberg: boolean array of rejected hypotheses."""
    p = np.asarray(p, dtype=float)
    m = len(p)
    if m == 0:
        return np.zeros(0, bool)
    order = np.argsort(p)
    passed = p[order] <= q * np.arange(1, m + 1) / m
    k = np.max(np.where(passed)[0]) + 1 if passed.any() else 0
    rej = np.zeros(m, bool)
    rej[order[:k]] = True
    return rej


def holm_adjust(p):
    """Holm-Bonferroni adjusted p-values (family-wise error control)."""
    p = np.asarray(p, dtype=float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (m - rank) * p[i]))
        adj[i] = run
    return adj


def top_pcs(X, k=5):
    Xs = (X - X.mean(0)) / (X.std(0) + 1e-8)
    U, S, _ = np.linalg.svd(Xs, full_matrices=False)
    k = min(k, U.shape[1])
    return U[:, :k] * S[:k]


def partial_corr_test(y1, y2, Z):
    """Partial correlation of y1, y2 given Z; returns (r, p, Cinelli-Hazlett robustness value)."""
    Z = np.column_stack([np.ones(len(y1)), Z]) if Z is not None and np.size(Z) else np.ones((len(y1), 1))
    e1 = y1 - Z @ np.linalg.lstsq(Z, y1, rcond=None)[0]
    e2 = y2 - Z @ np.linalg.lstsq(Z, y2, rcond=None)[0]
    r = float(e1 @ e2 / (np.sqrt((e1 @ e1) * (e2 @ e2)) + 1e-12))
    df = len(y1) - Z.shape[1] - 1
    t = r * np.sqrt(df / max(1 - r ** 2, 1e-12))
    p = 2 * sstats.t.sf(abs(t), df)
    f = abs(t) / np.sqrt(df)
    rv = 0.5 * (np.sqrt(f ** 4 + 4 * f ** 2) - f ** 2)
    return r, float(p), float(rv)


def lagged_ci_generic(X0, X1, C, q=0.05):
    """Directed lagged CI test: j at t -> i at t+1 given x_i,t, top-5 PCs at t and controls.
    Returns signed partial correlations where BH-significant (else 0); M[j, i]."""
    n_ = X0.shape[1]
    pcs = top_pcs(X0, 5)
    P_ = np.ones((n_, n_))
    r_ = np.zeros((n_, n_))
    for i in range(n_):
        Z = np.column_stack([np.ones(len(X0)), X0[:, i], pcs, C])
        ry = X1[:, i] - Z @ np.linalg.lstsq(Z, X1[:, i], rcond=None)[0]
        RX = X0 - Z @ np.linalg.lstsq(Z, X0, rcond=None)[0]
        df = len(X0) - Z.shape[1] - 1
        r = (RX * ry[:, None]).sum(0) / (np.sqrt((RX ** 2).sum(0) * (ry ** 2).sum()) + 1e-12)
        tt = r * np.sqrt(df / np.clip(1 - r ** 2, 1e-12, None))
        P_[:, i] = 2 * sstats.t.sf(np.abs(tt), df)
        r_[:, i] = r
    np.fill_diagonal(P_, 1.0)
    off = ~np.eye(n_, dtype=bool)
    rej = np.zeros((n_, n_), bool)
    rej[off] = bh_reject(P_[off], q)
    return r_ * rej


# ----------------------------------------------------------------- regime model (HMM)
def build_emissions(Rm, avail, corr_win=13):
    """Market-wide regime features at t using data up to t only."""
    T, _ = Rm.shape
    E = np.zeros((T, 4))
    for t in range(T):
        a = avail[t]
        x = Rm[t, a]
        if a.sum() >= 4:
            E[t, 0] = x.std()
            E[t, 1] = np.subtract(*np.percentile(x, [75, 25]))
            E[t, 2] = x.mean()
            if t >= corr_win:
                blk = Rm[t - corr_win + 1:t + 1][:, a]
                with np.errstate(invalid="ignore", divide="ignore"):
                    c = np.corrcoef(blk.T)
                E[t, 3] = np.nanmean(c[np.triu_indices_from(c, 1)])
    E[:, 0] = np.log(E[:, 0] + 1e-4)
    E[:, 1] = np.log(E[:, 1] + 1e-4)
    return np.nan_to_num(E)


def fit_hmm(E_train, K, seed=0):
    """Gaussian HMM (diag), 3 restarts; states sorted by volatility (1 = calm ... K = crisis)."""
    if K == 1:
        return None
    import logging
    logging.getLogger("hmmlearn").setLevel(logging.ERROR)
    from hmmlearn.hmm import GaussianHMM
    best, best_ll = None, -np.inf
    for r in range(3):
        try:
            m = GaussianHMM(n_components=K, covariance_type="diag", n_iter=300, min_covar=1e-3,
                            random_state=seed + 17 * r)
            m.fit(E_train)
            ll = m.score(E_train)
            if ll > best_ll:
                best, best_ll = m, ll
        except Exception:
            pass
    if best is None:
        raise RuntimeError("HMM fit failed in all restarts")
    order = np.argsort(best.means_[:, 0])
    cov = best.covars_
    cov = np.array([np.diag(c) for c in cov]) if cov.ndim == 3 else cov
    return dict(pi=best.startprob_[order], A=best.transmat_[order][:, order],
                mu=best.means_[order], var=cov[order])


def hmm_filter(E, prm, K):
    """Causal forward filter gamma_t = P(z_t | e_1..e_t)."""
    T = E.shape[0]
    if prm is None or K == 1:
        return np.ones((T, 1))
    mu, var = prm["mu"], prm["var"]
    le = -0.5 * (((E[:, None, :] - mu[None]) ** 2) / var[None] + np.log(2 * np.pi * var[None])).sum(-1)
    logA = np.log(prm["A"] + 1e-12)
    la = np.zeros((T, K))
    la[0] = np.log(prm["pi"] + 1e-12) + le[0]
    la[0] -= logsumexp(la[0])
    for t in range(1, T):
        la[t] = logsumexp(la[t - 1][:, None] + logA, axis=0) + le[t]
        la[t] -= logsumexp(la[t])
    return np.exp(la)


# ----------------------------------------------------------------- SVAR + DAGMA
def standardize_w(X, w):
    m = (w[:, None] * X).sum(0)
    s = np.sqrt((w[:, None] * (X - m) ** 2).sum(0)) + 1e-8
    return (X - m) / s


def dagma_h(W, s):
    """DAGMA log-det acyclicity: h_s(W) = -log det(sI - W o W) + N log s (Bello et al. 2022)."""
    n = W.shape[0]
    M = s * torch.eye(n, dtype=W.dtype, device=W.device) - W * W
    sign, logdet = torch.linalg.slogdet(M)
    return -logdet + n * math.log(s), sign


def svar_dagma(X, Xl, C, w, lam1=0.05, use_ctrl=True, seed=0,
               mus=(1.0, 0.1, 0.01, 0.001), s_vals=(1.0, 0.9, 0.8, 0.7), iters=(400, 400, 400, 1200),
               lr=3e-3):
    """Weighted linear SVAR x_t = W'x_t + A'x_{t-1} + B'c_t + e with the DAGMA penalty on W.
    X, Xl: (n, N) standardized current / lagged returns; C: (n, c); w: (n,) weights summing to 1.
    Returns W (contemporaneous, zero diagonal) and A (lagged), A[j, i] = effect of x_{j,t-1} on x_{i,t}."""
    torch.manual_seed(seed)
    dt = torch.float64
    X = torch.tensor(X, dtype=dt)
    Xl = torch.tensor(Xl, dtype=dt)
    C = torch.tensor(C if use_ctrl else np.zeros((len(X), 1)), dtype=dt)
    w = torch.tensor(w, dtype=dt)[:, None]
    n = X.shape[1]
    offdiag = 1 - torch.eye(n, dtype=dt)
    W = torch.zeros(n, n, dtype=dt, requires_grad=True)
    A = torch.zeros(n, n, dtype=dt, requires_grad=True)
    B = torch.zeros(C.shape[1], n, dtype=dt, requires_grad=True)
    for mu, s, it in zip(mus, s_vals, iters):
        opt = torch.optim.Adam([W, A, B], lr=lr, betas=(0.99, 0.999))
        good = [p.detach().clone() for p in (W, A, B)]
        cur_lr = lr
        for i in range(it):
            Wm = W * offdiag
            res = X - X @ Wm - Xl @ A - C @ B
            score = 0.5 * (w * res ** 2).sum()
            l1 = lam1 * (Wm.abs().sum() + A.abs().sum())
            hv, sign = dagma_h(Wm, s)
            if sign <= 0 or hv.item() < -1e-6 or not torch.isfinite(hv):
                with torch.no_grad():
                    for p, g in zip((W, A, B), good):
                        p.copy_(g)
                cur_lr *= 0.5
                for gr in opt.param_groups:
                    gr["lr"] = cur_lr
                if cur_lr < 1e-6:
                    break
                continue
            obj = mu * (score + l1) + hv
            opt.zero_grad()
            obj.backward()
            opt.step()
            if i % 50 == 0:
                good = [p.detach().clone() for p in (W, A, B)]
    return (W * offdiag).detach().numpy(), A.detach().numpy()


def is_dag(W, thr=0.3):
    """Kahn topological sort on |W| > thr (0.3 = DAGMA default w_threshold)."""
    adj = (np.abs(W) > thr).astype(int)
    indeg = adj.sum(0)
    q = list(np.where(indeg == 0)[0])
    seen = 0
    while q:
        v = q.pop()
        seen += 1
        for u in np.where(adj[v])[0]:
            adj[v, u] = 0
            indeg[u] -= 1
            if indeg[u] == 0:
                q.append(u)
    return seen == W.shape[0]


def block_bootstrap_idx(n, block, rng):
    starts = rng.integers(0, max(1, n - block), size=int(np.ceil(n / block)))
    return np.concatenate([np.arange(s, s + block) for s in starts])[:n]


def svar_boot_job(Xc, Xl, C, wk, boot_seed, lam1, use_ctrl, fit_seed):
    """One (bootstrap) SVAR-DAGMA fit; boot_seed=None means the full sample. Worker-safe."""
    torch.set_num_threads(1)
    n = len(Xc)
    if boot_seed is None:
        idx = np.arange(n)
    else:
        idx = block_bootstrap_idx(n, 26, np.random.default_rng(boot_seed))
    wb = wk[idx] / wk[idx].sum()
    W, A = svar_dagma(standardize_w(Xc[idx], wb), standardize_w(Xl[idx], wb),
                      standardize_w(C[idx], wb), wb, lam1=lam1, use_ctrl=use_ctrl, seed=fit_seed)
    np.fill_diagonal(A, 0.0)
    return A, is_dag(W)


# ----------------------------------------------------------------- synthetic ground truth
def simulate_regime_svar(N=48, T=1300, K=3, rho=0.3, seed=0, p_stay=0.98, deg=2.0, lag_density=0.05):
    rng = np.random.default_rng(seed)
    cls = np.repeat(np.arange(4), N // 4)
    P_tr = np.full((K, K), (1 - p_stay) / (K - 1))
    np.fill_diagonal(P_tr, p_stay)
    z = np.zeros(T, int)
    for t in range(1, T):
        z[t] = rng.choice(K, p=P_tr[z[t - 1]])
    vol_mult = np.linspace(1.0, 2.5, K)
    Wt, At = [], []
    for k in range(K):
        perm = rng.permutation(N)
        W = np.zeros((N, N))
        p_edge = deg / (N - 1)
        for a in range(N):
            for b in range(a + 1, N):
                if rng.random() < p_edge:
                    W[perm[a], perm[b]] = rng.choice([-1, 1]) * rng.uniform(0.1, 0.4)
        A = (rng.random((N, N)) < lag_density) * rng.choice([-1, 1], (N, N)) * rng.uniform(0.05, 0.3, (N, N))
        np.fill_diagonal(A, rng.uniform(0.03, 0.12, N))
        M = np.linalg.inv(np.eye(N) - W.T) @ A.T
        sr = max(abs(np.linalg.eigvals(M)))
        if sr > 0.8:
            A *= 0.8 / sr
        Wt.append(W)
        At.append(A)
    load = rho * (0.5 + rng.random(N)) * np.array([1.0, -0.6, 0.4, 0.8])[cls]
    X = np.zeros((T, N))
    f = rng.standard_normal(T)
    base_vol = 0.02 * (0.6 + 0.8 * rng.random(N))
    for t in range(1, T):
        k = z[t]
        eps = rng.standard_t(4, N) / np.sqrt(2.0) * vol_mult[k]
        u = At[k].T @ (X[t - 1] / base_vol) + load * f[t] * vol_mult[k] + eps
        X[t] = np.linalg.solve(np.eye(N) - Wt[k].T, u) * base_vol
    ctrl = np.column_stack([f + 0.5 * rng.standard_normal(T), rng.standard_normal(T)])
    return dict(X=X, W=np.array(Wt), A=np.array(At), z=z, ctrl=ctrl, cls=cls)


def f1_shd(est, true):
    off = ~np.eye(true.shape[0], dtype=bool)
    e, t_ = (est != 0) & off, (true != 0) & off
    tp = (e & t_).sum()
    fp = (e & ~t_).sum()
    fn = (~e & t_).sum()
    return 2 * tp / max(2 * tp + fp + fn, 1), int(fp + fn)


def spill_sharpe(Xtr, M_t):
    """Spillover-only signal s_t = sign(x_t @ M_t), equal-weight, earns x_{t+1}."""
    s = np.sign(np.einsum("tj,tji->ti", Xtr[:-1], M_t[:-1]))
    return sharpe((s * Xtr[1:]).mean(1))


def synthetic_one(rho, seed, lam1=0.05, edge_thresh=0.10):
    """One synthetic replication: graph recovery (F1/SHD), regime ARI and oracle-gap Sharpe."""
    torch.set_num_threads(1)
    from sklearn.linear_model import LassoLarsIC
    from sklearn.metrics import adjusted_rand_score
    sim = simulate_regime_svar(N=48, T=1300, K=3, rho=rho, seed=1000 + seed)
    X, z, C = sim["X"], sim["z"], sim["ctrl"]
    T_, n_ = X.shape
    cut = int(0.7 * T_)
    off = 1 - np.eye(n_)
    At = sim["A"] * off[None]
    Xe, Ce = X[:cut], C[:cut]
    X0, X1 = Xe[:-1], Xe[1:]
    est = {}
    cc = np.corrcoef(np.column_stack([X0, X1]).T)[:n_, n_:]
    est["Lagged correlation"] = cc * (np.abs(cc) > 0.1) * off
    Zs0 = (X0 - X0.mean(0)) / X0.std(0)
    lasso = np.zeros((n_, n_))
    for i in range(n_):
        y = (X1[:, i] - X1[:, i].mean()) / X1[:, i].std()
        lasso[:, i] = LassoLarsIC(criterion="bic").fit(Zs0, y).coef_
    est["VAR-Lasso (Granger)"] = lasso * off
    est["CI test (partial corr, BH)"] = lagged_ci_generic(X0, X1, Ce[1:]) * off
    w1 = np.ones(cut - 1) / (cut - 1)
    _, Ap = svar_dagma(standardize_w(X1, w1), standardize_w(X0, w1), standardize_w(Ce[1:], w1), w1,
                       lam1=lam1, seed=seed)
    est["SVAR-DAGMA pooled"] = Ap * (np.abs(Ap) > edge_thresh) * off
    av = np.ones_like(X, bool)
    E = build_emissions(X, av)
    mu_, sd_ = E[:cut].mean(0), E[:cut].std(0) + 1e-8
    prm = fit_hmm((E[:cut] - mu_) / sd_, 3, seed=seed)
    gam = hmm_filter((E - mu_) / sd_, prm, 3)
    Ak = []
    for k in range(3):
        wk = gam[1:cut, k] + 1e-6
        wk = wk / wk.sum()
        _, A_ = svar_dagma(standardize_w(X1, wk), standardize_w(X0, wk), standardize_w(Ce[1:], wk), wk,
                           lam1=lam1, seed=seed)
        Ak.append(A_ * (np.abs(A_) > edge_thresh) * off)
    Ak = np.array(Ak)
    Xtr = X[cut:]
    sr_true = spill_sharpe(Xtr, At[z[cut:]])
    rows = []
    for name, M in est.items():
        f1s = [f1_shd(M, At[k]) for k in range(3)]
        rows.append(dict(method=name, rho=rho, seed=seed, F1=np.mean([a for a, _ in f1s]),
                         SHD=np.mean([b for _, b in f1s]), ARI=np.nan,
                         oracle_gap=sr_true - spill_sharpe(Xtr, np.repeat(M[None], len(Xtr), 0))))
    f1s = [f1_shd(Ak[k], At[k]) for k in range(3)]
    Mt = np.einsum("tk,kji->tji", gam[cut:], Ak)
    rows.append(dict(method="SVAR-DAGMA regime-weighted", rho=rho, seed=seed, F1=np.mean([a for a, _ in f1s]),
                     SHD=np.mean([b for _, b in f1s]), ARI=adjusted_rand_score(z[:cut], gam[:cut].argmax(1)),
                     oracle_gap=sr_true - spill_sharpe(Xtr, Mt)))
    return rows
