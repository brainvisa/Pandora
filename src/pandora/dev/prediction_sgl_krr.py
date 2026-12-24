"""
Two-stage prediction on Pandora features X (n subjects, R regions, m columns).

    STAGE 1  Sparse Group Lasso (SGL) on the standardized entries Z[i, r, j]:
                 groups   = regions (the m features of region r form ONE group)
                 sparsity = individual (region, feature) entries inside a group
             objective (T targets, B in R^{R x m x T}):
                 1/(2n) ||Y - Z B||_F^2
                 + lambda * (1-alpha) * sqrt(m*T) * sum_r ||B_r||_F      (regions)
                 + lambda * alpha * ||B||_1                              (entries)
             alpha = 1 -> lasso ; alpha = 0 -> group lasso.
             multioutput=True : ONE common support for all targets (the group
             norm is taken over features AND targets, like a multitask SGL);
             multioutput=False: one SGL per target.
             Solver: FISTA with adaptive restart, on an ACTIVE SET of regions,
             warm-started along a lambda path, KKT check on the discarded
             regions (no external dependency).
             (alpha, lambda) are chosen by an internal family-aware CV on the
             training set (mean R2 over targets, optional one-SE rule).

    STAGE 2  Kernel ridge regression on the selected entries:
               flat=False (default): per-region FINGERPRINT kernel. For every
                   region with enough selected features, the kernel is built on
                   its selected features only; the kernels are averaged over
                   regions (invalid regions skipped pairwise);
               flat=True : Gram matrix of the flattened selected entries.
             Optional: weight_power > 0 scales every selected entry by
             (|coef| / max|coef|)^weight_power (SGL-weighted kernel).
             The "support level" (how far along the lambda path the support is
             taken: support_offsets) is an inner-CV hyper-parameter, like
             gamma and the KRR lambda.

NO LEAKAGE: stages 1 and 2 use the targets, so they are re-fitted inside every
OUTER training set (feature standardization too: training statistics only).
The covariates are regressed out of the targets on the training set first.
The inner KRR CV reuses the outer-train support: the selection of the support
level / gamma / lambda is therefore slightly optimistic (the inner validation
targets were seen by SGL), but the OUTER estimate stays unbiased.

Outputs in conf['save_dir']/prediction/<study>/<conf['name']>/ :
    <stem>_results.csv   ('krr' and 'sgl' rows: SGL's own predictions)
    <stem>_predictions.npz, _parameters.csv, _permutation.csv,
    figures/<stem>_results_per_target.png, _region_frequency.png,
    _feature_frequency.png
"""
import os
import time
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import RepeatedKFold
from sklearn.utils import check_random_state

from pandora.core import config
from pandora.core import helpers
from pandora.core import inout
from pandora.core import kernels as kern

NB_PROC = max(1, int(os.cpu_count() / 4))
NONLINEAR_KERNELS = ('rbf', 'sigmoid')
VALID_POOLINGS = (None, 'rms', 'pos', 'neg', 'relu_pos', 'relu_neg')
SEL_KEYS = ('alpha', 'sgl_lambda', 'level', 'gamma', 'lambda',
            'n_regions', 'n_entries', 'inner_r2')


# ============================================================
# DATA LOADING (demean, fractional whitening)  -- unchanged
# ============================================================

def canon_pooling(p):
    return None if (p is None or p == 'mean') else p


def should_demean(demean, pooling):
    if demean is True:
        return True
    if demean is None or demean is False:
        return False
    items = [demean] if isinstance(demean, str) else list(demean)
    return canon_pooling(pooling) in {canon_pooling(x) for x in items}


def demean_parcels(X):
    """Subtract, per subject and feature, the mean over parcels (NaN-aware)."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        mu = np.nanmean(X, axis=1, keepdims=True)
    mu = np.where(np.isfinite(mu), mu, 0.0)
    return (X - mu).astype(X.dtype, copy=False)


def load_inv_sqrt(conf, phenotype, mean_group='discovery'):
    mean = inout.read_matrix(conf, phenotype, 'mean', append=f'_{mean_group}',
                             template=True, ext='npz')
    return np.asarray(mean['inv_sqrt'], dtype=np.float64)


def _sym_power(S, e):
    S = 0.5 * (S + S.T)
    d, V = np.linalg.eigh(S)
    d = np.clip(d, max(d.max(), 1e-300) * 1e-12, None)
    return (V * d ** e) @ V.T


def inv_sqrt_power(S, p, m, n_regions=None):
    """W^-p = (W^-1/2)^(2p); S shape (m,), (m, m) or (R, m, m)."""
    S = np.asarray(S, dtype=np.float64)
    if S.shape[-1] != m:
        raise ValueError(f"'inv_sqrt' has shape {S.shape}, features have {m} modes.")
    if S.ndim == 1:
        return np.power(np.clip(S, max(S.max(), 1e-300) * 1e-12, None), 2 * p)
    if S.ndim == 2:
        return _sym_power(S, 2 * p)
    if S.ndim == 3:
        if n_regions is not None and S.shape[0] != n_regions:
            raise ValueError("'inv_sqrt' region count mismatch.")
        return np.stack([_sym_power(s, 2 * p) for s in S])
    raise ValueError(f"Unsupported 'inv_sqrt' shape {S.shape}.")


def apply_fractional(X, Wp):
    """X (n, R, m) @ W^-p along the mode axis; NaN regions stay NaN."""
    valid = np.isfinite(X).all(axis=2)
    X0 = np.nan_to_num(X)
    W = Wp.astype(X.dtype)
    if W.ndim == 1:
        Y = X0 * W
    elif W.ndim == 2:
        Y = X0 @ W
    else:
        Y = np.matmul(X0.transpose(1, 0, 2), W).transpose(1, 0, 2)
    Y = np.ascontiguousarray(Y, dtype=X.dtype)
    Y[~valid] = np.nan
    return Y


def load_features(conf, subjects, phenotype, pooling, demean, p, mean_group,
                  nb_processes):
    """-> float32 (n, R, m). Parcel mean removed if asked, then X W^-p."""
    pooling = canon_pooling(pooling)
    if pooling not in VALID_POOLINGS:
        raise ValueError(f"pooling={pooling!r}: use one of {VALID_POOLINGS} "
                         f"(sign-split composites are not supported here).")
    excl = helpers.get_exclude_labels(conf)
    raw = Parallel(n_jobs=nb_processes, prefer='processes')(
        delayed(kern.load_data)(conf, s, phenotype, 'features', excl,
                                rank=None, pca=None, pooling=pooling)
        for s in subjects)
    X = np.stack(raw).astype(np.float32)
    del raw
    if should_demean(demean, pooling):
        X = demean_parcels(X)
    if p != 0:
        S = load_inv_sqrt(conf, phenotype, mean_group)
        X = apply_fractional(X, inv_sqrt_power(S, p, X.shape[2], X.shape[1]))
    return X


def load_targets(conf, covariates, group, targets):
    beh = pd.read_csv(conf['prediction']['behavior'])
    phen = pd.read_csv(conf['prediction']['phenotypes'])
    beh['Subject'] = beh['Subject'].astype(str)
    phen['Subject'] = phen['Subject'].astype(str)
    extra = [c for c in list(covariates) + ([group] if group else [])
             if c not in beh.columns]
    df = beh.merge(phen[['Subject'] + extra], on='Subject', how='inner')
    df = df.drop_duplicates('Subject')
    if 'Sex' in df.columns and not pd.api.types.is_numeric_dtype(df['Sex']):
        df['Sex'] = df['Sex'].map({'F': 0, 'M': 1})
    excluded = {'Subject'} | set(covariates) | ({group} if group else set())
    if targets is None:
        targets = [c for c in beh.columns if c not in excluded]
    return df, list(targets)


# ============================================================
# CV SPLITTER, PERMUTATIONS, KERNEL PRE-PROCESSING  -- unchanged
# ============================================================

class RepeatedGroupKFold:
    """RepeatedKFold that keeps groups (families) whole; groups=None = sklearn."""

    def __init__(self, n_splits=10, n_repeats=5, random_state=None,
                 default_group=None):
        self.n_splits, self.n_repeats = n_splits, n_repeats
        self.random_state, self.default_group = random_state, default_group

    @staticmethod
    def _smallest(sizes, rng):
        c = np.flatnonzero(sizes == sizes.min())
        return int(c[0] if len(c) == 1 else rng.choice(c))

    def split(self, X, y=None, groups=None):
        if groups is None:
            yield from RepeatedKFold(n_splits=self.n_splits,
                                     n_repeats=self.n_repeats,
                                     random_state=self.random_state).split(X)
            return
        n = len(X)
        groups = np.asarray(groups).astype(str)
        unrel = (np.zeros(n, bool) if self.default_group is None
                 else groups == str(self.default_group))
        rel_idx, unrel_idx = np.flatnonzero(~unrel), np.flatnonzero(unrel)
        fams, inv, counts = np.unique(groups[rel_idx], return_inverse=True,
                                      return_counts=True)
        if len(fams) + len(unrel_idx) < self.n_splits:
            raise ValueError("Not enough families / subjects for the folds.")
        rng = check_random_state(self.random_state)
        for _ in range(self.n_repeats):
            fold = np.empty(n, dtype=int)
            sizes = np.zeros(self.n_splits)
            order = rng.permutation(len(fams))
            order = order[np.argsort(-counts[order], kind='stable')]
            fam_fold = np.empty(len(fams), dtype=int)
            for g in order:
                f = self._smallest(sizes, rng)
                fam_fold[g] = f
                sizes[f] += counts[g]
            fold[rel_idx] = fam_fold[inv]
            for i in rng.permutation(unrel_idx):
                f = self._smallest(sizes, rng)
                fold[i] = f
                sizes[f] += 1
            for f in range(self.n_splits):
                yield np.flatnonzero(fold != f), np.flatnonzero(fold == f)


def make_family_permutations(n, n_perm, random_state=0, groups=None):
    """Whole families swapped among families of the same size; y_perm = y[perm]."""
    rng = np.random.default_rng(random_state)
    perms = np.empty((n_perm, n), dtype=np.int32)
    if groups is None:
        for i in range(n_perm):
            perms[i] = rng.permutation(n)
        return perms
    _, inverse = np.unique(np.asarray(groups).astype(str), return_inverse=True)
    members = [np.flatnonzero(inverse == k) for k in range(inverse.max() + 1)]
    sizes = np.array([len(m) for m in members])
    by_size = [np.flatnonzero(sizes == s) for s in np.unique(sizes)]
    for i in range(n_perm):
        perm = np.arange(n)
        for ids in by_size:
            for src, dst in zip(ids, rng.permutation(ids)):
                perm[members[src]] = members[dst]
        perms[i] = perm
    return perms


def center_kernel(K_train, K_test):
    col, row, tot = K_train.mean(0), K_train.mean(1), K_train.mean()
    return (K_train - row[:, None] - col[None, :] + tot,
            K_test - K_test.mean(1)[:, None] - col[None, :] + tot)


def preprocess_kernel(K_aa, K_ba, center=True, normalize=True):
    """Center / Frobenius-normalize with TRAINING statistics only."""
    if center:
        K_aa, K_ba = center_kernel(K_aa, K_ba)
    if normalize:
        s = np.linalg.norm(K_aa)
        if s > 0:
            K_aa, K_ba = K_aa / s, K_ba / s
    return K_aa, K_ba


# ============================================================
# KERNELS
# ============================================================

def resolve_kernel(kernel, gammas):
    """-> (base kernel, nonlinearity). 'rbf' / 'sigmoid' need gammas."""
    if kernel in NONLINEAR_KERNELS:
        if gammas is None:
            raise ValueError(f"kernel='{kernel}' needs gammas=...")
        return 'linear', kernel
    return kernel, ('rbf' if gammas is not None else None)


def _gamma_list(gammas):
    if gammas is None:
        return [None]
    return [float(g) for g in np.atleast_1d(gammas)]


def apply_nonlinearity(K, gamma, nonlin, coef0=1.0):
    if nonlin is None or gamma is None:
        return K
    if nonlin == 'rbf':
        d = np.diag(K)
        return np.exp(-gamma * np.maximum(d[:, None] + d[None, :] - 2 * K, 0))
    if nonlin == 'sigmoid':
        return np.tanh(gamma * K + coef0)
    raise ValueError(nonlin)


def _cosine_gram(K):
    d = np.sqrt(np.clip(np.diag(K), 0, None))
    d = np.where(d > 0, d, 1.0)
    return K / np.outer(d, d)


def gram_kernel(Z, base):
    """Gram of flattened features Z (n, q): linear | cosine | correlation."""
    Z = np.asarray(Z, dtype=np.float32)
    if base == 'correlation':
        Z = Z - Z.mean(1, keepdims=True)
    K = (Z @ Z.T).astype(np.float64)
    return _cosine_gram(K) if base in ('cosine', 'correlation') else K


def fingerprint_kernel(Z, valid, mask, w, base, min_features):
    """
    Per-region fingerprint kernel on the SELECTED features of each region,
    averaged over regions. Z (n, R, m) standardized, valid (n, R) bool,
    mask (R, m) bool, w (R, m) feature weights or None.
    Regions with fewer than `min_features` selected features are skipped (a
    cosine / correlation kernel on 1 feature is just a +-1 sign kernel); if
    that removes every region, all selected regions are used.
    """
    n = Z.shape[0]
    cnt_feat = mask.sum(1)
    regions = np.flatnonzero(cnt_feat >= min_features)
    if regions.size == 0:
        regions = np.flatnonzero(cnt_feat >= 1)
    K, cnt = np.zeros((n, n)), np.zeros((n, n))
    for r in regions:
        idx = np.flatnonzero(mask[r])
        Xr = Z[:, r, idx].astype(np.float32)
        if w is not None:
            Xr = Xr * w[r, idx].astype(np.float32)
        if base == 'correlation':
            Xr = Xr - Xr.mean(1, keepdims=True)
        if base in ('cosine', 'correlation'):
            nr = np.linalg.norm(Xr, axis=1, keepdims=True)
            Xr = Xr / np.where(nr > 0, nr, 1.0)
        ok = valid[:, r]
        Xr[~ok] = 0
        K += Xr @ Xr.T
        cnt += np.outer(ok, ok)
    return K / np.maximum(cnt, 1)


def flat_kernel(Z, mask, w, base):
    """Gram of the flattened selected entries (R*m axis restricted to mask)."""
    n = Z.shape[0]
    sel = mask.reshape(-1)
    Zf = Z.reshape(n, -1)[:, sel]
    if w is not None:
        Zf = Zf * w.reshape(-1)[sel].astype(np.float32)
    return gram_kernel(Zf, base)


# ============================================================
# STAGE 1: SPARSE GROUP LASSO (groups = regions)
# ============================================================

def standardize_train(X, tr):
    """
    Z = (X - mean_train) / sd_train per (region, feature); NaN -> 0 and regions
    that are invalid for a subject are zeroed. -> Z float32 (N, R, m), valid (N, R).
    """
    valid = np.isfinite(X).all(axis=2)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        mu = np.nanmean(X[tr], axis=0)
        sd = np.nanstd(X[tr], axis=0)
    mu = np.nan_to_num(mu).astype(np.float32)
    sd = np.where(np.isfinite(sd) & (sd > 0), sd, 1.0).astype(np.float32)
    Z = ((X - mu) / sd).astype(np.float32, copy=False)
    Z = np.nan_to_num(Z, nan=0.0, posinf=0.0, neginf=0.0)
    Z[~valid] = 0.0
    return np.ascontiguousarray(Z), valid


def _prox_sgl(B, step, lam, alpha, w):
    """Exact prox of the SGL penalty: entry soft-threshold, then group shrink."""
    t1 = float(step * lam * alpha)
    t2 = float(step * lam * (1.0 - alpha) * w)
    B = np.sign(B) * np.maximum(np.abs(B) - t1, 0.0)
    nrm = np.sqrt((B ** 2).sum(axis=(1, 2), keepdims=True))
    return B * np.maximum(1.0 - t2 / np.where(nrm > 0, nrm, 1.0), 0.0)


def _spectral_sq(Za, iters=20, seed=0):
    """Largest eigenvalue of Za'Za by power iteration (x1.05 safety)."""
    rng = np.random.default_rng(seed)
    v = rng.standard_normal(Za.shape[1]).astype(np.float32)
    v /= np.linalg.norm(v)
    s = 1.0
    for _ in range(iters):
        u = Za.T @ (Za @ v)
        s = float(np.linalg.norm(u))
        if s <= 0:
            return 1.0
        v = u / s
    return 1.05 * s


def _fista(Za, Y, B0, lam, alpha, w, cfg):
    """FISTA + gradient restart on the active groups. Za (n, ng*m), B0 (ng, m, T)."""
    n, qa = Za.shape
    ng, m, T = B0.shape
    step = float(n / _spectral_sq(Za))              # 1 / L, L = sigma_max^2 / n
    B, Yk, t = B0.copy(), B0.copy(), 1.0
    for _ in range(cfg['sgl_max_iter']):
        res = Za @ Yk.reshape(qa, T) - Y
        grad = (Za.T @ res).reshape(ng, m, T) / n
        Bn = _prox_sgl(Yk - step * grad, step, lam, alpha, w)
        d = Bn - B
        if np.vdot(Yk - Bn, d) > 0:                 # momentum restart
            t_new, Yk = 1.0, Bn
        else:
            t_new = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t * t))
            Yk = Bn + np.float32((t - 1.0) / t_new) * d
        B, t = Bn, t_new
        if np.linalg.norm(d) <= cfg['sgl_tol'] * np.linalg.norm(B) + 1e-10:
            break
    return B


def _cols_of(groups, m):
    return (groups[:, None] * m + np.arange(m)).ravel()


def sgl_solve(Z, rows, Y, lam, alpha, B0, m, cfg):
    """
    SGL at one lambda on the rows `rows` of Z (N, R*m); Y (len(rows), T) centered.
    Active-set strategy: solve on the non-zero regions, check the KKT conditions
    of the others, add the worst violators (cfg['sgl_grow']) and repeat.
    """
    N, q = Z.shape
    R, T = q // m, Y.shape[1]
    n, lam = len(rows), float(lam)
    w = float(np.sqrt(m * T))
    B = B0.copy()
    active = np.sqrt((B ** 2).sum(axis=(1, 2))) > 0
    res_full = np.zeros((N, T), dtype=np.float32)
    for _ in range(cfg['sgl_max_rounds']):
        if active.any():
            gs = np.flatnonzero(active)
            Za = Z[np.ix_(rows, _cols_of(gs, m))]
            Ba = _fista(Za, Y, B[gs], lam, alpha, w, cfg)
            B = np.zeros_like(B)
            B[gs] = Ba
            fit = Za @ Ba.reshape(-1, T)
            active = np.sqrt((B ** 2).sum(axis=(1, 2))) > 0
        else:
            fit = 0.0
        res_full[:] = 0.0
        res_full[rows] = Y - fit
        G = (Z.T @ res_full).reshape(R, m, T) / n
        St = np.sign(G) * np.maximum(np.abs(G) - lam * alpha, 0.0)
        viol = np.sqrt((St ** 2).sum(axis=(1, 2))) - lam * (1 - alpha) * w
        viol[active] = -np.inf
        bad = np.flatnonzero(viol > cfg['sgl_kkt_tol'] * lam * ((1 - alpha) * w + alpha))
        if bad.size == 0:
            break
        active[bad[np.argsort(-viol[bad])[:cfg['sgl_grow']]]] = True
    return B


def sgl_lambda_max(Z, rows, Y, m, alpha):
    """Smallest lambda for which B = 0 (bisection per region, then max)."""
    N, q = Z.shape
    R, T, n = q // m, Y.shape[1], len(rows)
    Yf = np.zeros((N, T), dtype=np.float32)
    Yf[rows] = Y - Y.mean(0)
    A = np.abs((Z.T @ Yf).reshape(R, m, T) / n).astype(np.float64)
    if A.max() <= 0:
        return 1e-8
    w = np.sqrt(m * T)
    gn = np.sqrt((A ** 2).sum(axis=(1, 2)))
    hi = max(A.max() / alpha if alpha > 0 else 0.0,
             gn.max() / ((1 - alpha) * w) if alpha < 1 else 0.0)
    lo_v, hi_v = np.zeros(R), np.full(R, hi)
    for _ in range(60):
        mid = 0.5 * (lo_v + hi_v)
        f = (np.sqrt((np.maximum(A - mid[:, None, None] * alpha, 0) ** 2)
                     .sum(axis=(1, 2))) - mid * (1 - alpha) * w)
        pos = f > 0
        lo_v, hi_v = np.where(pos, mid, lo_v), np.where(pos, hi_v, mid)
    return float(max(hi_v.max(), 1e-8))


def _lambda_grid(Z, rows, Y, m, alpha, cfg):
    lmax = sgl_lambda_max(Z, rows, Y, m, alpha)
    return lmax * np.logspace(0, np.log10(cfg['sgl_lambda_ratio']),
                              cfg['sgl_n_lambda'])


def _predict(Z, rows, B):
    """Z[rows] @ B using only the non-zero regions. -> (len(rows), T)."""
    R, m, T = B.shape
    gs = np.flatnonzero(np.sqrt((B ** 2).sum(axis=(1, 2))) > 0)
    if gs.size == 0:
        return np.zeros((len(rows), T), dtype=np.float32)
    return Z[np.ix_(rows, _cols_of(gs, m))] @ B[gs].reshape(-1, T)


def _r2_mean(Yt, P):
    sst = ((Yt - Yt.mean(0)) ** 2).sum(0)
    sse = ((Yt - P) ** 2).sum(0)
    return float(np.where(sst > 0, 1 - sse / np.where(sst > 0, sst, 1), 0.0).mean())


def sgl_cv_select(Z, tr, Yz, groups_tr, m, cfg, seed):
    """
    Family-aware CV over (alpha, lambda). Z (N, R*m) all subjects, tr = global
    indices of the training subjects, Yz (len(tr), T) standardized targets.
    Returns dict(alpha, lams, il, score). il = 0 (the null model) is excluded.
    """
    R, T = Z.shape[1] // m, Yz.shape[1]
    folds = list(RepeatedGroupKFold(cfg['sgl_cv'], 1, seed).split(
        np.arange(len(tr)), groups=groups_tr))
    best = None
    for alpha in cfg['sgl_alphas']:
        lams = _lambda_grid(Z, tr, Yz, m, alpha, cfg)
        cv = np.full((len(folds), len(lams)), np.nan)
        for f, (a, b) in enumerate(folds):
            ra, rb = tr[a], tr[b]
            mu = Yz[a].mean(0)
            Ya = (Yz[a] - mu).astype(np.float32)
            B = np.zeros((R, m, T), dtype=np.float32)
            for il, lam in enumerate(lams):
                B = sgl_solve(Z, ra, Ya, lam, alpha, B, m, cfg)
                cv[f, il] = _r2_mean(Yz[b], _predict(Z, rb, B) + mu)
                cap = cfg['sgl_max_regions']
                if cap and (np.abs(B).sum(axis=(1, 2)) > 0).sum() > cap:
                    break
        mean_cv = np.where(np.isnan(cv).any(0), -np.inf, cv.mean(0))
        mean_cv[0] = -np.inf
        il = int(np.argmax(mean_cv))
        if not np.isfinite(mean_cv[il]):
            il = min(1, len(lams) - 1)
        elif cfg['sgl_one_se']:
            se = cv[:, il].std(ddof=1) / np.sqrt(len(folds)) if len(folds) > 1 else 0.0
            il = int(np.flatnonzero(mean_cv >= mean_cv[il] - se).min())
        if best is None or mean_cv[il] > best['score']:
            best = dict(alpha=float(alpha), lams=lams, il=il, score=float(mean_cv[il]))
    return best


def sgl_path(Z, rows, Y, alpha, lams, keep, m, cfg):
    """Warm-started path down to max(keep); returns {index: B} for index in keep."""
    R, T = Z.shape[1] // m, Y.shape[1]
    Yc = (Y - Y.mean(0)).astype(np.float32)
    B = np.zeros((R, m, T), dtype=np.float32)
    out = {}
    for il in range(max(keep) + 1):
        B = sgl_solve(Z, rows, Yc, lams[il], alpha, B, m, cfg)
        if il in keep:
            out[il] = B.copy()
    return out


# ============================================================
# STAGES 1-2: fit selection + kernels on a training set
# ============================================================

def _selection_kernel(Z, valid, mask, w, cfg):
    if cfg['flat']:
        return flat_kernel(Z, mask, w, cfg['base_kernel'])
    minf = cfg['min_region_features'] if cfg['base_kernel'] != 'linear' else 1
    return fingerprint_kernel(Z, valid, mask, w, cfg['base_kernel'], minf)


def build_stage_kernels(X, Ytr, tr, groups_tr, cfg, seed):
    """
    SGL on `tr` (CV for alpha / lambda, final path), then for every support
    level (path index offset w.r.t. the CV-best lambda): the kernels (one per
    gamma) on ALL subjects. Returns dict(levels=[...], pred_ref=(N, T) | None).
    """
    N, R, m = X.shape
    T = Ytr.shape[1]
    Z, valid = standardize_train(X, tr)
    Z2 = Z.reshape(N, R * m)
    ymu, ysd = Ytr.mean(0), Ytr.std(0)
    ysd = np.where(ysd > 0, ysd, 1.0)
    Yz = ((Ytr - ymu) / ysd).astype(np.float32)

    best = sgl_cv_select(Z2, tr, Yz, groups_tr, m, cfg, seed)
    nl = len(best['lams'])
    keep = []
    for o in cfg['support_offsets']:
        il = int(np.clip(best['il'] + o, 1, nl - 1))
        if il not in keep:
            keep.append(il)
    path = sgl_path(Z2, tr, Yz, best['alpha'], best['lams'], set(keep), m, cfg)

    levels, pred_ref = [], None
    all_rows = np.arange(N)
    for il in keep:
        B = path[il]
        mask = np.abs(B).sum(axis=2) > 0                         # (R, m)
        if not mask.any():
            continue
        cm = np.sqrt((B ** 2).sum(axis=2))
        w = None
        if cfg['weight_power'] > 0:
            w = np.where(mask, cm / cm.max(), 0.0) ** cfg['weight_power']
        pred = _predict(Z2, all_rows, B).astype(np.float64) * ysd + ymu
        levels.append(dict(offset=il - best['il'], alpha=best['alpha'],
                           lam=float(best['lams'][il]), mask=mask, w=w,
                           pred_sgl=pred, fallback=False))
        if il - best['il'] == 0 or pred_ref is None:
            pred_ref = pred
    if not levels:                      # nothing survived: strongest regions
        G = (Z2[tr].T @ Yz / len(tr)).reshape(R, m, T)
        top = np.argsort(-np.sqrt((G ** 2).sum(axis=(1, 2))))[:cfg['min_regions']]
        mask = np.zeros((R, m), dtype=bool)
        mask[top] = True
        levels.append(dict(offset=0, alpha=best['alpha'], lam=float('nan'),
                           mask=mask, w=None, pred_sgl=None, fallback=True))
    for s in levels:
        K0 = _selection_kernel(Z, valid, s['mask'], s['w'], cfg)
        s['Ks'] = [apply_nonlinearity(K0, g, cfg['nonlin'], cfg['coef0'])
                   for g in cfg['gammas']]
        s['n_regions'] = int(s['mask'].any(1).sum())
        s['n_entries'] = int(s['mask'].sum())
    return dict(levels=levels, pred_ref=pred_ref)


# ============================================================
# NESTED CV
# ============================================================

def _krr_predict(K_a, K_b, Y_a, lambdas, fit_intercept):
    m = 0.0
    if fit_intercept:
        m = Y_a.mean(0)
        Y_a = Y_a - m
    s, U = np.linalg.eigh(K_a)
    s = np.clip(s, 0, None)
    KU, UtY = K_b @ U, U.T @ Y_a
    return np.stack([KU @ (UtY / (s + lam)[:, None]) + m for lam in lambdas])


def _scores(true, pred):
    """R2, Pearson r, calibration slope (observed on predicted)."""
    with np.errstate(divide='ignore', invalid='ignore'):
        sse = ((true - pred) ** 2).sum(0)
        sst = ((true - true.mean(0)) ** 2).sum(0)
        tc, pc = true - true.mean(0), pred - pred.mean(0)
        corr = (tc * pc).sum(0) / np.sqrt((tc ** 2).sum(0) * (pc ** 2).sum(0))
        slope = (tc * pc).sum(0) / (pc ** 2).sum(0)
    return 1 - sse / sst, corr, np.where(np.isfinite(slope), slope, np.nan)


def _outer_splits(n, G, n_splits, n_repeats, random_state):
    return list(RepeatedGroupKFold(n_splits, n_repeats, random_state)
                .split(np.arange(n), groups=G))


def _residualize(Y, C, tr, te):
    Y_tr, cov_te = Y[tr], 0.0
    if C is not None:
        lin = LinearRegression().fit(C[tr], Y_tr)
        Y_tr = Y_tr - lin.predict(C[tr])
        cov_te = lin.predict(C[te])
    return Y_tr, cov_te


def _inner_r2(K, a, b, Y_a, Y_v, cfg):
    """Validation R2 for every lambda: (n_lambda, Tg)."""
    K_a, K_b = preprocess_kernel(K[np.ix_(a, a)], K[np.ix_(b, a)],
                                 cfg['center'], cfg['normalize'])
    P = _krr_predict(K_a, K_b, Y_a, cfg['lambdas'], cfg['fit_intercept'])
    sst = ((Y_v - Y_v.mean(0)) ** 2).sum(0)
    sse = ((Y_v[None] - P) ** 2).sum(1)
    return np.where(sst > 0, 1 - sse / np.where(sst > 0, sst, 1), 0.0)


def _combos(stage):
    """Flat list of (level index, gamma index, kernel) of a stage output."""
    return [(il, ig, K) for il, s in enumerate(stage['levels'])
            for ig, K in enumerate(s['Ks'])]


def _fold(X, Y, C, G, tr, te, split_id, cfg):
    n, T = Y.shape
    R, m = X.shape[1], X.shape[2]
    lambdas = cfg['lambdas']
    Y_tr, cov_te = _residualize(Y, C, tr, te)
    Gtr = None if G is None else G[tr]
    inner = list(RepeatedGroupKFold(
        cfg['inner_splits'], 1, cfg['random_state'] + split_id
    ).split(tr, groups=Gtr))
    inner_Y = []
    for itr, iva in inner:
        Y_a, cov_b = _residualize(Y, C, tr[itr], tr[iva])
        inner_Y.append((Y_a, Y[tr[iva]] - cov_b))

    col_groups = [np.arange(T)] if cfg['multioutput'] else [[t] for t in range(T)]
    pred = np.zeros((len(te), T))
    pred_sgl = np.full((len(te), T), np.nan)
    sel = {k: np.full(T, np.nan) for k in SEL_KEYS}
    masks = np.zeros((len(col_groups), R, m), dtype=bool)

    for gi, cols in enumerate(col_groups):
        cols = np.asarray(cols)
        seed = cfg['random_state'] + 1000 * split_id
        stage = build_stage_kernels(X, Y_tr[:, cols], tr, Gtr, cfg, seed)
        combos = _combos(stage)
        scores = np.zeros((len(combos), len(lambdas)))
        for (itr, iva), (Y_a, Y_v) in zip(inner, inner_Y):
            a, b = tr[itr], tr[iva]
            for ic, (_, _, K) in enumerate(combos):
                scores[ic] += _inner_r2(K, a, b, Y_a[:, cols], Y_v[:, cols],
                                        cfg).mean(1)
        scores /= len(inner)
        ic, il = np.unravel_index(np.argmax(scores), scores.shape)
        ilev, ig, K = combos[ic]
        K_a, K_b = preprocess_kernel(K[np.ix_(tr, tr)], K[np.ix_(te, tr)],
                                     cfg['center'], cfg['normalize'])
        P = _krr_predict(K_a, K_b, Y_tr[:, cols], lambdas, cfg['fit_intercept'])
        pred[:, cols] = P[il]
        if stage['pred_ref'] is not None:
            pred_sgl[:, cols] = stage['pred_ref'][te]
        s = stage['levels'][ilev]
        masks[gi] = s['mask']
        g = cfg['gammas'][ig]
        for key, val in (('alpha', s['alpha']), ('sgl_lambda', s['lam']),
                         ('level', s['offset']),
                         ('gamma', np.nan if g is None else g),
                         ('lambda', lambdas[il]), ('n_regions', s['n_regions']),
                         ('n_entries', s['n_entries']),
                         ('inner_r2', scores[ic, il])):
            sel[key][cols] = val

    if cfg['add_back_covariates']:
        pred, pred_sgl = pred + cov_te, pred_sgl + cov_te
        true = Y[te]
    else:
        true = Y[te] - cov_te
    return split_id, te, pred, pred_sgl, true, sel, masks


def cross_validate(X, Y, C, G, cfg, n_splits, n_repeats, n_jobs):
    n, T = Y.shape
    R_, m = X.shape[1], X.shape[2]
    splits = _outer_splits(n, G, n_splits, n_repeats, cfg['random_state'])
    out = Parallel(n_jobs=n_jobs, backend='loky')(
        delayed(_fold)(X, Y, C, G, tr, te, i, cfg)
        for i, (tr, te) in enumerate(splits))
    Rp, S = n_repeats, n_splits
    res = dict(pred_krr=np.zeros((Rp, n, T)), pred_sgl=np.full((Rp, n, T), np.nan),
               y_true=np.zeros((Rp, n, T)))
    for k in SEL_KEYS:
        res[f'selected_{k}'] = np.zeros((Rp, S, T))
    n_groups = 1 if cfg['multioutput'] else T
    ent = np.zeros((n_groups, R_, m))
    reg = np.zeros((n_groups, R_))
    for split_id, te, pred, pred_sgl, true, sel, masks in out:
        rep, f = divmod(split_id, S)
        res['pred_krr'][rep][te] = pred
        res['pred_sgl'][rep][te] = pred_sgl
        res['y_true'][rep][te] = true
        for k in SEL_KEYS:
            res[f'selected_{k}'][rep, f] = sel[k]
        ent += masks
        reg += masks.any(2)
    res['entry_frequency'] = ent / (Rp * S)
    res['region_frequency'] = reg / (Rp * S)
    return res


# ============================================================
# PERMUTATION TEST (whole pipeline rerun: VERY expensive)
# ============================================================

def permutation_test(X, Y, C, G, cfg, n_permutations, seed, n_splits, n_jobs):
    n, T = Y.shape
    perms = make_family_permutations(n, n_permutations, seed, G)
    all_perms = np.vstack([np.arange(n, dtype=np.int32)[None], perms])
    fitted = (LinearRegression().fit(C, Y).predict(C) if C is not None
              else np.zeros_like(Y))
    resid = Y - fitted
    splits = _outer_splits(n, G, n_splits, 1, cfg['random_state'])

    def one(perm):
        Yp = fitted + resid[perm]
        pr, tu = np.zeros((n, T)), np.zeros((n, T))
        for i, (tr, te) in enumerate(splits):
            _, te_, p, _, t, _, _ = _fold(X, Yp, C, G, tr, te, i, cfg)
            pr[te_], tu[te_] = p, t
        r2, corr, _ = _scores(tu, pr)
        return np.nanmean(r2), np.nanmean(corr)

    stat = np.array(Parallel(n_jobs=n_jobs, backend='loky')(
        delayed(one)(p) for p in all_perms))
    out = {}
    for j, name in enumerate(('r2', 'correlation')):
        obs, null = stat[0, j], stat[1:, j]
        out[name] = dict(observed_mean=obs, null_mean=null,
                         p_mean=(1 + (null >= obs).sum()) / (n_permutations + 1))
    return out


# ============================================================
# TABLES AND PLOTS
# ============================================================

def results_table(res, targets):
    rows = []
    for rep in range(res['y_true'].shape[0]):
        for kind, key in (('krr', 'pred_krr'), ('sgl', 'pred_sgl')):
            r2, corr, slope = _scores(res['y_true'][rep], res[key][rep])
            for t, name in enumerate(targets):
                rows.append(dict(kind=kind, repetition=rep + 1, target=name,
                                 r2=r2[t], corr=corr[t], slope=slope[t]))
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', RuntimeWarning)
                rows.append(dict(kind=kind, repetition=rep + 1, target='mean',
                                 r2=np.nanmean(r2), corr=np.nanmean(corr),
                                 slope=np.nanmedian(slope)))
    return pd.DataFrame(rows)


def parameter_table(res, targets):
    rows = []
    for t, name in enumerate(targets):
        g = lambda k: res[f'selected_{k}'][..., t]
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            rows.append(dict(
                target=name,
                alpha_mean=np.nanmean(g('alpha')),
                log10_sgl_lambda_mean=np.nanmean(np.log10(g('sgl_lambda'))),
                level_mode=pd.Series(g('level').ravel()).mode().iloc[0],
                n_regions_mean=g('n_regions').mean(), n_regions_sd=g('n_regions').std(),
                n_entries_mean=g('n_entries').mean(), n_entries_sd=g('n_entries').std(),
                gamma_mean=np.nanmean(g('gamma')),
                log10_lambda_mean=np.log10(g('lambda')).mean(),
                log10_lambda_sd=np.log10(g('lambda')).std(),
                inner_r2_mean=g('inner_r2').mean()))
    return pd.DataFrame(rows)


def _plt():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    return plt


def plot_results_per_target(table, path, title=''):
    plt = _plt()
    d = table.groupby(['kind', 'target'])['r2'].mean().unstack(0)
    order = d.drop(index='mean').sort_values('krr').index.tolist() + ['mean']
    d = d.loc[order]
    fig, ax = plt.subplots(figsize=(7, max(4, 0.3 * len(d) + 1.5)))
    h = 0.4 if d.shape[1] > 1 else 0.7
    for j, kind in enumerate(d.columns):
        ax.barh(np.arange(len(d)) + (j - (d.shape[1] - 1) / 2) * h, d[kind],
                height=h, label=kind, alpha=0.8)
    ax.axvline(0, color='k', lw=0.8)
    ax.set_yticks(range(len(d)))
    ax.set_yticklabels(d.index, fontsize=8)
    ax.set_xlabel('nested outer-CV R² (mean over repetitions)')
    ax.set_title(title, fontsize=9)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_region_frequency(freq, path, title=''):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(9, 3.2))
    ax.bar(np.arange(freq.shape[1]), freq.mean(0), width=1.0)
    ax.set_xlabel('region (group)')
    ax.set_ylabel('selection frequency\n(outer folds)')
    ax.set_title(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_feature_frequency(entry_freq, path, title=''):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(9, 3.2))
    ax.plot(entry_freq.mean(axis=(0, 1)), lw=0.8)
    ax.set_xlabel('feature column k')
    ax.set_ylabel('mean selection frequency\nover regions and folds')
    ax.set_title(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ============================================================
# RUN
# ============================================================

def run(confs, study, phenotypes=('multimodal',), pooling='rms', demean=True,
        p=0.0, mean_group='discovery', subjects_group='test',
        # stage 1: sparse group lasso (groups = regions)
        sgl_alphas=(0.5,), sgl_n_lambda=15, sgl_lambda_ratio=0.02, sgl_cv=3,
        sgl_one_se=False, sgl_max_regions=None, support_offsets=(0,),
        min_regions=1, sgl_tol=1e-3, sgl_max_iter=200, sgl_max_rounds=10,
        sgl_grow=20, sgl_kkt_tol=1e-2,
        # stage 2: kernel ridge on the selected entries
        kernel='cosine', gammas=None, coef0=1.0, flat=False, weight_power=0.0,
        min_region_features=2,
        lambdas=np.logspace(-2, 0, 10), center_kernels=True,
        normalize_kernels=True,
        # CV
        multioutput=True,
        covariates=('Age', 'Sex', 'Volume'), group='Family_ID', targets=None,
        n_splits=10, n_repeats=5, inner_splits=5, fit_intercept=True,
        add_back_covariates=False, random_state=10, nb_processes=NB_PROC,
        n_jobs=None, n_permutations=0, permutation_random_state=0,
        verbose=False):
    """
    One regression per (conf, phenotype). See the module docstring.

    sgl_alphas      : mixing(s) in [0, 1]; 1 = lasso, 0 = group lasso. Several
                      values are explored by the internal CV (cost x len).
    sgl_n_lambda,
    sgl_lambda_ratio: lambda path = lambda_max * logspace(0, log10(ratio)).
    sgl_cv          : folds of the internal (family-aware) SGL CV.
    sgl_one_se      : pick the sparsest lambda within 1 SE of the best.
    sgl_max_regions : stop a CV path once more regions than this are active.
    support_offsets : path-index offsets around the CV-best lambda whose
                      supports are given to the KRR stage as a hyper-parameter
                      (e.g. (-2, 0, 2)); (0,) = SGL's own choice only.
    min_regions     : fallback when SGL selects nothing.
    flat            : False = per-region fingerprint kernel; True = Gram of the
                      flattened selected entries.
    weight_power    : >0 scales entries by (|coef|/max|coef|)**weight_power.
    min_region_features : fingerprint only; regions with fewer selected
                      features are skipped (cosine / correlation kernels).
    p, demean       : optional X W^-p scaling and parcel-mean removal.
    """
    base_k, nonlin = resolve_kernel(kernel, gammas)
    if base_k not in ('cosine', 'correlation', 'linear'):
        raise ValueError("kernel must be cosine, correlation, linear, rbf or sigmoid.")
    sgl_alphas = tuple(float(a) for a in np.atleast_1d(sgl_alphas))
    if any(a < 0 or a > 1 for a in sgl_alphas):
        raise ValueError("sgl_alphas must lie in [0, 1].")
    covariates = list(covariates) if covariates else []
    n_jobs = n_jobs or nb_processes
    lambdas = np.asarray(lambdas, dtype=float)
    cfg = dict(sgl_alphas=sgl_alphas, sgl_n_lambda=sgl_n_lambda,
               sgl_lambda_ratio=sgl_lambda_ratio, sgl_cv=sgl_cv,
               sgl_one_se=sgl_one_se, sgl_max_regions=sgl_max_regions,
               support_offsets=tuple(int(o) for o in np.atleast_1d(support_offsets)),
               min_regions=min_regions, sgl_tol=sgl_tol, sgl_max_iter=sgl_max_iter,
               sgl_max_rounds=sgl_max_rounds, sgl_grow=sgl_grow,
               sgl_kkt_tol=sgl_kkt_tol, base_kernel=base_k, nonlin=nonlin,
               gammas=_gamma_list(gammas), coef0=coef0, flat=flat,
               weight_power=float(weight_power),
               min_region_features=min_region_features, lambdas=lambdas,
               center=center_kernels, normalize=normalize_kernels,
               multioutput=multioutput, inner_splits=inner_splits,
               fit_intercept=fit_intercept,
               add_back_covariates=add_back_covariates, random_state=random_state)

    for conf in confs:
        subjects = np.asarray(helpers.read_subjects(conf, subjects_group)).astype(str)
        df_all, tgt = load_targets(conf, covariates, group, targets)
        for phenotype in phenotypes:
            t0 = time.time()
            tag = (f"[SGL-KRR, {conf['name']}, {phenotype}, "
                   f"{canon_pooling(pooling) or 'mean'}, {kernel}"
                   f"{', flat' if flat else ', fingerprint'}]")
            X = load_features(conf, subjects, phenotype, pooling, demean, p,
                              mean_group, nb_processes)
            pos = {s: j for j, s in enumerate(subjects)}
            df = df_all[df_all['Subject'].isin(pos)].dropna(subset=tgt + covariates)
            idx = np.array([pos[s] for s in df['Subject']])
            X = np.ascontiguousarray(X[idx])
            Y = df[tgt].to_numpy(dtype=float)
            C = df[covariates].to_numpy(dtype=float) if covariates else None
            G = None
            if group:
                G = np.array([str(v) if not pd.isna(v) else f'__single_{j}'
                              for j, v in enumerate(df[group])])
            n, R, m = X.shape
            if verbose:
                print(f"{tag} {n} subjects, {R} regions, {m} columns, "
                      f"{len(tgt)} targets "
                      f"({'common selection' if multioutput else 'per target'})")
                print(f"    SGL: alphas {sgl_alphas}, {sgl_n_lambda} lambdas, "
                      f"cv={sgl_cv}, support offsets {cfg['support_offsets']}")
                print(f"    design per worker ~ {n * R * m * 4 / 1e9:.2f} GB "
                      f"(float32), {n_jobs} workers")

            res = cross_validate(X, Y, C, G, cfg, n_splits, n_repeats, n_jobs)

            out_dir = os.path.join(conf['save_dir'], 'prediction', study, conf['name'])
            fig_dir = os.path.join(out_dir, 'figures')
            os.makedirs(fig_dir, exist_ok=True)
            stem = (f"{phenotype}_{canon_pooling(pooling) or 'mean'}_sgl"
                    f"_{kernel}" + ('_flat' if flat else '_fingerprint')
                    + ('_multioutput' if multioutput else '_univariate'))
            table = results_table(res, tgt)
            table.to_csv(os.path.join(out_dir, f'{stem}_results.csv'), index=False)
            parameter_table(res, tgt).to_csv(
                os.path.join(out_dir, f'{stem}_parameters.csv'), index=False)
            np.savez_compressed(
                os.path.join(out_dir, f'{stem}_predictions.npz'),
                y_pred_krr=res['pred_krr'].astype(np.float32),
                y_pred_sgl=res['pred_sgl'].astype(np.float32),
                y_true=res['y_true'].astype(np.float32),
                subjects=np.asarray(df['Subject'], dtype=str),
                targets=np.asarray(tgt, dtype=str), lambdas=lambdas,
                region_frequency=res['region_frequency'],
                entry_frequency=res['entry_frequency'].astype(np.float32),
                **{f'selected_{k}': res[f'selected_{k}'] for k in SEL_KEYS})

            perm = None
            if n_permutations:
                perm = permutation_test(X, Y, C, G, cfg, n_permutations,
                                        permutation_random_state, n_splits, n_jobs)
                pd.DataFrame([dict(metric=k, observed=v['observed_mean'],
                                   p_mean=v['p_mean'], n_permutations=n_permutations)
                              for k, v in perm.items()]).to_csv(
                    os.path.join(out_dir, f'{stem}_permutation.csv'), index=False)

            ttl = f"{conf['name']} / {phenotype} ({tag})"
            plot_results_per_target(table, os.path.join(
                fig_dir, f'{stem}_results_per_target.png'), ttl)
            plot_region_frequency(res['region_frequency'], os.path.join(
                fig_dir, f'{stem}_region_frequency.png'), ttl)
            plot_feature_frequency(res['entry_frequency'], os.path.join(
                fig_dir, f'{stem}_feature_frequency.png'), ttl)

            if verbose:
                for kind in table['kind'].unique():
                    d = table[(table['kind'] == kind) & (table['target'] == 'mean')]
                    print(f"{tag} {kind:4s}: mean R2 = {d['r2'].mean():.4f} "
                          f"(sd {d['r2'].std():.4f}) | mean r = {d['corr'].mean():.4f}"
                          f" | median slope = {d['slope'].mean():.2f}")
                print(f"    selected regions: {res['selected_n_regions'].mean():.1f} / {R}; "
                      f"entries: {res['selected_n_entries'].mean():.0f} / {R * m}")
                if perm:
                    print(f"    permutation: p(R2) = {perm['r2']['p_mean']:.4f}, "
                          f"p(r) = {perm['correlation']['p_mean']:.4f}")
                print(f"    duration: {time.time() - t0:.1f} s")
            del X, res


if __name__ == '__main__':
    confs = config.load_confs(['glasser', 'glasser-individual'])
    # SGL (regions = groups) -> per-region fingerprint cosine kernel -> KRR
    run(confs, study='sgl_krr', phenotypes=['multimodal'], pooling='mean',
        demean=False, sgl_alphas=(0.3, 0.7), support_offsets=(-2, 0, 2),
        kernel='cosine', flat=False, multioutput=True,
        n_splits=10, n_repeats=5, inner_splits=5, nb_processes=20, verbose=True)
    # Flattened variant, SGL-weighted:
    # run(confs, study='sgl_krr_flat', flat=True, weight_power=0.5, ...)
