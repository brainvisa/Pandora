"""
Three-stage prediction on Pandora features X (n subjects, R regions, m columns).

    STAGE 1  CPM-like screening of WHOLE feature columns (column k = all the
             regions of mode k). Every column gets ONE p-value against the
             target(s); columns with p < threshold are kept.
    STAGE 2  (optional, use_enet=True) ElasticNet on the flattened remaining
             features (n, R * k_kept): sparse selection of (region, column)
             entries. Its own predictions are reported ('enet' rows).
    STAGE 3  Kernel ridge regression
               use_enet=True : kernel (linear / cosine / correlation, then
                               optional rbf / sigmoid) on the flattened
                               ElasticNet-selected entries;
               use_enet=False: per-region fingerprint kernel on the kept
                               columns (as in the original script; flat=True
                               gives the Gram of the flattened columns).

NO LEAKAGE: stages 1 and 2 use the targets, so they are re-fitted inside every
OUTER training set (kernels are therefore built per fold, not once). The
covariates are regressed out of the targets on the training set first.
`inner_reselect=True` also re-runs stages 1-2 inside every INNER fold (correct
inner CV, slow). With False (default) the inner CV reuses the outer-train
selection: lambda / gamma / threshold selection is then slightly optimistic
(the inner validation targets were seen by the selection), but the OUTER
estimate stays unbiased.

Stage-1 column statistic (stage1_stat):
    'quadratic' : S_k = sum over regions (and targets) of squared correlation
                  between entry (r, k) and the target; p-value by (family-aware)
                  permutation of the training targets. Multivariate in
                  the regions, no distributional assumption, costs
                  n_stage1_perm matrix products.  Smallest possible p is
                  1 / (n_stage1_perm + 1): keep it well below the threshold.
    'minp'      : smallest parametric p-value over regions (and targets),
                  Sidak-corrected for R * T tests. Instant, but ignores
                  families and region dependence (conservative).

Targets: multioutput=True  -> ONE common selection (stages 1-3) for all targets
                              (joint statistic, MultiTask ElasticNet);
         multioutput=False -> the whole pipeline is run separately per target.

Hyper-parameters chosen by the inner CV (mean inner R2): p-threshold (list
allowed), gamma, lambda. ElasticNet alpha / l1_ratio are chosen by its own
family-aware internal CV on the training set.

Outputs in conf['save_dir']/prediction/<study>/<conf['name']>/ :
    <stem>_results.csv, _predictions.npz, _parameters.csv, _permutation.csv,
    figures/<stem>_results_per_target.png, <stem>_column_frequency.png
"""
import os
import time
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats
from sklearn.linear_model import (ElasticNetCV, LinearRegression,
                                  MultiTaskElasticNetCV)
from sklearn.model_selection import RepeatedKFold
from sklearn.utils import check_random_state

from pandora.core import config
from pandora.core import helpers
from pandora.core import inout
from pandora.core import kernels as kern

NB_PROC = max(1, int(os.cpu_count() / 4))
NONLINEAR_KERNELS = ('rbf', 'sigmoid')
VALID_POOLINGS = (None, 'rms', 'pos', 'neg', 'relu_pos', 'relu_neg')


# ============================================================
# DATA LOADING (demean, fractional whitening)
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
# CV SPLITTER, PERMUTATIONS, KERNEL PRE-PROCESSING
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


def region_kernel(X, idx, base):
    """
    Per-region fingerprint kernel on columns idx, averaged over regions
    (invalid regions skipped pairwise). X (n, R, m).
    """
    n, R, _ = X.shape
    K, cnt = np.zeros((n, n)), np.zeros((n, n))
    for r in range(R):
        Xr = X[:, r, :][:, idx].astype(np.float32)
        ok = np.isfinite(Xr).all(1)
        Xr = np.nan_to_num(Xr)
        if base == 'correlation':
            Xr = Xr - Xr.mean(1, keepdims=True)
        if base in ('cosine', 'correlation'):
            nr = np.linalg.norm(Xr, axis=1, keepdims=True)
            Xr = Xr / np.where(nr > 0, nr, 1.0)
        Xr[~ok] = 0
        K += Xr @ Xr.T
        cnt += np.outer(ok, ok)
    return K / np.maximum(cnt, 1)


# ============================================================
# STAGE 1: screening of whole columns
# ============================================================

def stage1_pvalues(X, Y, tr, groups_tr, stat='quadratic', n_perm=500, seed=0,
                   block_bytes=2e8):
    """
    One p-value per column k of X (n, R, m), from the training rows `tr` and
    the (residualized) training targets Y (n_tr, T).
    """
    n_tr, T = len(tr), Y.shape[1]
    R, m = X.shape[1], X.shape[2]
    Yc = Y - Y.mean(0)
    nrm = np.linalg.norm(Yc, axis=0)
    Yn = (Yc / np.where(nrm > 0, nrm, 1.0)).astype(np.float32)
    pv = np.ones(m)

    if stat == 'quadratic':
        perms = make_family_permutations(n_tr, n_perm, seed, groups_tr)
        Yall = np.concatenate([Yn] + [Yn[p] for p in perms], axis=1)  # col = b*T + t
        kb = max(1, int(block_bytes // (4 * (n_perm + 1) * T * R)))
    elif stat == 'minp':
        kb = max(1, int(block_bytes // (4 * T * R)))
    else:
        raise ValueError("stage1_stat must be 'quadratic' or 'minp'.")

    for s in range(0, m, kb):
        e = min(m, s + kb)
        A = X[:, :, s:e][tr].astype(np.float32)                  # (n_tr, R, kb)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            mu = np.nanmean(A, axis=0, keepdims=True)
        A = np.nan_to_num(A - np.nan_to_num(mu))
        nr = np.sqrt((A ** 2).sum(0, keepdims=True))
        A = (A / np.where(nr > 0, nr, 1.0)).reshape(n_tr, -1)    # unit-norm entries
        if stat == 'quadratic':
            C = Yall.T @ A                                       # ((B+1)T, R*kb)
            np.square(C, out=C)
            S = C.reshape(n_perm + 1, T, -1).sum(1).reshape(n_perm + 1, R, e - s).sum(1)
            pv[s:e] = (1 + (S[1:] >= S[0]).sum(0)) / (n_perm + 1)
        else:
            r = np.clip(Yn.T @ A, -1 + 1e-7, 1 - 1e-7)           # (T, R*kb)
            t = r * np.sqrt((n_tr - 2) / (1 - r ** 2))
            p = 2 * stats.t.sf(np.abs(t), n_tr - 2).reshape(T, R, e - s)
            pmin = p.min(axis=(0, 1))
            pv[s:e] = -np.expm1(R * T * np.log1p(-np.minimum(pmin, 1 - 1e-16)))
    return pv


# ============================================================
# STAGE 2: ElasticNet
# ============================================================

def enet_feasibility(n_train, n_regions, n_columns, fractions=(0.01, 0.05, 0.2, 1.0),
                     n_targets=1, l1_ratios=3, n_alphas=30, cv=3):
    """Printable memory / cost estimate of ElasticNet on whole rows (R * k entries)."""
    lines = ["ElasticNet feasibility (float32, rows = flattened R x k entries):"]
    for f in fractions:
        k = max(1, int(round(f * n_columns)))
        q = n_regions * k
        mem = n_train * q * 4 / 1e9
        flop = 2.0 * n_train * q * 50 * n_alphas * l1_ratios * (cv + 1) * n_targets
        lines.append(f"  {100 * f:5.1f}% columns kept: k={k:5d}, q={q:9d} entries, "
                     f"design {mem:6.2f} GB per worker, ~{flop / 1e11:7.2f} x10^11 "
                     f"flop for the CV path (about {flop / 5e9 / 60:.1f} min/core)")
    return '\n'.join(lines)


def run_enet(X, idx, Ytr, tr, groups_tr, cfg, seed):
    """
    ElasticNet on the flattened entries (R * len(idx)) of the kept columns.
    Returns (Zs, pred_all, n_nonzero, fallback): Zs = standardized selected
    entries for ALL subjects (n, q'), pred_all = ElasticNet predictions for all
    subjects (n, Tg) on the residualized-target scale.
    """
    n = X.shape[0]
    Z = np.nan_to_num(X[:, :, idx]).reshape(n, -1).astype(np.float32)
    mu, sd = Z[tr].mean(0), Z[tr].std(0)
    keep = sd > 0
    Z = (Z[:, keep] - mu[keep]) / sd[keep]
    ymu, ysd = Ytr.mean(0), Ytr.std(0)
    ysd = np.where(ysd > 0, ysd, 1.0)
    Yz = (Ytr - ymu) / ysd
    cv = list(RepeatedGroupKFold(cfg['enet_cv'], 1, seed).split(
        np.arange(len(tr)), groups=groups_tr))
    kw = dict(l1_ratio=list(cfg['enet_l1_ratios']), n_alphas=cfg['enet_n_alphas'],
              cv=cv, max_iter=cfg['enet_max_iter'], tol=1e-3, n_jobs=1,
              selection='random', random_state=seed)
    if Yz.shape[1] > 1:
        model = MultiTaskElasticNetCV(**kw).fit(Z[tr], Yz)
    else:
        model = ElasticNetCV(**kw).fit(Z[tr], Yz[:, 0])
    coef = np.atleast_2d(model.coef_)                            # (Tg, q)
    nz = np.flatnonzero((coef != 0).any(0))
    pred = model.predict(Z).reshape(n, -1) * ysd + ymu
    if nz.size == 0:                       # nothing survived: keep all entries
        return Z, pred, 0, True
    return Z[:, nz], pred, int(nz.size), False


# ============================================================
# STAGES 1-3: fit selection + kernels on a training set
# ============================================================

def build_stage_kernels(X, Ytr, tr, groups_tr, cfg, seed):
    """
    Stage 1 (once), then for every p-threshold: stage 2 (optional) and the
    kernels (one per gamma) on ALL subjects, built from the selection learned
    on `tr` only. Returns a list (one dict per threshold).
    """
    pv = stage1_pvalues(X, Ytr, tr, groups_tr, cfg['stage1_stat'],
                        cfg['n_stage1_perm'], seed)
    out = []
    for thr in cfg['thresholds']:
        idx = np.flatnonzero(pv < thr)
        if len(idx) < cfg['min_columns']:
            idx = np.argsort(pv, kind='stable')[:cfg['min_columns']]
        idx = np.sort(idx)
        pred_enet, fallback = None, False
        if cfg['use_enet']:
            Zs, pred_enet, n_entries, fallback = run_enet(
                X, idx, Ytr, tr, groups_tr, cfg, seed)
            K0 = gram_kernel(Zs, cfg['base_kernel'])
            if fallback:
                n_entries = Zs.shape[1]
        elif cfg['flat']:
            Z = np.nan_to_num(X[:, :, idx]).reshape(X.shape[0], -1)
            K0, n_entries = gram_kernel(Z, cfg['base_kernel']), Z.shape[1]
        else:
            K0 = region_kernel(X, idx, cfg['base_kernel'])
            n_entries = X.shape[1] * len(idx)
        Ks = [apply_nonlinearity(K0, g, cfg['nonlin'], cfg['coef0'])
              for g in cfg['gammas']]
        out.append(dict(thr=thr, idx=idx, Ks=Ks, pred_enet=pred_enet,
                        n_cols=len(idx), n_entries=n_entries,
                        enet_fallback=fallback))
    return out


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


def _combos(stage, cfg):
    """Flat list of (threshold index, gamma index, kernel) of a stage output."""
    return [(it, ig, K) for it, s in enumerate(stage)
            for ig, K in enumerate(s['Ks'])]


def _fold(X, Y, C, G, tr, te, split_id, cfg):
    n, T = Y.shape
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
    pred_enet = np.full((len(te), T), np.nan)
    sel = {k: np.full(T, np.nan) for k in
           ('thr', 'gamma', 'lambda', 'n_cols', 'n_entries', 'inner_r2')}
    masks = np.zeros((len(col_groups), X.shape[2]), dtype=bool)

    for gi, cols in enumerate(col_groups):
        cols = np.asarray(cols)
        seed = cfg['random_state'] + 1000 * split_id
        outer_stage = build_stage_kernels(X, Y_tr[:, cols], tr, Gtr, cfg, seed)
        combos = _combos(outer_stage, cfg)
        scores = np.zeros((len(combos), len(lambdas)))
        for k, ((itr, iva), (Y_a, Y_v)) in enumerate(zip(inner, inner_Y)):
            a, b = tr[itr], tr[iva]
            if cfg['inner_reselect']:
                st = build_stage_kernels(X, Y_a[:, cols], a,
                                         None if G is None else G[a], cfg,
                                         seed + 1 + k)
                cmb = _combos(st, cfg)
            else:
                cmb = combos
            for ic, (_, _, K) in enumerate(cmb):
                scores[ic] += _inner_r2(K, a, b, Y_a[:, cols], Y_v[:, cols],
                                        cfg).mean(1)
        scores /= len(inner)
        ic, il = np.unravel_index(np.argmax(scores), scores.shape)
        it, ig, K = combos[ic]
        K_a, K_b = preprocess_kernel(K[np.ix_(tr, tr)], K[np.ix_(te, tr)],
                                     cfg['center'], cfg['normalize'])
        P = _krr_predict(K_a, K_b, Y_tr[:, cols], lambdas, cfg['fit_intercept'])
        pred[:, cols] = P[il]
        s = outer_stage[it]
        if s['pred_enet'] is not None:
            pred_enet[:, cols] = s['pred_enet'][te]
        masks[gi, s['idx']] = True
        g = cfg['gammas'][ig]
        for key, val in (('thr', s['thr']), ('gamma', np.nan if g is None else g),
                         ('lambda', lambdas[il]), ('n_cols', s['n_cols']),
                         ('n_entries', s['n_entries']),
                         ('inner_r2', scores[ic, il])):
            sel[key][cols] = val

    if cfg['add_back_covariates']:
        pred, pred_enet = pred + cov_te, pred_enet + cov_te
        true = Y[te]
    else:
        true = Y[te] - cov_te
    return split_id, te, pred, pred_enet, true, sel, masks


def cross_validate(X, Y, C, G, cfg, n_splits, n_repeats, n_jobs):
    n, T = Y.shape
    splits = _outer_splits(n, G, n_splits, n_repeats, cfg['random_state'])
    out = Parallel(n_jobs=n_jobs, backend='loky')(
        delayed(_fold)(X, Y, C, G, tr, te, i, cfg)
        for i, (tr, te) in enumerate(splits))
    R, S = n_repeats, n_splits
    res = dict(pred_krr=np.zeros((R, n, T)), pred_enet=np.full((R, n, T), np.nan),
               y_true=np.zeros((R, n, T)), use_enet=cfg['use_enet'])
    keys = ('thr', 'gamma', 'lambda', 'n_cols', 'n_entries', 'inner_r2')
    for k in keys:
        res[f'selected_{k}'] = np.zeros((R, S, T))
    n_groups = 1 if cfg['multioutput'] else T
    freq = np.zeros((n_groups, X.shape[2]))
    for split_id, te, pred, pred_enet, true, sel, masks in out:
        rep, f = divmod(split_id, S)
        res['pred_krr'][rep][te] = pred
        res['pred_enet'][rep][te] = pred_enet
        res['y_true'][rep][te] = true
        for k in keys:
            res[f'selected_{k}'][rep, f] = sel[k]
        freq += masks
    res['column_frequency'] = freq / (R * S)
    return res


# ============================================================
# PERMUTATION TEST (whole 3-stage pipeline rerun: very expensive)
# ============================================================

def permutation_test(X, Y, C, G, cfg, n_permutations, seed, n_splits, n_jobs):
    n, T = Y.shape
    perms = make_family_permutations(n, n_permutations, seed, G)
    all_perms = np.vstack([np.arange(n, dtype=np.int32)[None], perms])
    fitted = (LinearRegression().fit(C, Y).predict(C) if C is not None
              else np.zeros_like(Y))
    resid = Y - fitted
    splits = _outer_splits(n, G, n_splits, 1, cfg['random_state'])
    cfg1 = dict(cfg, inner_reselect=False)

    def one(perm):
        Yp = fitted + resid[perm]
        pr, tu = np.zeros((n, T)), np.zeros((n, T))
        for i, (tr, te) in enumerate(splits):
            _, te_, p, _, t, _, _ = _fold(X, Yp, C, G, tr, te, i, cfg1)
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
    kinds = [('krr', 'pred_krr')] + ([('enet', 'pred_enet')] if res['use_enet'] else [])
    for rep in range(res['y_true'].shape[0]):
        for kind, key in kinds:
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
        rows.append(dict(
            target=name, thr_mode=pd.Series(g('thr').ravel()).mode().iloc[0],
            n_columns_mean=g('n_cols').mean(), n_columns_sd=g('n_cols').std(),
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


def plot_column_frequency(freq, path, title=''):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(9, 3.2))
    ax.plot(freq.mean(0), lw=0.8)
    ax.set_xlabel('feature column k')
    ax.set_ylabel('selection frequency\n(outer folds)')
    ax.set_title(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ============================================================
# RUN
# ============================================================

def run(confs, study, phenotypes=('multimodal',), pooling='rms', demean=True,
        p=0.0, mean_group='discovery', subjects_group='test',
        # stage 1
        thresholds=0.01, stage1_stat='quadratic', n_stage1_perm=500,
        min_columns=5,
        # stage 2
        use_enet=False, enet_l1_ratios=(0.1, 0.5, 0.9), enet_n_alphas=30,
        enet_cv=3, enet_max_iter=3000,
        # stage 3
        kernel='cosine', gammas=None, coef0=1.0, flat=False,
        lambdas=np.logspace(-2, 0, 10), center_kernels=True,
        normalize_kernels=True,
        # CV
        multioutput=True, inner_reselect=False,
        covariates=('Age', 'Sex', 'Volume'), group='Family_ID', targets=None,
        n_splits=10, n_repeats=5, inner_splits=5, fit_intercept=True,
        add_back_covariates=False, random_state=10, nb_processes=NB_PROC,
        n_jobs=None, n_permutations=0, permutation_random_state=0,
        verbose=False):
    """
    One regression per (conf, phenotype). See the module docstring.

    thresholds     : p-value threshold of stage 1 (default 0.01); a list makes
                     it a hyper-parameter (with use_enet=True every value costs
                     one ElasticNet fit per fold).
    stage1_stat    : 'quadratic' (permutation) | 'minp' (parametric, fast).
    n_stage1_perm  : permutations of 'quadratic'; need 1/(n+1) << threshold.
    min_columns    : safety net: if fewer columns pass, keep the best ones.
    use_enet       : stage 2 on/off. Off -> per-region kernel on kept columns.
    inner_reselect : redo stages 1-2 inside every inner fold (slow, exact).
    p, demean      : optional X W^-p scaling and parcel-mean removal (as in the
                     original script), applied once, target-free.
    """
    base_k, nonlin = resolve_kernel(kernel, gammas)
    if base_k not in ('cosine', 'correlation', 'linear'):
        raise ValueError("kernel must be cosine, correlation, linear, rbf or sigmoid.")
    thr = [float(t) for t in np.atleast_1d(thresholds)]
    if stage1_stat == 'quadratic' and min(thr) < 1.0 / (n_stage1_perm + 1):
        raise ValueError(f"n_stage1_perm={n_stage1_perm} cannot resolve "
                         f"p < {min(thr)}; raise it.")
    covariates = list(covariates) if covariates else []
    n_jobs = n_jobs or nb_processes
    lambdas = np.asarray(lambdas, dtype=float)
    cfg = dict(thresholds=thr, stage1_stat=stage1_stat, n_stage1_perm=n_stage1_perm,
               min_columns=min_columns, use_enet=use_enet,
               enet_l1_ratios=tuple(enet_l1_ratios), enet_n_alphas=enet_n_alphas,
               enet_cv=enet_cv, enet_max_iter=enet_max_iter, base_kernel=base_k,
               nonlin=nonlin, gammas=_gamma_list(gammas), coef0=coef0, flat=flat,
               lambdas=lambdas, center=center_kernels, normalize=normalize_kernels,
               multioutput=multioutput, inner_reselect=inner_reselect,
               inner_splits=inner_splits, fit_intercept=fit_intercept,
               add_back_covariates=add_back_covariates, random_state=random_state)

    for conf in confs:
        subjects = np.asarray(helpers.read_subjects(conf, subjects_group)).astype(str)
        df_all, tgt = load_targets(conf, covariates, group, targets)
        for phenotype in phenotypes:
            t0 = time.time()
            tag = (f"[screen{'-enet' if use_enet else ''}-KRR, {conf['name']}, "
                   f"{phenotype}, {canon_pooling(pooling) or 'mean'}, {kernel}]")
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
                print(f"    stage 1: {stage1_stat}, thresholds {thr}"
                      f"{f', {n_stage1_perm} perms' if stage1_stat == 'quadratic' else ''}"
                      f", inner_reselect={inner_reselect}")
                if use_enet:
                    print(enet_feasibility(int(n * (1 - 1 / n_splits)), R, m,
                                           n_targets=len(tgt) if multioutput else 1,
                                           l1_ratios=len(enet_l1_ratios),
                                           n_alphas=enet_n_alphas, cv=enet_cv))

            res = cross_validate(X, Y, C, G, cfg, n_splits, n_repeats, n_jobs)

            out_dir = os.path.join(conf['save_dir'], 'prediction', study, conf['name'])
            fig_dir = os.path.join(out_dir, 'figures')
            os.makedirs(fig_dir, exist_ok=True)
            stem = (f"{phenotype}_{canon_pooling(pooling) or 'mean'}"
                    f"_screen{stage1_stat}"
                    + ('_enet' if use_enet else '')
                    + f"_{kernel}" + ('_flat' if flat and not use_enet else '')
                    + ('_multioutput' if multioutput else '_univariate'))
            table = results_table(res, tgt)
            table.to_csv(os.path.join(out_dir, f'{stem}_results.csv'), index=False)
            parameter_table(res, tgt).to_csv(
                os.path.join(out_dir, f'{stem}_parameters.csv'), index=False)
            np.savez_compressed(
                os.path.join(out_dir, f'{stem}_predictions.npz'),
                y_pred_krr=res['pred_krr'].astype(np.float32),
                y_pred_enet=res['pred_enet'].astype(np.float32),
                y_true=res['y_true'].astype(np.float32),
                subjects=np.asarray(df['Subject'], dtype=str),
                targets=np.asarray(tgt, dtype=str),
                thresholds=np.asarray(thr), lambdas=lambdas,
                column_frequency=res['column_frequency'],
                **{f'selected_{k}': res[f'selected_{k}'] for k in
                   ('thr', 'gamma', 'lambda', 'n_cols', 'n_entries', 'inner_r2')})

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
            plot_column_frequency(res['column_frequency'], os.path.join(
                fig_dir, f'{stem}_column_frequency.png'), ttl)

            if verbose:
                for kind in table['kind'].unique():
                    d = table[(table['kind'] == kind) & (table['target'] == 'mean')]
                    print(f"{tag} {kind:4s}: mean R2 = {d['r2'].mean():.4f} "
                          f"(sd {d['r2'].std():.4f}) | mean r = {d['corr'].mean():.4f}"
                          f" | median slope = {d['slope'].mean():.2f}")
                print(f"    kept columns: {res['selected_n_cols'].mean():.1f} / {m}; "
                      f"entries in the kernel: {res['selected_n_entries'].mean():.0f}")
                if perm:
                    print(f"    permutation: p(R2) = {perm['r2']['p_mean']:.4f}, "
                          f"p(r) = {perm['correlation']['p_mean']:.4f}")
                print(f"    duration: {time.time() - t0:.1f} s")
            del X, res


if __name__ == '__main__':
    confs = config.load_confs(['glasser', 'glasser-individual'])
    # Without ElasticNet: screening (p < .01) -> per-region cosine kernel -> KRR
    run(confs, study='krr_screen', phenotypes=['multimodal'], pooling='mean',
        demean=True, thresholds=[0.001, 0.01, 0.05, 0.2], stage1_stat='minp', n_stage1_perm=1000,
        use_enet=False, kernel='cosine', multioutput=True,
        n_splits=10, n_repeats=5, inner_splits=5, nb_processes=20, verbose=True)
    # With ElasticNet on the flattened surviving entries, then KRR on them:
    # run(confs, study='krr_screen_enet', use_enet=True, kernel='cosine',
    #     thresholds=0.01, ..., verbose=True)