"""
Kernel ridge regression on Pandora data, one kernel PER REGION.

In mode 'features' a kernel is computed for every region (parcel) and the R
region kernels are combined into ONE kernel by a weighted NaN-mean:

    K_ij = sum_r w_r K_r,ij / sum_r w_r      over the regions where K_r,ij is
                                             available (finite)

Entries involving an invalid (NaN) region of a subject, or any other
non-finite entry, are missing and simply left out of both sums, exactly like
np.nanmean over the region axis (with weights).

    lasso=None            : w_r = 1 (raw NaN-mean, default)
    lasso=0.1 or [0.05, 0.2, 0.5]
                          : w learned by a NON-NEGATIVE LASSO (below), then the
                            region kernels are averaged with these weights. A
                            list makes the lasso penalty a hyper-parameter
                            selected by the inner CV.

Centering / normalizing the region kernels BEFORE averaging
-----------------------------------------------------------
    center_regions    : every K_r centered
    normalize_regions : every K_r divided by its Frobenius norm
                        (after centering when both are on)
The statistics (means, norms) are estimated where `region_stats` says:
    'fold' (default)  : inside every TRAINING set (inner or outer), with
                        training subjects only. Nothing from the validation /
                        test subjects is used. Needs the region kernels in
                        memory when normalize_regions=True (the norms depend on
                        the fold). Centering a region kernel with train
                        statistics and averaging commutes (centering is linear),
                        so center_regions in this mode simply makes sure the
                        averaged kernel is centered with train statistics.
    'reference'       : once, on `reference_group` (the same group as the
                        `standardize` statistics; None = the analysed subjects).
                        Kernels are computed on analysed + reference subjects,
                        centered / normalized with the reference block, and the
                        analysed block is kept. Target-free, cheap (kernels are
                        accumulated on the fly), but with reference_group=None
                        the test subjects' features take part in the statistics.
The averaged kernel is, in addition, centered / Frobenius-normalized inside
every training set (center_kernels, normalize_kernels), as before.

Lasso weights (multiple-kernel learning by kernel alignment)
------------------------------------------------------------
On a training set with residualized targets Y (columns standardized), the
weights solve
        min_{w >= 0}  1/(2P) || t - sum_r w_r phi_r ||^2 + lam * ||w||_1
with  phi_r = off-diagonal entries (i < j) of the TRAIN-centered region kernel
(scaled like the averaged kernel, i.e. divided by its train norm when
normalize_regions + 'fold') and t_ij = mean_k Y_ik Y_jk. Only the R x R Gram
matrix A = Phi Phi^T / P and b = Phi t / P are needed; the problem is solved by
coordinate descent, warm-started along the whole penalty path. `lasso` values
are RATIOS lam / lam_max in [0, 1) (lam_max is computed from the data); weights
are normalized to sum 1. They are learned INSIDE every training set (inner
folds for selection, outer train for the final refit); multioutput=True: one
weight vector from all the targets, multioutput=False: one per target.

SAVED WEIGHTS: the weights of the final refit of every outer fold (selected
window / combo / penalty) are saved in <stem>_predictions.npz as
`region_weights` with shape (repetition, fold, 1 or n_targets, n_regions)
(NaN when lasso is not used).

Cost: one weight fit (R=360, n_train~380, single thread) takes about 0.5 s:
~0.4 s to slice the R region kernels to the training subjects and build Phi,
0.1 s for A = Phi Phi^T, a few ms for the whole penalty path. All penalties and
(with multioutput=False) all targets share that cost. `lasso_max_pairs`
subsamples the pairs but helps only a little because the slicing dominates.
Memory: lasso (and normalize_regions with region_stats='fold') needs ALL region
kernels in memory, n_windows * n_base_combos * R * n^2 * 4 bytes (float32);
otherwise the regions are accumulated on the fly.

Everything else is as in the previous version
---------------------------------------------
Pooling ('mean'/None, 'rms', 'pos', 'neg', 'relu_pos', 'relu_neg', 'pos_neg',
'relu_pos_neg', connectome 'signsplit'), list of poolings selected by the inner
CV (pooling_cv), parcel-mean removal (demean), fractional whitening W^-p (ps),
tanh gain (alphas), standardization, feature windows (k_start, k_end), kernels
'cosine' | 'correlation' | 'linear' | 'rbf' | 'sigmoid', nested CV with
family-aware folds, optional permutation test, tables and figures.

Notes
  * `flat` is gone; 'pos_neg' / 'relu_pos_neg' compute kernel_from_relu PER
    REGION: K_r = P P^T + N N^T - cross * (P N^T + N P^T).
  * Per-region Gram matrices are computed here; 'correlation' = Pearson
    correlation across the window's features. gamma='auto' is not supported.
  * `standardize_group` was renamed `reference_group` (it now also serves the
    region statistics).
  * The kernels are built only for subjects having all targets / covariates
    (plus the reference subjects when a reference group is used).
  * `lasso` and the region options are available in mode 'features' only.

NAMING: `alphas` = tanh gain; `cross_alphas` = cross-sign weight of
kernel_from_relu; `lasso` = lasso penalty ratio(s) of the region weights.

Outputs in conf['save_dir']/prediction/<study>/<conf['name']>/:
    <stem>_results.csv, _predictions.npz (incl. region_weights),
    _parameters.csv, _permutation.csv/.npz, figures/<stem>_*.png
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
VALID_MODES = ('features', 'connectome', 'connectome_from_features')

# Axes of the combo dimension of the kernel bank (one value per combo)
COMBO_KEYS = ('p', 'alpha', 'gamma', 'pooling', 'cross', 'lasso')

POOLINGS = {
    'features': (None, 'rms', 'pos', 'neg', 'relu_pos', 'relu_neg',
                 'pos_neg', 'relu_pos_neg'),
    'connectome': (None, 'signsplit'),
}
COMPOSITE = {'pos_neg': ('pos', 'neg'),
             'relu_pos_neg': ('relu_pos', 'relu_neg')}
DEFAULT_CROSS = (-1.0, -0.5, 0.0, 0.5, 1.0)


# ============================================================
# POOLING HELPERS
# ============================================================

def canon_pooling(p):
    """'mean' is the same as None (default pooling)."""
    return None if (p is None or p == 'mean') else p


def _pooling_list(pooling):
    """None / str -> [canonical]; sequence -> canonical list (no duplicates)."""
    items = ([pooling] if (pooling is None or isinstance(pooling, str))
             else list(pooling))
    if not items:
        raise ValueError("`pooling` is an empty list.")
    out = []
    for p in items:
        c = canon_pooling(p)
        if c not in out:
            out.append(c)
    return out


def _pooling_kind(mode):
    return 'connectome' if mode == 'connectome' else 'features'


def check_pooling(mode, pooling, base_kernel=None):
    """Validate a pooling for a mode (sign-split ones need cosine / linear)."""
    c = canon_pooling(pooling)
    valid = POOLINGS[_pooling_kind(mode)]
    if c not in valid:
        shown = tuple('mean' if v is None else v for v in valid)
        raise ValueError(f"pooling={pooling!r} is not valid for mode "
                         f"'{mode}'; use one of {shown} ('mean' = None).")
    if c in COMPOSITE:
        if mode == 'connectome_from_features':
            raise ValueError(f"pooling='{c}' is not available in mode "
                             f"'connectome_from_features'.")
        if base_kernel is not None and base_kernel not in ('cosine', 'linear'):
            raise ValueError(f"pooling='{c}' uses per-region Gram matrices: "
                             f"kernel must be 'cosine', 'linear', 'rbf' or "
                             f"'sigmoid' (got '{base_kernel}').")


def pooling_name(p):
    return 'mean' if p is None else p


def pooling_label(names):
    """'' for the default pooling alone; else names joined by '-'."""
    return '' if list(names) == [None] else '-'.join(pooling_name(n)
                                                     for n in names)


def should_demean(demean, pooling):
    """Is the parcel mean removed for this (concrete or composite) pooling?"""
    if demean is True:
        return True
    if demean is None or demean is False:
        return False
    items = [demean] if isinstance(demean, str) else list(demean)
    return canon_pooling(pooling) in {canon_pooling(x) for x in items}


def _is_demeaned(demean, pooling, mode):
    if mode == 'connectome':
        return False
    if should_demean(demean, pooling):
        return True
    return any(should_demean(demean, part)
               for part in COMPOSITE.get(pooling, ()))


# ============================================================
# CV SPLITTER AND KERNEL CENTERING
# ============================================================

class RepeatedGroupKFold:
    """
    RepeatedKFold that optionally respects groups (e.g. families).

    groups=None : exactly sklearn's RepeatedKFold. Otherwise, per repetition:
    families are shuffled, sorted by size (largest first) and assigned whole
    to the currently smallest fold; unrelated subjects (label ==
    default_group) are then added one by one to the smallest fold.
    """

    def __init__(self, n_splits=10, n_repeats=5, random_state=None,
                 default_group=None):
        self.n_splits = n_splits
        self.n_repeats = n_repeats
        self.random_state = random_state
        self.default_group = default_group

    def get_n_splits(self, X=None, y=None, groups=None):
        return self.n_splits * self.n_repeats

    @staticmethod
    def _smallest_fold(fold_sizes, rng):
        candidates = np.flatnonzero(fold_sizes == fold_sizes.min())
        return int(candidates[0] if len(candidates) == 1
                   else rng.choice(candidates))

    def split(self, X, y=None, groups=None):
        if groups is None:
            yield from RepeatedKFold(
                n_splits=self.n_splits, n_repeats=self.n_repeats,
                random_state=self.random_state).split(X)
            return

        n = len(X)
        groups = np.asarray(groups).astype(str)
        if groups.shape != (n,):
            raise ValueError(f"groups must have shape ({n},), got {groups.shape}")

        unrelated_mask = (np.zeros(n, dtype=bool) if self.default_group is None
                          else groups == str(self.default_group))
        related_idx = np.flatnonzero(~unrelated_mask)
        unrelated_idx = np.flatnonzero(unrelated_mask)
        families, family_inverse, family_counts = np.unique(
            groups[related_idx], return_inverse=True, return_counts=True)
        n_families = len(families)
        if n_families + len(unrelated_idx) < self.n_splits:
            raise ValueError(
                f"Cannot make {self.n_splits} folds from {n_families} "
                f"families and {len(unrelated_idx)} unrelated subjects")

        rng = check_random_state(self.random_state)
        for _ in range(self.n_repeats):
            sample_fold = np.empty(n, dtype=int)
            fold_sizes = np.zeros(self.n_splits)
            order = rng.permutation(n_families)
            order = order[np.argsort(-family_counts[order], kind="stable")]
            family_fold = np.empty(n_families, dtype=int)
            for g in order:
                f = self._smallest_fold(fold_sizes, rng)
                family_fold[g] = f
                fold_sizes[f] += family_counts[g]
            sample_fold[related_idx] = family_fold[family_inverse]
            for i in rng.permutation(unrelated_idx):
                f = self._smallest_fold(fold_sizes, rng)
                sample_fold[i] = f
                fold_sizes[f] += 1
            for f in range(self.n_splits):
                yield (np.flatnonzero(sample_fold != f),
                       np.flatnonzero(sample_fold == f))


def center_kernel(K_train, K_test=None):
    """Center a kernel with TRAINING statistics only (= KernelCenterer)."""
    col_mean = K_train.mean(axis=0)
    row_mean = K_train.mean(axis=1)
    all_mean = K_train.mean()
    K_train_c = K_train - row_mean[:, None] - col_mean[None, :] + all_mean
    if K_test is None:
        return K_train_c
    K_test_c = K_test - K_test.mean(axis=1)[:, None] - col_mean[None, :] + all_mean
    return K_train_c, K_test_c


def preprocess_kernel(K_aa, K_ba, center=True, normalize=True):
    """Center / Frobenius-normalize with the statistics of the TRAIN block."""
    if center:
        K_aa, K_ba = center_kernel(K_aa, K_ba)
    if normalize:
        s = np.linalg.norm(K_aa)
        if s > 0:
            K_aa = K_aa / s
            K_ba = K_ba / s
    return K_aa, K_ba


# ============================================================
# GRIDS, FRACTIONAL SCALING, WINDOWS, ELEMENTARY TRANSFORMS
# ============================================================

def _as_list(v, none_value):
    """None -> [none_value]; scalar -> [v]; sequence -> list."""
    if v is None:
        return [none_value]
    if isinstance(v, (int, float, np.integer, np.floating)):
        return [v]
    return list(v)


def make_windows(k_start, k_end, m):
    """All windows (start, stop), start < stop <= m, from the two grids."""
    starts = sorted({0 if s is None else int(s) for s in _as_list(k_start, 0)})
    ends = sorted({m if e is None else min(int(e), m)
                   for e in _as_list(k_end, None)})
    if starts[0] < 0:
        raise ValueError(f"k_start must be >= 0 (got {starts}).")
    windows = [(s, e) for s in starts for e in ends if s < e]
    if not windows:
        raise ValueError(f"No valid window: k_start={starts}, k_end={ends} "
                         f"(m={m} features); need k_start < k_end.")
    return windows


def _p_list(ps):
    return [0.0 if p is None else float(p) for p in _as_list(ps, 0.0)]


def _gamma_list(gammas):
    if gammas is None:
        return [None]
    if isinstance(gammas, str):
        raise ValueError("gamma='auto' is not supported; pass floats.")
    return [float(g) for g in np.atleast_1d(gammas)]


def _alpha_list(alphas):
    if alphas is None:
        return [None]
    if isinstance(alphas, (int, float, np.integer, np.floating)):
        return [float(alphas)]
    return [None if a is None else float(a) for a in alphas]


def _cross_list(cross_alphas):
    w = np.array([float(x) for x in _as_list(cross_alphas, 1.0)], dtype=float)
    if w.size == 0 or np.any(w < -1.0) or np.any(w > 1.0):
        raise ValueError(f"cross_alphas must lie in [-1, 1] to keep K PSD "
                         f"(got {cross_alphas}).")
    return w


def _lasso_list(lasso):
    """None -> None (raw average); scalar / sequence -> sorted unique ratios in [0, 1)."""
    if lasso is None:
        return None
    v = np.unique(np.asarray(_as_list(lasso, 0.0), dtype=float))
    if v.size == 0 or np.any(v < 0) or np.any(v >= 1):
        raise ValueError(f"`lasso` values are ratios lam / lam_max and must "
                         f"lie in [0, 1) (got {lasso}).")
    return [float(x) for x in v]


def load_inv_sqrt(conf, phenotype, mean_group='discovery'):
    """W^-1/2 of the 'mean' file of this conf / phenotype / `mean_group`."""
    mean = inout.read_matrix(conf, phenotype, 'mean', append=f'_{mean_group}',
                             template=True, ext='npz')
    return np.asarray(mean['inv_sqrt'], dtype=np.float64)


def _sym_power(S, e):
    S = 0.5 * (S + S.T)
    d, V = np.linalg.eigh(S)
    d = np.clip(d, max(d.max(), 1e-300) * 1e-12, None)
    return (V * d ** e) @ V.T


def inv_sqrt_power(W_inv_sqrt, p, m, n_regions=None):
    """W^-p = (W^-1/2)^(2p); shapes (m,), (m, m) or (R, m, m)."""
    S = np.asarray(W_inv_sqrt, dtype=np.float64)
    if S.shape[-1] != m or (S.ndim >= 2 and S.shape[-2] != m):
        raise ValueError(f"'inv_sqrt' has shape {S.shape} but the features "
                         f"have {m} modes.")
    if S.ndim == 1:
        return np.power(np.clip(S, max(S.max(), 1e-300) * 1e-12, None), 2 * p)
    if S.ndim == 2:
        return _sym_power(S, 2 * p)
    if S.ndim == 3:
        if n_regions is not None and S.shape[0] != n_regions:
            raise ValueError(f"'inv_sqrt' has {S.shape[0]} matrices but the "
                             f"features have {n_regions} regions.")
        return np.stack([_sym_power(s, 2 * p) for s in S])
    raise ValueError(f"Unsupported 'inv_sqrt' shape {S.shape}.")


def apply_fractional(X, Wp):
    """X (n, R, m) @ W^-p along the mode axis. NaN (invalid) regions stay NaN."""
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
    if not valid.all():
        Y[~valid] = np.nan
    return Y


def demean_parcels(X):
    """X (n, R, m): subtract, per subject and feature, the mean over parcels."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        mu = np.nanmean(X, axis=1, keepdims=True)
    mu = np.where(np.isfinite(mu), mu, 0.0)
    return (X - mu).astype(X.dtype, copy=False)


def rbf_from_gram(K, gamma):
    """RBF on top of a Gram matrix: ||x-y||^2 = K_ii + K_jj - 2 K_ij."""
    if gamma is None:
        return K
    d = np.diag(K)
    D2 = np.maximum(d[:, None] + d[None, :] - 2.0 * K, 0.0)
    return np.exp(-gamma * D2)


def resolve_kernel(kernel, gammas):
    """-> (base_kernel, nonlinearity); 'rbf' / 'sigmoid' = linear + nonlinearity."""
    if kernel in NONLINEAR_KERNELS:
        if gammas is None:
            raise ValueError(f"kernel='{kernel}' needs a gamma grid (gammas=...).")
        return 'linear', kernel
    return kernel, ('rbf' if gammas is not None else None)


def apply_nonlinearity(K, gamma, nonlin, coef0=1.0):
    """RBF or sigmoid on top of a precomputed linear-type Gram matrix."""
    if nonlin is None or gamma is None:
        return K
    if nonlin == 'rbf':
        return rbf_from_gram(K, gamma)
    if nonlin == 'sigmoid':
        return np.tanh(gamma * K + coef0)
    raise ValueError(f"Unknown nonlinearity '{nonlin}'.")


def standardization_stats(A):
    """Per-entry mean and sd over axis 0, NaN-aware; sd 0 -> 1."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        mu = np.nanmean(A, axis=0)
        sd = np.nanstd(A, axis=0)
    sd = np.where(np.isfinite(sd) & (sd > 0), sd, 1.0)
    mu = np.where(np.isfinite(mu), mu, 0.0)
    return mu, sd


def standardize_data(A, mu, sd):
    return ((A - mu) / sd).astype(A.dtype, copy=False)


def tanh_transform(A, alpha):
    return A if alpha is None else np.tanh(alpha * A)


def _grid_with_nan(vals):
    """Sorted unique finite values, plus NaN at the end if present (= 'none')."""
    v = np.asarray(vals, dtype=float)
    u = np.unique(v[np.isfinite(v)])
    return np.append(u, np.nan) if np.any(~np.isfinite(v)) else u


def _combo_labels(combos, pooling_names):
    """Tick labels for the combined hyper-parameter axis."""
    v = {k: np.asarray(combos[k], float) for k in COMBO_KEYS}
    names = [pooling_name(n) for n in pooling_names]
    nuniq = lambda a: len(np.unique(a[np.isfinite(a)]))
    show = dict(pool=nuniq(v['pooling']) > 1, cross=nuniq(v['cross']) > 1,
                p=nuniq(v['p']) > 1, gamma=nuniq(v['gamma']) > 1,
                lasso=nuniq(v['lasso']) > 1,
                alpha=nuniq(v['alpha']) > 1
                or (nuniq(v['alpha']) == 1 and np.any(~np.isfinite(v['alpha']))))
    labels = []
    for i in range(len(v['p'])):
        parts = []
        if show['pool']:
            parts.append(names[int(v['pooling'][i])])
        if show['cross'] and np.isfinite(v['cross'][i]):
            parts.append(f"cross={v['cross'][i]:.2g}")
        if show['p']:
            parts.append(f"p={v['p'][i]:.3g}")
        if show['alpha']:
            parts.append('α=none' if not np.isfinite(v['alpha'][i])
                         else f"α={v['alpha'][i]:.3g}")
        if show['gamma']:
            parts.append(f"γ={v['gamma'][i]:.3g}")
        if show['lasso']:
            parts.append(f"lasso={v['lasso'][i]:.2g}")
        labels.append(' '.join(parts) if parts else 'single')
    return labels


def second_order_kernel(X, kernel='cosine', block=32, upper=True,
                        edge_kernel='linear'):
    """
    Second-order (edge-similarity) kernel from per-region features X (n, R, k):
    G2(i, j) = <M(i), M(j)>_F, M(i) = Z(i) Z(i)^T, accumulated `block` regions
    at a time. upper=True uses the strict upper triangle of M.
    kernel: 'cosine' | 'correlation' | 'linear' (feature normalization of each
    region). edge_kernel: 'linear' | 'cosine' | 'correlation' (how two
    subjects' edge vectors are compared).
    """
    if edge_kernel not in ('linear', 'cosine', 'correlation'):
        raise ValueError(f"Unknown edge_kernel '{edge_kernel}'.")
    X = np.nan_to_num(np.asarray(X, dtype=np.float32))
    if kernel == 'correlation':
        X = X - X.mean(axis=2, keepdims=True)
    if kernel in ('cosine', 'correlation'):
        nrm = np.linalg.norm(X, axis=2, keepdims=True)
        X = X / np.where(nrm > 0, nrm, 1.0)
    elif kernel != 'linear':
        raise ValueError(f"Unknown kernel '{kernel}' for second-order kernel.")

    n, R, _ = X.shape
    Zt = X.transpose(0, 2, 1)
    G = np.zeros((n, n), dtype=np.float64)
    S = np.zeros(n, dtype=np.float64)
    for s in range(0, R, block):
        A = np.matmul(X[:, s:s + block, :], Zt)
        if upper:
            r = np.arange(A.shape[1])
            A[:, r, s + r] = 0.0
        A = A.reshape(n, -1)
        G += (A @ A.T).astype(np.float64)
        S += A.sum(axis=1, dtype=np.float64)
    if upper:
        G, S, E = G / 2.0, S / 2.0, R * (R - 1) / 2.0
    else:
        E = float(R * R)
    if edge_kernel == 'linear':
        return G
    q = np.diag(G).copy()
    if edge_kernel == 'correlation':
        G = G - np.outer(S, S) / E
        q = q - S ** 2 / E
    nrm = np.sqrt(np.clip(q, 0, None))
    nrm = np.where(nrm > 0, nrm, 1.0)
    return G / np.outer(nrm, nrm)


# ============================================================
# PER-REGION KERNELS
# ============================================================

def _unit_rows(x, center):
    """Rows of x (optionally centered over features) scaled to unit L2 norm."""
    if center:
        x = x - x.mean(axis=1, keepdims=True)
    nrm = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.where(nrm > 0, nrm, 1.0)


def region_gram(x, base_kernel):
    """(n, k) features of ONE region -> (n, n) Gram: linear / cosine / correlation."""
    if base_kernel == 'correlation':
        x = _unit_rows(x, True)
    elif base_kernel == 'cosine':
        x = _unit_rows(x, False)
    elif base_kernel != 'linear':
        raise ValueError(f"Unknown kernel '{base_kernel}' (use 'cosine', "
                         f"'correlation' or 'linear').")
    return x @ x.T


def _cosine_gram(K):
    """K_ij / sqrt(K_ii K_jj)."""
    d = np.sqrt(np.clip(np.diag(K), 0, None))
    d = np.where(d > 0, d, 1.0)
    return K / np.outer(d, d)


class RegionKernels:
    """Region kernels K (R, n, n) float32 (NaN = missing entry) and dirty (R,)
    = region has at least one missing entry."""

    def __init__(self, K, dirty):
        self.K = K
        self.dirty = np.asarray(dirty, dtype=bool)


def prepare_region_kernel(K, valid, center=False, normalize=False, ref=None):
    """
    Region kernel -> float32 with NaN where an entry is missing (invalid
    subject or non-finite value). Optionally center and / or Frobenius-
    normalize using statistics of the valid subjects of `ref` (indices into K;
    None = all valid subjects):
        K_c = K - m 1' - 1 m' + mean(m[ref]),   m_i = mean_{k in ref} K_ik
        K_c / ||K_c[ref, ref]||_F
    """
    K = np.asarray(K, dtype=np.float32)
    missing = ~np.isfinite(K)
    if not valid.all():
        missing[~valid, :] = True
        missing[:, ~valid] = True
    if center or normalize:
        idx = (np.flatnonzero(valid) if ref is None
               else np.asarray(ref)[valid[ref]])
        Kz = np.where(missing, np.float32(0.0), K)
        if center:
            m = Kz[:, idx].mean(axis=1, dtype=np.float64)
            Kz = (Kz - m[:, None] - m[None, :] + m[idx].mean()
                  ).astype(np.float32)
        if normalize:
            s = np.linalg.norm(Kz[np.ix_(idx, idx)].astype(np.float64))
            if s > 0:
                Kz = (Kz / s).astype(np.float32)
        K = Kz
    elif not missing.any():
        return K
    return np.where(missing, np.float32(np.nan), K).astype(np.float32,
                                                           copy=False)


def _region_kernel_stream(parts, valid, a, b, n, n_k, composite, base_kernel,
                          crosses, gammas, nonlin, coef0, center, normalize,
                          ref):
    """
    For every region r yield the list of prepared (n, n) float32 kernels (NaN =
    missing), one for every (cross alpha, gamma), for columns [a:b]. Kernels
    are computed on the first n_k subjects (n_k > n when reference subjects
    are appended for the region statistics) and the first n x n block is kept.
    Sign-split poolings: K_r = P P^T + N N^T - cross (P N^T + N P^T).
    """
    R = parts[0].shape[1]
    for r in range(R):
        if composite:
            P = np.nan_to_num(parts[0][:n_k, r, a:b])
            N = np.nan_to_num(parts[1][:n_k, r, a:b])
            pp, nn, pn = P @ P.T, N @ N.T, P @ N.T
            base = []
            for c in crosses:
                K0 = pp + nn - c * (pn + pn.T)
                base.append(_cosine_gram(K0) if base_kernel == 'cosine' else K0)
        else:
            base = [region_gram(np.nan_to_num(parts[0][:n_k, r, a:b]),
                                base_kernel)]
        out = []
        for K0 in base:
            for g in gammas:
                K = apply_nonlinearity(K0, g, nonlin, coef0)
                K = prepare_region_kernel(K, valid[:n_k, r], center,
                                          normalize, ref)
                out.append(np.ascontiguousarray(K[:n, :n]))
        yield out


def combine_regions(rk, w_num, w_den=None):
    """
    Weighted NaN-mean of the region kernels.
        K_ij = sum_r w_num_r K_r,ij / sum_r w_den_r        (finite entries only)
    rk : RegionKernels; w_num, w_den (R,) >= 0 (w_den defaults to w_num; they
    differ when the kernels are divided by a fold-specific norm: the numerator
    uses w / norm, the denominator the plain w). Entries with no available
    region are 0.
    """
    Kreg, dirty = rk.K, rk.dirty
    n = Kreg.shape[1]
    w_num = np.asarray(w_num, dtype=np.float64)
    w_den = w_num if w_den is None else np.asarray(w_den, dtype=np.float64)
    num = np.zeros((n, n), dtype=np.float64)
    den = np.zeros((n, n), dtype=np.float64)
    den_all = 0.0
    for r in np.flatnonzero((w_num > 0) & (w_den > 0)):
        Kr = Kreg[r]
        if dirty[r]:
            fin = np.isfinite(Kr)
            num += w_num[r] * np.where(fin, Kr, 0.0)
            den += w_den[r] * fin
        else:
            num += w_num[r] * Kr
            den_all += w_den[r]
    den += den_all
    return np.divide(num, den, out=np.zeros_like(num), where=den > 0)


# ------------------------------------------------------------
# lasso weights of the region kernels (kernel alignment)
# ------------------------------------------------------------

def _cd_sweep(A, b, d, w, lam, idx):
    """One coordinate-descent sweep (non-negative lasso) over coordinates idx."""
    change = 0.0
    for r in idx:
        if d[r] <= 0:
            continue
        new = (b[r] - A[r] @ w + d[r] * w[r] - lam) / d[r]
        if new < 0.0:
            new = 0.0
        diff = abs(new - w[r])
        if diff > change:
            change = diff
        w[r] = new
    return change


def _lasso_cd(A, b, d, w, lam, tol, max_iter):
    """Active-set coordinate descent, in place on w (warm start)."""
    full = np.arange(len(b))
    for _ in range(max_iter):
        if _cd_sweep(A, b, d, w, lam, full) <= tol * max(w.max(), 1e-300):
            return
        active = np.flatnonzero(w)
        for _ in range(max_iter):
            if _cd_sweep(A, b, d, w, lam, active) <= tol * max(w.max(), 1e-300):
                break


def nn_lasso_path(A, b, ratios, tol=1e-6, max_iter=200):
    """
    min_{w>=0} 1/2 w'Aw - b'w + lam |w|_1 for lam = ratio * lam_max, with
    lam_max = max(b). Warm-started from the largest to the smallest penalty.
    Returns (len(ratios), R) weights normalized to sum 1 (uniform if all 0).
    """
    R = len(b)
    ratios = np.asarray(ratios, dtype=float)
    out = np.full((len(ratios), R), 1.0 / R)
    lam_max = float(np.max(b)) if R else 0.0
    if not lam_max > 0:                 # no region aligned with the targets
        return out
    d = np.diag(A).copy()
    w = np.zeros(R)
    for k in np.argsort(-ratios):
        _lasso_cd(A, b, d, w, ratios[k] * lam_max, tol, max_iter)
        s = w.sum()
        if s > 0:
            out[k] = w / s
    return out


def train_region_stats(rk, a, Zs=None, ratios=None, center=False,
                       normalize=False, max_pairs=None, seed=0):
    """
    One pass over the region kernels restricted to the training subjects `a`:

      * scale (R,) : Frobenius norm of every train-centered (center=True) or
                     raw (center=False) region kernel, when normalize=True
                     (inf for a degenerate region); else None.
      * weights    : when Zs and ratios are given, the lasso region weights
                     learned on `a`: a list (one per target group in Zs) of
                     (len(ratios), R) arrays, non-negative, rows summing to 1.
                     The alignment uses TRAIN-centered kernels, divided by
                     `scale` when normalize=True. Zs : residualized training
                     targets (len(a), k) of every group, standardized here.
    Missing (NaN) entries are skipped in the means, norms and pair sums.
    Returns (scale, weights).
    """
    Kreg, dirty = rk.K, rk.dirty
    R, na = Kreg.shape[0], len(a)
    want_w = Zs is not None and ratios is not None
    if not (want_w or normalize):
        return None, None
    if want_w:
        iu, ju = np.triu_indices(na, 1)
        if max_pairs and len(iu) > max_pairs:
            keep = np.random.default_rng(seed).choice(len(iu), int(max_pairs),
                                                      replace=False)
            iu, ju = iu[keep], ju[keep]
        P = len(iu)
        T = np.empty((P, len(Zs)), dtype=np.float32)
        for g, Z in enumerate(Zs):
            Z = np.asarray(Z, dtype=np.float64)
            Z = Z - Z.mean(axis=0)
            sd = Z.std(axis=0)
            Z = Z / np.where(sd > 0, sd, 1.0)
            T[:, g] = (Z[iu] * Z[ju]).mean(axis=1)
        Phi = np.empty((R, P), dtype=np.float32)
    scale = np.ones(R) if normalize else None

    for r in range(R):
        Kt = Kreg[r][np.ix_(a, a)]
        if dirty[r]:
            fin = np.isfinite(Kt)
            Kz = np.where(fin, Kt, np.float32(0.0))
            cnt = fin.sum(axis=0)
            rm = np.where(cnt > 0, Kz.sum(axis=0, dtype=np.float64)
                          / np.maximum(cnt, 1), 0.0)
        else:
            fin, Kz = None, Kt
            rm = Kz.mean(axis=0, dtype=np.float64)
        m = rm.mean()
        if want_w:
            ph = Kz[iu, ju] - rm[iu] - rm[ju] + m
            Phi[r] = ph if fin is None else np.where(fin[iu, ju], ph, 0.0)
        if normalize:
            if fin is None:
                ss = float(np.einsum('ij,ij->', Kz, Kz, dtype=np.float64))
                if center:           # ||HKH||^2 = ||K||^2 - 2n|r|^2 + n^2 m^2
                    ss += -2.0 * na * float(rm @ rm) + float(na * na) * m * m
            else:
                Kc = (Kz - rm[:, None] - rm[None, :] + m) if center else Kz
                ss = float((np.where(fin, Kc, 0.0).astype(np.float64) ** 2
                            ).sum())
            scale[r] = np.sqrt(ss) if ss > 1e-30 else np.inf

    if not want_w:
        return scale, None
    if normalize:
        Phi /= scale.astype(np.float32)[:, None]
    A = (Phi @ Phi.T).astype(np.float64) / P
    B = (Phi @ T).astype(np.float64) / P
    return scale, [nn_lasso_path(A, B[:, g], ratios) for g in range(len(Zs))]


# ============================================================
# KERNEL BANK
# ============================================================

class KernelBank:
    """
    The kernels the nested CV selects from.

    Precombined : `Ks` (n_windows, n_base, n, n), the NaN-mean over regions.
    With regions: `Kreg[iw][ib]` = RegionKernels, combined on demand inside
                  every training set (lasso weights and / or fold-specific
                  region norms).
    The combo axis seen by the CV is  ic = ib * n_las + il  (base combo x lasso
    penalty). combos has one value per ic for every key of COMBO_KEYS.
    """

    def __init__(self, blocks, windows, base_combos, pooling_names,
                 lasso=None, max_pairs=None, fold_center=False,
                 fold_normalize=False):
        self.windows = list(windows)
        self.pooling_names = list(pooling_names)
        self.lasso = lasso
        self.max_pairs = max_pairs
        self.fold_center = bool(fold_center)        # region centering in fold
        self.fold_normalize = bool(fold_normalize)  # region norm in fold
        self.n_w = len(blocks)
        self.n_base = len(blocks[0])
        self.n_las = 1 if lasso is None else len(lasso)
        self.n_c = self.n_base * self.n_las
        self.keep_regions = isinstance(blocks[0][0], RegionKernels)
        if (lasso is not None or fold_normalize) and not self.keep_regions:
            raise ValueError("lasso / fold normalization need region kernels.")
        self.Ks = self.Kreg = None
        if self.keep_regions:
            self.Kreg = blocks
        else:
            self.Ks = np.stack([np.stack(w) for w in blocks])
        keys = [k for k in COMBO_KEYS if k != 'lasso']
        self.combos = {k: np.repeat(np.asarray(base_combos[k], float),
                                    self.n_las) for k in keys}
        self.combos['lasso'] = np.tile(
            np.array(lasso if lasso is not None else [np.nan], float),
            self.n_base)

    @property
    def n_regions(self):
        return self.Kreg[0][0].K.shape[0] if self.keep_regions else None

    @property
    def nbytes(self):
        if self.Ks is not None:
            return self.Ks.nbytes
        return sum(k.K.nbytes for w in self.Kreg for k in w)

    def fit(self, iw, ib, a, Zs):
        """
        Training-set statistics of base combo ib on subjects a:
        (scale, weights) = (region norms or None, list of (n_las, R) lasso
        weights, one per target group in Zs, or None).
        """
        if not self.keep_regions:
            return None, None
        return train_region_stats(
            self.Kreg[iw][ib], a, Zs if self.lasso is not None else None,
            self.lasso, center=self.fold_center,
            normalize=self.fold_normalize, max_pairs=self.max_pairs)

    def block(self, iw, ic, W, scale, a, b, center, normalize):
        """(K_aa, K_ba) of window iw / combo ic, preprocessed with TRAIN stats."""
        ib, il = divmod(int(ic), self.n_las)
        if self.Ks is not None:
            K = self.Ks[iw, ib]
        else:
            rk = self.Kreg[iw][ib]
            w = W[il] if self.lasso is not None else np.ones(rk.K.shape[0])
            wn = w if scale is None else w / scale
            K = combine_regions(rk, wn, np.where(wn > 0, w, 0.0))
        return preprocess_kernel(K[np.ix_(a, a)], K[np.ix_(b, a)],
                                 center or self.fold_center, normalize)


# ============================================================
# BUILDING THE KERNELS
# ============================================================

def _kernels_one(conf, subjects, phenotype, mode, kernel, pooling=None,
                 k_start=0, k_end=None, ps=None, gammas=None,
                 nb_processes=NB_PROC, coef0=1.0, alphas=None,
                 standardize=False, reference_group=None,
                 edge_kernel='correlation', mean_group='discovery',
                 demean=False, cross_alphas=DEFAULT_CROSS,
                 pre_center=False, pre_normalize=False, keep_regions=False):
    """
    Kernels for ONE pooling. Returns (blocks, windows, combos), blocks[iw][ib]
    = (n, n) float64 NaN-mean kernel (keep_regions=False) or RegionKernels.
    pre_center / pre_normalize : region centering / normalization with
    statistics of the reference subjects, done here ('reference' mode); in
    'fold' mode they are False and handled inside the CV.
    """
    exclude_labels = helpers.get_exclude_labels(conf)
    gammas = _gamma_list(gammas)
    alphas = _alpha_list(alphas)
    ps = _p_list(ps)
    base_kernel, nonlin = resolve_kernel(
        kernel, None if gammas == [None] else gammas)
    composite = pooling in COMPOSITE
    part_names = COMPOSITE.get(pooling, (pooling,))
    crosses = ([float(c) for c in _cross_list(cross_alphas)] if composite
               else [None])
    check_pooling(mode, pooling, base_kernel)

    def outputs(ps_used):
        combos = [(p, a, c, g) for p in ps_used for a in alphas
                  for c in crosses for g in gammas]
        f = lambda v: np.nan if (v is None or isinstance(v, str)) else v
        return dict(p=np.array([c[0] for c in combos], dtype=float),
                    alpha=np.array([f(c[1]) for c in combos], dtype=float),
                    cross=np.array([f(c[2]) for c in combos], dtype=float),
                    gamma=np.array([f(c[3]) for c in combos], dtype=float))

    def load(subs, name):
        load_mode = 'features' if mode == 'connectome_from_features' else mode
        return Parallel(n_jobs=nb_processes, prefer='processes')(
            delayed(kern.load_data)(conf, s, phenotype, load_mode,
                                    exclude_labels, rank=None, pca=None,
                                    pooling=name)
            for s in subs)

    def demean_part(name):
        return mode != 'connectome' and (should_demean(demean, name)
                                         or should_demean(demean, pooling))

    def load_features(subs):
        out = []
        for name in part_names:
            X_ = np.stack(load(subs, name)).astype(np.float32)
            out.append(demean_parcels(X_) if demean_part(name) else X_)
        if len(out) == 2 and out[0].shape != out[1].shape:
            raise ValueError(f"'{part_names[0]}' and '{part_names[1]}' features "
                             f"have different shapes {out[0].shape} / "
                             f"{out[1].shape}.")
        return out

    def reference_subjects():
        if reference_group is None:
            return None
        return np.asarray(helpers.read_subjects(conf, reference_group)
                          ).astype(str)

    # ---- connectome: one kernel, no window, no p ----
    if mode == 'connectome':
        if any(p != 0 for p in ps):
            warnings.warn("Fractional scaling p is ignored in mode 'connectome'.")
        raw = load(subjects, pooling)
        arr = ref_arr = None
        if standardize or any(a is not None for a in alphas):
            arr = np.stack([np.asarray(c, dtype=np.float64) for c in raw])
            if standardize:
                ref = reference_subjects()
                ref_arr = arr if ref is None else np.stack(
                    [np.asarray(c, dtype=np.float64) for c in load(ref, pooling)])
        Kg = []
        for alpha in alphas:
            data = raw
            if arr is not None:
                A = tanh_transform(arr, alpha)
                if standardize:
                    R_ = A if ref_arr is arr else tanh_transform(ref_arr, alpha)
                    A = standardize_data(A, *standardization_stats(R_))
                    del R_
                data = list(A)
            K0 = np.nan_to_num(kern.connectome_kernel(data)).astype(np.float64)
            Kg += [apply_nonlinearity(K0, g, nonlin, coef0) for g in gammas]
        return [Kg], [(0, 0)], outputs([0.0])

    # ---- features ----
    n = len(subjects)
    region_ref = pre_center or pre_normalize
    ref = reference_subjects() if (standardize or region_ref) else None
    subs_u = [str(s) for s in subjects]      # analysed first, then extra reference
    if ref is not None:
        seen = set(subs_u)
        for s in ref:
            if s not in seen:
                subs_u.append(s)
                seen.add(s)
        pos_u = {s: i for i, s in enumerate(subs_u)}
        ref_idx = np.array(sorted({pos_u[s] for s in ref}))
    else:
        ref_idx = np.arange(n)

    combos_out = outputs(ps)
    X = load_features(subs_u)
    valid = np.logical_and.reduce([np.isfinite(x).all(axis=2) for x in X])
    n_u, R, m = X[0].shape
    n_k = n_u if region_ref else n
    windows = make_windows(k_start, k_end, m)
    S = (load_inv_sqrt(conf, phenotype, mean_group)
         if any(p != 0 for p in ps) else None)

    def window_blocks(Xa):
        """Per window: list over (cross, gamma) of kernels / RegionKernels."""
        out = []
        for a, b in windows:
            if mode == 'connectome_from_features':
                K0 = second_order_kernel(Xa[0][:n, :, a:b], base_kernel,
                                         edge_kernel=edge_kernel)
                out.append([apply_nonlinearity(K0, g, nonlin, coef0)
                            for g in gammas])
                continue
            n_cg = len(crosses) * len(gammas)
            stream = _region_kernel_stream(
                Xa, valid, a, b, n, n_k, composite, base_kernel, crosses,
                gammas, nonlin, coef0, pre_center, pre_normalize,
                ref_idx if region_ref else None)
            if keep_regions:
                Kst = [np.empty((R, n, n), dtype=np.float32)
                       for _ in range(n_cg)]
                dirty = [np.zeros(R, dtype=bool) for _ in range(n_cg)]
                for r, ks in enumerate(stream):
                    for j, K in enumerate(ks):
                        Kst[j][r] = K
                        dirty[j][r] = not np.isfinite(K).all()
                out.append([RegionKernels(k, d) for k, d in zip(Kst, dirty)])
            else:                                  # running weighted NaN-mean
                num = [np.zeros((n, n)) for _ in range(n_cg)]
                cnt = [np.zeros((n, n)) for _ in range(n_cg)]
                for ks in stream:
                    for j, K in enumerate(ks):
                        fin = np.isfinite(K)
                        if fin.all():
                            num[j] += K
                            cnt[j] += 1.0
                        else:
                            num[j] += np.where(fin, K, 0.0)
                            cnt[j] += fin
                out.append([np.divide(s, c, out=np.zeros_like(s), where=c > 0)
                            for s, c in zip(num, cnt)])
        return out

    blocks = [[] for _ in windows]
    for p in ps:
        if p == 0:
            Xp = X
        else:
            Wp = inv_sqrt_power(S, p, m, R)
            Xp = [apply_fractional(x, Wp) for x in X]
        for alpha in alphas:
            Xa = [tanh_transform(x, alpha) for x in Xp]
            if standardize:       # statistics of the reference subjects only
                Xa = [standardize_data(x, *standardization_stats(x[ref_idx]))
                      for x in Xa]
            for iw, wb in enumerate(window_blocks(Xa)):
                blocks[iw].extend(wb)
            del Xa
        del Xp
    return blocks, windows, combos_out


def build_bank(conf, subjects, phenotype, mode, kernel, k_start=0, k_end=None,
               ps=None, gammas=None, nb_processes=NB_PROC, coef0=1.0,
               alphas=None, standardize=False, reference_group=None,
               edge_kernel='correlation', mean_group='discovery', pooling=None,
               demean='rms', cross_alphas=DEFAULT_CROSS, center_regions=False,
               normalize_regions=False, region_stats='fold', lasso=None,
               lasso_max_pairs=None):
    """
    Build the KernelBank of all (window, pooling, cross, p, alpha, gamma
    [, lasso]) combinations. In mode 'features' one kernel is computed per
    region, optionally centered / normalized (statistics inside every training
    fold, or on the reference group), then combined by a (weighted) NaN-mean;
    the weights are 1 or learned by the non-negative lasso inside every
    training set.
    """
    if region_stats not in ('fold', 'reference'):
        raise ValueError("region_stats must be 'fold' or 'reference'.")
    names = _pooling_list(pooling)
    base_kernel = resolve_kernel(kernel, None if gammas is None else gammas)[0]
    for nm in names:
        check_pooling(mode, nm, base_kernel)
    lasso_grid = _lasso_list(lasso)
    regional = mode == 'features'
    if not regional and (lasso_grid is not None or center_regions
                         or normalize_regions):
        warnings.warn(f"`lasso`, `center_regions` and `normalize_regions` only "
                      f"apply to mode 'features'; ignored in mode '{mode}'.")
        lasso_grid, center_regions, normalize_regions = None, False, False
    in_fold = region_stats == 'fold'
    fold_norm = regional and in_fold and normalize_regions
    fold_center = regional and in_fold and center_regions
    kw = dict(k_start=k_start, k_end=k_end, ps=ps, gammas=gammas,
              nb_processes=nb_processes, coef0=coef0, alphas=alphas,
              standardize=standardize, reference_group=reference_group,
              edge_kernel=edge_kernel, mean_group=mean_group, demean=demean,
              cross_alphas=cross_alphas,
              pre_center=regional and not in_fold and center_regions,
              pre_normalize=regional and not in_fold and normalize_regions,
              keep_regions=lasso_grid is not None or fold_norm)
    parts = [_kernels_one(conf, subjects, phenotype, mode, kernel, pooling=nm,
                          **kw) for nm in names]
    windows = parts[0][1]
    for q in parts[1:]:
        if list(q[1]) != list(windows):
            raise ValueError("The poolings give different feature windows; "
                             "cannot stack them.")
    blocks = [sum((q[0][iw] for q in parts), []) for iw in range(len(windows))]
    base = {k: np.concatenate([q[2][k] for q in parts])
            for k in ('p', 'alpha', 'gamma', 'cross')}
    base['pooling'] = np.concatenate(
        [np.full(len(q[2]['p']), j, dtype=float) for j, q in enumerate(parts)])
    parts = None
    return KernelBank(blocks, windows, base, names, lasso_grid,
                      lasso_max_pairs, fold_center, fold_norm)


# ============================================================
# BEHAVIOR / PHENOTYPES
# ============================================================

def load_targets(conf, covariates, group, targets):
    """Behavior + covariates + group column, read from conf['prediction']."""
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
# NESTED CV BUILDING BLOCKS
# ============================================================

def _krr_predict(K_a, K_b, Y_a, lambdas, fit_intercept):
    """Kernel ridge for every lambda: (len(lambdas), n_b, T)."""
    m = 0.0
    if fit_intercept:
        m = Y_a.mean(axis=0)
        Y_a = Y_a - m
    s, U = np.linalg.eigh(K_a)
    s = np.clip(s, 0, None)
    KU = K_b @ U
    UtY = U.T @ Y_a
    return np.stack([KU @ (UtY / (s + lam)[:, None]) + m for lam in lambdas])


def _scores(true, pred):
    """R2, Pearson r and calibration slope (observed regressed on predicted)."""
    with np.errstate(divide='ignore', invalid='ignore'):
        sse = ((true - pred) ** 2).sum(0)
        sst = ((true - true.mean(0)) ** 2).sum(0)
        r2 = 1 - sse / sst
        tc, pc = true - true.mean(0), pred - pred.mean(0)
        corr = (tc * pc).sum(0) / np.sqrt((tc ** 2).sum(0) * (pc ** 2).sum(0))
        slope = (tc * pc).sum(0) / (pc ** 2).sum(0)
    slope = np.where(np.isfinite(slope), slope, np.nan)
    return r2, corr, slope


def _outer_splits(n, G, n_splits, n_repeats, random_state):
    return list(RepeatedGroupKFold(
        n_splits=n_splits, n_repeats=n_repeats, random_state=random_state,
    ).split(np.arange(n), groups=G))


def _residualize(Y, C, tr, te):
    """Regress covariates out on the training set only."""
    Y_tr, cov_te = Y[tr], 0.0
    if C is not None:
        lin = LinearRegression().fit(C[tr], Y_tr)
        Y_tr = Y_tr - lin.predict(C[tr])
        cov_te = lin.predict(C[te])
    return Y_tr, cov_te


def _inner_targets(Y, C, tr, inner):
    """Per inner fold: (train targets, validation targets), residualized on the inner train."""
    out = []
    for itr, iva in inner:
        a, b = tr[itr], tr[iva]
        Y_a, cov_b = _residualize(Y, C, a, b)
        out.append((Y_a, Y[b] - cov_b))
    return out


def _column_groups(group_of_col):
    return [np.flatnonzero(group_of_col == g) for g in np.unique(group_of_col)]


def _inner_scores(bank, Y, C, tr, inner, lambdas, fit_intercept, center,
                  normalize, group_of_col):
    """
    Inner-CV R2 for every (window, combo, lambda, column). Region statistics
    (norms) and lasso weights are learned on each inner TRAIN set, once per
    weight group (= selection group) and shared by all lasso penalties.
    """
    T = Y.shape[1]
    inner_Y = _inner_targets(Y, C, tr, inner)
    groups = (_column_groups(group_of_col) if bank.lasso is not None
              else [np.arange(T)])
    scores = np.zeros((bank.n_w, bank.n_c, len(lambdas), T))
    for iw in range(bank.n_w):
        for ib in range(bank.n_base):
            for (itr, iva), (Y_a, Y_v) in zip(inner, inner_Y):
                a, b = tr[itr], tr[iva]
                scale, Ws = bank.fit(iw, ib, a, [Y_a[:, c] for c in groups])
                for gi, cols in enumerate(groups):
                    W = None if Ws is None else Ws[gi]
                    Yv, Ya = Y_v[:, cols], Y_a[:, cols]
                    sst = ((Yv - Yv.mean(0)) ** 2).sum(0)
                    for il in range(bank.n_las):
                        ic = ib * bank.n_las + il
                        K_a, K_b = bank.block(iw, ic, W, scale, a, b, center,
                                              normalize)
                        P = _krr_predict(K_a, K_b, Ya, lambdas, fit_intercept)
                        sse = ((Yv[None] - P) ** 2).sum(1)
                        scores[iw, ic][:, cols] += np.where(
                            sst > 0, 1 - sse / np.where(sst > 0, sst, 1), 0.0)
    return scores / len(inner)


def _select(scores, group_of_col, n_groups):
    """
    Selection from scores (n_w, n_c, n_l, n_cols). Columns of a group share ONE
    (window, combo, lambda): the mean inner R2 over the group is maximized.
    Per window the best combo / lambda is kept; w_sel is the best window.
    Returns w_sel (n_groups,), combo and lambda indices (n_w, n_cols) each.
    """
    n_w, n_c, n_l, n_cols = scores.shape
    W = np.zeros((n_cols, n_groups))
    W[np.arange(n_cols), group_of_col] = 1.0
    W /= W.sum(0, keepdims=True)
    group_val = np.einsum('wclk,kG->wclG', scores, W)
    flat = group_val.reshape(n_w, n_c * n_l, n_groups)
    best = flat.argmax(axis=1)
    win_val = np.take_along_axis(flat, best[:, None, :], axis=1)[:, 0, :]
    w_sel = win_val.argmax(axis=0)
    c_grp, l_grp = np.divmod(best, n_l)
    return w_sel, c_grp[:, group_of_col], l_grp[:, group_of_col]


def _refit(bank, Y_tr, tr, te, iw, cols, g, l, group_of_col, lambdas,
           fit_intercept, center, normalize):
    """
    Refit on the outer training set for window iw, columns `cols` of Y_tr, with
    per-column combo / lambda indices g, l. Region norms and lasso weights are
    learned on the outer train with the targets of the column's weight group.
    Returns (predictions (len(te), len(cols)), weights (len(cols), R) float32
    of the region weights used, or None without lasso).
    """
    out = np.empty((len(te), len(cols)))
    wts = (np.full((len(cols), bank.n_regions), np.nan, dtype=np.float32)
           if bank.lasso is not None else None)
    wg = (group_of_col if bank.lasso is not None
          else np.zeros_like(group_of_col))
    gcol = wg[cols]
    ugrp = np.unique(gcol)
    subs = {grp: np.flatnonzero(gcol == grp) for grp in ugrp}

    fits = {}                    # ib -> (scale, {group: (n_las, R) weights})
    if bank.keep_regions:
        needs = {}
        for grp in ugrp:
            for ic in np.unique(g[subs[grp]]):
                lst = needs.setdefault(int(ic) // bank.n_las, [])
                if grp not in lst:
                    lst.append(grp)
        for ib, grps in needs.items():
            scale, Ws = bank.fit(iw, ib, tr,
                                 [Y_tr[:, np.flatnonzero(wg == q)] for q in grps])
            fits[ib] = (scale, None if Ws is None else dict(zip(grps, Ws)))

    for grp in ugrp:
        sub = subs[grp]
        for ic in np.unique(g[sub]):
            ib, il = divmod(int(ic), bank.n_las)
            scale, Wd = fits.get(ib, (None, None))
            W = None if Wd is None else Wd[grp]
            K_a, K_b = bank.block(iw, ic, W, scale, tr, te, center, normalize)
            s2 = sub[g[sub] == ic]
            P = _krr_predict(K_a, K_b, Y_tr[:, cols[s2]], lambdas,
                             fit_intercept)
            out[:, s2] = P[l[s2], :, np.arange(len(s2))].T
            if wts is not None:
                wts[s2] = W[il]
    return out, wts


def _fold(bank, Y, C, G, tr, te, split_id, lambdas, inner_splits,
          random_state, fit_intercept, center, normalize, add_back_covariates,
          multioutput=True, refit_all_windows=True):
    n_w, T = bank.n_w, Y.shape[1]
    Y_tr, cov_te = _residualize(Y, C, tr, te)
    inner = list(RepeatedGroupKFold(
        n_splits=inner_splits, n_repeats=1,
        random_state=random_state + split_id,
    ).split(tr, groups=None if G is None else G[tr]))

    if multioutput:
        group_of_col, n_groups = np.zeros(T, dtype=int), 1
    else:
        group_of_col, n_groups = np.arange(T), T
    scores = _inner_scores(bank, Y, C, tr, inner, lambdas, fit_intercept,
                           center, normalize, group_of_col)
    w_arr, g_c, l_c = _select(scores, group_of_col, n_groups)
    w_cols = w_arr[group_of_col]

    cols = np.arange(T)
    preds = np.full((n_w, len(te), T), np.nan)
    wts_w = (np.full((n_w, T, bank.n_regions), np.nan, dtype=np.float32)
             if bank.lasso is not None else None)
    todo = range(n_w) if refit_all_windows else np.unique(w_cols)
    for iw in todo:
        preds[iw], wt = _refit(bank, Y_tr, tr, te, iw, cols, g_c[iw], l_c[iw],
                               group_of_col, lambdas, fit_intercept, center,
                               normalize)
        if wts_w is not None:
            wts_w[iw] = wt
    w_sel = None                  # weights of the selected window, per group
    if wts_w is not None:
        w_sel = wts_w[w_cols, np.arange(T)]
        if multioutput:
            w_sel = w_sel[:1]

    if add_back_covariates:
        preds = preds + cov_te
        true = Y[te]
    else:
        true = Y[te] - cov_te
    mean_T = scores.mean(axis=3, keepdims=True) if multioutput else scores
    return split_id, te, preds, true, w_cols, g_c, l_c, mean_T, w_sel


def cross_validate(bank, Y, C, G, lambdas, n_splits=10, n_repeats=10,
                   inner_splits=5, fit_intercept=True, center=True,
                   normalize=True, add_back_covariates=False, random_state=10,
                   n_jobs=10, multioutput=True, refit_all_windows=True):
    """
    Nested CV. multioutput=True: the columns of Y share ONE (window, pooling,
    cross, p, alpha, gamma, lasso, lambda) selected on the mean inner R2;
    multioutput=False: selected (and, with lasso, region weights learned)
    separately for each column. res['region_weights'] (rep, fold, 1 or T, R):
    weights of the final refit of every outer fold (empty without lasso).
    """
    n, T = Y.shape
    n_w, n_c = bank.n_w, bank.n_c
    n_out = 1 if multioutput else T
    lambdas = np.asarray(lambdas, dtype=float)
    combo_vals = {k: np.asarray(bank.combos[k], dtype=float)
                  for k in COMBO_KEYS}
    win = np.asarray(bank.windows, dtype=int).reshape(n_w, 2)
    splits = _outer_splits(n, G, n_splits, n_repeats, random_state)

    out = Parallel(n_jobs=n_jobs, backend='loky')(
        delayed(_fold)(bank, Y, C, G, tr, te, i, lambdas, inner_splits,
                       random_state, fit_intercept, center, normalize,
                       add_back_covariates, multioutput, refit_all_windows)
        for i, (tr, te) in enumerate(splits))

    R, S = n_repeats, n_splits
    t_idx = np.arange(T)
    keys = COMBO_KEYS + ('lambda',)
    pred_fixed = np.full((R, n_w, n, T), np.nan)
    pred_nested = np.zeros((R, n, T))
    y_true = np.zeros((R, n, T))
    sel_window = np.zeros((R, S, n_out), dtype=int)
    sel = {k: np.zeros((R, S, T)) for k in keys}
    per_window = {k: np.zeros((R, S, n_w, T)) for k in keys}
    inner_scores = np.zeros((R, S, n_w, n_c, len(lambdas), n_out))
    region_weights = (np.full((R, S, n_out, bank.n_regions), np.nan,
                              dtype=np.float32)
                      if bank.lasso is not None else np.zeros((R, S, n_out, 0),
                                                              dtype=np.float32))

    for split_id, te, preds, true, w_cols, g_c, l_c, mean_T, w_sel in out:
        rep, f = divmod(split_id, S)
        pred_fixed[rep][:, te] = preds
        pred_nested[rep, te] = preds[w_cols, :, t_idx].T
        y_true[rep, te] = true
        sel_window[rep, f] = w_cols[:n_out]
        g_sel = g_c[w_cols, t_idx]
        for k, v in combo_vals.items():
            sel[k][rep, f] = v[g_sel]
            per_window[k][rep, f] = v[g_c]
        sel['lambda'][rep, f] = lambdas[l_c[w_cols, t_idx]]
        per_window['lambda'][rep, f] = lambdas[l_c]
        inner_scores[rep, f] = mean_T
        if w_sel is not None:
            region_weights[rep, f] = w_sel

    res = dict(pred_fixed=pred_fixed, pred_nested=pred_nested, y_true=y_true,
               fixed_windows=bool(refit_all_windows),
               selected_window=sel_window,
               selected_kstart=win[sel_window, 0],
               selected_kend=win[sel_window, 1],
               inner_scores=inner_scores, region_weights=region_weights)
    for k in keys:
        res[f'selected_{k}'] = sel[k]
        res[f'{k}_per_window'] = per_window[k]
    return res


# ============================================================
# PERMUTATION TEST
# ============================================================

def make_family_permutations(n, n_permutations, random_state=0, groups=None,
                             default_group=None):
    """
    Restricted permutations: whole families are swapped among families of the
    SAME size (member order kept); singletons among themselves. y_perm = y[perm].
    """
    rng = np.random.default_rng(random_state)
    perms = np.empty((n_permutations, n), dtype=np.int32)
    if groups is None:
        for p in range(n_permutations):
            perms[p] = rng.permutation(n)
        return perms

    g = np.asarray(groups).astype(str).copy()
    if default_group is not None:
        unrelated = np.flatnonzero(g == str(default_group))
        g[unrelated] = [f"__unrelated_{i}" for i in unrelated]
    _, inverse = np.unique(g, return_inverse=True)
    members = [np.flatnonzero(inverse == k) for k in range(inverse.max() + 1)]
    sizes = np.array([len(m) for m in members])
    by_size = [np.flatnonzero(sizes == s) for s in np.unique(sizes)]
    for p in range(n_permutations):
        perm = np.arange(n)
        for family_ids in by_size:
            shuffled = rng.permutation(family_ids)
            for src, dst in zip(family_ids, shuffled):
                perm[members[src]] = members[dst]
        perms[p] = perm
    return perms


def _perm_pvalues(observed, null):
    """Uncorrected p, FWER p (max statistic), p of the mean, observed mean."""
    n_perm = null.shape[0]
    null0 = np.nan_to_num(null, nan=-np.inf)
    p_unc = (1 + (null0 >= observed).sum(0)) / (n_perm + 1)
    null_max = null0.max(1)
    p_fwer = (1 + (null_max[:, None] >= observed).sum(0)) / (n_perm + 1)
    p_unc = np.where(np.isnan(observed), np.nan, p_unc)
    p_fwer = np.where(np.isnan(observed), np.nan, p_fwer)
    obs_mean = np.nanmean(observed)
    null_mean = np.nanmean(null, axis=1)
    p_mean = (1 + (null_mean >= obs_mean).sum()) / (n_perm + 1)
    return p_unc, p_fwer, p_mean, obs_mean


def _perm_chunk(bank, fitted, resid, C, G, outer_splits, n_repeats, n_splits,
                inner_splits, random_state, add_back_covariates, lambdas,
                perm_idx, multioutput=True, fit_intercept=True, center=True,
                normalize=True):
    n, T = resid.shape
    c = perm_idx.shape[0]
    n_cols = c * T
    Y = (fitted[None] + resid[perm_idx]).transpose(1, 0, 2).reshape(n, n_cols)
    if multioutput:
        n_groups, group_of_col = c, np.repeat(np.arange(c), T)
    else:
        n_groups, group_of_col = n_cols, np.arange(n_cols)

    r2_out = np.zeros((n_repeats, c, T))
    corr_out = np.zeros((n_repeats, c, T))
    for rep in range(n_repeats):
        pred = np.zeros((n, n_cols))
        true = np.zeros((n, n_cols))
        for k in range(n_splits):
            split_id = rep * n_splits + k
            tr, te = outer_splits[split_id]
            Y_tr, cov_te = _residualize(Y, C, tr, te)
            inner = list(RepeatedGroupKFold(
                n_splits=inner_splits, n_repeats=1,
                random_state=random_state + split_id,
            ).split(tr, groups=None if G is None else G[tr]))
            scores = _inner_scores(bank, Y, C, tr, inner, lambdas,
                                   fit_intercept, center, normalize,
                                   group_of_col)
            w_sel, g_win, l_win = _select(scores, group_of_col, n_groups)
            w_cols = w_sel[group_of_col]
            pred_te = np.empty((len(te), n_cols))
            for iw in np.unique(w_cols):
                cols = np.flatnonzero(w_cols == iw)
                pred_te[:, cols], _ = _refit(
                    bank, Y_tr, tr, te, iw, cols, g_win[iw, cols],
                    l_win[iw, cols], group_of_col, lambdas, fit_intercept,
                    center, normalize)
            if add_back_covariates:
                pred_te = pred_te + cov_te
                true_te = Y[te]
            else:
                true_te = Y[te] - cov_te
            pred[te] = pred_te
            true[te] = true_te
        r2_col, corr_col, _ = _scores(true, pred)
        r2_out[rep] = r2_col.reshape(c, T)
        corr_out[rep] = corr_col.reshape(c, T)
    return r2_out.mean(0), corr_out.mean(0)


def permutation_test(bank, Y, C, G, lambdas, n_permutations=1000,
                     permutation_random_state=0, n_repeats=1,
                     multioutput=True, n_splits=10, inner_splits=5,
                     fit_intercept=True, center=True, normalize=True,
                     add_back_covariates=False, random_state=10, n_jobs=10,
                     n_chunks=None):
    """
    Permutation test of the NESTED cross-validated performance (all
    hyper-parameters, and the lasso weights, re-selected inside every fold for
    every permutation). Y permuted jointly across targets, family-aware;
    Freedman-Lane with covariates; same splits as the observed run. With lasso
    this is expensive: weights are refitted for every permutation.
    """
    n, T = Y.shape
    R = int(n_repeats)
    perms = make_family_permutations(n, n_permutations,
                                     random_state=permutation_random_state,
                                     groups=G)
    all_perms = np.vstack([np.arange(n, dtype=np.int32)[None], perms])
    fitted = (LinearRegression().fit(C, Y).predict(C) if C is not None
              else np.zeros_like(Y))
    resid = Y - fitted
    splits = _outer_splits(n, G, n_splits, R, random_state)

    n_chunks = n_chunks or n_jobs or (os.cpu_count() or 1)
    n_chunks = max(1, min(int(n_chunks), len(all_perms)))
    chunks = np.array_split(np.arange(len(all_perms)), n_chunks)
    chunk_results = Parallel(n_jobs=n_jobs, backend='loky')(
        delayed(_perm_chunk)(
            bank, fitted, resid, C, G, splits, R, n_splits, inner_splits,
            random_state, add_back_covariates,
            np.asarray(lambdas, dtype=float), all_perms[idx], multioutput,
            fit_intercept, center, normalize)
        for idx in chunks)

    out = {"permutations": perms, "n_repeats": R}
    for m, name in enumerate(["r2", "correlation"]):
        stat = np.vstack([r[m] for r in chunk_results])
        observed, null = stat[0], stat[1:]
        p_unc, p_fwer, p_mean, obs_mean = _perm_pvalues(observed, null)
        out[name] = {"observed": observed, "null": null,
                     "p_uncorrected": p_unc, "p_fwer_targets": p_fwer,
                     "observed_mean": obs_mean,
                     "null_mean": np.nanmean(null, axis=1), "p_mean": p_mean}
    return out


def permutation_table(perm, targets):
    """Observed statistic and permutation p-values, per target and mean."""
    n_perm = perm['r2']['null'].shape[0]
    rows = []
    for metric in ('r2', 'correlation'):
        d = perm[metric]
        for t, name in enumerate(targets):
            rows.append(dict(metric=metric, target=name,
                             observed=d['observed'][t],
                             p_uncorrected=d['p_uncorrected'][t],
                             p_fwer_targets=d['p_fwer_targets'][t],
                             n_permutations=n_perm,
                             n_repeats=perm['n_repeats']))
        rows.append(dict(metric=metric, target='mean',
                         observed=float(d['observed_mean']),
                         p_uncorrected=float(d['p_mean']),
                         p_fwer_targets=np.nan, n_permutations=n_perm,
                         n_repeats=perm['n_repeats']))
    return pd.DataFrame(rows)


# ============================================================
# TABLES
# ============================================================

def results_table(res, windows, targets):
    """
    kind='fixed': window fixed, other hyper-parameters selected by the inner CV
    for that window. kind='nested': window selected too (k_start/k_end = NaN).
    """
    rows = []

    def add(kind, w, rep, r2, corr, slope):
        ks, ke = (np.nan, np.nan) if w is None else w
        base = dict(kind=kind, k_start=ks, k_end=ke, repetition=rep + 1)
        for t, name in enumerate(targets):
            rows.append(dict(base, target=name, r2=r2[t], corr=corr[t],
                             slope=slope[t]))
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            rows.append(dict(base, target='mean', r2=np.nanmean(r2),
                             corr=np.nanmean(corr), slope=np.nanmedian(slope)))

    for rep in range(res['y_true'].shape[0]):
        true = res['y_true'][rep]
        if res.get('fixed_windows', True):
            for iw, w in enumerate(windows):
                add('fixed', w, rep, *_scores(true, res['pred_fixed'][rep, iw]))
        add('nested', None, rep, *_scores(true, res['pred_nested'][rep]))
    return pd.DataFrame(rows)


def positive_scores(table, kind='nested', window=None):
    """Summary over targets with mean R2 > 0: (n_pos, n_targets, R2, r, slope)."""
    d = table[(table['kind'] == kind) & (table['target'] != 'mean')]
    if window is not None:
        d = d[(d['k_start'] == window[0]) & (d['k_end'] == window[1])]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        per = d.groupby('target')[['r2', 'corr', 'slope']].mean()
        pos = per[per['r2'] > 0]
        if len(pos) == 0:
            return 0, len(per), np.nan, np.nan, np.nan
        return (len(pos), len(per), pos['r2'].mean(), pos['corr'].mean(),
                pos['slope'].median())


def _col(arr, t):
    """Column t of an array whose last axis is 1 (common selection) or T."""
    return arr[..., t if arr.shape[-1] > 1 else 0].ravel()


def parameter_table(res, targets, pooling_names):
    """Per target: summary of the hyper-parameters selected over folds x repetitions."""
    names = [pooling_name(n) for n in pooling_names]
    rows = []
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        for t, name in enumerate(targets):
            ks, ke = _col(res['selected_kstart'], t), _col(res['selected_kend'], t)
            lam = res['selected_lambda'][..., t].ravel()
            pool_sel = res['selected_pooling'][..., t].ravel()
            rows.append(dict(
                target=name,
                pooling_mode=names[int(pd.Series(pool_sel).mode().iloc[0])],
                cross_mean=np.nanmean(res['selected_cross'][..., t]),
                cross_sd=np.nanstd(res['selected_cross'][..., t]),
                k_start_mode=pd.Series(ks).mode().iloc[0], k_start_mean=ks.mean(),
                k_end_mode=pd.Series(ke).mode().iloc[0], k_end_mean=ke.mean(),
                p_mean=np.nanmean(res['selected_p'][..., t]),
                p_sd=np.nanstd(res['selected_p'][..., t]),
                alpha_mean=np.nanmean(res['selected_alpha'][..., t]),
                gamma_mean=np.nanmean(res['selected_gamma'][..., t]),
                lasso_mean=np.nanmean(res['selected_lasso'][..., t]),
                lasso_sd=np.nanstd(res['selected_lasso'][..., t]),
                log10_lambda_mean=np.log10(lam).mean(),
                log10_lambda_sd=np.log10(lam).std()))
    return pd.DataFrame(rows)


def _param_specs(res, windows, combos, lambdas, pooling_names):
    """(label, result key, grid, formatter) of every selectable parameter."""
    w = np.asarray(windows, dtype=int)
    names = [pooling_name(n) for n in pooling_names]
    nan_fmt = lambda f: (lambda v: 'none' if np.isnan(v) else f(v))
    return [('k_start', 'selected_kstart', np.unique(w[:, 0]).astype(float),
             lambda v: f'{v:.0f}'),
            ('k_end', 'selected_kend', np.unique(w[:, 1]).astype(float),
             lambda v: f'{v:.0f}'),
            ('pooling', 'selected_pooling',
             np.unique(np.asarray(combos['pooling'], float)),
             lambda v: names[int(v)]),
            ('cross', 'selected_cross', _grid_with_nan(combos['cross']),
             nan_fmt(lambda v: f'{v:.3g}')),
            ('p', 'selected_p', np.unique(np.asarray(combos['p'], float)),
             lambda v: f'{v:.3g}'),
            ('alpha', 'selected_alpha', _grid_with_nan(combos['alpha']),
             nan_fmt(lambda v: f'{v:.3g}')),
            ('gamma', 'selected_gamma', _grid_with_nan(combos['gamma']),
             nan_fmt(lambda v: f'{v:.3g}')),
            ('lasso', 'selected_lasso', _grid_with_nan(combos['lasso']),
             nan_fmt(lambda v: f'{v:.3g}')),
            ('lambda', 'selected_lambda', np.asarray(lambdas, float),
             lambda v: f'{v:.2g}')]


def hyperparameter_summary(res, windows, targets, combos, lambdas,
                           multioutput, pooling_names):
    """Text summary of the selected hyper-parameters (verbose mode)."""
    def freq(values, grid, fmt):
        v = np.asarray(values, dtype=float).ravel()
        items = [(g, np.isclose(v, g, equal_nan=True).mean()) for g in grid]
        return ', '.join(f'{fmt(g)}: {100 * f:.0f}%' for g, f in items if f > 0)

    specs = [s for s in _param_specs(res, windows, combos, lambdas,
                                     pooling_names)
             if len(s[2]) > 1 or s[0] == 'lambda']
    lines = []
    if multioutput:
        for label, key, grid, fmt in specs:
            lines.append(f"    {label:7s}: {freq(_col(res[key], 0), grid, fmt)}")
    else:
        for t, name in enumerate(targets):
            lines.append(f"    {name}: " + ' | '.join(
                f"{label} {freq(_col(res[key], t), grid, fmt)}"
                for label, key, grid, fmt in specs))
    return '\n'.join(lines)


# ============================================================
# PLOTS
# ============================================================

_METRICS = (('r2', 'R²'), ('corr', 'correlation'),
            ('slope', 'calibration slope'))
_PERM_NAME = {'r2': 'r2', 'corr': 'correlation'}


def _plt():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    return plt


def _savefig(fig, path):
    import matplotlib.pyplot as plt
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _selection_freq(values, grid):
    """values (rep, fold, C) -> (C, len(grid)) selection frequencies."""
    v = np.asarray(values, dtype=float)
    v = v.reshape(-1, v.shape[-1])
    return np.array([[np.isclose(v[:, c], g, equal_nan=True).mean() for g in grid]
                     for c in range(v.shape[1])])


def _plot_selection(values, grid, names, path, xlabel, title, labels=None,
                    color='C0'):
    """Bar of selection frequency (+ target x value heatmap if per target)."""
    plt = _plt()
    freq = _selection_freq(values, grid)
    labels = labels or [f'{g:.3g}' for g in grid]
    n_c, n_g = freq.shape
    x = np.arange(n_g)
    rot = 45 if max(len(s) for s in labels) > 4 else 0

    if n_c == 1 or names is None or len(names) != n_c:
        fig, ax = plt.subplots(figsize=(max(4.5, 0.6 * n_g + 2.5), 3.8))
        ax.bar(x, freq.mean(0), color=color)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=rot)
        ax.set_ylabel('selection frequency')
        ax.set_xlabel(xlabel)
        ax.set_title(title)
        _savefig(fig, path)
        return

    fig, (ax0, ax1) = plt.subplots(
        2, 1, figsize=(max(5, 0.6 * n_g + 3), 2.6 + 0.3 * n_c),
        gridspec_kw={'height_ratios': [1, max(1.5, 0.3 * n_c)]})
    ax0.bar(x, freq.mean(0), color=color)
    ax0.set_xticks(x)
    ax0.set_xticklabels([])
    ax0.set_ylabel('freq. (all targets)')
    ax0.set_title(title)
    im = ax1.imshow(freq, aspect='auto', vmin=0, vmax=1, cmap='viridis')
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=rot)
    ax1.set_yticks(range(n_c))
    ax1.set_yticklabels(names, fontsize=8)
    ax1.set_xlabel(xlabel)
    if freq.size <= 200:
        for i in range(n_c):
            for j in range(n_g):
                if freq[i, j] >= 0.05:
                    ax1.text(j, i, f'{freq[i, j]:.2f}', ha='center', va='center',
                             color='w' if freq[i, j] < 0.6 else 'k', fontsize=6)
    fig.colorbar(im, ax=[ax0, ax1], label='selection frequency', pad=0.02)
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)


def _heat(ax, fig, M, xl, yl, xlabel, ylabel, title):
    im = ax.imshow(M, aspect='auto', origin='lower', cmap='viridis')
    ax.set_xticks(range(len(xl)))
    ax.set_xticklabels(xl, rotation=45 if max(len(s) for s in xl) > 4 else 0)
    ax.set_yticks(range(len(yl)))
    ax.set_yticklabels(yl, fontsize=7 if len(yl) > 20 else 10)
    if np.isfinite(M).any():
        i, j = np.unravel_index(np.nanargmax(M), M.shape)
        ax.plot(j, i, '*', color='red', ms=14)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    fig.colorbar(im, ax=ax, label='inner-CV R²')


def _window_grid(windows):
    return sorted({w[0] for w in windows}), sorted({w[1] for w in windows})


def plot_parameter_selection(res, windows, combos, lambdas, targets, fig_dir,
                             prefix, pooling_names, title='',
                             connectome=False, common=True):
    """One figure per selected parameter plus the inner-CV score landscape."""
    plt = _plt()
    names = None if common else list(targets)
    out = []
    lambdas = np.asarray(lambdas)

    def path(s):
        p = os.path.join(fig_dir, f'{prefix}_param_{s}.png')
        out.append(p)
        return p

    fname = {'k_start': 'kstart', 'k_end': 'kend', 'pooling': 'pooling',
             'cross': 'cross', 'p': 'p', 'alpha': 'alpha', 'gamma': 'gamma',
             'lasso': 'lasso', 'lambda': 'lambda'}
    xlab = {'k_start': 'first feature k_start', 'k_end': 'last feature k_end',
            'pooling': 'pooling',
            'cross': 'cross-sign weight alpha (kernel_from_relu)',
            'p': 'p (W^-(1/2+p))', 'alpha': 'alpha (tanh gain)',
            'gamma': 'gamma', 'lasso': 'lasso penalty ratio lam / lam_max',
            'lambda': 'log10 lambda'}
    color = {'k_start': 'C0', 'k_end': 'C0', 'pooling': 'C5', 'cross': 'C6',
             'p': 'C4', 'alpha': 'C1', 'gamma': 'C2', 'lasso': 'C7',
             'lambda': 'C3'}
    for label, key, grid, fmt in _param_specs(res, windows, combos, lambdas,
                                              pooling_names):
        if label != 'lambda' and len(grid) <= 1:
            continue
        if label in ('k_start', 'k_end') and connectome:
            continue
        labels = ([f'{np.log10(g):.1f}' for g in grid] if label == 'lambda'
                  else [fmt(g) for g in grid])
        _plot_selection(res[key], grid, names, path(fname[label]), xlab[label],
                        f'{title}: selected {label}', labels=labels,
                        color=color[label])

    M = res['inner_scores'].mean(axis=(0, 1, 5))
    n_w, n_c, n_l = M.shape
    lam_lab = [f'{np.log10(l):.1f}' for l in lambdas]
    combo_lab = _combo_labels(combos, pooling_names)

    panels = []
    if not connectome and n_w > 1:
        starts, ends = _window_grid(windows)
        mat = np.full((len(starts), len(ends)), np.nan)
        for (s, e), v in zip(windows, np.nanmax(M, axis=(1, 2))):
            mat[starts.index(s), ends.index(e)] = v
        panels.append(('heat', mat, [str(e) for e in ends],
                       [str(s) for s in starts], 'k_end', 'k_start',
                       'best over the other hyper-parameters'))
    if n_c > 1:
        panels.append(('heat', np.nanmax(M, axis=0), lam_lab, combo_lab,
                       'log10 lambda',
                       'pooling / cross / p / alpha / gamma / lasso',
                       'best over window'))
    if not panels:
        iw, ic, _ = np.unravel_index(np.nanargmax(M), M.shape)
        panels.append(('line', M[iw, ic], lam_lab, None, 'log10 lambda',
                       'inner-CV R²', 'best window / combo'))

    fig, axes = plt.subplots(1, len(panels), figsize=(5.4 * len(panels), 4.4),
                             squeeze=False)
    for ax, (kind, mat, xl, yl, xlab_, ylab, sub) in zip(axes[0], panels):
        if kind == 'line':
            ax.plot(range(len(xl)), mat, 'o-')
            ax.set_xticks(range(len(xl)))
            ax.set_xticklabels(xl, rotation=45)
            ax.set_xlabel(xlab_)
            ax.set_ylabel(ylab)
            ax.set_title(f'Inner-CV score ({sub})')
        else:
            _heat(ax, fig, mat, xl, yl, xlab_, ylab, f'Inner-CV score ({sub})')
    fig.suptitle(f'{title}: inner-CV landscape (mean over folds, repetitions, '
                 f'targets; red star = max)', fontsize=10)
    _savefig(fig, path('inner_cv'))
    return out


def plot_performance_vs_window(table, windows, path, title=''):
    """Outer-CV R2 / r / slope for every FIXED window (mean over targets, reps)."""
    plt = _plt()
    fixed = table[(table['kind'] == 'fixed') & (table['target'] == 'mean')]
    if fixed.empty:
        return False
    nested = table[(table['kind'] == 'nested') & (table['target'] == 'mean')]
    starts, ends = _window_grid(windows)
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.6))
    for ax, (metric, label) in zip(axes, _METRICS):
        mat = np.full((len(starts), len(ends)), np.nan)
        for (s, e), v in fixed.groupby(['k_start', 'k_end'])[metric].mean().items():
            mat[starts.index(int(s)), ends.index(int(e))] = v
        im = ax.imshow(mat, aspect='auto', origin='lower', cmap='viridis')
        ax.set_xticks(range(len(ends)))
        ax.set_xticklabels([str(e) for e in ends])
        ax.set_yticks(range(len(starts)))
        ax.set_yticklabels([str(s) for s in starts])
        if metric != 'slope' and np.isfinite(mat).any():
            i, j = np.unravel_index(np.nanargmax(mat), mat.shape)
            ax.plot(j, i, '*', color='red', ms=14)
        if mat.size <= 60:
            for i in range(mat.shape[0]):
                for j in range(mat.shape[1]):
                    if np.isfinite(mat[i, j]):
                        ax.text(j, i, f'{mat[i, j]:.3f}', ha='center',
                                va='center', color='w', fontsize=7)
        ax.set_xlabel('k_end')
        ax.set_ylabel('k_start')
        ax.set_title(f'{title}\n{label} per window (nested: '
                     f'{nested[metric].mean():.3f})', fontsize=10)
        fig.colorbar(im, ax=ax)
    _savefig(fig, path)
    return True


def plot_results_per_target(table, path, title='', perm_table=None):
    """Nested R2 / r / slope per target (bar = mean over reps, dots = reps)."""
    plt = _plt()
    nested = table[table['kind'] == 'nested']
    per = nested[nested['target'] != 'mean']
    targets = list(dict.fromkeys(per['target']))
    order = (per.groupby('target')['r2'].mean().reindex(targets)
             .sort_values().index.tolist())
    rows = order + ['mean']
    fig, axes = plt.subplots(1, 3, figsize=(17, max(4, 0.32 * len(rows) + 1.5)),
                             sharey=True)
    rng = np.random.default_rng(0)
    for ax, (metric, label) in zip(axes, _METRICS):
        for i, name in enumerate(rows):
            v = nested[nested['target'] == name][metric].to_numpy()
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', RuntimeWarning)
                mu, sd = np.nanmean(v), np.nanstd(v)
            ax.barh(i, mu, xerr=sd, height=0.7,
                    color='C3' if name == 'mean' else 'C0', alpha=0.75,
                    error_kw=dict(lw=1))
            ax.scatter(v, i + rng.uniform(-0.2, 0.2, len(v)), s=5, color='k',
                       alpha=0.35, zorder=3)
            if metric == 'slope' and mu > 5:
                ax.text(4.9, i, '>', va='center', ha='right', fontsize=9)
            if perm_table is not None and metric in _PERM_NAME:
                p = perm_table[(perm_table['metric'] == _PERM_NAME[metric])
                               & (perm_table['target'] == name)]
                if len(p):
                    mark = ('**' if p['p_fwer_targets'].iloc[0] < 0.05 else
                            '*' if p['p_uncorrected'].iloc[0] < 0.05 else '')
                    ax.text(max(mu + sd, 0), i, ' ' + mark, va='center',
                            fontsize=9)
        ax.axvline(0, color='k', lw=0.8)
        if metric == 'slope':
            ax.axvline(1, color='k', ls=':', lw=1)
            ax.set_xlim(-0.5, 5)
        ax.set_yticks(range(len(rows)))
        ax.set_yticklabels(rows, fontsize=8)
        ax.set_xlabel(f'nested outer-CV {label}')
        ax.set_title(f'{title}\n{label} per target', fontsize=10)
    _savefig(fig, path)


def plot_predictions(res, targets, path, title='', max_targets=12):
    """Predicted vs observed (nested predictions averaged over repetitions)."""
    plt = _plt()
    T = min(len(targets), max_targets)
    ncols = min(4, T)
    nrows = int(np.ceil(T / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.6 * ncols, 3.4 * nrows),
                             squeeze=False)
    yt = res['y_true'].mean(0)
    yp = res['pred_nested'].mean(0)
    for t in range(nrows * ncols):
        ax = axes[t // ncols, t % ncols]
        if t >= T:
            ax.axis('off')
            continue
        x, y = yp[:, t], yt[:, t]
        ax.scatter(x, y, s=6, alpha=0.4)
        xs = np.array([x.min(), x.max()])
        ax.plot(xs, xs, 'k--', lw=0.8, label='identity')
        if np.ptp(x) > 0:
            b, a = np.polyfit(x, y, 1)
            ax.plot(xs, a + b * xs, color='C3', lw=1.5, label='fit')
            txt = f'slope = {b:.2f}'
        else:
            txt = 'constant prediction'
        r = np.corrcoef(x, y)[0, 1] if np.ptp(x) > 0 else np.nan
        ax.set_title(f'{targets[t]}\nr = {r:.2f}, {txt}', fontsize=9)
        ax.set_xlabel('predicted')
        ax.set_ylabel('observed')
        if t == 0:
            ax.legend(fontsize=7)
    fig.suptitle(f'{title}: nested predictions (mean over repetitions)',
                 fontsize=10)
    _savefig(fig, path)


def plot_permutation(perm, path, title=''):
    """Null distribution of the mean (over targets) R2 and correlation."""
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for ax, (metric, label) in zip(axes, (('r2', 'R²'),
                                          ('correlation', 'correlation'))):
        d = perm[metric]
        ax.hist(d['null_mean'], bins=30, color='0.7')
        ax.axvline(d['observed_mean'], color='C3', lw=2,
                   label=f"observed = {d['observed_mean']:.3f}\n"
                         f"p = {d['p_mean']:.4f}")
        ax.set_xlabel(f'mean {label} over targets')
        ax.set_ylabel('permutations')
        ax.set_title(f'{title}\nnull distribution, {label}', fontsize=10)
        ax.legend(fontsize=8)
    _savefig(fig, path)


# ============================================================
# RUN
# ============================================================

def run(confs, study, *,
        # ---- 1. DATA AND SUBJECTS ----
        phenotypes=('multimodal',), modes='features', subjects_group='test',
        mean_group='discovery', reference_group=None, targets=None,
        covariates=('Age', 'Sex', 'Volume'), group='Family_ID',
        # ---- 2. FEATURE PRE-PROCESSING (fixed choices) ----
        demean='rms', standardize=False,
        # ---- 3. KERNEL BUILDING (fixed choices) ----
        kernel='cosine', coef0=1.0, edge_kernel='correlation',
        # ---- 4. COMBINATION OF THE REGION KERNELS (fixed choices) ----
        center_regions=False, normalize_regions=False, region_stats='fold',
        lasso_max_pairs=None,
        # ---- 5. KERNEL PRE-PROCESSING INSIDE EVERY TRAINING SET ----
        center_kernels=True, normalize_kernels=True,
        # ---- 6. HYPER-PARAMETER GRIDS (selected by the inner CV) ----
        pooling=None, pooling_cv=True, cross_alphas=DEFAULT_CROSS,
        ps=None, alphas=None, gammas=None, k_start=0, k_end=None,
        lasso=None, lambdas=np.logspace(-5, 1, 13),
        # ---- 7. MODEL AND CROSS-VALIDATION SCHEME ----
        multioutput=True, fit_intercept=True, add_back_covariates=False,
        n_splits=10, n_repeats=50, inner_splits=5, refit_all_windows=True,
        random_state=10,
        # ---- 8. PERMUTATION TEST ----
        n_permutations=0, permutation_random_state=0, permutation_n_repeats=1,
        # ---- 9. COMPUTATION AND OUTPUT ----
        nb_processes=NB_PROC, n_jobs=None, verbose=False):
    """
    One regression per (conf, phenotype). Everything after `study` is keyword
    only. In mode 'features' one kernel is computed per region and the region
    kernels are combined into one by a (weighted) NaN-mean.

    1. DATA AND SUBJECTS
      phenotypes, modes : 'features' | 'connectome' | 'connectome_from_features'
                    (one mode, or one per phenotype).
      subjects_group : group of the analysed subjects.
      mean_group     : group on which W^-1/2 ('mean' file) was estimated.
      reference_group: group on which the target-free statistics are estimated:
                    `standardize` and, with region_stats='reference', the
                    region centering / normalization. None = analysed subjects.
      targets, covariates, group : target columns (None = all), covariates
                    regressed out inside every fold, family-ID column (relatives
                    stay in the same fold).

    2. FEATURE PRE-PROCESSING (order: demean -> W^-p -> tanh -> standardize)
      demean       : False / None / True / 'rms' / list of poolings: remove the
                    parcel mean per subject and feature right after loading.
      standardize  : z-score every entry (after tanh) with the statistics of the
                    reference group. Cancels a diagonal W^-p: avoid with a grid on p.

    3. KERNEL BUILDING
      kernel       : 'cosine' | 'correlation' | 'linear' | 'rbf' | 'sigmoid'
                    ('rbf' / 'sigmoid' need `gammas`; with the others `gammas`
                    adds an RBF on top). Computed per region.
      coef0        : offset of the sigmoid kernel.
      edge_kernel  : mode 'connectome_from_features' only.

    4. COMBINATION OF THE REGION KERNELS (mode 'features')
      center_regions, normalize_regions : center / Frobenius-normalize every
                    region kernel before averaging (default: neither).
      region_stats : where these statistics are estimated: 'fold' (default,
                    inside every training set) or 'reference' (once, on
                    `reference_group`). See the module docstring.
      lasso_max_pairs : use at most this many random subject pairs to learn the
                    lasso weights (None = all pairs).
      The averaging itself is a NaN-mean; the weights are 1, or learned by the
      lasso when `lasso` (section 6) is given.

    5. KERNEL PRE-PROCESSING INSIDE EVERY TRAINING SET
      center_kernels, normalize_kernels : center / Frobenius-normalize the
                    averaged kernel with TRAINING statistics.

    6. HYPER-PARAMETER GRIDS (one value = fixed; list = chosen by the inner CV)
      pooling      : None | 'mean' | 'rms' | 'pos' | 'neg' | 'relu_pos' |
                    'relu_neg' | 'pos_neg' | 'relu_pos_neg' (features);
                    None | 'mean' | 'signsplit' (connectome). A list with
                    pooling_cv=True = hyper-parameter (one run); with
                    pooling_cv=False = one independent run per pooling.
      cross_alphas : cross-sign weight of 'pos_neg' / 'relu_pos_neg', in [-1, 1].
      ps           : exponent p of W^-p (X W^-(1/2+p)); None / 0 = as loaded.
      alphas       : gain of tanh(alpha * data); None = no tanh.
      gammas       : RBF / sigmoid gamma grid.
      k_start, k_end : feature window [k_start:k_end) (lists: every pair with
                    k_start < k_end; k_end=None = all features).
      lasso        : None = raw NaN-mean of the region kernels; float / list of
                    ratios lam / lam_max in [0, 1) = lasso-learned region weights.
      lambdas      : ridge grid.

    7. MODEL AND CROSS-VALIDATION SCHEME
      multioutput  : True = one common selection (and one weight vector) for all
                    targets; False = one per target.
      fit_intercept, add_back_covariates, n_splits x n_repeats outer folds,
      inner_splits inner folds, refit_all_windows (False = refit only the
      selected windows, faster, no 'fixed window' results), random_state.

    8. PERMUTATION TEST
      n_permutations (0 = none), permutation_random_state,
      permutation_n_repeats.

    9. COMPUTATION AND OUTPUT
      nb_processes (loading), n_jobs (CV), verbose.
    """
    base_k, _ = resolve_kernel(kernel, gammas)
    mode_list = list(modes) if isinstance(modes, (list, tuple)) else [modes]
    bad = [m for m in mode_list if m not in VALID_MODES]
    if bad:
        raise ValueError(f"Unknown mode(s) {bad}; use one of {VALID_MODES}.")
    all_poolings = _pooling_list(pooling)
    for m_ in mode_list:
        for p_ in all_poolings:
            check_pooling(m_, p_, base_k)
    _cross_list(cross_alphas)
    lasso_grid = _lasso_list(lasso)
    if region_stats not in ('fold', 'reference'):
        raise ValueError("region_stats must be 'fold' or 'reference'.")
    pool_runs = ([all_poolings] if pooling_cv
                 else [[p_] for p_ in all_poolings])
    covariates = list(covariates) if covariates else []
    n_jobs = n_jobs or nb_processes
    use_alpha = any(a is not None for a in _alpha_list(alphas))
    use_p = any(p != 0 for p in _p_list(ps))

    for conf in confs:
        subjects_all = np.asarray(
            helpers.read_subjects(conf, subjects_group)).astype(str)
        df_all, tgt = load_targets(conf, covariates, group, targets)
        # Subjects with every target / covariate: kernels are built for them only
        df = df_all[df_all['Subject'].isin(set(subjects_all))].dropna(
            subset=tgt + covariates)
        subjects = df['Subject'].to_numpy().astype(str)
        Y = df[tgt].to_numpy(dtype=float)
        C = df[covariates].to_numpy(dtype=float) if covariates else None
        G = None
        if group:
            G = np.array([str(v) if not pd.isna(v) else f'__single_{j}'
                          for j, v in enumerate(df[group])])

        for i, phenotype in enumerate(phenotypes):
            mode = modes[i] if isinstance(modes, (list, tuple)) else modes
            connectome = mode == 'connectome'
            use_lasso = lasso_grid is not None and mode == 'features'
            for pool_names in pool_runs:
                t = time.time()
                pool_lab = pooling_label(pool_names)
                kernel_name = (kernel if kernel in NONLINEAR_KERNELS else
                               'correlation' if connectome else kernel)
                lambdas_arr = np.asarray(lambdas, float)
                demeaned = [pooling_name(nm) for nm in pool_names
                            if _is_demeaned(demean, nm, mode)]
                has_cross = any(nm in COMPOSITE for nm in pool_names)
                region_mode = mode == 'features'
                comb_txt = ('' if not region_mode else
                            f"lasso {lasso_grid}" if use_lasso else 'raw average')

                tag = (f"[KRR, {conf['name']}, {phenotype}, {mode}"
                       + (f", {pool_lab}" if pool_lab else "")
                       + f", {kernel_name}"
                       + (f", edge {edge_kernel}"
                          if mode == 'connectome_from_features' else "")
                       + (f", {comb_txt}" if comb_txt else "") + "]")

                bank = build_bank(
                    conf, subjects, phenotype, mode, kernel, k_start=k_start,
                    k_end=k_end, ps=ps, gammas=gammas,
                    nb_processes=nb_processes, coef0=coef0, alphas=alphas,
                    standardize=standardize, reference_group=reference_group,
                    edge_kernel=edge_kernel, mean_group=mean_group,
                    pooling=pool_names, demean=demean,
                    cross_alphas=cross_alphas, center_regions=center_regions,
                    normalize_regions=normalize_regions,
                    region_stats=region_stats,
                    lasso=lasso_grid if use_lasso else None,
                    lasso_max_pairs=lasso_max_pairs)
                pool_names = bank.pooling_names
                windows, combos = bank.windows, bank.combos

                if verbose:
                    n = len(subjects)
                    n_te = n / n_splits
                    n_tr = n - n_te
                    print(f"{tag} {n} subjects, {len(tgt)} targets, "
                          f"{'one common selection' if multioutput else 'one analysis per target'}")
                    pool_txt = ""
                    if pool_lab:
                        pool_txt = (
                            ("pooling CV over " if len(pool_names) > 1
                             else "pooling ")
                            + ', '.join(pooling_name(nm) for nm in pool_names)
                            + (f" (kernel_from_relu per region, cross-sign "
                               f"alpha in "
                               f"{sorted(set(_cross_list(cross_alphas).tolist()))})"
                               if has_cross else "")
                            + (f"; parcel mean removed for {demeaned}"
                               if demeaned else "") + "; ")
                    elif demeaned:
                        pool_txt = "parcel mean removed; "
                    print("    data: " + pool_txt
                          + (f"X W^-(1/2+p), p in "
                             f"{sorted(set(combos['p'].tolist()))}; "
                             if use_p and not connectome else "W^-1/2 as loaded; ")
                          + (f"tanh(alpha * data), alpha in "
                             f"{[None if np.isnan(a) else float(a) for a in _grid_with_nan(combos['alpha'])]}"
                             if use_alpha else "no tanh")
                          + (f", then standardized (stats from "
                             f"{reference_group or 'analysed subjects'})"
                             if standardize else ", not standardized"))
                    if region_mode:
                        print(f"    regions: one kernel per region, "
                              f"{'centered' if center_regions else 'not centered'}, "
                              f"{'normalized' if normalize_regions else 'not normalized'}"
                              f", statistics: {region_stats}"
                              f" -> {comb_txt}"
                              + (f" (max {lasso_max_pairs} pairs)"
                                 if use_lasso and lasso_max_pairs else ""))
                    print(f"    windows ({len(windows)}): "
                          f"{'-' if connectome else windows}")
                    print(f"    outer CV: {n_splits} folds x {n_repeats} repetitions = "
                          f"{n_splits * n_repeats} splits, ~{n_tr:.0f} train / "
                          f"{n_te:.0f} test subjects"
                          f"{', families kept together' if G is not None else ''}")
                    print(f"    inner CV: {inner_splits} folds per outer split, "
                          f"~{n_tr * (1 - 1 / inner_splits):.0f} train / "
                          f"{n_tr / inner_splits:.0f} validation subjects")
                    print(f"    grid: {len(windows)} windows x {bank.n_c} "
                          f"(pooling, cross, p, alpha, gamma"
                          f"{', lasso' if use_lasso else ''}) x "
                          f"{len(lambdas_arr)} lambdas = "
                          f"{len(windows) * bank.n_c * len(lambdas_arr)} models "
                          f"per inner fit; kernels = {bank.nbytes / 1e9:.2f} GB")

                cv = dict(lambdas=lambdas_arr, n_splits=n_splits,
                          n_repeats=n_repeats, inner_splits=inner_splits,
                          fit_intercept=fit_intercept, center=center_kernels,
                          normalize=normalize_kernels,
                          add_back_covariates=add_back_covariates,
                          random_state=random_state, n_jobs=n_jobs)
                res = cross_validate(
                    bank, Y, C, G, multioutput=multioutput,
                    refit_all_windows=refit_all_windows and not connectome,
                    **cv)

                # ---- save ----
                out_dir = os.path.join(conf['save_dir'], 'prediction', study,
                                       conf['name'])
                fig_dir = os.path.join(out_dir, 'figures')
                os.makedirs(fig_dir, exist_ok=True)
                stem = (f"{phenotype}_{mode}"
                        + (f"_{pool_lab}" if pool_lab else '')
                        + ('_pmrm' if demeaned else '')
                        + (f"_cross{len(_cross_list(cross_alphas))}"
                           if has_cross else '')
                        + f"_{kernel_name}"
                        + ('_rbf' if gammas is not None
                           and kernel not in NONLINEAR_KERNELS else '')
                        + (f'_edge{edge_kernel}'
                           if mode == 'connectome_from_features' else '')
                        + ('_regC' if region_mode and center_regions else '')
                        + ('_regN' if region_mode and normalize_regions else '')
                        + ('_regref' if region_mode and region_stats == 'reference'
                           and (center_regions or normalize_regions) else '')
                        + (f'_lasso{len(lasso_grid)}' if use_lasso else '')
                        + ('_std' if standardize else '')
                        + ('_tanh' if use_alpha else '')
                        + ('_frac' if use_p and not connectome else '')
                        + ('' if connectome else '_window')
                        + ('_multioutput' if multioutput else '_univariate'))
                table = results_table(res, windows, tgt)
                if connectome:
                    table = table[table['kind'] == 'nested']
                table.to_csv(os.path.join(out_dir, f'{stem}_results.csv'),
                             index=False)

                np.savez_compressed(
                    os.path.join(out_dir, f'{stem}_predictions.npz'),
                    y_pred_nested=res['pred_nested'].astype(np.float32),
                    y_pred_by_window=res['pred_fixed'].astype(np.float32),
                    y_true=res['y_true'].astype(np.float32),
                    y_raw=Y.astype(np.float32),
                    subjects=subjects,
                    groups=np.asarray(G if G is not None else [], dtype=str),
                    targets=np.asarray(tgt, dtype=str),
                    covariates=np.asarray(covariates, dtype=str),
                    pooling_names=np.asarray([pooling_name(nm) for nm in pool_names],
                                             dtype=str),
                    demeaned=np.asarray(demeaned, dtype=str),
                    cross_alphas=_cross_list(cross_alphas),
                    lasso_grid=np.asarray(lasso_grid if use_lasso else [],
                                          dtype=float),
                    center_regions=np.asarray(bool(center_regions)),
                    normalize_regions=np.asarray(bool(normalize_regions)),
                    windows=np.asarray(windows),
                    coef0=np.asarray(coef0),
                    standardize=np.asarray(bool(standardize)),
                    reference_group=np.asarray(str(reference_group)),
                    region_stats=np.asarray(region_stats),
                    lambdas=lambdas_arr,
                    ps=combos['p'], alphas=combos['alpha'],
                    gammas=combos['gamma'], poolings=combos['pooling'],
                    crosses=combos['cross'], lassos=combos['lasso'],
                    selected_window=res['selected_window'],
                    selected_kstart=res['selected_kstart'],
                    selected_kend=res['selected_kend'],
                    selected_pooling=res['selected_pooling'],
                    selected_cross=res['selected_cross'],
                    selected_p=res['selected_p'],
                    selected_alpha=res['selected_alpha'],
                    selected_gamma=res['selected_gamma'],
                    selected_lasso=res['selected_lasso'],
                    selected_lambda=res['selected_lambda'],
                    pooling_per_window=res['pooling_per_window'],
                    cross_per_window=res['cross_per_window'],
                    p_per_window=res['p_per_window'],
                    alpha_per_window=res['alpha_per_window'],
                    gamma_per_window=res['gamma_per_window'],
                    lasso_per_window=res['lasso_per_window'],
                    lambda_per_window=res['lambda_per_window'],
                    inner_scores=res['inner_scores'],
                    region_weights=res['region_weights'],  # (rep, fold, 1 or T, R)
                )
                parameter_table(res, tgt, pool_names).to_csv(
                    os.path.join(out_dir, f'{stem}_parameters.csv'), index=False)

                # ---- permutation test (optional) ----
                perm_tab = None
                if n_permutations and n_permutations > 0:
                    perm = permutation_test(
                        bank, Y, C, G, lambdas_arr,
                        n_permutations=n_permutations,
                        permutation_random_state=permutation_random_state,
                        n_repeats=min(permutation_n_repeats or n_repeats, n_repeats),
                        multioutput=multioutput, n_splits=n_splits,
                        inner_splits=inner_splits, fit_intercept=fit_intercept,
                        center=center_kernels, normalize=normalize_kernels,
                        add_back_covariates=add_back_covariates,
                        random_state=random_state, n_jobs=n_jobs)
                    perm_tab = permutation_table(perm, tgt)
                    perm_tab.to_csv(
                        os.path.join(out_dir, f'{stem}_permutation.csv'),
                        index=False)
                    to_save = {
                        'permutations': perm['permutations'],
                        'n_repeats': np.asarray(perm['n_repeats']),
                        'targets': np.asarray(tgt, dtype=str),
                        'subjects': subjects,
                        'permutation_random_state': np.asarray(permutation_random_state),
                    }
                    for metric in ('r2', 'correlation'):
                        for key, value in perm[metric].items():
                            to_save[f'{metric}_{key}'] = np.asarray(value)
                    np.savez_compressed(
                        os.path.join(out_dir, f'{stem}_permutation.npz'),
                        **to_save)
                    if verbose:
                        print(f"{tag} permutation test ({n_permutations}): "
                              f"mean R2 = {perm['r2']['observed_mean']:.4f}, "
                              f"mean r = {perm['correlation']['observed_mean']:.4f}, "
                              f"p(R2 mean) = {perm['r2']['p_mean']:.4f}, "
                              f"p(r mean) = {perm['correlation']['p_mean']:.4f}")

                # ---- figures ----
                ttl = (f"{conf['name']} / {phenotype} ({mode}"
                       + (f", {pool_lab}" if pool_lab else "")
                       + f", {kernel_name}"
                       + (f", {comb_txt}" if comb_txt else "") + ")")
                fp = lambda name: os.path.join(fig_dir, f'{stem}_{name}.png')
                plot_parameter_selection(
                    res, windows, combos, lambdas_arr, tgt, fig_dir, stem,
                    pool_names, title=ttl, connectome=connectome,
                    common=multioutput)
                if not connectome:
                    plot_performance_vs_window(table, windows,
                                               fp('results_vs_window'), title=ttl)
                plot_results_per_target(table, fp('results_per_target'),
                                        title=ttl, perm_table=perm_tab)
                plot_predictions(res, tgt, fp('results_predictions'), title=ttl)
                if perm_tab is not None:
                    plot_permutation(perm, fp('results_permutation'), title=ttl)

                if verbose:
                    nest = table[(table['kind'] == 'nested')
                                 & (table['target'] == 'mean')]
                    print(f"{tag} nested, all {len(tgt)} targets: "
                          f"mean R2 = {nest['r2'].mean():.4f} "
                          f"(sd {nest['r2'].std():.4f} over repetitions) | "
                          f"mean r = {nest['corr'].mean():.4f} "
                          f"(sd {nest['corr'].std():.4f}) | median slope = "
                          f"{nest['slope'].mean():.2f}")
                    n_pos, n_tot, r2_p, r_p, sl_p = positive_scores(table, 'nested')
                    print(f"    nested, positive targets (R2 > 0): {n_pos}/{n_tot} | "
                          f"mean R2 = {r2_p:.4f} | mean r = {r_p:.4f} | "
                          f"median slope = {sl_p:.2f}")
                    fx = table[(table['kind'] == 'fixed')
                               & (table['target'] == 'mean')]
                    if not fx.empty:
                        top = (fx.groupby(['k_start', 'k_end'])[['r2', 'corr']]
                               .mean().sort_values('r2', ascending=False).head(5))
                        print("    best fixed windows (all targets):")
                        for (ks, ke), row in top.iterrows():
                            print(f"      [{int(ks)}:{int(ke)}]: R2 {row['r2']:.4f} "
                                  f"r {row['corr']:.3f}")
                    if use_lasso:
                        w_ = res['region_weights']
                        print(f"    lasso region weights (saved per fold): "
                              f"{(w_ > 0).sum(-1).mean():.1f} non-zero regions "
                              f"of {w_.shape[-1]} on average")
                    print("    selected hyper-parameters (outer folds x repetitions):")
                    print(hyperparameter_summary(res, windows, tgt, combos,
                                                 lambdas_arr, multioutput,
                                                 pool_names))
                    print(f"    duration: {time.time() - t:.1f} s")

                del bank, res


if __name__ == '__main__':
    confs = config.load_confs(['glasser', 'glasser-individual'])

    # 1) Raw NaN-mean of the region kernels:
    run(confs, study='krr_regions',
        phenotypes=['multimodal'], modes=['features'], subjects_group='test',
        demean='rms',
        kernel='cosine',
        # pooling=['mean', 'rms', 'pos_neg', 'relu_pos_neg'], pooling_cv=True,
        pooling=['mean', 'rms'], pooling_cv=True,
        # cross_alphas=(-1, -0.5, 0, 0.5, 1),
        k_start=0, k_end=2015,
        lasso=[0.1, 0.3, 0.6],
        center_regions=True, normalize_regions=True,
        lambdas=np.logspace(-2, 0, 10),
        multioutput=True, n_repeats=20, n_splits=20, inner_splits=10,
        nb_processes=20, verbose=True)

    # 2) Region kernels centered + normalized INSIDE every training fold, then
    #    lasso-weighted average (penalty ratio chosen by the inner CV). The
    #    weights of every outer fold are saved in the predictions .npz.
    # run(confs, study='krr_regions_lasso',
    #     phenotypes=['multimodal'], modes=['features'], subjects_group='test',
    #     demean='rms', kernel='cosine',
    #     center_regions=True, normalize_regions=True, region_stats='fold',
    #     pooling='rms', k_start=0, k_end=2015,
    #     lasso=[0.1, 0.3, 0.6], lasso_max_pairs=50_000,
    #     lambdas=np.logspace(-2, 0, 10),
    #     multioutput=True, n_repeats=5, n_splits=10, inner_splits=5,
    #     nb_processes=20, verbose=True)

    # 3) Same, but statistics estimated once on a reference group
    #    (the one used for `standardize`):
    # run(confs, study='krr_regions_ref', ..., reference_group='discovery',
    #     center_regions=True, normalize_regions=True, region_stats='reference')