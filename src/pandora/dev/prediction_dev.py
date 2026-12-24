"""
Kernel ridge regression on Pandora data with a two-band kernel:

    K = 0.5 * K_low + 0.5 * K_high            (fixed, no mixing parameter)

For every pivot rank k of the grid two kernels are built ONCE (n, n):
    K_low  : leading ("low") modes,   features [0 : k]
    K_high : trailing ("high") modes, features [k : k_high]
k_high is an absolute cap (None = all available features) and must exceed
every integer k. k = None is the FULL rank: all the features are kept as
they are, in one single kernel (no band split).

Modes:
    'features'                 per-region fingerprint kernels (or flat Gram)
    'connectome'               kernel on precomputed connectomes (no modes)
    'connectome_from_features' second-order kernel G2 on the region-region
                               similarity M(i) = Z(i) Z(i)^T computed directly
                               from the features, per band:
                               G2(i, j) = <M(i), M(j)>_F = ||Z(i)^T Z(j)||_F^2
                               with edge_kernel='correlation' (default) G2 is
                               the Pearson correlation, across the edges
                               (upper triangle of M), between the M of two
                               subjects: the way connectomes are processed.

Pre-processing of the LOADED data (features or connectomes), before any
kernel is computed, in this order:
    1. alphas : data <- tanh(alpha * data), entrywise. alpha is a
       hyper-parameter: a grid builds one set of kernels per alpha and the
       inner CV selects it with k, gamma and lambda (None in the grid = no
       transform). alpha acts on the RAW data, so its useful range depends on
       the units of the features / connectome entries.
    2. standardize=True : every entry (feature / connectome edge) of the
       tanh-transformed data is centered and scaled with mean / sd taken over
       a reference group of subjects (the same tanh(alpha * .) is applied to
       the reference group first): `standardize_group` (e.g. 'train', a group
       name known to helpers.read_subjects) or, if None, the analysed subjects
       themselves (unsupervised, no target information, but not fold-wise).
       The statistics are recomputed for every alpha.

Kernels (argument `kernel`):
    'cosine' | 'correlation' | 'linear'
        base inner product; if `gammas` is given an RBF is applied on top
        (legacy behaviour).
    'rbf'     LINEAR inner product, then K = exp(-gamma * ||x - y||^2)
    'sigmoid' LINEAR inner product, then K = tanh(gamma * <x, y> + coef0)
    For 'rbf' / 'sigmoid' the `gammas` grid is required and selected by the
    inner CV together with k and lambda. (The sigmoid kernel is not PSD in
    general; negative eigenvalues are clipped in the ridge solver.)

Band analysis (run(..., band_analysis=True); not for mode 'connectome'):
the nested CV is run ONCE, on K = 0.5 K_low + 0.5 K_high, and selects k, alpha,
gamma and lambda. With these selected values the outer-training refit is also
used to predict the test subjects in four more ways:
    low_only / high_only : KRR refitted on K_low alone / K_high alone
                           (stand-alone predictive power of each band)
    low_part / high_part : the prediction of the combined model split into the
                           part coming from each band, exactly additive:
                           y_hat = mean + 0.5 K_low,test a + 0.5 K_high,test a
                           with a the dual coefficients of the combined fit
                           (actual contribution of each band to that model)
From the parts, per target and repetition (pooled out-of-fold predictions):
    contribution to r : Cov(y, part) / (sd(y) sd(y_hat)); r_low + r_high
                        + r_other = r of the combined model (r_other = fold
                        intercepts, and added-back covariates if any)
    variance share    : Cov(y_hat, part) / Var(y_hat); low + high + other = 1
(the covariance between the two parts is split equally between them.)
At the full rank K_low == K_high: both bands are the same kernel there.

Memory: Ks has shape (n_ranks, n_alphas * n_gammas, 2, n, n) in float64.

Inside every training set (outer or inner), each band kernel is
    1. centered with TRAINING statistics            (center_kernels=True)
    2. Frobenius-normalized with the TRAINING norm  (normalize_kernels=True)
       (the same scale is applied to the test rows, so nothing leaks)
and only then averaged with weight 0.5 / 0.5.

Hyper-parameters, selected by the inner CV (mean R2 over inner folds):
    k       pivot rank
    alpha   tanh gain (optional grid)
    gamma   RBF / sigmoid width (optional grid)
    lambda  ridge penalty
multioutput=True  : ONE common (k, alpha, gamma, lambda) for all the targets,
                    selected on the mean of the inner R2 over the targets.
multioutput=False : one analysis per target, hyper-parameters selected
                    separately for each target.
For every k the best (alpha, gamma, lambda) is kept (to give the
performance-vs-rank curve); the nested result uses the k with the best inner
score.

Verbose summary: scores are printed over ALL targets and over the POSITIVE
targets (mean R2 over repetitions > 0). The latter are selected on the same
scores they are averaged over, hence optimistic: descriptive only.

Outputs in conf['save_dir']/prediction/<study>/<conf['name']>/ (one folder per
parcellation):
    <stem>_results.csv      R2 / r / calibration slope per repetition, rank, target
                            (slope = regression of observed on predicted; 1 = calibrated;
                            the 'mean' row holds the MEDIAN slope over targets)
    <stem>_predictions.npz  out-of-fold predictions and selected hyper-params
    <stem>_parameters.csv   selected hyper-parameters summarized per target
    <stem>_permutation.csv/.npz   permutation test of the nested performance
    figures/<stem>_param_{rank,alpha,gamma,lambda}.png   selection frequencies
    figures/<stem>_param_inner_cv.png   inner-CV score landscape
    figures/<stem>_results_vs_rank.png  R2, correlation, slope vs pivot rank
    figures/<stem>_results_per_target.png  nested R2 / correlation / slope per target
    figures/<stem>_results_predictions.png predicted vs observed per target
    figures/<stem>_results_permutation.png null distributions (if permuted)
    <stem>_bandcomparison_results.csv   both / low_only / high_only results
    <stem>_bandcontribution.csv         contribution of each band to r, variance share
    <stem>_bandpredictions.npz          low_only / high_only / low_part / high_part predictions
    figures/<stem>_band_comparison.png  stand-alone low / high band vs both
    figures/<stem>_band_contribution.png  contribution of each band inside the combined model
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
from pandora.core import kernels as kern


NB_PROC = max(1, int(os.cpu_count() / 4))
BAND_WEIGHT = .5          # K = BAND_WEIGHT * K_low + (1 - BAND_WEIGHT) * K_high
NONLINEAR_KERNELS = ('rbf', 'sigmoid')
VALID_MODES = ('features', 'connectome', 'connectome_from_features')
BAND_VARIANTS = ('both', 'low_only', 'high_only', 'low_part', 'high_part')
BAND_EXTRA = BAND_VARIANTS[1:]          # 'both' is the main prediction


# ============================================================
# CV SPLITTER AND CENTERING
# ============================================================

class RepeatedGroupKFold:
    """
    RepeatedKFold that optionally respects groups (e.g. families).

    groups=None : exactly sklearn's RepeatedKFold.
    groups given, per repetition:
        1. real groups (families) are shuffled, sorted by size (largest
           first, random tie-breaking) and assigned whole to the currently
           smallest fold, so relatives are never split between train and test;
        2. unrelated subjects (label == default_group) are then shuffled and
           added one by one to the currently smallest fold.
    Labels are compared as strings.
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
                random_state=self.random_state,
            ).split(X)
            return

        n = len(X)
        groups = np.asarray(groups).astype(str)
        if groups.shape != (n,):
            raise ValueError(f"groups must have shape ({n},), got {groups.shape}")

        if self.default_group is None:
            unrelated_mask = np.zeros(n, dtype=bool)
        else:
            unrelated_mask = groups == str(self.default_group)

        related_idx = np.flatnonzero(~unrelated_mask)
        unrelated_idx = np.flatnonzero(unrelated_mask)

        families, family_inverse, family_counts = np.unique(
            groups[related_idx], return_inverse=True, return_counts=True
        )
        n_families = len(families)

        if n_families + len(unrelated_idx) < self.n_splits:
            raise ValueError(
                f"Cannot make {self.n_splits} folds from {n_families} "
                f"families and {len(unrelated_idx)} unrelated subjects"
            )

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
    """
    Center a kernel with TRAINING statistics only (same as sklearn's
    KernelCenterer fitted on K_train and applied to K_test).
    Returns the centered K_train, or (K_train, K_test) when K_test is given.
    """
    col_mean = K_train.mean(axis=0)
    row_mean = K_train.mean(axis=1)
    all_mean = K_train.mean()

    K_train_c = K_train - row_mean[:, None] - col_mean[None, :] + all_mean
    if K_test is None:
        return K_train_c

    K_test_c = K_test - K_test.mean(axis=1)[:, None] - col_mean[None, :] + all_mean
    return K_train_c, K_test_c


def preprocess_kernel(K_aa, K_ba, center=True, normalize=True):
    """
    Center and/or Frobenius-normalize a kernel block with the statistics of
    the TRAINING block K_aa; K_ba (test x train) gets the same transform.
    After normalization ||K_aa||_F = 1.
    """
    if center:
        K_aa, K_ba = center_kernel(K_aa, K_ba)
    if normalize:
        s = np.linalg.norm(K_aa)           # Frobenius
        if s > 0:
            K_aa = K_aa / s
            K_ba = K_ba / s
    return K_aa, K_ba


# ============================================================
# BANDS AND KERNELS (two per rank k, one for the full rank)
# ============================================================

def rank_bands(k, m, k_high=None):
    """
    Feature ranges ((0, k), (k, k_high)) of the low-mode and high-mode kernels
    for the integer pivot rank k among m available features.
    k_high=None -> all features.
    """
    if int(k) >= m:
        raise ValueError(f"Pivot rank k={k} leaves no high band among {m} "
                         f"features: use integer ranks < {m} (or None for "
                         f"the full rank).")
    kh = m if k_high is None else min(int(k_high), m)
    if kh <= int(k):
        raise ValueError(f"k_high={k_high} must be larger than every pivot "
                         f"rank (got k={k}).")
    return (0, int(k)), (int(k), kh)


def _gamma_list(gammas):
    """None -> [None] (no RBF); scalar / sequence -> list of floats; 'auto' kept."""
    if gammas is None:
        return [None]
    if isinstance(gammas, str):
        return [gammas]
    return [float(g) for g in np.atleast_1d(gammas)]


def _alpha_list(alphas):
    """None -> [None] (no tanh); scalar / sequence -> list of floats (None entries allowed)."""
    if alphas is None:
        return [None]
    if isinstance(alphas, (int, float, np.integer, np.floating)):
        return [float(alphas)]
    return [None if a is None else float(a) for a in alphas]


def rbf_from_gram(K, gamma):
    """RBF on top of any precomputed kernel: ||x-y||^2 = K_ii + K_jj - 2 K_ij."""
    if gamma is None:
        return K
    if isinstance(gamma, str):
        raise ValueError("gamma='auto' is only supported for per-region "
                         "profiles (flat=False); pass floats.")
    d = np.diag(K)
    D2 = np.maximum(d[:, None] + d[None, :] - 2.0 * K, 0.0)
    return np.exp(-gamma * D2)


def resolve_kernel(kernel, gammas):
    """
    -> (base_kernel, nonlinearity).
    'rbf' / 'sigmoid': linear inner product + that nonlinearity (gammas required).
    other kernels    : unchanged; gammas given -> RBF on top (legacy), else none.
    """
    if kernel in NONLINEAR_KERNELS:
        if gammas is None:
            raise ValueError(f"kernel='{kernel}' needs a gamma grid (gammas=...).")
        return 'linear', kernel
    return kernel, ('rbf' if gammas is not None else None)


def apply_nonlinearity(K, gamma, nonlin, coef0=1.0):
    """RBF or sigmoid on top of any precomputed linear-type Gram matrix."""
    if nonlin is None or gamma is None:
        return K
    if isinstance(gamma, str):
        raise ValueError("gamma='auto' is not supported here; pass floats.")
    if nonlin == 'rbf':
        return rbf_from_gram(K, gamma)
    if nonlin == 'sigmoid':
        return np.tanh(gamma * K + coef0)
    raise ValueError(f"Unknown nonlinearity '{nonlin}'.")


def _region_nonlinear_mean(L, nonlin, gamma, coef0):
    """
    L : (n, n, R) per-region LINEAR Gram matrices. Apply the nonlinearity to
    each region and average over regions (NaN-aware, one region at a time to
    avoid a second (n, n, R) copy).
    """
    n = L.shape[0]
    acc, cnt = np.zeros((n, n)), np.zeros((n, n))
    for r in range(L.shape[2]):
        Kr = apply_nonlinearity(np.asarray(L[:, :, r], dtype=np.float64),
                                gamma, nonlin, coef0)
        ok = np.isfinite(Kr)
        acc += np.where(ok, Kr, 0.0)
        cnt += ok
    return acc / np.maximum(cnt, 1)


# ---------- pre-processing of the loaded data ----------

def standardization_stats(A):
    """
    Per-entry mean and sd over axis 0 (subjects), NaN-aware. Entries with
    zero / undefined sd get sd = 1 (they become constant 0 after centering).
    """
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        mu = np.nanmean(A, axis=0)
        sd = np.nanstd(A, axis=0)
    sd = np.where(np.isfinite(sd) & (sd > 0), sd, 1.0)
    mu = np.where(np.isfinite(mu), mu, 0.0)
    return mu, sd


def standardize_data(A, mu, sd):
    """(A - mu) / sd with statistics from a reference group; keeps dtype."""
    return ((A - mu) / sd).astype(A.dtype, copy=False)


def tanh_transform(A, alpha):
    """Entrywise tanh(alpha * A); alpha=None leaves the data unchanged."""
    if alpha is None:
        return A
    return np.tanh(alpha * A)


def _combo_labels(alphas, gammas):
    """Tick labels for the combined (alpha, gamma) axis of Ks."""
    ua = np.unique(np.asarray(alphas, float)[np.isfinite(alphas)])
    ug = np.unique(np.asarray(gammas, float)[np.isfinite(gammas)])
    show_a = len(ua) > 1 or (len(ua) == 1 and np.any(~np.isfinite(alphas)))
    show_g = len(ug) > 1
    labels = []
    for a, g in zip(alphas, gammas):
        parts = []
        if show_a:
            parts.append('α=none' if not np.isfinite(a) else f'α={a:.3g}')
        if show_g:
            parts.append(f'γ={g:.3g}')
        labels.append('\n'.join(parts) if parts else 'single')
    return labels


def _grid_with_nan(vals):
    """Sorted unique finite values, plus NaN at the end if present (= 'none')."""
    v = np.asarray(vals, dtype=float)
    u = np.unique(v[np.isfinite(v)])
    return np.append(u, np.nan) if np.any(~np.isfinite(v)) else u


def second_order_kernel(X, kernel='cosine', block=32, upper=True,
                        edge_kernel='linear'):
    """
    Second-order (edge-similarity) kernel from per-region features.

    X : (n, R, k) features of every region for every subject (Z^(i)).
    M^(i) = Z^(i) Z^(i)^T  (R x R region-region similarity, never stored for all
    subjects at once), and
        G2(i, j) = <M^(i), M^(j)>_F = || Z^(i)^T Z^(j) ||_F^2.
    The rows of M are produced `block` regions at a time, flattened to
    (n, block * R) and accumulated into the (n, n) Gram matrix.

    upper=True : same as a connectome kernel, only the STRICT upper triangle
        of M (region r < region s) is used, i.e. the diagonal is dropped and
        every edge is counted once:
            G2(i, j) = sum_{r<s} M^(i)[r, s] * M^(j)[r, s]
        (M is symmetric, so this is half of the off-diagonal Frobenius
        product; the factor 1/2 is exact, not an approximation). The diagonal
        is zeroed inside every block, so there is no cancellation error.
    upper=False : full Frobenius product, diagonal and both triangles.

    kernel : 'cosine'      -> each region's feature vector is L2-normalized
             'correlation' -> centered over features, then L2-normalized
             'linear'      -> features used as they are

    edge_kernel : how two subjects' edge vectors m_i (the entries of M^(i)
        kept by `upper`, E of them) are compared:
        'linear'      -> G2 = <m_i, m_j>
        'cosine'      -> <m_i, m_j> / (||m_i|| ||m_j||)
        'correlation' -> Pearson correlation across the E edges,
                         (<m_i, m_j> - S_i S_j / E) /
                         sqrt((||m_i||^2 - S_i^2 / E)(||m_j||^2 - S_j^2 / E))
                         with S_i = sum of the edges of subject i. The edge
                         sums are accumulated in the same block loop, so M is
                         still never stored. Unit diagonal.
    """
    if edge_kernel not in ('linear', 'cosine', 'correlation'):
        raise ValueError(f"Unknown edge_kernel '{edge_kernel}' (use 'linear', "
                         f"'cosine' or 'correlation').")
    X = np.nan_to_num(np.asarray(X, dtype=np.float32))
    if kernel == 'correlation':
        X = X - X.mean(axis=2, keepdims=True)
    if kernel in ('cosine', 'correlation'):
        nrm = np.linalg.norm(X, axis=2, keepdims=True)
        X = X / np.where(nrm > 0, nrm, 1.0)
    elif kernel != 'linear':
        raise ValueError(f"Unknown kernel '{kernel}' for second-order kernel "
                         f"(use 'cosine', 'correlation' or 'linear').")

    n, R, _ = X.shape
    Zt = X.transpose(0, 2, 1)                                   # (n, k, R)
    G = np.zeros((n, n), dtype=np.float64)
    S = np.zeros(n, dtype=np.float64)                           # edge sums
    for s in range(0, R, block):
        A = np.matmul(X[:, s:s + block, :], Zt)                 # M[:, s:s+b, :]
        if upper:
            r = np.arange(A.shape[1])
            A[:, r, s + r] = 0.0                                # drop diagonal
        A = A.reshape(n, -1)
        G += (A @ A.T).astype(np.float64)
        S += A.sum(axis=1, dtype=np.float64)
    if upper:      # both triangles were summed: halve (exact, M symmetric)
        G, S, E = G / 2.0, S / 2.0, R * (R - 1) / 2.0
    else:
        E = float(R * R)
    if edge_kernel == 'linear':
        return G
    q = np.diag(G).copy()                                       # ||m_i||^2
    if edge_kernel == 'correlation':
        G = G - np.outer(S, S) / E
        q = q - S ** 2 / E
    nrm = np.sqrt(np.clip(q, 0, None))
    nrm = np.where(nrm > 0, nrm, 1.0)
    return G / np.outer(nrm, nrm)


def build_kernels(conf, subjects, phenotype, mode, kernel, ranks, flat=False,
                  gammas=None, k_high=None, nb_processes=NB_PROC, coef0=1.0,
                  alphas=None, standardize=False, standardize_group=None,
                  edge_kernel='correlation'):
    """
    Returns (Ks, ranks, gammas, alphas, bands). Ks has shape
    (n_ranks, n_alphas * n_gammas, 2, n, n): axis 1 enumerates the (alpha,
    gamma) combinations (alpha-major); `gammas` and `alphas` are float arrays
    of that length (NaN = none). Axis 2 = (K_low, K_high).
    K_low uses features [0:k], K_high features [k:k_high] (k_high=None: all).
    The full rank (None in `ranks`) keeps all the features in ONE kernel
    (K_low == K_high); it is reported with rank = number of features.
    bands[i] = ((a_low, b_low), (a_high, b_high)) for ranks[i].

    For every alpha the loaded data are first transformed entrywise with
    tanh(alpha * data) and then standardized (standardize=True, statistics of
    the transformed data from the subjects of `standardize_group`, or from
    `subjects` if None).

    Per-region profiles: RBF per region, then average over regions.
    Flat / connectome: RBF applied to the final Gram matrix.
    Connectome: no modes, K_low == K_high == the connectome kernel.
    connectome_from_features: features loaded as in 'features' mode, each band
    kernel is the second-order kernel G2 on the region-region similarity
    M = Z Z^T of that band (computed in blocks, M never stored for all
    subjects), compared across subjects with `edge_kernel` ('correlation' =
    Pearson correlation of the edge vectors, like a connectome kernel);
    RBF (if any) is applied on the final Gram matrix.
    kernel 'rbf' / 'sigmoid': linear inner product, then RBF / tanh(gamma*K +
    coef0) with gamma from `gammas` (per region for profiles, on the final
    Gram for flat / connectome / connectome_from_features).
    """
    exclude_labels = helpers.get_exclude_labels(conf)
    gammas = _gamma_list(gammas)
    alphas = _alpha_list(alphas)
    base_kernel, nonlin = resolve_kernel(
        kernel, None if gammas == [None] else gammas)

    gam_out = np.array([np.nan if (g is None or isinstance(g, str)) else g
                        for a in alphas for g in gammas], dtype=float)
    alpha_out = np.array([np.nan if a is None else a
                          for a in alphas for g in gammas], dtype=float)

    def load(subs, rank=None):
        load_mode = 'features' if mode == 'connectome_from_features' else mode
        return Parallel(n_jobs=nb_processes, prefer='processes')(
            delayed(kern.load_data)(conf, s, phenotype, load_mode,
                                    exclude_labels, rank, None)
            for s in subs
        )

    def reference_subjects():
        if standardize_group is None:
            return None
        return np.asarray(helpers.read_subjects(conf, standardize_group)).astype(str)

    if mode == 'connectome':
        raw = load(subjects)
        arr = ref_arr = None
        if standardize or any(a is not None for a in alphas):
            arr = np.stack([np.asarray(c, dtype=np.float64) for c in raw])
            if standardize:
                ref = reference_subjects()
                ref_arr = arr if ref is None else np.stack(
                    [np.asarray(c, dtype=np.float64) for c in load(ref)])
        Kg = []
        for alpha in alphas:
            data = raw
            if arr is not None:
                A = tanh_transform(arr, alpha)
                if standardize:
                    R = A if ref_arr is arr else tanh_transform(ref_arr, alpha)
                    A = standardize_data(A, *standardization_stats(R))
                    del R
                data = list(A)
            K0 = np.nan_to_num(kern.connectome_kernel(data)).astype(np.float64)
            Kg += [apply_nonlinearity(K0, g, nonlin, coef0) for g in gammas]
        Kg = np.stack(Kg)                                            # (n_a*n_g, n, n)
        Ks = np.stack([Kg, Kg], axis=1)                              # (n_a*n_g, 2, n, n)
        return Ks[None], [0], gam_out, alpha_out, [((0, 0), (0, 0))]

    has_full = any(k is None for k in ranks)
    ints = sorted(set(int(k) for k in ranks if k is not None))
    # all features are needed for the full rank; otherwise only up to k_high
    need = None if (has_full or k_high is None) else int(k_high)
    X = np.stack(load(subjects, need)).astype(np.float32)
    X_ref = None
    if standardize:
        ref = reference_subjects()
        X_ref = X if ref is None else np.stack(
            load(ref, need)).astype(np.float32)
    m = X.shape[2]

    grid = list(ints)
    bands = [rank_bands(k, m, k_high) for k in ints]
    if has_full:
        grid.append(m)
        bands.append(((0, m), (0, m)))

    def kernels_for(Xa):
        """(n_ranks, n_gammas, 2, n, n) for the (already transformed) data Xa."""
        cache = {}

        def band_kernels(a, b):
            """List (one per gamma) of (n, n) kernels for feature columns [a:b]."""
            if (a, b) not in cache:
                if mode == 'connectome_from_features':
                    K0 = second_order_kernel(Xa[:, :, a:b], base_kernel,
                                             edge_kernel=edge_kernel)
                    cache[(a, b)] = [apply_nonlinearity(K0, g, nonlin, coef0)
                                     for g in gammas]
                elif flat:
                    Xk = list(Xa[:, :, a:b])
                    K0 = np.nan_to_num(
                        kern.profiles_kernel_flat(Xk, base_kernel)
                    ).astype(np.float64)
                    cache[(a, b)] = [apply_nonlinearity(K0, g, nonlin, coef0)
                                     for g in gammas]
                elif kernel in NONLINEAR_KERNELS:
                    # per-region linear Gram computed ONCE, nonlinearity per gamma
                    Xk = list(Xa[:, :, a:b])
                    L = kern.profiles_kernel(Xk, 'linear', gamma=None)
                    cache[(a, b)] = [_region_nonlinear_mean(L, nonlin, g, coef0)
                                     for g in gammas]
                    del L
                else:                                  # legacy path
                    Xk = list(Xa[:, :, a:b])
                    cache[(a, b)] = [np.nan_to_num(np.nanmean(
                        kern.profiles_kernel(Xk, kernel, gamma=g), axis=2)
                    ).astype(np.float64) for g in gammas]
            return cache[(a, b)]

        out = []
        for low, high in bands:
            Kl, Kh = band_kernels(*low), band_kernels(*high)
            out.append(np.stack([np.stack([Kl[ig], Kh[ig]])
                                 for ig in range(len(gammas))]))
        return np.stack(out)

    Ks = []
    for alpha in alphas:
        Xa = tanh_transform(X, alpha)
        if standardize:
            R = Xa if X_ref is X else tanh_transform(X_ref, alpha)
            Xa = standardize_data(Xa, *standardization_stats(R))
            del R
        Ks.append(kernels_for(Xa))
        del Xa
    return np.concatenate(Ks, axis=1), grid, gam_out, alpha_out, bands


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
# NESTED CV BUILDING BLOCKS (shared by cross_validate and permutations)
# ============================================================

def _krr_predict(K_a, K_b, Y_a, lambdas, fit_intercept):
    """
    Kernel ridge for every lambda: (len(lambdas), n_b, T).
    K_a (train x train) and K_b (test x train) are already preprocessed
    (centered / normalized / averaged). fit_intercept only centers Y.
    """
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


def _prepared_kernel(Ks, ik, ig, a, b, center, normalize):
    """
    BAND_WEIGHT * K_low + (1 - BAND_WEIGHT) * K_high on rows a (train) and
    b (test), each band centered / Frobenius-normalized with the statistics
    of its TRAIN block. Returns (K_aa, K_ba).
    """
    parts = []
    for band in (0, 1):
        K = Ks[ik, ig, band]
        parts.append(preprocess_kernel(K[np.ix_(a, a)], K[np.ix_(b, a)],
                                       center, normalize))
    (Kl_a, Kl_b), (Kh_a, Kh_b) = parts
    w = BAND_WEIGHT
    return w * Kl_a + (1 - w) * Kh_a, w * Kl_b + (1 - w) * Kh_b


def _inner_targets(Y, C, tr, inner):
    """
    Per inner fold: (train targets, validation targets), both residualized
    with a covariate model fitted on the INNER train subjects only.
    Independent of (rank, gamma, lambda), so computed once per outer split.
    """
    out = []
    for itr, iva in inner:
        a, b = tr[itr], tr[iva]
        Y_a, cov_b = _residualize(Y, C, a, b)
        out.append((Y_a, Y[b] - cov_b))
    return out


def _inner_scores(Ks, Y, C, tr, inner, lambdas, fit_intercept, center,
                  normalize):
    """Inner-CV R2 for every (rank, alpha/gamma combo, lambda, column).
    Y is the RAW target matrix (all subjects); covariates are regressed out
    inside every inner fold, with inner-train statistics only."""
    n_k, n_g = Ks.shape[:2]
    inner_Y = _inner_targets(Y, C, tr, inner)
    scores = np.zeros((n_k, n_g, len(lambdas), Y.shape[1]))
    for ik in range(n_k):
        for ig in range(n_g):
            for (itr, iva), (Y_a, Y_v) in zip(inner, inner_Y):
                K_a, K_b = _prepared_kernel(Ks, ik, ig, tr[itr], tr[iva],
                                            center, normalize)
                sst = ((Y_v - Y_v.mean(0)) ** 2).sum(0)
                P = _krr_predict(K_a, K_b, Y_a, lambdas, fit_intercept)
                sse = ((Y_v[None] - P) ** 2).sum(1)              # (n_l, cols)
                scores[ik, ig] += np.where(
                    sst > 0, 1 - sse / np.where(sst > 0, sst, 1), 0.0)
    return scores / len(inner)


def _select(scores, group_of_col, n_groups):
    """
    Selection from scores (n_k, n_g, n_l, n_cols). The columns of a group
    share ONE (rank, alpha/gamma combo, lambda): the mean of the inner R2 over
    the group's columns is maximized. For every rank the best combo / lambda
    is kept (performance-vs-rank curve); k_sel is the rank with the best score.
    Returns k_sel (n_groups,) and the selected combo / lambda indices per
    rank and column, each (n_k, n_cols).
    """
    n_k, n_g, n_l, n_cols = scores.shape
    W = np.zeros((n_cols, n_groups))
    W[np.arange(n_cols), group_of_col] = 1.0
    W /= W.sum(0, keepdims=True)
    group_val = np.einsum('kglc,cG->kglG', scores, W)    # (n_k, n_g, n_l, n_groups)

    flat = group_val.reshape(n_k, n_g * n_l, n_groups)
    best = flat.argmax(axis=1)                                   # (n_k, n_groups)
    rank_val = np.take_along_axis(flat, best[:, None, :], axis=1)[:, 0, :]
    k_sel = rank_val.argmax(axis=0)                              # (n_groups,)

    g_grp, l_grp = np.divmod(best, n_l)                          # (n_k, n_groups)
    return k_sel, g_grp[:, group_of_col], l_grp[:, group_of_col]


def _refit(Ks, Y_tr, tr, te, ik, cols, g, l, lambdas, fit_intercept, center,
           normalize):
    """
    Refit on the outer training set for rank ik, columns `cols` of Y_tr,
    with per-column combo / lambda indices g, l. -> (len(te), len(cols))
    """
    out = np.empty((len(te), len(cols)))
    for ig in np.unique(g):
        K_a, K_b = _prepared_kernel(Ks, ik, ig, tr, te, center, normalize)
        sub = np.flatnonzero(g == ig)
        P = _krr_predict(K_a, K_b, Y_tr[:, cols[sub]], lambdas, fit_intercept)
        out[:, sub] = P[l[sub], :, np.arange(len(sub))].T
    return out


def _krr_parts(K_a, K_bs, Y_a, lambdas, fit_intercept):
    """
    KRR fitted on K_a (train x train); for every test kernel in K_bs the
    PURE kernel part K_b a (no intercept) for every lambda: list of
    (len(lambdas), n_b, T) arrays. Also returns the intercept m (0 if none).
    """
    m = 0.0
    if fit_intercept:
        m = Y_a.mean(axis=0)
        Y_a = Y_a - m
    s, U = np.linalg.eigh(K_a)
    s = np.clip(s, 0, None)
    UtY = U.T @ Y_a
    coef = np.stack([UtY / (s + lam)[:, None] for lam in lambdas])  # (n_l, n_a, T)
    return [np.matmul(K_b @ U, coef) for K_b in K_bs], m


def _refit_bands(Ks, Y_tr, tr, te, ik, cols, g, l, lambdas, fit_intercept,
                 center, normalize):
    """
    Like _refit (rank ik, per-column alpha/gamma combo g and lambda l selected
    with BOTH bands) but returns a dict with the test predictions of
        both      : 0.5 K_low + 0.5 K_high                      (= _refit)
        low_only  : K_low alone, refitted
        high_only : K_high alone, refitted
        low_part  : 0.5 K_low,test a   of the combined fit (no intercept)
        high_part : 0.5 K_high,test a  of the combined fit (no intercept)
    each (len(te), len(cols)). both = m + low_part + high_part exactly.
    """
    out = {v: np.empty((len(te), len(cols))) for v in BAND_VARIANTS}
    w = BAND_WEIGHT
    for ig in np.unique(g):
        sub = np.flatnonzero(g == ig)
        Yc = Y_tr[:, cols[sub]]
        ar = np.arange(len(sub))
        pick = lambda P: P[l[sub], :, ar].T
        (Kl_a, Kl_b), (Kh_a, Kh_b) = [
            preprocess_kernel(Ks[ik, ig, band][np.ix_(tr, tr)],
                              Ks[ik, ig, band][np.ix_(te, tr)],
                              center, normalize) for band in (0, 1)]
        (both_b, low_b, high_b), m = _krr_parts(
            w * Kl_a + (1 - w) * Kh_a,
            [w * Kl_b + (1 - w) * Kh_b, w * Kl_b, (1 - w) * Kh_b],
            Yc, lambdas, fit_intercept)
        (low_o,), _ = _krr_parts(Kl_a, [Kl_b], Yc, lambdas, fit_intercept)
        (high_o,), _ = _krr_parts(Kh_a, [Kh_b], Yc, lambdas, fit_intercept)
        out['both'][:, sub] = pick(both_b + m)
        out['low_only'][:, sub] = pick(low_o + m)
        out['high_only'][:, sub] = pick(high_o + m)
        out['low_part'][:, sub] = pick(low_b)
        out['high_part'][:, sub] = pick(high_b)
    return out


def _fold(Ks, Y, C, G, tr, te, split_id, lambdas, inner_splits, random_state,
          fit_intercept, center, normalize, add_back_covariates,
          multioutput=True, band_analysis=False):
    n_k, T = Ks.shape[0], Y.shape[1]
    Y_tr, cov_te = _residualize(Y, C, tr, te)

    inner = list(RepeatedGroupKFold(
        n_splits=inner_splits, n_repeats=1,
        random_state=random_state + split_id,
    ).split(tr, groups=None if G is None else G[tr]))

    scores = _inner_scores(Ks, Y, C, tr, inner, lambdas, fit_intercept,
                           center, normalize)
    if multioutput:      # one common selection
        group_of_col, n_groups = np.zeros(T, dtype=int), 1
    else:                # one selection per target
        group_of_col, n_groups = np.arange(T), T
    k_arr, g_c, l_c = _select(scores, group_of_col, n_groups)
    k_cols = k_arr[group_of_col]                                 # (T,)

    cols = np.arange(T)
    preds_b = None
    if band_analysis:      # same selected hyper-parameters, band variants
        per_rank = [_refit_bands(Ks, Y_tr, tr, te, ik, cols, g_c[ik], l_c[ik],
                                 lambdas, fit_intercept, center, normalize)
                    for ik in range(n_k)]
        preds_b = {v: np.stack([d[v] for d in per_rank])
                   for v in BAND_VARIANTS}                       # (n_k, n_te, T)
        preds = preds_b['both']
    else:
        preds = np.stack([
            _refit(Ks, Y_tr, tr, te, ik, cols, g_c[ik], l_c[ik], lambdas,
                   fit_intercept, center, normalize)
            for ik in range(n_k)])                               # (n_k, n_te, T)

    if add_back_covariates:
        preds = preds + cov_te
        if preds_b is not None:     # full predictions only; parts stay pure
            for v in ('low_only', 'high_only'):
                preds_b[v] = preds_b[v] + cov_te
        true = Y[te]
    else:
        true = Y[te] - cov_te
    if preds_b is not None:
        preds_b = {v: preds_b[v].astype(np.float32) for v in BAND_EXTRA}
    mean_T = scores.mean(axis=3, keepdims=True) if multioutput else scores
    return split_id, te, preds, true, k_cols, g_c, l_c, mean_T, preds_b


def cross_validate(Ks, Y, C, G, ranks, gammas, lambdas, n_splits=10,
                   n_repeats=10, inner_splits=5, fit_intercept=True,
                   center=True, normalize=True, add_back_covariates=False,
                   random_state=10, n_jobs=10, multioutput=True, alphas=None,
                   band_analysis=False):
    """
    Nested CV. multioutput=True: the columns of Y share ONE (k, alpha, gamma,
    lambda), selected on the mean inner R2 over the columns. multioutput=False:
    selected separately for each column, in the same pass (the kernel work is
    shared by all targets).
    `gammas`, `alphas`: arrays of length Ks.shape[1] (NaN = none); the axis of
    Ks enumerates the (alpha, gamma) combinations.
    """
    n, T = Y.shape
    n_k, n_g = Ks.shape[:2]
    n_out = 1 if multioutput else T
    lambdas = np.asarray(lambdas, dtype=float)
    gammas = np.asarray(gammas, dtype=float)
    alphas = (np.full(n_g, np.nan) if alphas is None
              else np.asarray(alphas, dtype=float))
    ranks_arr = np.asarray(ranks)
    splits = _outer_splits(n, G, n_splits, n_repeats, random_state)

    out = Parallel(n_jobs=n_jobs, backend='loky')(
        delayed(_fold)(Ks, Y, C, G, tr, te, i, lambdas, inner_splits,
                       random_state, fit_intercept, center, normalize,
                       add_back_covariates, multioutput, band_analysis)
        for i, (tr, te) in enumerate(splits)
    )

    R, S = n_repeats, n_splits
    t_idx = np.arange(T)
    pred_fixed = np.zeros((R, n_k, n, T))
    pred_nested = np.zeros((R, n, T))
    y_true = np.zeros((R, n, T))
    sel_rank = np.zeros((R, S, n_out), dtype=int)
    sel_gamma = np.zeros((R, S, T))
    sel_alpha = np.zeros((R, S, T))
    sel_lambda = np.zeros((R, S, T))
    gamma_per_rank = np.zeros((R, S, n_k, T))
    alpha_per_rank = np.zeros((R, S, n_k, T))
    lambda_per_rank = np.zeros((R, S, n_k, T))
    inner_scores = np.zeros((R, S, n_k, n_g, len(lambdas), n_out))
    if band_analysis:
        pred_band = {v: np.zeros((R, n_k, n, T), dtype=np.float32)
                     for v in BAND_EXTRA}
        pred_band_nested = {v: np.zeros((R, n, T), dtype=np.float32)
                            for v in BAND_EXTRA}

    for split_id, te, preds, true, k_cols, g_c, l_c, mean_T, preds_b in out:
        rep, f = divmod(split_id, S)
        pred_fixed[rep][:, te] = preds
        pred_nested[rep, te] = preds[k_cols, :, t_idx].T         # (n_te, T)
        if band_analysis:
            for v in BAND_EXTRA:
                pred_band[v][rep][:, te] = preds_b[v]
                pred_band_nested[v][rep, te] = preds_b[v][k_cols, :, t_idx].T
        y_true[rep, te] = true
        sel_rank[rep, f] = ranks_arr[k_cols[:n_out]]
        sel_gamma[rep, f] = gammas[g_c[k_cols, t_idx]]
        sel_alpha[rep, f] = alphas[g_c[k_cols, t_idx]]
        sel_lambda[rep, f] = lambdas[l_c[k_cols, t_idx]]
        gamma_per_rank[rep, f] = gammas[g_c]
        alpha_per_rank[rep, f] = alphas[g_c]
        lambda_per_rank[rep, f] = lambdas[l_c]
        inner_scores[rep, f] = mean_T

    res = dict(pred_fixed=pred_fixed, pred_nested=pred_nested, y_true=y_true,
                selected_rank=sel_rank,                      # (rep, fold, 1 or T)
                selected_gamma=sel_gamma,                    # (rep, fold, T)
                selected_alpha=sel_alpha,                    # (rep, fold, T)
                selected_lambda=sel_lambda,                  # (rep, fold, T)
                gamma_per_rank=gamma_per_rank,               # (rep, fold, rank, T)
                alpha_per_rank=alpha_per_rank,
                lambda_per_rank=lambda_per_rank,
                inner_scores=inner_scores)                   # (rep, fold, rank, combo, lambda, 1 or T)
    if band_analysis:
        res['pred_band'] = pred_band                  # variant -> (rep, rank, n, T)
        res['pred_band_nested'] = pred_band_nested    # variant -> (rep, n, T)
    return res


def merge_results(parts):
    if len(parts) == 1:
        return parts[0]
    out = {}
    for key in parts[0]:
        out[key] = np.concatenate([p[key] for p in parts], axis=-1)
    return out


# ============================================================
# PERMUTATION TEST
# ============================================================

def make_family_permutations(n, n_permutations, random_state=0, groups=None,
                             default_group=None):
    """
    Restricted permutations that respect the family structure.

    Whole families are swapped among families of the SAME size (the order of
    members inside a family is kept); singletons / unrelated subjects are
    swapped among themselves. With groups=None, plain permutations.
    Convention: y_perm = y[perm]. Returns (n_permutations, n) int32,
    reproducible from random_state.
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
    """
    observed : (T,)   null : (n_perm, T)
    Returns uncorrected p per target, FWER-corrected p per target
    (max-statistic across targets), p of the mean across targets, and the
    mean observed statistic.
    """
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


def _perm_chunk(Ks, fitted, resid, C, G, outer_splits, n_repeats, n_splits,
                inner_splits, random_state, add_back_covariates, lambdas,
                perm_idx, multioutput=True, fit_intercept=True, center=True,
                normalize=True):
    n, T = resid.shape
    c = perm_idx.shape[0]
    n_cols = c * T

    Y = (fitted[None] + resid[perm_idx]).transpose(1, 0, 2).reshape(n, n_cols)

    if multioutput:      # one common selection per permutation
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

            scores = _inner_scores(Ks, Y, C, tr, inner, lambdas,
                                   fit_intercept, center, normalize)
            k_sel, g_rank, l_rank = _select(scores, group_of_col, n_groups)
            k_cols = k_sel[group_of_col]

            pred_te = np.empty((len(te), n_cols))
            for ik in np.unique(k_cols):
                cols = np.flatnonzero(k_cols == ik)
                pred_te[:, cols] = _refit(
                    Ks, Y_tr, tr, te, ik, cols, g_rank[ik, cols],
                    l_rank[ik, cols], lambdas, fit_intercept, center,
                    normalize)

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


def permutation_test(Ks, Y, C, G, ranks, lambdas, n_permutations=1000,
                     permutation_random_state=0, n_repeats=1,
                     multioutput=True, n_splits=10, inner_splits=5,
                     fit_intercept=True, center=True, normalize=True,
                     add_back_covariates=False, random_state=10, n_jobs=10,
                     n_chunks=None):
    """
    Permutation test of the NESTED cross-validated performance (all
    hyper-parameters selected inside every fold, as in cross_validate).

    * Y is permuted jointly across targets, family-aware if G is given.
    * With covariates, Freedman-Lane: covariates are fitted on the full
      sample, their prediction is kept, the residuals are permuted.
    * The whole nested procedure is rerun for each permutation, on the SAME
      outer / inner splits as the observed run.
    * The observed statistic is computed by the same code (identity
      permutation), averaged over the first `n_repeats` repetitions.
    """
    n, T = Y.shape
    R = int(n_repeats)

    perms = make_family_permutations(n, n_permutations,
                                     random_state=permutation_random_state,
                                     groups=G)
    all_perms = np.vstack([np.arange(n, dtype=np.int32)[None], perms])

    if C is not None:
        fitted = LinearRegression().fit(C, Y).predict(C)
    else:
        fitted = np.zeros_like(Y)
    resid = Y - fitted

    splits = _outer_splits(n, G, n_splits, R, random_state)

    n_chunks = n_chunks or n_jobs or (os.cpu_count() or 1)
    n_chunks = max(1, min(int(n_chunks), len(all_perms)))
    chunks = np.array_split(np.arange(len(all_perms)), n_chunks)

    chunk_results = Parallel(n_jobs=n_jobs, backend='loky')(
        delayed(_perm_chunk)(
            Ks, fitted, resid, C, G, splits, R, n_splits, inner_splits,
            random_state, add_back_covariates, np.asarray(lambdas, dtype=float),
            all_perms[idx], multioutput, fit_intercept, center, normalize)
        for idx in chunks
    )

    out = {"permutations": perms, "n_repeats": R}
    for m, name in enumerate(["r2", "correlation"]):
        stat = np.vstack([r[m] for r in chunk_results])          # (1+P, T)
        observed, null = stat[0], stat[1:]
        p_unc, p_fwer, p_mean, obs_mean = _perm_pvalues(observed, null)
        out[name] = {
            "observed": observed,
            "null": null,
            "p_uncorrected": p_unc,
            "p_fwer_targets": p_fwer,
            "observed_mean": obs_mean,
            "null_mean": np.nanmean(null, axis=1),
            "p_mean": p_mean,
        }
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
                         p_fwer_targets=np.nan,
                         n_permutations=n_perm, n_repeats=perm['n_repeats']))
    return pd.DataFrame(rows)


# ============================================================
# TABLES
# ============================================================

def results_table(res, ranks, targets):
    rows = []

    def add(kind, rank, rep, r2, corr, slope):
        for t, name in enumerate(targets):
            rows.append(dict(kind=kind, rank=rank, repetition=rep + 1,
                             target=name, r2=r2[t], corr=corr[t], slope=slope[t]))
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            rows.append(dict(kind=kind, rank=rank, repetition=rep + 1,
                             target='mean', r2=np.nanmean(r2),
                             corr=np.nanmean(corr), slope=np.nanmedian(slope)))

    for rep in range(res['y_true'].shape[0]):
        true = res['y_true'][rep]
        for ik, k in enumerate(ranks):
            add('fixed', k, rep, *_scores(true, res['pred_fixed'][rep, ik]))
        add('nested', np.nan, rep, *_scores(true, res['pred_nested'][rep]))
    return pd.DataFrame(rows)


def positive_scores(table, kind='nested', rank=None):
    """
    Summary over targets whose mean R2 (over repetitions) is > 0.
    -> (n_positive, n_targets, mean R2, mean r, median slope) over those
    targets (NaN if none). Descriptive only: selection and averaging use the
    same scores, so the numbers are optimistic.
    """
    d = table[(table['kind'] == kind) & (table['target'] != 'mean')]
    if rank is not None:
        d = d[d['rank'] == rank]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        per = d.groupby('target')[['r2', 'corr', 'slope']].mean()
        pos = per[per['r2'] > 0]
        if len(pos) == 0:
            return 0, len(per), np.nan, np.nan, np.nan
        return (len(pos), len(per), pos['r2'].mean(), pos['corr'].mean(),
                pos['slope'].median())


def _decompose(true, both, low, high):
    """
    One repetition, pooled out-of-fold predictions (n, T): `both` is the full
    prediction, `low` / `high` the pure band parts. Returns, per target,
      r_*     contribution to the correlation of the combined model,
              Cov(y, part) / (sd(y) sd(both)); r = r_low + r_high + r_other
      share_* contribution to the prediction variance,
              Cov(both, part) / Var(both); sums to 1
    'other' = both - low - high (fold intercepts, added-back covariates).
    """
    true, both, low, high = (np.asarray(a, dtype=np.float64)
                             for a in (true, both, low, high))
    parts = {'low': low, 'high': high, 'other': both - low - high}
    with np.errstate(divide='ignore', invalid='ignore'):
        tc, pc = true - true.mean(0), both - both.mean(0)
        denom = np.sqrt((tc ** 2).sum(0) * (pc ** 2).sum(0))
        var_p = (pc ** 2).sum(0)
        out = {'r': (tc * pc).sum(0) / denom}
        for k, v in parts.items():
            vc = v - v.mean(0)
            out[f'r_{k}'] = (tc * vc).sum(0) / denom
            out[f'share_{k}'] = (pc * vc).sum(0) / var_p
    return out


_CONTRIB_COLS = ('r', 'r_low', 'r_high', 'r_other',
                 'share_low', 'share_high', 'share_other')


def band_contribution_table(res, ranks, targets):
    """
    Contribution of each band inside the combined model, per repetition,
    target and rank (fixed k) or selected k (nested); see _decompose.
    Needs cross_validate(..., band_analysis=True). The 'mean' row is the mean
    over targets.
    """
    pb, pbn = res['pred_band'], res['pred_band_nested']
    rows = []

    def add(kind, rank, rep, d):
        for t, name in enumerate(targets):
            rows.append(dict(kind=kind, rank=rank, repetition=rep + 1,
                             target=name, **{c: d[c][t] for c in _CONTRIB_COLS}))
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            rows.append(dict(kind=kind, rank=rank, repetition=rep + 1,
                             target='mean',
                             **{c: np.nanmean(d[c]) for c in _CONTRIB_COLS}))

    for rep in range(res['y_true'].shape[0]):
        true = res['y_true'][rep]
        for ik, k in enumerate(ranks):
            add('fixed', k, rep, _decompose(
                true, res['pred_fixed'][rep, ik], pb['low_part'][rep, ik],
                pb['high_part'][rep, ik]))
        add('nested', np.nan, rep, _decompose(
            true, res['pred_nested'][rep], pbn['low_part'][rep],
            pbn['high_part'][rep]))
    return pd.DataFrame(rows)


def parameter_table(res, ranks, targets):
    """Per target: summary of the hyper-parameters selected over folds x repetitions."""
    sr = res['selected_rank']
    rows = []
    for t, name in enumerate(targets):
        rk = sr[..., t if sr.shape[-1] > 1 else 0].ravel()
        vals, counts = np.unique(rk, return_counts=True)
        lam = res['selected_lambda'][..., t].ravel()
        gam = res['selected_gamma'][..., t].ravel()
        alp = res['selected_alpha'][..., t].ravel()
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            g_mean = np.nanmean(gam)
            a_mean = np.nanmean(alp)
        rows.append(dict(target=name, rank_mode=vals[counts.argmax()],
                         rank_mean=rk.mean(),
                         log10_lambda_mean=np.log10(lam).mean(),
                         log10_lambda_sd=np.log10(lam).std(), gamma_mean=g_mean,
                         alpha_mean=a_mean))
    return pd.DataFrame(rows)


def hyperparameter_summary(res, ranks, targets, gammas, lambdas, multioutput,
                           full_rank=None, alphas=None):
    """Text summary of the selected hyper-parameters (for verbose mode)."""
    sr = res['selected_rank']

    def freq(values, grid, fmt):
        v = np.asarray(values, dtype=float).ravel()
        items = [(g, np.isclose(v, g, equal_nan=True).mean()) for g in grid]
        return ', '.join(f'{fmt(g)}: {100 * f:.0f}%' for g, f in items if f > 0)

    rk = lambda k: f'{k}(full)' if k == full_rank else str(k)
    lm = lambda l: f'{l:.2g}'
    gm = lambda g: f'{g:.3g}'
    al = lambda a: 'none' if np.isnan(a) else f'{a:.3g}'
    g_grid = _grid_with_nan(gammas)
    a_grid = _grid_with_nan(alphas if alphas is not None else [np.nan])
    use_gamma = len(g_grid) > 1
    use_alpha = len(a_grid) > 1
    lines = []
    if multioutput:
        if list(ranks) != [0]:                 # connectome: no rank
            lines.append(f"    k      : {freq(sr, ranks, rk)}")
        if use_alpha:
            lines.append(f"    alpha  : {freq(res['selected_alpha'][..., 0], a_grid, al)}")
        if use_gamma:
            lines.append(f"    gamma  : {freq(res['selected_gamma'][..., 0], g_grid, gm)}")
        lines.append(f"    lambda : {freq(res['selected_lambda'][..., 0], lambdas, lm)}")
    else:
        for t, name in enumerate(targets):
            parts = ([] if list(ranks) == [0] else
                     [f"k {freq(sr[..., t], ranks, rk)}"])
            if use_alpha:
                parts.append(f"alpha {freq(res['selected_alpha'][..., t], a_grid, al)}")
            if use_gamma:
                parts.append(f"gamma {freq(res['selected_gamma'][..., t], g_grid, gm)}")
            parts.append(f"lambda {freq(res['selected_lambda'][..., t], lambdas, lm)}")
            lines.append(f"    {name}: " + ' | '.join(parts))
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


def _rank_labels(ranks, full_rank=None):
    return [f'{k}\n(full)' if k == full_rank else str(k) for k in ranks]


# ---------- parameter selection ----------

def _selection_freq(values, grid):
    """values (rep, fold, C) -> (C, len(grid)) frequency with which each grid value was selected."""
    v = np.asarray(values, dtype=float)
    v = v.reshape(-1, v.shape[-1])
    return np.array([[np.isclose(v[:, c], g, equal_nan=True).mean() for g in grid]
                     for c in range(v.shape[1])])


def _plot_selection(values, grid, names, path, xlabel, title, labels=None,
                    color='C0'):
    """Bar of selection frequency (+ target x value heatmap when selected per target)."""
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
    import matplotlib.pyplot as _p
    _p.close(fig)


def _heat(ax, fig, M, xl, yl, xlabel, ylabel, title):
    im = ax.imshow(M, aspect='auto', origin='lower', cmap='viridis')
    ax.set_xticks(range(len(xl)))
    ax.set_xticklabels(xl, rotation=45 if max(len(s) for s in xl) > 4 else 0)
    ax.set_yticks(range(len(yl)))
    ax.set_yticklabels(yl)
    i, j = np.unravel_index(np.nanargmax(M), M.shape)
    ax.plot(j, i, '*', color='red', ms=14)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    fig.colorbar(im, ax=ax, label='inner-CV R²')


def plot_parameter_selection(res, ranks, gammas, lambdas, targets, fig_dir,
                             prefix, title='', full_rank=None,
                             connectome=False, common=True, alphas=None):
    """
    One figure per selected parameter (k, alpha, gamma, lambda) plus the
    inner-CV score landscape. common=True (multioutput): one selection shared
    by all targets, so only the bar chart is drawn; otherwise a target x value
    heatmap too. Returns the list of written files.
    """
    plt = _plt()
    names = None if common else list(targets)
    out = []
    ranks = list(ranks)
    gammas = np.asarray(gammas, dtype=float)
    alphas = (np.full(len(gammas), np.nan) if alphas is None
              else np.asarray(alphas, dtype=float))
    lambdas = np.asarray(lambdas)

    def path(s):
        p = os.path.join(fig_dir, f'{prefix}_param_{s}.png')
        out.append(p)
        return p

    if not connectome:
        _plot_selection(res['selected_rank'], ranks, names, path('rank'),
                        'pivot rank k', f'{title}: selected rank k',
                        labels=[str(k) + (' (full)' if k == full_rank else '')
                                for k in ranks])
    a_grid, g_grid = _grid_with_nan(alphas), _grid_with_nan(gammas)
    if len(a_grid) > 1:
        _plot_selection(res['selected_alpha'], a_grid, names, path('alpha'),
                        'alpha (tanh gain)', f'{title}: selected alpha',
                        labels=['none' if np.isnan(a) else f'{a:.3g}'
                                for a in a_grid], color='C1')
    if len(g_grid) > 1:
        _plot_selection(res['selected_gamma'], g_grid, names, path('gamma'),
                        'gamma', f'{title}: selected gamma', color='C2')
    _plot_selection(res['selected_lambda'], lambdas, names, path('lambda'),
                    'log10 lambda', f'{title}: selected ridge lambda',
                    labels=[f'{np.log10(l):.1f}' for l in lambdas], color='C3')

    # inner-CV landscape: (rank, alpha/gamma combo, lambda), mean over folds/reps/targets
    M = res['inner_scores'].mean(axis=(0, 1, 5))
    n_k, n_g, n_l = M.shape
    ik, ig, _ = np.unravel_index(np.nanargmax(M), M.shape)
    lam_lab = [f'{np.log10(l):.1f}' for l in lambdas]
    rk_lab = [str(k) + ('\n(full)' if k == full_rank else '') for k in ranks]
    combo_lab = _combo_labels(alphas, gammas)

    panels = []
    if not connectome and n_k > 1:
        panels.append(('kl', np.nanmax(M, axis=1), lam_lab, rk_lab,
                       'log10 lambda', 'pivot rank k', 'best over alpha/gamma'))
    if not connectome and n_g > 1:
        panels.append(('kg', np.nanmax(M, axis=2), combo_lab, rk_lab,
                       'alpha / gamma', 'pivot rank k', 'best over lambda'))
    if connectome and n_g > 1:
        panels.append(('cg', np.nanmax(M[0], axis=1)[None, :], combo_lab,
                       ['best over lambda'], 'alpha / gamma', '', 'connectome'))
    if connectome or n_k == 1:
        panels.append(('line', M[ik, ig], lam_lab, None, 'log10 lambda',
                       'inner-CV R²', 'best alpha/gamma'))

    fig, axes = plt.subplots(1, len(panels), figsize=(5.2 * len(panels), 4.3),
                             squeeze=False)
    for ax, (kind, mat, xl, yl, xlab, ylab, sub) in zip(axes[0], panels):
        if kind == 'line':
            ax.plot(range(len(xl)), mat, 'o-')
            ax.set_xticks(range(len(xl)))
            ax.set_xticklabels(xl, rotation=45)
            ax.set_xlabel(xlab)
            ax.set_ylabel(ylab)
            ax.set_title(f'Inner-CV score ({sub})')
        else:
            _heat(ax, fig, mat, xl, yl, xlab, ylab, f'Inner-CV score ({sub})')
    fig.suptitle(f'{title}: inner-CV landscape (mean over folds, repetitions, '
                 f'targets; red star = max)', fontsize=10)
    _savefig(fig, path('inner_cv'))
    return out


# ---------- results ----------

def plot_performance_vs_rank(table, ranks, path, title='', full_rank=None):
    """R², correlation and calibration slope vs pivot rank k (fixed k); nested result as a dashed line."""
    plt = _plt()
    fixed = table[table['kind'] == 'fixed']
    nested = table[(table['kind'] == 'nested') & (table['target'] == 'mean')]
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.5))
    for ax, (metric, label) in zip(axes, _METRICS):
        slope = metric == 'slope'
        per_t = (fixed[fixed['target'] != 'mean']
                 .groupby(['target', 'rank'])[metric].mean().unstack(0))
        ax.plot(per_t.index, per_t.values, color='0.75', lw=0.8, zorder=1)
        m = (fixed[fixed['target'] == 'mean']
             .groupby(['repetition', 'rank'])[metric].mean().unstack('rank'))
        mu, sd = m.mean(axis=0), m.std(axis=0)
        ax.plot(mu.index, mu.values, 'o-', color='C0', lw=2, zorder=3,
                label=f"{'median' if slope else 'mean'} over targets (fixed k)")
        ax.fill_between(mu.index, mu - sd, mu + sd, color='C0', alpha=0.2,
                        zorder=2, label='±1 sd over repetitions')
        nv = nested[metric]
        ax.axhline(nv.mean(), color='C3', ls='--', zorder=3,
                   label=f'nested (k by inner CV): {nv.mean():.3f}')
        ax.axhspan(nv.mean() - nv.std(), nv.mean() + nv.std(), color='C3',
                   alpha=0.1)
        if slope:
            ax.axhline(1, color='k', ls=':', lw=1)
            ax.set_ylim(-0.5, 5)
        ax.set_xscale('log')
        ax.set_xticks(list(ranks))
        ax.set_xticklabels(_rank_labels(ranks, full_rank))
        ax.minorticks_off()
        ax.set_xlabel('pivot rank k')
        ax.set_ylabel(f'outer-CV {label}')
        ax.set_title(f'{title}\n{label} vs rank (grey = single targets)',
                     fontsize=10)
        ax.legend(fontsize=8)
    _savefig(fig, path)


def plot_results_per_target(table, path, title='', perm_table=None):
    """
    Nested R², correlation and calibration slope per target: bar = mean over
    repetitions, error bar = sd, dots = single repetitions. The 'mean' row is
    the mean over targets (median for the slope). With a permutation table:
    '**' p_fwer < .05, '*' uncorrected p < .05. Slope = 1 is a calibrated
    model, > 1 over-shrunk predictions, < 1 over-dispersed predictions
    (bars beyond 5 are cut and marked '>').
    """
    plt = _plt()
    nested = table[table['kind'] == 'nested']
    per = nested[nested['target'] != 'mean']
    targets = list(dict.fromkeys(per['target']))
    order = (per.groupby('target')['r2'].mean().reindex(targets)
             .sort_values().index.tolist())           # best at the top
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
    """
    Predicted (x) vs observed (y), nested predictions averaged over
    repetitions, one panel per target. Dashed = identity (perfect
    calibration), red = fitted regression of observed on predicted, whose
    slope is the calibration slope. (The slope reported in results.csv is
    computed per repetition and is the one to quote; this one uses
    repetition-averaged predictions and is therefore a little larger.)
    """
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
    """Null distribution of the mean (over targets) R² and correlation."""
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for ax, (metric, label) in zip(axes, (('r2', 'R²'), ('correlation', 'correlation'))):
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


_BAND_STYLE = {'low': ('C0', 'low modes only'),
               'high': ('C1', 'high modes only'),
               'both': ('C2', 'both bands (0.5 / 0.5)')}


def _fixed_by_rep(table, metric):
    """(repetition x rank) matrix of the mean-over-targets fixed-k score."""
    f = table[(table['kind'] == 'fixed') & (table['target'] == 'mean')]
    return f.pivot_table(index='repetition', columns='rank', values=metric)


def plot_band_comparison(tables, ranks, path, title='', full_rank=None,
                         max_targets=40):
    """
    Stand-alone predictive power of each band. `tables` = {band: results
    table} for 'low' (K_low only), 'high' (K_high only) and 'both'; the
    hyper-parameters (k, alpha, gamma, lambda) were selected ONCE, with both
    bands, and reused for the single-band refits.
      A, B : outer-CV R2 / correlation (mean over targets) vs pivot rank k for
             each kernel, band = +-1 sd over repetitions; dashed line = the
             nested result (k chosen by the inner CV on both bands).
      C    : what one band adds to the other, paired by repetition (same
             splits): R2(both) - R2(low only) is the contribution of the high
             band, R2(both) - R2(high only) that of the low band.
      D    : nested R2 per target for the three modes (best targets).
    At the full rank the bands coincide, so all modes agree there.
    """
    plt = _plt()
    bands = [b for b in ('low', 'high', 'both') if b in tables]
    x = np.arange(len(ranks))
    xl = _rank_labels(ranks, full_rank)
    fig = plt.figure(figsize=(15, 10))
    gs = fig.add_gridspec(2, 2)
    axes = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]),
            fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])]

    for ax, (metric, label) in zip(axes[:2], (('r2', 'R²'),
                                              ('corr', 'correlation'))):
        for b in bands:
            color, name = _BAND_STYLE[b]
            m = _fixed_by_rep(tables[b], metric).reindex(columns=ranks)
            mu, sd = m.mean(axis=0).to_numpy(), m.std(axis=0).to_numpy()
            ax.plot(x, mu, 'o-', color=color, lw=2, label=name)
            ax.fill_between(x, mu - sd, mu + sd, color=color, alpha=0.15)
            nv = tables[b][(tables[b]['kind'] == 'nested')
                           & (tables[b]['target'] == 'mean')][metric].mean()
            ax.axhline(nv, color=color, ls='--', lw=1,
                       label=f'nested, {b}: {nv:.3f}')
        ax.axhline(0, color='k', lw=0.6)
        ax.set_xticks(x)
        ax.set_xticklabels(xl)
        ax.set_xlabel('pivot rank k')
        ax.set_ylabel(f'outer-CV {label} (mean over targets)')
        ax.set_title(f'{label} vs rank', fontsize=10)
        ax.legend(fontsize=7, ncol=2)

    ax = axes[2]
    if 'both' in tables and ('low' in tables or 'high' in tables):
        both = _fixed_by_rep(tables['both'], 'r2').reindex(columns=ranks)
        for b, other in (('low', 'high'), ('high', 'low')):
            if b not in tables:
                continue
            diff = both - _fixed_by_rep(tables[b], 'r2').reindex(columns=ranks)
            mu, sd = diff.mean(axis=0).to_numpy(), diff.std(axis=0).to_numpy()
            color = _BAND_STYLE[other][0]
            ax.plot(x, mu, 'o-', color=color, lw=2,
                    label=f'+ {other} band  (both − {b} only)')
            ax.fill_between(x, mu - sd, mu + sd, color=color, alpha=0.15)
        ax.axhline(0, color='k', lw=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels(xl)
        ax.set_xlabel('pivot rank k')
        ax.set_ylabel('Δ outer-CV R² (paired, ±1 sd)')
        ax.set_title('what each band adds to the other', fontsize=10)
        ax.legend(fontsize=8)
    else:
        ax.axis('off')
        ax.text(0.5, 0.5, "needs band mode 'both' and 'low' / 'high'",
                ha='center', va='center')

    ax = axes[3]
    per = {}
    for b in bands:
        n = tables[b][(tables[b]['kind'] == 'nested')
                      & (tables[b]['target'] != 'mean')]
        per[b] = n.groupby('target')['r2'].mean()
    df = pd.DataFrame(per)
    df = df.loc[df.max(axis=1).sort_values(ascending=False)
                .index[:max_targets]].iloc[::-1]
    y = np.arange(len(df))
    ax.hlines(y, df.min(axis=1), df.max(axis=1), color='0.8', lw=1, zorder=1)
    for b, marker in zip(bands, ('o', 's', 'D')):
        color, name = _BAND_STYLE[b]
        ax.scatter(df[b], y, s=22, color=color, marker=marker, label=name,
                   zorder=3)
    ax.axvline(0, color='k', lw=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels(df.index, fontsize=7)
    ax.set_xlabel('nested outer-CV R² (mean over repetitions)')
    ax.set_title(f'per target (best {len(df)})', fontsize=10)
    ax.legend(fontsize=8)

    fig.suptitle(f'{title}: low / high band alone vs both '
                 f'(hyper-parameters selected on both)', fontsize=11)
    _savefig(fig, path)


def _stack_bars(ax, x, series, width=0.7):
    """Stacked bars; positive parts stack upwards, negative ones downwards."""
    pos, neg = np.zeros(len(x)), np.zeros(len(x))
    for v, color, label in series:
        v = np.nan_to_num(np.asarray(v, dtype=float))
        ax.bar(x, v, width, bottom=np.where(v >= 0, pos, neg), color=color,
               label=label, alpha=0.9)
        pos += np.where(v >= 0, v, 0.0)
        neg += np.where(v < 0, v, 0.0)


def plot_band_contribution(contrib, ranks, path, title='', full_rank=None,
                           max_targets=40):
    """
    Actual contribution of each band to the prediction of the combined model
    (low part / high part of the same fit, see _decompose).
      A : contribution to the correlation r of the model (mean over targets
          and repetitions) at every rank and for the selected k ('nested');
          stacked bars add up to r (black dot, +-1 sd over repetitions).
      B : the same as a share of the prediction variance.
      C : nested, per target (best ones): bars stack to the model's r.
      D : nested, per target: contribution of the low band (x) vs the high
          band (y) to r; colour = model r. Above the diagonal the high band
          carries the prediction, below it the low band.
    """
    plt = _plt()
    col_low, col_high = _BAND_STYLE['low'][0], _BAND_STYLE['high'][0]
    fixed = contrib[(contrib['kind'] == 'fixed') & (contrib['target'] == 'mean')]
    nested = contrib[(contrib['kind'] == 'nested') & (contrib['target'] == 'mean')]
    x = np.arange(len(ranks) + 1)
    xl = _rank_labels(ranks, full_rank) + ['nested']

    def values(col):
        v = fixed.groupby('rank')[col].mean().reindex(ranks).to_numpy()
        return np.append(v, nested[col].mean())

    r_tot = values('r')
    r_sd = np.append(fixed.groupby('rank')['r'].std().reindex(ranks).to_numpy(),
                     nested['r'].std())

    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    ax = axes[0, 0]
    _stack_bars(ax, x, [(values('r_low'), col_low, 'low band'),
                        (values('r_high'), col_high, 'high band')])
    ax.errorbar(x, r_tot, yerr=r_sd, fmt='ko', ms=4, capsize=2,
                label='model r (= sum)')
    ax.axhline(0, color='k', lw=0.8)
    ax.axvline(len(ranks) - 0.5, color='0.6', ls=':')
    ax.set_xticks(x)
    ax.set_xticklabels(xl)
    ax.set_xlabel('pivot rank k')
    ax.set_ylabel('contribution to r (mean over targets)')
    ax.set_title('contribution of each band to the correlation', fontsize=10)
    ax.legend(fontsize=8)

    ax = axes[0, 1]
    _stack_bars(ax, x, [(values('share_low'), col_low, 'low band'),
                        (values('share_high'), col_high, 'high band')])
    ax.axhline(0, color='k', lw=0.8)
    ax.axhline(1, color='k', ls=':', lw=1)
    ax.axvline(len(ranks) - 0.5, color='0.6', ls=':')
    ax.set_xticks(x)
    ax.set_xticklabels(xl)
    ax.set_xlabel('pivot rank k')
    ax.set_ylabel('share of prediction variance')
    ax.set_title('share of the prediction variance (mean over targets)',
                 fontsize=10)
    ax.legend(fontsize=8)

    per = (contrib[(contrib['kind'] == 'nested') & (contrib['target'] != 'mean')]
           .groupby('target')[['r', 'r_low', 'r_high']].mean())
    top = per.sort_values('r', ascending=False).iloc[:max_targets].iloc[::-1]
    y = np.arange(len(top))
    ax = axes[1, 0]
    pos, neg = np.zeros(len(top)), np.zeros(len(top))
    for col, color, label in (('r_low', col_low, 'low band'),
                              ('r_high', col_high, 'high band')):
        v = top[col].to_numpy()
        ax.barh(y, v, left=np.where(v >= 0, pos, neg), color=color,
                height=0.7, label=label, alpha=0.9)
        pos += np.where(v >= 0, v, 0.0)
        neg += np.where(v < 0, v, 0.0)
    ax.scatter(top['r'], y, color='k', s=14, zorder=4, label='model r')
    ax.axvline(0, color='k', lw=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels(top.index, fontsize=7)
    ax.set_xlabel('contribution to r (nested)')
    ax.set_title(f'per target (best {len(top)})', fontsize=10)
    ax.legend(fontsize=8)

    ax = axes[1, 1]
    sc = ax.scatter(per['r_low'], per['r_high'], c=per['r'], cmap='viridis',
                    s=28, edgecolor='k', linewidth=0.3)
    lim = np.nanmax(np.abs(per[['r_low', 'r_high']].to_numpy())) * 1.1 or 1.0
    ax.plot([-lim, lim], [-lim, lim], 'k--', lw=0.8)
    ax.axhline(0, color='k', lw=0.6)
    ax.axvline(0, color='k', lw=0.6)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    for name in per.sort_values('r', ascending=False).index[:5]:
        ax.annotate(name, (per.loc[name, 'r_low'], per.loc[name, 'r_high']),
                    fontsize=7, xytext=(3, 3), textcoords='offset points')
    ax.set_xlabel('low band contribution to r')
    ax.set_ylabel('high band contribution to r')
    ax.set_title('which band carries each target (nested)', fontsize=10)
    fig.colorbar(sc, ax=ax, label='model r')

    fig.suptitle(f'{title}: contribution of each band inside the combined model',
                 fontsize=11)
    _savefig(fig, path)


def _print_band_summary(tables_by_band, contrib):
    """Verbose summary of the band analysis (nested results)."""
    print("    bands, nested (hyper-parameters selected once, on both bands):")
    for b in ('both', 'low', 'high'):
        tb = tables_by_band[b]
        m = tb[(tb['kind'] == 'nested') & (tb['target'] == 'mean')]
        n_pos, n_tot, r2_p, r_p, _ = positive_scores(tb, 'nested')
        print(f"      {b if b == 'both' else b + ' only':9s}: "
              f"R2 {m['r2'].mean():.4f} r {m['corr'].mean():.4f} | "
              f"positive targets {n_pos}/{n_tot}: R2 {r2_p:.4f} r {r_p:.4f}")
    nc = contrib[contrib['kind'] == 'nested']
    per = (nc[nc['target'] != 'mean']
           .groupby('target')[list(_CONTRIB_COLS)].mean())
    print("    contribution of each band inside the combined model (nested):")
    for label, d in (('all targets', per),
                     (f'positive targets ({int((per["r"] > 0).sum())}/{len(per)})',
                      per[per['r'] > 0])):
        if len(d) == 0:
            continue
        mu = d.mean()
        print(f"      {label:24s}: r {mu['r']:.4f} = low {mu['r_low']:.4f} + "
              f"high {mu['r_high']:.4f} (+ other {mu['r_other']:.4f}) | "
              f"variance share low {100 * mu['share_low']:.0f}% / "
              f"high {100 * mu['share_high']:.0f}%")


# ============================================================
# RUN
# ============================================================

def run(confs, study, phenotypes=('multimodal',), modes='features',
        kernel='cosine', gammas=None, coef0=1.0, alphas=None,
        standardize=False, standardize_group=None,
        edge_kernel='correlation', band_analysis=False, flat=False,
        ranks=(10, 50, 100, 200, 400, None), k_high=None,
        center_kernels=True, normalize_kernels=True,
        subjects_group='test', multioutput=True,
        covariates=('Age', 'Sex', 'Volume'), group='Family_ID', targets=None,
        lambdas=np.logspace(-5, 1, 13),
        n_splits=10, n_repeats=50, inner_splits=5, fit_intercept=True,
        add_back_covariates=False, random_state=10, nb_processes=NB_PROC,
        n_jobs=None, n_permutations=0, permutation_random_state=0,
        permutation_n_repeats=1, verbose=False):
    """
    One regression per (conf, phenotype), K = 0.5 K_low + 0.5 K_high.

    modes          : 'features', 'connectome' or 'connectome_from_features'
                     (one value, or one per phenotype). The last one builds,
                     per band, the second-order kernel
                     G2(i, j) = ||Z(i)^T Z(j)||_F^2 from the features (cosine /
                     correlation / linear region-region similarity).
    edge_kernel    : only for mode 'connectome_from_features': how the region-
                     region similarity matrices M of two subjects are compared:
                     'correlation' (default; Pearson correlation across the
                     edges, as for connectomes), 'cosine' or 'linear' (plain
                     inner product, the previous behaviour).
    kernel         : 'cosine' | 'correlation' | 'linear' | 'rbf' | 'sigmoid'.
                     'rbf' / 'sigmoid' use a LINEAR inner product and require
                     `gammas`:
                         rbf     K = exp(-gamma ||x - y||^2)
                         sigmoid K = tanh(gamma <x, y> + coef0)
                     (sigmoid is not PSD in general; negative eigenvalues are
                     clipped in the ridge solver.) With the other kernels,
                     `gammas` still adds an RBF on top (legacy).
    coef0          : offset of the sigmoid kernel.
    alphas         : None = no transform; float / list = grid of gains for the
                     entrywise transform data <- tanh(alpha * data) applied to
                     the loaded RAW data (features, or connectomes in mode
                     'connectome') BEFORE the kernel is computed. Selected by
                     the inner CV with k, gamma and lambda; None inside the
                     list = identity. Memory / time grow with len(alphas).
    standardize    : AFTER the tanh, center and scale every entry (feature or
                     connectome edge) with mean / sd of the tanh-transformed
                     data from `standardize_group` (recomputed per alpha).
    standardize_group : group name given to helpers.read_subjects (e.g.
                     'train') whose subjects provide the mean / sd; None = the
                     analysed subjects themselves (target-free, but computed
                     once on all of them, not inside each CV fold).
    band_analysis  : True = after the single nested CV (on both bands), also
                     predict with the selected hyper-parameters using the low
                     band only, the high band only, and split the combined
                     prediction into its low / high parts; adds the band
                     comparison / contribution tables, npz and figures (see
                     the module docstring). No effect for mode 'connectome'.
    ranks          : grid of PIVOT ranks k. Integer k: K_low = features [0 : k],
                     K_high = features [k : k_high]. None = full rank: all the
                     features kept as they are in one kernel (reported with
                     rank = number of features). Ignored for connectomes.
    k_high         : absolute end of the high band (None = all features); must
                     exceed every integer k.
    center_kernels, normalize_kernels : center / Frobenius-normalize EACH band
                     kernel inside every training set (train statistics only).
    lambdas        : grid of ridge penalties. With normalize_kernels the kernels
                     have unit Frobenius norm, hence the low default range.
    gammas         : None = no nonlinearity; float / list = gamma grid
                     (selected with k, alpha and lambda).
    multioutput    : True  = ONE common (k, alpha, gamma, lambda) for all the
                     targets, selected on the mean inner R2 over the targets;
                     False = one analysis per target, hyper-parameters
                     selected separately for each target.
    covariates     : columns of conf['prediction']['phenotypes'] regressed out
                     of the targets in every outer fold (None / () = none)
    group          : column holding family IDs (relatives stay in the same
                     fold; missing IDs = unrelated subjects). None = plain KFold.
    targets        : None = every column of conf['prediction']['behavior']
                     except Subject, covariates and group
    n_permutations : 0 = none; otherwise the nested procedure is rerun on each
                     permuted y (family-aware, Freedman-Lane), same splits;
                     statistic averaged over the first `permutation_n_repeats`
                     CV repetitions (None = all).
    verbose        : prints the outer / inner CV design, the selected
                     hyper-parameters and the mean R2 and correlation over all
                     targets and over the positive targets (R2 > 0).
    """
    ranks = list(ranks)
    resolve_kernel(kernel, gammas)          # fail early if gammas is missing
    mode_list = list(modes) if isinstance(modes, (list, tuple)) else [modes]
    bad = [m for m in mode_list if m not in VALID_MODES]
    if bad:
        raise ValueError(f"Unknown mode(s) {bad}; use one of {VALID_MODES}.")
    covariates = list(covariates) if covariates else []
    n_jobs = n_jobs or nb_processes
    use_alpha = any(a is not None for a in _alpha_list(alphas))

    for conf in confs:
        subjects = np.asarray(helpers.read_subjects(conf, subjects_group)).astype(str)
        df_all, tgt = load_targets(conf, covariates, group, targets)

        for i, phenotype in enumerate(phenotypes):
            t = time.time()
            mode = modes[i] if isinstance(modes, (list, tuple)) else modes
            connectome = mode == 'connectome'
            kernel_name = (kernel if kernel in NONLINEAR_KERNELS else
                           'correlation' if connectome else kernel)
            lambdas_arr = np.asarray(lambdas, float)

            # Kernels: (rank, alpha/gamma combo, band, n, n)
            Ks, ranks_cv, gam_vals, alpha_vals, bands = build_kernels(
                conf, subjects, phenotype, mode, kernel, ranks, flat=flat,
                gammas=gammas, k_high=k_high, nb_processes=nb_processes,
                coef0=coef0, alphas=alphas, standardize=standardize,
                standardize_group=standardize_group, edge_kernel=edge_kernel)
            full_rank = (None if connectome else
                         next((k for k, (lo, hi) in zip(ranks_cv, bands)
                               if lo == hi), None))

            pos = {s: j for j, s in enumerate(subjects)}
            df = df_all[df_all['Subject'].isin(pos)].dropna(
                subset=tgt + covariates)
            idx = np.array([pos[s] for s in df['Subject']])
            Ks = Ks[..., idx, :][..., idx]

            Y = df[tgt].to_numpy(dtype=float)
            C = df[covariates].to_numpy(dtype=float) if covariates else None
            G = None
            if group:
                G = np.array([str(v) if not pd.isna(v) else f'__single_{j}'
                              for j, v in enumerate(df[group])])

            if verbose:
                n = len(idx)
                n_te = n / n_splits
                n_tr = n - n_te
                n_combo = len(gam_vals)
                n_models = len(ranks_cv) * n_combo * len(lambdas_arr)
                print(f"[KRR, {conf['name']}, {phenotype}, {mode}, {kernel_name}"
                      f"{', edge ' + edge_kernel if mode == 'connectome_from_features' else ''}] "
                      f"{n} subjects, {len(tgt)} targets, "
                      f"{'one common selection' if multioutput else 'one analysis per target'}")
                print(f"    data: "
                      + (f"tanh(alpha * data), alpha in "
                         f"{[None if np.isnan(a) else float(a) for a in dict.fromkeys(alpha_vals)]}"
                         if use_alpha else "no tanh")
                      + (f", then standardized (stats from "
                         f"{standardize_group or 'analysed subjects'})"
                         if standardize else ", not standardized"))
                print(f"    ranks {'-' if connectome else ranks_cv}"
                      f"{'' if full_rank is None else f' (full = {full_rank})'}, "
                      f"bands {'-' if connectome else bands}")
                print(f"    outer CV: {n_splits} folds x {n_repeats} repetitions = "
                      f"{n_splits * n_repeats} splits, ~{n_tr:.0f} train / "
                      f"{n_te:.0f} test subjects"
                      f"{', families kept together' if G is not None else ''}")
                print(f"    inner CV: {inner_splits} folds per outer split "
                      f"({n_splits * n_repeats * inner_splits} inner fits per "
                      f"(rank, alpha/gamma)), ~{n_tr * (1 - 1 / inner_splits):.0f} train / "
                      f"{n_tr / inner_splits:.0f} validation subjects")
                print(f"    grid: {len(ranks_cv)} ranks x {n_combo} (alpha, gamma) x "
                      f"{len(lambdas_arr)} lambdas = {n_models} models per inner fit")

            cv = dict(lambdas=lambdas_arr, n_splits=n_splits,
                      n_repeats=n_repeats, inner_splits=inner_splits,
                      fit_intercept=fit_intercept, center=center_kernels,
                      normalize=normalize_kernels,
                      add_back_covariates=add_back_covariates,
                      random_state=random_state, n_jobs=n_jobs)
            res = cross_validate(Ks, Y, C, G, ranks_cv, gam_vals,
                                 multioutput=multioutput, alphas=alpha_vals,
                                 band_analysis=band_analysis and not connectome,
                                 **cv)

            # Save
            out_dir = os.path.join(conf['save_dir'], 'prediction', study,
                                   conf['name'])          # one folder per parcellation
            fig_dir = os.path.join(out_dir, 'figures')
            os.makedirs(fig_dir, exist_ok=True)
            stem = (f"{phenotype}_{mode}_{kernel_name}"
                    + ('_flat' if flat and not connectome else '')
                    + ('_rbf' if gammas is not None
                       and kernel not in NONLINEAR_KERNELS else '')
                    + (f'_edge{edge_kernel}'
                       if mode == 'connectome_from_features' else '')
                    + ('_std' if standardize else '')
                    + ('_tanh' if use_alpha else '')
                    + ('' if connectome else '_bands')
                    + ('_multioutput' if multioutput else '_univariate'))
            table = results_table(res, ranks_cv, tgt)
            if connectome:       # one kernel: nested == fixed, no rank
                table = table[table['kind'] == 'nested'].assign(rank=np.nan)
            table.to_csv(os.path.join(out_dir, f'{stem}_results.csv'), index=False)

            tables_by_band = contrib = None
            if band_analysis and not connectome:
                tables_by_band = {'both': table}
                for b, v in (('low', 'low_only'), ('high', 'high_only')):
                    tables_by_band[b] = results_table(
                        dict(y_true=res['y_true'],
                             pred_fixed=res['pred_band'][v],
                             pred_nested=res['pred_band_nested'][v]),
                        ranks_cv, tgt)
                pd.concat([tb.assign(band=b)
                           for b, tb in tables_by_band.items()]).to_csv(
                    os.path.join(out_dir, f'{stem}_bandcomparison_results.csv'),
                    index=False)
                contrib = band_contribution_table(res, ranks_cv, tgt)
                contrib.to_csv(
                    os.path.join(out_dir, f'{stem}_bandcontribution.csv'),
                    index=False)
                np.savez_compressed(
                    os.path.join(out_dir, f'{stem}_bandpredictions.npz'),
                    **{f'y_pred_by_rank_{v}': res['pred_band'][v]
                       for v in BAND_EXTRA},
                    **{f'y_pred_nested_{v}': res['pred_band_nested'][v]
                       for v in BAND_EXTRA},
                    y_true=res['y_true'].astype(np.float32),
                    ranks=np.asarray(ranks_cv),
                    targets=np.asarray(tgt, dtype=str))

            np.savez_compressed(
                os.path.join(out_dir, f'{stem}_predictions.npz'),
                y_pred_nested=res['pred_nested'].astype(np.float32),
                y_pred_by_rank=res['pred_fixed'].astype(np.float32),
                y_true=res['y_true'].astype(np.float32),
                y_raw=Y.astype(np.float32),
                subjects=np.asarray(df['Subject'], dtype=str),
                groups=np.asarray(G if G is not None else [], dtype=str),
                targets=np.asarray(tgt, dtype=str),
                covariates=np.asarray(covariates, dtype=str),
                ranks=np.asarray([] if connectome else ranks_cv),
                bands=np.asarray(bands),                  # (rank, low/high, start/stop)
                band_weight=np.asarray(BAND_WEIGHT),
                coef0=np.asarray(coef0),
                standardize=np.asarray(bool(standardize)),
                standardize_group=np.asarray(str(standardize_group)),
                lambdas=lambdas_arr,                      # ridge grid
                gammas=gam_vals,                          # per (alpha, gamma) combo
                alphas=alpha_vals,                        # per (alpha, gamma) combo
                selected_rank=res['selected_rank'],       # (rep, fold, 1 or T)
                selected_gamma=res['selected_gamma'],     # (rep, fold, T)
                selected_alpha=res['selected_alpha'],     # (rep, fold, T)
                selected_lambda=res['selected_lambda'],   # (rep, fold, T)
                gamma_per_rank=res['gamma_per_rank'],     # (rep, fold, rank, T)
                alpha_per_rank=res['alpha_per_rank'],
                lambda_per_rank=res['lambda_per_rank'],
                inner_scores=res['inner_scores'],         # (rep, fold, rank, combo, lambda, 1 or T)
            )

            parameter_table(res, ranks_cv, tgt).to_csv(
                os.path.join(out_dir, f'{stem}_parameters.csv'), index=False)

            # Permutation test (optional)
            perm_tab = None
            if n_permutations and n_permutations > 0:
                perm = permutation_test(
                    Ks, Y, C, G, ranks_cv, lambdas_arr,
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
                    os.path.join(out_dir, f'{stem}_permutation.csv'), index=False)
                to_save = {
                    'permutations': perm['permutations'],
                    'n_repeats': np.asarray(perm['n_repeats']),
                    'targets': np.asarray(tgt, dtype=str),
                    'subjects': np.asarray(df['Subject'], dtype=str),
                    'permutation_random_state': np.asarray(permutation_random_state),
                }
                for metric in ('r2', 'correlation'):
                    for key, value in perm[metric].items():
                        to_save[f'{metric}_{key}'] = np.asarray(value)
                np.savez_compressed(
                    os.path.join(out_dir, f'{stem}_permutation.npz'), **to_save)
                if verbose:
                    print(f"[KRR, {conf['name']}, {phenotype}] permutation test "
                          f"({n_permutations}): mean R2 = "
                          f"{perm['r2']['observed_mean']:.4f}, "
                          f"mean r = {perm['correlation']['observed_mean']:.4f}, "
                          f"p(R2 mean) = {perm['r2']['p_mean']:.4f}, "
                          f"p(r mean) = {perm['correlation']['p_mean']:.4f}")

            # Figures (fig_dir = <study>/<parcellation>/figures)
            ttl = f"{conf['name']} / {phenotype} ({mode}, {kernel_name})"
            fp = lambda name: os.path.join(fig_dir, f'{stem}_{name}.png')
            plot_parameter_selection(
                res, ranks_cv, gam_vals, lambdas_arr, tgt, fig_dir, stem,
                title=ttl, full_rank=full_rank, connectome=connectome,
                common=multioutput, alphas=alpha_vals)
            if not connectome:
                plot_performance_vs_rank(table, ranks_cv, fp('results_vs_rank'),
                                         title=ttl, full_rank=full_rank)
            plot_results_per_target(table, fp('results_per_target'), title=ttl,
                                    perm_table=perm_tab)
            plot_predictions(res, tgt, fp('results_predictions'), title=ttl)
            if tables_by_band is not None:
                plot_band_comparison(tables_by_band, ranks_cv,
                                     fp('band_comparison'), title=ttl,
                                     full_rank=full_rank)
                plot_band_contribution(contrib, ranks_cv, fp('band_contribution'),
                                       title=ttl, full_rank=full_rank)
            if perm_tab is not None:
                plot_permutation(perm, fp('results_permutation'), title=ttl)

            if verbose:
                nest = table[(table['kind'] == 'nested') & (table['target'] == 'mean')]
                print(f"[KRR, {conf['name']}, {phenotype}] nested, all {len(tgt)} targets: "
                      f"mean R2 = {nest['r2'].mean():.4f} "
                      f"(sd {nest['r2'].std():.4f} over repetitions) | "
                      f"mean r = {nest['corr'].mean():.4f} "
                      f"(sd {nest['corr'].std():.4f}) | median slope = "
                      f"{nest['slope'].mean():.2f}")
                n_pos, n_tot, r2_p, r_p, sl_p = positive_scores(table, 'nested')
                print(f"    nested, positive targets (R2 > 0): {n_pos}/{n_tot} | "
                      f"mean R2 = {r2_p:.4f} | mean r = {r_p:.4f} | "
                      f"median slope = {sl_p:.2f}")
                if not connectome:
                    fx = (table[(table['kind'] == 'fixed') & (table['target'] == 'mean')]
                          .groupby('rank')[['r2', 'corr']].mean())
                    print("    fixed k (all targets | positive targets):")
                    for k, row in fx.iterrows():
                        n_p, n_t, r2_k, r_k, _ = positive_scores(table, 'fixed', k)
                        print(f"      k={int(k)}{'(full)' if k == full_rank else ''}: "
                              f"R2 {row['r2']:.4f} r {row['corr']:.3f} | "
                              f"{n_p}/{n_t}: R2 {r2_k:.4f} r {r_k:.3f}")
                if tables_by_band is not None:
                    _print_band_summary(tables_by_band, contrib)
                print("    selected hyper-parameters (outer folds x repetitions):")
                print(hyperparameter_summary(res, ranks_cv, tgt, gam_vals,
                                             lambdas_arr, multioutput,
                                             full_rank, alphas=alpha_vals))
                print(f"    duration: {time.time() - t:.1f} s")


if __name__ == '__main__':
    confs = config.load_confs(['glasser', 'glasser-individual'])
    # confs = config.load_confs(['glasser', 'glasser-individual', 'schaefer400-individual'])
    # Connectome built from the features (correlation across edges). One nested
    # CV on both bands; the selected hyper-parameters are then also used to
    # predict with the low band only / high band only and to split the
    # prediction into its low / high contributions (band_analysis=True).
    run(confs, study='krr_band_analysis', phenotypes=['multimodal'],
        modes=['connectome_from_features'], kernel='cosine',
        edge_kernel='correlation', band_analysis=True,
        ranks=(5, 50, 100, 200, None),
        standardize=False, standardize_group=None,    # e.g. 'train'
        subjects_group='test',
        lambdas=np.logspace(-2, 0, 10), multioutput=True, n_repeats=20,
        n_splits=20, inner_splits=10,
        nb_processes=20, verbose=True)
    # Features, bands, RBF on top of the tanh-transformed features:
    # run(confs, study='krr_rbf', phenotypes=['multimodal'],
    #     modes=['connectome_from_features'], kernel='rbf',
    #     gammas=[0.01, 0.1, 1, 10], alphas=[0.5, 1, 2], standardize=True,
    #     subjects_group='test', ranks=(5, 10, 20, 50, 100, None),
    #     lambdas=np.logspace(-3, 2, 10), multioutput=False, n_repeats=20,
    #     n_splits=20, inner_splits=10, nb_processes=20, verbose=True)