"""
Repeated nested kernel ridge regression (KRR) from regional couplings to
behavioral scores, with optional PCA before the KRR and a permutation test.

Input: the coupling files written by coupling.py,
    conf['save_dir']/coupling/coupling_<conf['name']>.csv
(long format: ID, sc_metric, label, [region], <coupling columns>, e.g.
'architecture-sc', 'architecture-fc', 'sc-fc').

Features: for each subject, the regional coupling values (one value per
region / label) of the requested coupling(s). If several couplings are given,
their regional vectors are CONCATENATED for each subject. A coupling is either
a column name or a (column name, sc_metric) tuple; `sc_metric` is the default
SC metric ('nb_streamlines', 'streamline_density', 'profile_similarity') used
to select the rows of the file (None = no filtering, values averaged).

Missing data (target-free, done once before the CV):
    features (coupling x region) and subjects with a fraction of missing values
    > max_missing are dropped. The remaining NaNs are imputed with the TRAINING
    mean inside every fold.

Inside every training set (outer or inner), with training statistics only:
    1. imputation + standardization of every feature
    2. optional PCA, fitted on the training set. The size of the PCA is a
       hyper-parameter ("components" grid), each item being
           float in (0, 1] : fraction of the TRAINING variance to keep (the
                             smallest number of components whose cumulative
                             explained variance reaches it, so the number of
                             components can differ between folds)
           int >= 1        : fixed number of components
           None            : no PCA (all the standardized features)
    3. kernel (linear, or RBF with gamma relative to the mean squared training
       distance), centered, scaled to unit mean diagonal
    4. kernel ridge regression (ridge penalty lambda)
Covariates (Age, Sex, Volume by default) are regressed out of the targets with
a model fitted on the training subjects only (inner folds: inner-train only).

Nested CV: outer CV repeated n_repeats times (families kept in the same fold),
inner CV selects (components, gamma, lambda) by mean R2 over inner folds.
multioutput=True : ONE common selection for all targets (mean inner R2)
multioutput=False: one selection per target
For every PCA setting the best (gamma, lambda) is kept (performance-vs-
components curve); the nested result uses the setting with the best inner score.

Permutation test (n_permutations > 0): the whole nested procedure is rerun on
permuted targets (family-aware, Freedman-Lane with covariates), on the same
outer / inner splits as the observed run.

Outputs in conf['save_dir']/prediction/<study>/<conf['name']>/:
    <stem>_results.csv      R2 / r / calibration slope per repetition,
                            components setting and target
    <stem>_predictions.npz  out-of-fold predictions and selected hyper-params
    <stem>_parameters.csv   selected hyper-parameters summarized per target
    <stem>_permutation.csv/.npz   permutation test of the nested performance
    figures/<stem>_param_{components,gamma,lambda}.png   selection frequencies
    figures/<stem>_param_inner_cv.png      inner-CV score landscape
    figures/<stem>_results_vs_components.png  R2, correlation, slope vs PCA
    figures/<stem>_results_per_target.png  nested R2 / correlation / slope
    figures/<stem>_results_predictions.png predicted vs observed per target
    figures/<stem>_results_permutation.png null distributions (if permuted)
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


NB_PROC = max(1, int(os.cpu_count() / 4))
KERNELS = ('linear', 'rbf')


# ============================================================
# CV SPLITTER (family-aware)
# ============================================================

class RepeatedGroupKFold:
    """
    RepeatedKFold that optionally respects groups (e.g. families).

    groups=None : exactly sklearn's RepeatedKFold.
    groups given, per repetition: families are shuffled, sorted by size
    (largest first) and assigned whole to the currently smallest fold; then
    unrelated subjects (label == default_group) are added one by one to the
    currently smallest fold.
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

        if self.default_group is None:
            unrelated_mask = np.zeros(n, dtype=bool)
        else:
            unrelated_mask = groups == str(self.default_group)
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


# ============================================================
# DATA: coupling features and behavior
# ============================================================

def _parse_couplings(couplings, sc_metric):
    """-> list of (column, sc_metric) from a str / tuple / list of both."""
    if isinstance(couplings, (str, tuple)):
        couplings = [couplings]
    specs = []
    for c in couplings:
        if isinstance(c, str):
            specs.append((c, sc_metric))
        else:
            specs.append((c[0], c[1] if len(c) > 1 else sc_metric))
    return specs


def load_coupling_features(conf, couplings, sc_metric, subjects,
                           max_missing=0.2):
    """
    Regional couplings of every subject, concatenated over the requested
    couplings. Returns a DataFrame (subjects x features), index = subject ID.
    Features / subjects with a fraction of NaN > max_missing are dropped.
    """
    path = os.path.join(conf['save_dir'], 'coupling',
                        'coupling_' + conf['name'] + '.csv')
    if not os.path.exists(path):
        raise FileNotFoundError(f"Coupling file not found: {path}")
    df = pd.read_csv(path)
    df['ID'] = df['ID'].astype(str)

    blocks = []
    for col, metric in _parse_couplings(couplings, sc_metric):
        if col not in df.columns:
            raise ValueError(f"Coupling '{col}' not in {path}. Available: "
                             f"{[c for c in df.columns if '-' in c]}")
        d = df
        if metric is not None and 'sc_metric' in df.columns:
            d = df[df['sc_metric'] == metric]
            if d.empty:
                raise ValueError(f"No rows with sc_metric='{metric}' in {path}")
        wide = d.groupby(['ID', 'label'])[col].mean().unstack('label')
        name = col if metric is None else f'{col}@{metric}'
        wide.columns = [f'{name}|{l}' for l in wide.columns]
        blocks.append(wide)

    X = pd.concat(blocks, axis=1).reindex(subjects)
    X = X.loc[:, X.isna().mean(axis=0) <= max_missing]
    X = X.loc[X.isna().mean(axis=1) <= max_missing]
    return X.astype(float)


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
# PCA SETTINGS, PREPROCESSING, KERNEL, KRR
# ============================================================

def parse_components(pca_components):
    """
    -> (specs, labels). Each spec is None (no PCA), a float in (0, 1]
    (fraction of training variance) or an int >= 1 (number of components).
    """
    if pca_components is None:
        items = [None]
    elif isinstance(pca_components, (list, tuple, np.ndarray)):
        items = list(pca_components)
    else:
        items = [pca_components]
    specs, labels = [], []
    for v in items:
        if v is None:
            specs.append(None)
            labels.append('none')
        elif isinstance(v, (bool, np.bool_)):
            raise ValueError("pca_components: booleans are not valid.")
        elif isinstance(v, (int, np.integer)):
            if v < 1:
                raise ValueError(f"pca_components: integer {v} must be >= 1.")
            specs.append(int(v))
            labels.append(f'{int(v)} PCs')
        elif isinstance(v, (float, np.floating)):
            if not 0 < v <= 1:
                raise ValueError(f"pca_components: float {v} must be in (0, 1]"
                                 f" (fraction of variance); use an int for a "
                                 f"number of components.")
            specs.append(float(v))
            labels.append(f'{100 * float(v):g}% var')
        else:
            raise ValueError(f"pca_components: invalid item {v!r}.")
    return specs, labels


def _n_components(pre, spec):
    """Number of components for `spec` given the preprocessed fold `pre`."""
    Za, _, Sa, _, cumvar = pre
    if spec is None:
        return Za.shape[1]
    if isinstance(spec, int):
        return min(spec, Sa.shape[1])
    return int(min(np.searchsorted(cumvar, spec - 1e-12) + 1, Sa.shape[1]))


def _preprocess(Xa, Xb, need_pca):
    """
    Impute (train mean) + standardize with TRAINING statistics; optional PCA
    fitted on the training set. Returns (Za, Zb, Sa, Sb, cumvar): standardized
    features, PCA scores (components in decreasing variance order, so the
    first k columns are the k-component PCA) and the cumulative fraction of
    explained training variance (None without PCA).
    """
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        mu, sd = np.nanmean(Xa, axis=0), np.nanstd(Xa, axis=0)
    mu = np.where(np.isfinite(mu), mu, 0.0)
    sd = np.where(np.isfinite(sd) & (sd > 0), sd, 1.0)
    Za = np.nan_to_num((Xa - mu) / sd, nan=0.0)
    Zb = np.nan_to_num((Xb - mu) / sd, nan=0.0)
    if not need_pca:
        return Za, Zb, None, None, None
    U, s, Vt = np.linalg.svd(Za, full_matrices=False)
    var = s ** 2
    cumvar = np.cumsum(var) / var.sum() if var.sum() > 0 else np.ones(len(s))
    return Za, Zb, U * s, Zb @ Vt.T, cumvar


def _center_kernel(K_train, K_test):
    """Center with TRAINING statistics only."""
    col_mean = K_train.mean(axis=0)
    all_mean = K_train.mean()
    K_train_c = (K_train - K_train.mean(axis=1)[:, None]
                 - col_mean[None, :] + all_mean)
    K_test_c = (K_test - K_test.mean(axis=1)[:, None]
                - col_mean[None, :] + all_mean)
    return K_train_c, K_test_c


def _kernel(pre, spec, kernel, gamma):
    """
    Train x train and test x train kernels for the PCA setting `spec` (None =
    all the standardized features, no PCA). RBF: exp(-gamma * d2 / mean train
    d2). Centered and scaled to unit mean diagonal with training statistics.
    """
    Za, Zb, Sa, Sb, _ = pre
    if spec is None:
        Fa, Fb = Za, Zb
    else:
        k = _n_components(pre, spec)
        Fa, Fb = Sa[:, :k], Sb[:, :k]
    if kernel == 'linear':
        Ka, Kb = Fa @ Fa.T, Fb @ Fa.T
    else:
        na, nb = (Fa ** 2).sum(1), (Fb ** 2).sum(1)
        Da = np.maximum(na[:, None] + na[None, :] - 2 * Fa @ Fa.T, 0)
        Db = np.maximum(nb[:, None] + na[None, :] - 2 * Fb @ Fa.T, 0)
        s = Da.mean()
        s = s if s > 0 else 1.0
        Ka, Kb = np.exp(-gamma * Da / s), np.exp(-gamma * Db / s)
    Ka, Kb = _center_kernel(Ka, Kb)
    d = np.trace(Ka) / len(Ka)
    if d > 0:
        Ka, Kb = Ka / d, Kb / d
    return Ka, Kb


def _krr_predict(K_a, K_b, Y_a, lambdas):
    """Kernel ridge for every lambda: (len(lambdas), n_b, T). Y is centered."""
    m = Y_a.mean(axis=0)
    s, U = np.linalg.eigh(K_a)
    s = np.clip(s, 0, None)
    KU = K_b @ U
    UtY = U.T @ (Y_a - m)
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


def _residualize(Y, C, tr, te):
    """Regress covariates out of the targets, fitted on the training set only."""
    Y_tr, cov_te = Y[tr], 0.0
    if C is not None:
        lin = LinearRegression().fit(C[tr], Y_tr)
        Y_tr = Y_tr - lin.predict(C[tr])
        cov_te = lin.predict(C[te])
    return Y_tr, cov_te


# ============================================================
# NESTED CV BUILDING BLOCKS (shared by cross_validate and permutations)
# ============================================================

def _outer_splits(n, G, n_splits, n_repeats, random_state):
    return list(RepeatedGroupKFold(
        n_splits=n_splits, n_repeats=n_repeats, random_state=random_state,
    ).split(np.arange(n), groups=G))


def _inner_splits_list(tr, G, inner_splits, random_state, split_id):
    return list(RepeatedGroupKFold(
        n_splits=inner_splits, n_repeats=1,
        random_state=random_state + split_id,
    ).split(tr, groups=None if G is None else G[tr]))


def _inner_scores(X, Y, C, tr, inner, comps, kernel, gammas, lambdas,
                  need_pca):
    """Inner-CV R2, shape (n_comps, n_gammas, n_lambdas, columns of Y)."""
    scores = np.zeros((len(comps), len(gammas), len(lambdas), Y.shape[1]))
    for itr, iva in inner:
        a, b = tr[itr], tr[iva]
        Y_a, cov_b = _residualize(Y, C, a, b)
        Y_v = Y[b] - cov_b
        sst = ((Y_v - Y_v.mean(0)) ** 2).sum(0)
        pre = _preprocess(X[a], X[b], need_pca)
        for ik, spec in enumerate(comps):
            for ig, g in enumerate(gammas):
                K_a, K_b = _kernel(pre, spec, kernel, g)
                P = _krr_predict(K_a, K_b, Y_a, lambdas)
                sse = ((Y_v[None] - P) ** 2).sum(1)              # (n_l, cols)
                scores[ik, ig] += np.where(
                    sst > 0, 1 - sse / np.where(sst > 0, sst, 1), 0.0)
    return scores / len(inner)


def _select(scores, group_of_col, n_groups):
    """
    Selection from scores (n_k, n_g, n_l, n_cols). The columns of a group
    share ONE (components, gamma, lambda): the mean of the inner R2 over the
    group's columns is maximized. For every components setting the best
    gamma / lambda is kept (performance-vs-components curve); k_sel is the
    setting with the best score.
    Returns k_sel (n_groups,) and the selected gamma / lambda indices per
    components setting and column, each (n_k, n_cols).
    """
    n_k, n_g, n_l, n_cols = scores.shape
    if n_groups == n_cols and np.array_equal(group_of_col, np.arange(n_cols)):
        group_val = scores
    else:
        W = np.zeros((n_cols, n_groups))
        W[np.arange(n_cols), group_of_col] = 1.0
        W /= W.sum(0, keepdims=True)
        group_val = np.einsum('kglc,cG->kglG', scores, W)

    flat = group_val.reshape(n_k, n_g * n_l, n_groups)
    best = flat.argmax(axis=1)                                   # (n_k, n_groups)
    rank_val = np.take_along_axis(flat, best[:, None, :], axis=1)[:, 0, :]
    k_sel = rank_val.argmax(axis=0)                              # (n_groups,)

    g_grp, l_grp = np.divmod(best, n_l)
    return k_sel, g_grp[:, group_of_col], l_grp[:, group_of_col]


def _refit(pre, comps, ik, kernel, gammas, Y_tr, cols, g, l, lambdas):
    """
    Refit on the outer training set for components setting ik, columns `cols`
    of Y_tr, with per-column gamma / lambda indices g, l. -> (n_te, len(cols))
    """
    n_te = pre[1].shape[0]
    out = np.empty((n_te, len(cols)))
    for ig in np.unique(g):
        K_a, K_b = _kernel(pre, comps[ik], kernel, gammas[ig])
        sub = np.flatnonzero(g == ig)
        P = _krr_predict(K_a, K_b, Y_tr[:, cols[sub]], lambdas)
        out[:, sub] = P[l[sub], :, np.arange(len(sub))].T
    return out


def _fold(X, Y, C, G, tr, te, split_id, comps, kernel, gammas, lambdas,
          inner_splits, random_state, multioutput):
    need_pca = any(k is not None for k in comps)
    n_k, T = len(comps), Y.shape[1]
    Y_tr, cov_te = _residualize(Y, C, tr, te)
    inner = _inner_splits_list(tr, G, inner_splits, random_state, split_id)

    scores = _inner_scores(X, Y, C, tr, inner, comps, kernel, gammas, lambdas,
                           need_pca)
    if multioutput:
        group_of_col, n_groups = np.zeros(T, dtype=int), 1
    else:
        group_of_col, n_groups = np.arange(T), T
    k_arr, g_c, l_c = _select(scores, group_of_col, n_groups)
    k_cols = k_arr[group_of_col]                                 # (T,)

    pre = _preprocess(X[tr], X[te], need_pca)
    cols = np.arange(T)
    preds = np.stack([_refit(pre, comps, ik, kernel, gammas, Y_tr, cols,
                             g_c[ik], l_c[ik], lambdas)
                      for ik in range(n_k)])                     # (n_k, n_te, T)
    ncomp = np.array([_n_components(pre, s) for s in comps])[k_cols]

    true = Y[te] - cov_te
    mean_T = scores.mean(axis=3, keepdims=True) if multioutput else scores
    return split_id, te, preds, true, k_cols, g_c, l_c, mean_T, ncomp


def cross_validate(X, Y, C, G, comps, kernel, gammas, lambdas, n_splits=10,
                   n_repeats=10, inner_splits=5, random_state=10,
                   n_jobs=NB_PROC, multioutput=True):
    """Repeated nested CV. X may contain NaN (imputed inside the folds)."""
    n, T = Y.shape
    n_k, n_g = len(comps), len(gammas)
    n_out = 1 if multioutput else T
    gam_arr = np.asarray([np.nan if g is None else g for g in gammas], float)
    splits = _outer_splits(n, G, n_splits, n_repeats, random_state)

    out = Parallel(n_jobs=n_jobs, backend='loky')(
        delayed(_fold)(X, Y, C, G, tr, te, i, comps, kernel, gammas, lambdas,
                       inner_splits, random_state, multioutput)
        for i, (tr, te) in enumerate(splits))

    R, S = n_repeats, n_splits
    t_idx = np.arange(T)
    res = dict(pred_fixed=np.zeros((R, n_k, n, T)),
               pred_nested=np.zeros((R, n, T)),
               y_true=np.zeros((R, n, T)),
               selected_components=np.zeros((R, S, T), dtype=int),
               selected_ncomp=np.zeros((R, S, T)),
               selected_gamma=np.zeros((R, S, T)),
               selected_lambda=np.zeros((R, S, T)),
               inner_scores=np.zeros((R, S, n_k, n_g, len(lambdas), n_out)))
    for split_id, te, preds, true, k_cols, g_c, l_c, mean_T, ncomp in out:
        rep, f = divmod(split_id, S)
        res['pred_fixed'][rep][:, te] = preds
        res['pred_nested'][rep, te] = preds[k_cols, :, t_idx].T
        res['y_true'][rep, te] = true
        res['selected_components'][rep, f] = k_cols
        res['selected_ncomp'][rep, f] = ncomp
        res['selected_gamma'][rep, f] = gam_arr[g_c[k_cols, t_idx]]
        res['selected_lambda'][rep, f] = lambdas[l_c[k_cols, t_idx]]
        res['inner_scores'][rep, f] = mean_T
    return res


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


def _perm_chunk(X, fitted, resid, C, G, outer_splits, n_repeats, n_splits,
                inner_splits, random_state, comps, kernel, gammas, lambdas,
                perm_idx, multioutput=True):
    need_pca = any(k is not None for k in comps)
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
            inner = _inner_splits_list(tr, G, inner_splits, random_state,
                                       split_id)

            scores = _inner_scores(X, Y, C, tr, inner, comps, kernel, gammas,
                                   lambdas, need_pca)
            k_sel, g_rank, l_rank = _select(scores, group_of_col, n_groups)
            k_cols = k_sel[group_of_col]

            pre = _preprocess(X[tr], X[te], need_pca)
            pred_te = np.empty((len(te), n_cols))
            for ik in np.unique(k_cols):
                cols = np.flatnonzero(k_cols == ik)
                pred_te[:, cols] = _refit(pre, comps, ik, kernel, gammas,
                                          Y_tr, cols, g_rank[ik, cols],
                                          l_rank[ik, cols], lambdas)
            pred[te] = pred_te
            true[te] = Y[te] - cov_te

        r2_col, corr_col, _ = _scores(true, pred)
        r2_out[rep] = r2_col.reshape(c, T)
        corr_out[rep] = corr_col.reshape(c, T)

    return r2_out.mean(0), corr_out.mean(0)


def permutation_test(X, Y, C, G, comps, kernel, gammas, lambdas,
                     n_permutations=1000, permutation_random_state=0,
                     n_repeats=1, multioutput=True, n_splits=10,
                     inner_splits=5, random_state=10, n_jobs=NB_PROC,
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
            X, fitted, resid, C, G, splits, R, n_splits, inner_splits,
            random_state, comps, kernel, gammas, lambdas, all_perms[idx],
            multioutput)
        for idx in chunks)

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
# TABLES AND SUMMARIES
# ============================================================

def results_table(res, comp_labels, targets):
    """
    R2 / r / slope per repetition and target, for every fixed PCA setting
    ('fixed') and for the setting selected by the inner CV ('nested'). The
    'mean' row is the mean over targets (median for the slope).
    """
    rows = []

    def add(kind, comp, rep, r2, corr, slope):
        for t, name in enumerate(targets):
            rows.append(dict(kind=kind, components=comp, repetition=rep + 1,
                             target=name, r2=r2[t], corr=corr[t],
                             slope=slope[t]))
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            rows.append(dict(kind=kind, components=comp, repetition=rep + 1,
                             target='mean', r2=np.nanmean(r2),
                             corr=np.nanmean(corr), slope=np.nanmedian(slope)))

    for rep in range(res['y_true'].shape[0]):
        true = res['y_true'][rep]
        for ik, lab in enumerate(comp_labels):
            add('fixed', lab, rep, *_scores(true, res['pred_fixed'][rep, ik]))
        add('nested', '', rep, *_scores(true, res['pred_nested'][rep]))
    return pd.DataFrame(rows)


def positive_scores(table, kind='nested', components=None):
    """
    Summary over targets whose mean R2 (over repetitions) is > 0.
    -> (n_positive, n_targets, mean R2, mean r, median slope) over those
    targets (NaN if none). Descriptive only: selection and averaging use the
    same scores, so the numbers are optimistic.
    """
    d = table[(table['kind'] == kind) & (table['target'] != 'mean')]
    if components is not None:
        d = d[d['components'] == components]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        per = d.groupby('target')[['r2', 'corr', 'slope']].mean()
        pos = per[per['r2'] > 0]
        if len(pos) == 0:
            return 0, len(per), np.nan, np.nan, np.nan
        return (len(pos), len(per), pos['r2'].mean(), pos['corr'].mean(),
                pos['slope'].median())


def parameter_table(res, comp_labels, targets):
    """Per target: summary of the hyper-parameters selected over folds x reps."""
    rows = []
    for t, name in enumerate(targets):
        idx = res['selected_components'][..., t].ravel()
        vals, counts = np.unique(idx, return_counts=True)
        lam = res['selected_lambda'][..., t].ravel()
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            gam = np.nanmean(res['selected_gamma'][..., t])
        rows.append(dict(target=name,
                         components_mode=comp_labels[vals[counts.argmax()]],
                         n_components_mean=res['selected_ncomp'][..., t].mean(),
                         log10_lambda_mean=np.log10(lam).mean(),
                         log10_lambda_sd=np.log10(lam).std(),
                         gamma_mean=gam))
    return pd.DataFrame(rows)


def hyperparameter_summary(res, comp_labels, targets, gammas, lambdas,
                           multioutput):
    """Text summary of the selected hyper-parameters (for verbose mode)."""
    def freq(values, grid, fmt):
        v = np.asarray(values, dtype=float).ravel()
        return ', '.join(f'{fmt(g)}: {100 * np.isclose(v, g).mean():.0f}%'
                         for g in grid if np.isclose(v, g).any())

    g_grid = _grid_with_nan(gammas)
    use_pca = len(comp_labels) > 1 or comp_labels[0] != 'none'
    use_gamma = len(g_grid) > 1 or (len(g_grid) == 1 and np.isfinite(g_grid[0]))

    def one(t):
        parts = []
        if use_pca:
            parts.append('components ' + freq(
                res['selected_components'][..., t], range(len(comp_labels)),
                lambda i: comp_labels[int(i)])
                + f" (mean {res['selected_ncomp'][..., t].mean():.1f} PCs)")
        if use_gamma:
            parts.append('gamma ' + freq(res['selected_gamma'][..., t],
                                         g_grid, lambda g: f'{g:.3g}'))
        parts.append('lambda ' + freq(res['selected_lambda'][..., t],
                                      lambdas, lambda g: f'{g:.2g}'))
        return ' | '.join(parts)

    if multioutput:
        return '    ' + one(0)
    return '\n'.join(f'    {name}: {one(t)}' for t, name in enumerate(targets))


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


def _grid_with_nan(vals):
    """Sorted unique finite values, plus NaN at the end if present."""
    v = np.asarray(vals, dtype=float)
    u = np.unique(v[np.isfinite(v)])
    return np.append(u, np.nan) if np.any(~np.isfinite(v)) else u


def _selection_freq(values, grid):
    """values (rep, fold, C) -> (C, len(grid)) selection frequency."""
    v = np.asarray(values, dtype=float)
    v = v.reshape(-1, v.shape[-1])
    return np.array([[np.isclose(v[:, c], g, equal_nan=True).mean()
                      for g in grid] for c in range(v.shape[1])])


def _plot_selection(values, grid, names, path, xlabel, title, labels=None,
                    color='C0'):
    """Bar of selection frequency (+ target x value heatmap when per target)."""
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
                    ax1.text(j, i, f'{freq[i, j]:.2f}', ha='center',
                             va='center', color='w' if freq[i, j] < 0.6
                             else 'k', fontsize=6)
    fig.colorbar(im, ax=[ax0, ax1], label='selection frequency', pad=0.02)
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)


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


def plot_parameter_selection(res, comp_labels, gammas, lambdas, targets,
                             fig_dir, prefix, title='', common=True):
    """
    One figure per selected parameter (components, gamma, lambda) plus the
    inner-CV score landscape. common=True (multioutput): one selection shared
    by all targets, so only the bar chart is drawn; otherwise a target x value
    heatmap too. Returns the list of written files.
    """
    plt = _plt()
    names = None if common else list(targets)
    out = []
    gammas = np.asarray(gammas, dtype=float)
    lambdas = np.asarray(lambdas)
    n_k = len(comp_labels)

    def path(s):
        p = os.path.join(fig_dir, f'{prefix}_param_{s}.png')
        out.append(p)
        return p

    if n_k > 1:
        _plot_selection(res['selected_components'], np.arange(n_k), names,
                        path('components'), 'PCA setting',
                        f'{title}: selected PCA setting', labels=comp_labels)
    g_grid = _grid_with_nan(gammas)
    if len(g_grid) > 1:
        _plot_selection(res['selected_gamma'], g_grid, names, path('gamma'),
                        'gamma', f'{title}: selected gamma', color='C2')
    _plot_selection(res['selected_lambda'], lambdas, names, path('lambda'),
                    'log10 lambda', f'{title}: selected ridge lambda',
                    labels=[f'{np.log10(l):.1f}' for l in lambdas], color='C3')

    # inner-CV landscape: (components, gamma, lambda), mean over folds/reps/targets
    M = res['inner_scores'].mean(axis=(0, 1, 5))
    n_k, n_g, n_l = M.shape
    ik, ig, _ = np.unravel_index(np.nanargmax(M), M.shape)
    lam_lab = [f'{np.log10(l):.1f}' for l in lambdas]
    gam_lab = [f'γ={g:.3g}' if np.isfinite(g) else 'none' for g in gammas]

    panels = []
    if n_k > 1:
        panels.append(('kl', np.nanmax(M, axis=1), lam_lab, comp_labels,
                       'log10 lambda', 'PCA setting', 'best over gamma'))
    if n_g > 1:
        panels.append(('kg', np.nanmax(M, axis=2), gam_lab, comp_labels,
                       'gamma', 'PCA setting', 'best over lambda'))
    if n_k == 1 or not panels:
        panels.append(('line', M[ik, ig], lam_lab, None, 'log10 lambda',
                       'inner-CV R²', 'best gamma'))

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


def plot_performance_vs_components(table, comp_labels, path, title=''):
    """R², correlation and calibration slope vs PCA setting (fixed setting);
    nested result as a dashed line."""
    plt = _plt()
    fixed = table[table['kind'] == 'fixed']
    nested = table[(table['kind'] == 'nested') & (table['target'] == 'mean')]
    x = np.arange(len(comp_labels))
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.5))
    for ax, (metric, label) in zip(axes, _METRICS):
        slope = metric == 'slope'
        per_t = (fixed[fixed['target'] != 'mean']
                 .groupby(['target', 'components'])[metric].mean()
                 .unstack(0).reindex(comp_labels))
        ax.plot(x, per_t.values, color='0.75', lw=0.8, zorder=1)
        m = (fixed[fixed['target'] == 'mean']
             .groupby(['repetition', 'components'])[metric].mean()
             .unstack('components')[comp_labels])
        mu, sd = m.mean(axis=0).to_numpy(), m.std(axis=0).to_numpy()
        ax.plot(x, mu, 'o-', color='C0', lw=2, zorder=3,
                label=f"{'median' if slope else 'mean'} over targets "
                      f"(fixed setting)")
        ax.fill_between(x, mu - sd, mu + sd, color='C0', alpha=0.2, zorder=2,
                        label='±1 sd over repetitions')
        nv = nested[metric]
        ax.axhline(nv.mean(), color='C3', ls='--', zorder=3,
                   label=f'nested (selected by inner CV): {nv.mean():.3f}')
        ax.axhspan(nv.mean() - nv.std(), nv.mean() + nv.std(), color='C3',
                   alpha=0.1)
        if slope:
            ax.axhline(1, color='k', ls=':', lw=1)
            ax.set_ylim(-0.5, 5)
        ax.set_xticks(x)
        ax.set_xticklabels(comp_labels, rotation=30)
        ax.set_xlabel('PCA setting')
        ax.set_ylabel(f'outer-CV {label}')
        ax.set_title(f'{title}\n{label} vs PCA (grey = single targets)',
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

def run(confs, study, couplings, sc_metric=None, max_missing=0.2,
        kernel='linear', gammas=(0.25, 0.5, 1, 2), pca_components=None,
        subjects_group='test', multioutput=True,
        covariates=('Age', 'Sex', 'Volume'), group='Family_ID', targets=None,
        lambdas=np.logspace(-2, 3, 11), n_splits=10, n_repeats=50,
        inner_splits=5, random_state=10, n_jobs=None, n_permutations=0,
        permutation_random_state=0, permutation_n_repeats=1, verbose=False):
    """
    One regression per conf: regional couplings -> behavioral scores.

    couplings      : coupling column(s) of the coupling file ('architecture-sc',
                     'sc-fc', ...); str, or list. Items may be (column,
                     sc_metric) tuples. Several couplings are concatenated
                     (regional vectors side by side) for each subject.
    sc_metric      : default SC metric used to select the rows of the coupling
                     file ('nb_streamlines', 'streamline_density',
                     'profile_similarity'); None = no filtering.
    max_missing    : features / subjects with a larger fraction of missing
                     values are dropped; remaining NaNs imputed (train mean).
    kernel         : 'linear' or 'rbf' (gamma relative to the mean squared
                     training distance; `gammas` is a grid selected by the
                     inner CV; ignored for 'linear').
    pca_components : None = no PCA. Otherwise a value or a list (grid selected
                     by the inner CV); each item is
                         float in (0, 1] : fraction of the training variance
                                           kept (e.g. .9 = 90%; 1.0 = all)
                         int >= 1        : fixed number of components
                         None            : no PCA (all features)
                     e.g. [.5, .8, .9, .95, .99, None].
    subjects_group : group name given to helpers.read_subjects.
    multioutput    : True = one common selection for all the targets;
                     False = hyper-parameters selected per target.
    covariates     : columns of conf['prediction']['phenotypes'] regressed out
                     of the targets (training set only); None / () = none.
    group          : column of family IDs (relatives stay in the same fold;
                     missing = unrelated). None = plain KFold.
    targets        : None = all columns of the behavior file except Subject,
                     covariates and group.
    n_permutations : 0 = none; otherwise the nested procedure is rerun on each
                     permuted y (family-aware, Freedman-Lane), same splits;
                     statistic averaged over the first `permutation_n_repeats`
                     CV repetitions (None = all).
    """
    if kernel not in KERNELS:
        raise ValueError(f"kernel must be in {KERNELS}")
    covariates = list(covariates) if covariates else []
    n_jobs = n_jobs or NB_PROC
    lambdas = np.asarray(lambdas, float)
    gam_grid = ([None] if kernel == 'linear'
                else [float(g) for g in np.atleast_1d(gammas)])
    gam_vals = np.asarray([np.nan if g is None else g for g in gam_grid], float)
    comps, comp_labels = parse_components(pca_components)
    use_pca = any(k is not None for k in comps)
    specs = _parse_couplings(couplings, sc_metric)

    for conf in confs:
        t0 = time.time()
        subjects = np.asarray(
            helpers.read_subjects(conf, subjects_group)).astype(str)
        feats = load_coupling_features(conf, couplings, sc_metric, subjects,
                                       max_missing)
        df_all, tgt = load_targets(conf, covariates, group, targets)
        df = df_all[df_all['Subject'].isin(feats.index)].dropna(
            subset=tgt + covariates)
        df = df.set_index('Subject', drop=False)
        feats = feats.loc[df['Subject']]

        X = feats.to_numpy(dtype=float)
        Y = df[tgt].to_numpy(dtype=float)
        C = df[covariates].to_numpy(dtype=float) if covariates else None
        G = None
        if group:
            G = np.array([str(v) if not pd.isna(v) else f'__single_{j}'
                          for j, v in enumerate(df[group])])
        n, p = X.shape

        if verbose:
            n_te = n / n_splits
            print(f"[coupling KRR, {conf['name']}] {n} subjects, {p} features "
                  f"from {[s[0] for s in specs]}, {len(tgt)} targets, "
                  f"{'one common selection' if multioutput else 'one analysis per target'}")
            print(f"    {kernel} kernel, PCA {comp_labels if use_pca else '-'}, "
                  f"gammas {gam_grid if kernel == 'rbf' else '-'}, "
                  f"{len(lambdas)} lambdas, "
                  f"{100 * np.isnan(X).mean():.2f}% missing")
            print(f"    outer CV: {n_splits} folds x {n_repeats} repetitions, "
                  f"~{n - n_te:.0f} train / {n_te:.0f} test; inner CV: "
                  f"{inner_splits} folds"
                  f"{'; families kept together' if G is not None else ''}")
            print(f"    grid: {len(comps)} PCA settings x {len(gam_grid)} gammas "
                  f"x {len(lambdas)} lambdas = "
                  f"{len(comps) * len(gam_grid) * len(lambdas)} models per "
                  f"inner fit")

        res = cross_validate(
            X, Y, C, G, comps, kernel, gam_grid, lambdas,
            n_splits=n_splits, n_repeats=n_repeats, inner_splits=inner_splits,
            random_state=random_state, n_jobs=n_jobs, multioutput=multioutput)

        # ---- save
        out_dir = os.path.join(conf['save_dir'], 'prediction', study,
                               conf['name'])
        fig_dir = os.path.join(out_dir, 'figures')
        os.makedirs(fig_dir, exist_ok=True)
        stem = ('coupling_' + '+'.join(
                    c if m is None else f'{c}@{m}' for c, m in specs)
                + f'_{kernel}' + ('_pca' if use_pca else '')
                + ('_multioutput' if multioutput else '_univariate'))
        table = results_table(res, comp_labels, tgt)
        table.to_csv(os.path.join(out_dir, f'{stem}_results.csv'), index=False)
        parameter_table(res, comp_labels, tgt).to_csv(
            os.path.join(out_dir, f'{stem}_parameters.csv'), index=False)
        np.savez_compressed(
            os.path.join(out_dir, f'{stem}_predictions.npz'),
            y_pred_nested=res['pred_nested'].astype(np.float32),
            y_pred_by_components=res['pred_fixed'].astype(np.float32),
            y_true=res['y_true'].astype(np.float32),
            y_raw=Y.astype(np.float32),
            subjects=np.asarray(df['Subject'], dtype=str),
            groups=np.asarray(G if G is not None else [], dtype=str),
            targets=np.asarray(tgt, dtype=str),
            covariates=np.asarray(covariates, dtype=str),
            features=np.asarray(feats.columns, dtype=str),
            components=np.asarray(comp_labels, dtype=str),
            gammas=gam_vals,
            lambdas=lambdas,
            selected_components=res['selected_components'],   # index in `components`
            selected_ncomp=res['selected_ncomp'],             # actual number of PCs
            selected_gamma=res['selected_gamma'],
            selected_lambda=res['selected_lambda'],
            inner_scores=res['inner_scores'])   # (rep, fold, comp, gamma, lambda, 1 or T)

        # ---- permutation test (optional)
        perm, perm_tab = None, None
        if n_permutations and n_permutations > 0:
            perm = permutation_test(
                X, Y, C, G, comps, kernel, gam_grid, lambdas,
                n_permutations=n_permutations,
                permutation_random_state=permutation_random_state,
                n_repeats=min(permutation_n_repeats or n_repeats, n_repeats),
                multioutput=multioutput, n_splits=n_splits,
                inner_splits=inner_splits, random_state=random_state,
                n_jobs=n_jobs)
            perm_tab = permutation_table(perm, tgt)
            perm_tab.to_csv(os.path.join(out_dir, f'{stem}_permutation.csv'),
                            index=False)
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
            np.savez_compressed(os.path.join(out_dir, f'{stem}_permutation.npz'),
                                **to_save)
            if verbose:
                print(f"[coupling KRR, {conf['name']}] permutation test "
                      f"({n_permutations}): mean R2 = "
                      f"{perm['r2']['observed_mean']:.4f}, "
                      f"mean r = {perm['correlation']['observed_mean']:.4f}, "
                      f"p(R2 mean) = {perm['r2']['p_mean']:.4f}, "
                      f"p(r mean) = {perm['correlation']['p_mean']:.4f}")

        # ---- figures
        ttl = (f"{conf['name']} / coupling ({kernel}"
               f"{', PCA' if use_pca else ''})")
        fp = lambda name: os.path.join(fig_dir, f'{stem}_{name}.png')
        plot_parameter_selection(res, comp_labels, gam_vals, lambdas, tgt,
                                 fig_dir, stem, title=ttl, common=multioutput)
        plot_performance_vs_components(table, comp_labels,
                                       fp('results_vs_components'), title=ttl)
        plot_results_per_target(table, fp('results_per_target'), title=ttl,
                                perm_table=perm_tab)
        plot_predictions(res, tgt, fp('results_predictions'), title=ttl)
        if perm is not None:
            plot_permutation(perm, fp('results_permutation'), title=ttl)

        if verbose:
            nest = table[(table['kind'] == 'nested') & (table['target'] == 'mean')]
            print(f"[coupling KRR, {conf['name']}] nested, all {len(tgt)} targets: "
                  f"mean R2 = {nest['r2'].mean():.4f} "
                  f"(sd {nest['r2'].std():.4f} over repetitions) | "
                  f"mean r = {nest['corr'].mean():.4f} "
                  f"(sd {nest['corr'].std():.4f}) | median slope = "
                  f"{nest['slope'].mean():.2f}")
            n_pos, n_tot, r2_p, r_p, sl_p = positive_scores(table, 'nested')
            print(f"    nested, positive targets (R2 > 0, optimistic): "
                  f"{n_pos}/{n_tot} | mean R2 = {r2_p:.4f} | "
                  f"mean r = {r_p:.4f} | median slope = {sl_p:.2f}")
            if len(comps) > 1:
                fx = (table[(table['kind'] == 'fixed') & (table['target'] == 'mean')]
                      .groupby('components')[['r2', 'corr']].mean()
                      .reindex(comp_labels))
                print("    fixed PCA setting (all targets | positive targets):")
                for lab, row in fx.iterrows():
                    n_p, n_t, r2_k, r_k, _ = positive_scores(table, 'fixed', lab)
                    print(f"      {lab}: R2 {row['r2']:.4f} r {row['corr']:.3f} | "
                          f"{n_p}/{n_t}: R2 {r2_k:.4f} r {r_k:.3f}")
            print("    selected hyper-parameters (outer folds x repetitions):")
            print(hyperparameter_summary(res, comp_labels, tgt, gam_vals,
                                         lambdas, multioutput))
            print(f"    duration: {time.time() - t0:.1f} s")


if __name__ == '__main__':
    confs = config.load_confs(['constellation-fsl-atlas', 'constellation-fsl'])
    run(confs, study='coupling_krr',
        couplings=['architecture-sc', 'sc-fc', 'architecture-fc'],
        sc_metric='profile_similarity',
        kernel='linear', pca_components=[.3, .4, .5, .6, .7, .8, .9, None],
        subjects_group='test', multioutput=True,
        lambdas=np.logspace(-1, 2, 10),
        n_repeats=20, n_splits=10, inner_splits=5,
        n_permutations=0, permutation_n_repeats=1,
        n_jobs=20, verbose=True)