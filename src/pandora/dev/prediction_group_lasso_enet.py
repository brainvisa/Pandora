"""
Sparse group lasso + elastic net on Pandora features X (n subjects, R regions,
m columns). The groups are the REGIONS: all the features of one region are
selected or dropped together (group lasso), with an optional element-wise
elastic-net term inside the surviving regions.

Penalty (W = coefficients, W_g = block of region g, p_g = its size):

    lambda * [ rho * sum_g sqrt(p_g) ||W_g||_2
               + (1 - rho) * ( l1 * ||W||_1 + 0.5 * (1 - l1) * ||W||_F^2 ) ]

    rho = 1 : pure group lasso          rho = 0 : pure elastic net (= sklearn
    0<rho<1 : sparse group lasso                  ElasticNet; see check_against_sklearn)

Loss: 1/(2n) ||Y - X W||^2 (data and targets centered with TRAINING means,
which gives the intercept). With several targets the group norm runs over the
region block AND all the targets, i.e. a region is selected for all targets
(multioutput=True); multioutput=False fits every target separately.
Solver: FISTA with adaptive restart and a warm-started lambda path
(sklearn has no group lasso). Everything else (PCA, CV splitters, covariate
regression, R2) is sklearn.

Optional joint PCA (`pca`), target-free and fitted on the subjects of
`pca_group` (default 'discovery', different from the analysed subjects):
    pca_mode='stacked' (default): the (subject, region) rows of the reference
        group are stacked, so ONE basis of m -> k components is shared by all
        the regions. Every region keeps k features and the region groups
        survive. This is the "joint PCA over the concatenated regions".
    pca_mode='flat': PCA of the (n, R*m) concatenation. The components mix the
        regions, so the region structure is lost; every component becomes its
        own group (group lasso -> plain lasso / elastic net on components).
`pca` is None (no PCA) or a list / scalar. Values >= 1 are numbers of
components, values in (0, 1) are fractions of explained variance (computed on
the reference group). When several values are given the inner CV selects them
(PCA components are nested, so one fit serves the whole grid).

Nested CV (sklearn splitters; GroupKFold(shuffle=True) needs scikit-learn
>= 1.6): the inner CV selects (pca size, rho, l1, lambda) by mean R2 over the
inner folds and over the targets of the group. The lambda grid is relative to
lambda_max of the outer training set (`n_lambdas`, `lambda_ratio`), the same
absolute values are used in all the inner folds. Covariates are regressed out
of the targets on the training set only.

Outputs in conf['save_dir']/prediction/<study>/<conf['name']>/:
    <stem>_results.csv      R2 / r / slope per repetition and target
    <stem>_parameters.csv   selected hyper-parameters per target
    <stem>_regions.csv      selection frequency and mean group norm per region
    <stem>_predictions.npz
    figures/<stem>_summary.png
"""
import os
import time
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.decomposition import PCA, IncrementalPCA
from sklearn.linear_model import ElasticNet, LinearRegression
from sklearn.metrics import r2_score
from sklearn.model_selection import GroupKFold, KFold

from pandora.core import config
from pandora.core import helpers
from pandora.core import kernels as kern

NB_PROC = max(1, int(os.cpu_count() / 4))
VALID_POOLINGS = (None, 'rms', 'pos', 'neg', 'relu_pos', 'relu_neg')


# ============================================================
# DATA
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
    return (X - np.where(np.isfinite(mu), mu, 0.0)).astype(X.dtype, copy=False)


def load_features(conf, subjects, phenotype, pooling, demean, nb_processes):
    """float32 (n, R, m); parcel mean removed if asked; NaN = invalid region."""
    pooling = canon_pooling(pooling)
    if pooling not in VALID_POOLINGS:
        raise ValueError(f"pooling={pooling!r}: use one of {VALID_POOLINGS}.")
    excl = helpers.get_exclude_labels(conf)
    raw = Parallel(n_jobs=nb_processes, prefer='processes')(
        delayed(kern.load_data)(conf, s, phenotype, 'features', excl,
                                rank=None, pca=None, pooling=pooling)
        for s in subjects)
    X = np.stack(raw).astype(np.float32)
    return demean_parcels(X) if should_demean(demean, pooling) else X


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
# JOINT PCA
# ============================================================

def _pca_request(pca, m):
    """-> (ints, fractions, n_components_to_fit_upper_bound_hint)."""
    vals = [pca] if np.isscalar(pca) else list(pca)
    ints = sorted({int(v) for v in vals if v >= 1})
    fracs = sorted({float(v) for v in vals if 0 < v < 1})
    bad = [v for v in vals if v <= 0]
    if bad or not vals:
        raise ValueError(f"Invalid `pca` values {bad or vals}.")
    return ints, fracs


def fit_joint_pca(X_ref, pca, mode='stacked', max_components=256):
    """
    PCA on the reference subjects X_ref (n_ref, R, m).
    Returns (model, sizes): sizes = sorted list of numbers of components
    (the grid), all <= model.n_components_.
    """
    n_ref, R, m = X_ref.shape
    ints, fracs = _pca_request(pca, m)
    kmax = max(ints + [max_components if fracs else 1])
    kmax = min(kmax, m) if mode == 'stacked' else min(kmax, n_ref - 1, m * R)
    if mode == 'stacked':
        model = IncrementalPCA(n_components=kmax)
        n_chunks = max(1, min(n_ref, (n_ref * R) // (2 * kmax)))
        for idx in np.array_split(np.arange(n_ref), n_chunks):
            A = X_ref[idx].reshape(-1, m)
            model.partial_fit(A[np.isfinite(A).all(1)])
    elif mode == 'flat':
        model = PCA(n_components=kmax, svd_solver='auto').fit(
            np.nan_to_num(X_ref).reshape(n_ref, -1))
    else:
        raise ValueError("pca_mode must be 'stacked' or 'flat'.")
    cum = np.cumsum(model.explained_variance_ratio_)
    sizes = {min(k, kmax) for k in ints}
    for f in fracs:
        sizes.add(int(min(np.searchsorted(cum, f) + 1, kmax)))
        if cum[-1] < f:
            warnings.warn(f"{kmax} components explain only {cum[-1]:.3f} of the "
                          f"variance (< {f}); raise pca_max_components.")
    return model, sorted(sizes)


def pca_transform(X, model, mode='stacked', chunk=64):
    """
    stacked: (n, R, m) -> (n, R, kmax), invalid regions set to 0.
    flat   : (n, R, m) -> (n, kmax).
    """
    if mode == 'flat':
        return model.transform(np.nan_to_num(X).reshape(len(X), -1)).astype(np.float32)
    out = np.zeros((X.shape[0], X.shape[1], model.n_components_), np.float32)
    for s in range(0, len(X), chunk):
        A = X[s:s + chunk]
        ok = np.isfinite(A).all(2)
        Z = np.nan_to_num(A - model.mean_.astype(np.float32)) @ model.components_.T.astype(np.float32)
        Z[~ok] = 0
        out[s:s + chunk] = Z
    return out


def _design(Xp, k, mode):
    """Flat design (n, p) for the first k components and the group size."""
    if mode == 'flat':
        return np.ascontiguousarray(Xp[:, :k]), 1
    return np.ascontiguousarray(Xp[:, :, :k]).reshape(len(Xp), -1), k


# ============================================================
# SPARSE GROUP LASSO + ELASTIC NET (FISTA)
# ============================================================

def _prox(Z, step, a1, ag, gs):
    """Prox of a1 * ||.||_1 + ag * sum_g ||.||_2 (soft-threshold, then group shrink)."""
    if a1 > 0:
        Z = np.sign(Z) * np.maximum(np.abs(Z) - step * a1, 0)
    if ag > 0:
        Zg = Z.reshape(-1, gs, Z.shape[1])
        # nrm = np.sqrt((Zg ** 2).sum((1, 2)))
        # scale = np.maximum(0, 1 - step * ag / np.maximum(nrm, 1e-300))
        # Z = (Zg * scale[:, None, None].astype(Z.dtype)).reshape(Z.shape)
        nrm = np.sqrt((Zg ** 2).sum((1, 2)))
        scale = np.zeros_like(nrm)
        nz = nrm > 0
        scale[nz] = np.maximum(
            0.0,
            1.0 - step * ag / nrm[nz]
        )
        Z = (Zg * scale[:, None, None].astype(Z.dtype)).reshape(Z.shape)
    return Z


def lipschitz(X):
    """Largest eigenvalue of X^T X / n (via the smaller Gram matrix)."""
    n, p = X.shape
    G = X @ X.T if n <= p else X.T @ X
    return float(np.linalg.eigvalsh(G.astype(np.float64))[-1]) / n


def lambda_path(X, Y, gs, rho, l1, n_lambdas, ratio):
    """lambda_max (all coefficients zero) down to ratio * lambda_max, log-spaced."""
    if not (0 <= rho <= 1 and 0 <= l1 <= 1):
        raise ValueError("group_ratios and l1_ratios must lie in [0, 1].")
    if rho == 0 and l1 == 0:
        raise ValueError("rho = 0 and l1 = 0 is pure ridge (not supported).")
    g = X.T @ Y / len(X)
    bounds = []
    if rho > 0:
        gn = np.sqrt((g.reshape(-1, gs, g.shape[1]) ** 2).sum((1, 2)))
        bounds.append(gn.max() / (rho * np.sqrt(gs)))
    if (1 - rho) * l1 > 0:
        bounds.append(np.abs(g).max() / ((1 - rho) * l1))
    return min(bounds) * np.logspace(0, np.log10(ratio), n_lambdas)


def sgl_path(X, Y, gs, lambdas, rho, l1, L=None, max_iter=500, tol=1e-4):
    """
    Generator: coefficients W (p, T) for every lambda (decreasing), warm
    started. X, Y must be centered. L = lipschitz(X) (computed if None).
    """
    n, p = X.shape
    Y = Y.astype(X.dtype, copy=False)
    L = lipschitz(X) if L is None else L
    W = np.zeros((p, Y.shape[1]), X.dtype)
    for lam in lambdas:
        a1, a2 = lam * (1 - rho) * l1, lam * (1 - rho) * (1 - l1)
        ag = lam * rho * np.sqrt(gs)
        step = 1.0 / (L + a2)
        V, tk = W, 1.0
        for _ in range(max_iter):
            grad = X.T @ (X @ V - Y) / n + a2 * V
            Wn = _prox(V - step * grad, step, a1, ag, gs)
            tn = (1 + np.sqrt(1 + 4 * tk * tk)) / 2
            if np.sum((V - Wn) * (Wn - W)) > 0:          # adaptive restart
                V, tk = Wn, 1.0
            else:
                V, tk = Wn + ((tk - 1) / tn) * (Wn - W), tn
            done = np.linalg.norm(Wn - W) <= tol * max(np.linalg.norm(Wn), 1e-8)
            W = Wn
            if done:
                break
        yield W


def check_against_sklearn(seed=0):
    """rho = 0 must reproduce sklearn's ElasticNet (same objective)."""
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((120, 40))
    X -= X.mean(0)
    y = X[:, :5] @ rng.standard_normal(5) + rng.standard_normal(120)
    y -= y.mean()
    alpha, l1 = 0.1, 0.5
    ref = ElasticNet(alpha=alpha, l1_ratio=l1, fit_intercept=False,
                     tol=1e-12, max_iter=100000).fit(X, y).coef_
    mine = next(sgl_path(X, y[:, None], 1, [alpha], 0.0, l1, max_iter=20000,
                         tol=1e-10))[:, 0]
    err = np.abs(ref - mine).max()
    print(f"max |coef| difference vs sklearn ElasticNet: {err:.2e}")
    return err


# ============================================================
# CV HELPERS
# ============================================================

def make_splits(n, groups, n_splits, n_repeats, seed):
    """Repeated (group) K-fold from sklearn: relatives stay in the same fold."""
    out = []
    for r in range(n_repeats):
        cv = (KFold(n_splits, shuffle=True, random_state=seed + r) if groups is None
              else GroupKFold(n_splits, shuffle=True, random_state=seed + r))
        out += list(cv.split(np.arange(n), groups=groups))
    return out


def _residualize(Y, C, tr, te):
    """Regress covariates out of the targets, fitted on the training rows."""
    Y_tr, cov_te = Y[tr], 0.0
    if C is not None:
        lin = LinearRegression().fit(C[tr], Y_tr)
        Y_tr = Y_tr - lin.predict(C[tr])
        cov_te = lin.predict(C[te])
    return Y_tr, cov_te


def _scores(true, pred):
    """R2, Pearson r, calibration slope (observed on predicted), per target."""
    r2 = r2_score(true, pred, multioutput='raw_values')
    tc, pc = true - true.mean(0), pred - pred.mean(0)
    with np.errstate(divide='ignore', invalid='ignore'):
        corr = (tc * pc).sum(0) / np.sqrt((tc ** 2).sum(0) * (pc ** 2).sum(0))
        slope = (tc * pc).sum(0) / (pc ** 2).sum(0)
    return r2, corr, slope


def _center_scale(Yfit):
    mu, sd = Yfit.mean(0), Yfit.std(0)
    return mu, np.where(sd > 0, sd, 1.0)


# ============================================================
# NESTED CV
# ============================================================

def _fold(Xp, Y, C, G, tr, te, sid, cfg):
    n, T = Y.shape
    mode, ks = cfg['pca_mode'], cfg['ks']
    rhos, l1s = cfg['group_ratios'], cfg['l1_ratios']
    Y_tr, cov_te = _residualize(Y, C, tr, te)
    inner = make_splits(len(tr), None if G is None else G[tr],
                        cfg['inner_splits'], 1, cfg['seed'] + sid)
    inner_Y = []
    for itr, iva in inner:
        Ya, cb = _residualize(Y, C, tr[itr], tr[iva])
        inner_Y.append((Ya, Y[tr[iva]] - cb))
    col_groups = ([np.arange(T)] if cfg['multioutput']
                  else [np.array([t]) for t in range(T)])
    shape = (len(ks), len(rhos), len(l1s), cfg['n_lambdas'])
    scores = [np.zeros(shape) for _ in col_groups]
    lams = {}                                              # (gi, ik, ir, il) -> lambdas

    def build(k):
        X2, gs = _design(Xp, k, mode)
        if cfg['standardize']:
            sd = X2[tr].std(0)
            X2 = X2 / np.where(sd > 0, sd, 1.0)
        return X2, gs

    for ik, k in enumerate(ks):
        X2, gs = build(k)
        Xc = X2[tr] - X2[tr].mean(0)
        for gi, cols in enumerate(col_groups):
            ymu, ysd = _center_scale(Y_tr[:, cols])
            Yc = (Y_tr[:, cols] - ymu) / ysd
            for ir, rho in enumerate(rhos):
                for il, l1 in enumerate(l1s):
                    lams[gi, ik, ir, il] = lambda_path(
                        Xc, Yc.astype(Xc.dtype), gs, rho, l1,
                        cfg['n_lambdas'], cfg['lambda_ratio'])
        del Xc
        for (itr, iva), (Ya, Yv) in zip(inner, inner_Y):
            a, b = tr[itr], tr[iva]
            mu = X2[a].mean(0)
            Xa, Xb = X2[a] - mu, X2[b] - mu
            La = lipschitz(Xa)
            for gi, cols in enumerate(col_groups):
                ymu, ysd = _center_scale(Ya[:, cols])
                Yc = (Ya[:, cols] - ymu) / ysd
                Yv_g = Yv[:, cols]
                sst = ((Yv_g - Yv_g.mean(0)) ** 2).sum(0)
                for ir, rho in enumerate(rhos):
                    for il, l1 in enumerate(l1s):
                        path = sgl_path(Xa, Yc, gs, lams[gi, ik, ir, il], rho, l1,
                                        La, cfg['max_iter'], cfg['tol'])
                        for ilam, W in enumerate(path):
                            P = (Xb @ W) * ysd + ymu
                            r2 = np.where(sst > 0, 1 - ((Yv_g - P) ** 2).sum(0)
                                          / np.where(sst > 0, sst, 1), 0.0)
                            scores[gi][ik, ir, il, ilam] += r2.mean()
        del X2

    # selection, refit on the outer training set
    pred = np.zeros((len(te), T))
    sel = {k: np.full(T, np.nan) for k in
           ('k', 'rho', 'l1', 'lambda_frac', 'inner_r2', 'n_groups')}
    G_axis = Xp.shape[1]
    freq = np.zeros((len(col_groups), G_axis))
    norms = np.zeros((len(col_groups), G_axis))
    for gi, cols in enumerate(col_groups):
        S = scores[gi] / len(inner)
        ik, ir, il, ilam = np.unravel_index(np.argmax(S), S.shape)
        k, rho, l1 = ks[ik], rhos[ir], l1s[il]
        lam_path = lams[gi, ik, ir, il]
        X2, gs = build(k)
        mu = X2[tr].mean(0)
        Xc, Xt = X2[tr] - mu, X2[te] - mu
        ymu, ysd = _center_scale(Y_tr[:, cols])
        Yc = (Y_tr[:, cols] - ymu) / ysd
        W = None
        for j, W in enumerate(sgl_path(Xc, Yc, gs, lam_path[:ilam + 1], rho, l1,
                                       None, cfg['max_iter'], cfg['tol'])):
            pass
        pred[:, cols] = (Xt @ W) * ysd + ymu
        gn = np.sqrt((W.reshape(-1, gs, W.shape[1]) ** 2).sum((1, 2)))
        freq[gi, :len(gn)] = gn > 0
        norms[gi, :len(gn)] = gn
        for key, val in (('k', k), ('rho', rho), ('l1', l1),
                         ('lambda_frac', lam_path[ilam] / lam_path[0]),
                         ('inner_r2', S[ik, ir, il, ilam]),
                         ('n_groups', (gn > 0).sum())):
            sel[key][cols] = val

    if cfg['add_back_covariates']:
        pred, true = pred + cov_te, Y[te]
    else:
        true = Y[te] - cov_te
    return sid, te, pred, true, sel, freq, norms


def cross_validate(Xp, Y, C, G, cfg, n_splits, n_repeats, n_jobs):
    n, T = Y.shape
    splits = make_splits(n, G, n_splits, n_repeats, cfg['seed'])
    out = Parallel(n_jobs=n_jobs, backend='loky')(
        delayed(_fold)(Xp, Y, C, G, tr, te, i, cfg)
        for i, (tr, te) in enumerate(splits))
    keys = ('k', 'rho', 'l1', 'lambda_frac', 'inner_r2', 'n_groups')
    res = dict(pred=np.zeros((n_repeats, n, T)), y_true=np.zeros((n_repeats, n, T)),
               **{f'selected_{k}': np.zeros((n_repeats, n_splits, T)) for k in keys})
    n_grp = 1 if cfg['multioutput'] else T
    freq = np.zeros((n_grp, Xp.shape[1]))
    norms = np.zeros_like(freq)
    for sid, te, pred, true, sel, f, nr in out:
        rep, fold = divmod(sid, n_splits)
        res['pred'][rep][te], res['y_true'][rep][te] = pred, true
        for k in keys:
            res[f'selected_{k}'][rep, fold] = sel[k]
        freq += f
        norms += nr
    res['region_frequency'] = freq / len(splits)
    res['region_norm'] = norms / len(splits)
    return res


# ============================================================
# TABLES AND PLOTS
# ============================================================

def results_table(res, targets):
    rows = []
    for rep in range(res['y_true'].shape[0]):
        r2, corr, slope = _scores(res['y_true'][rep], res['pred'][rep])
        for t, name in enumerate(targets):
            rows.append(dict(repetition=rep + 1, target=name, r2=r2[t],
                             corr=corr[t], slope=slope[t]))
        rows.append(dict(repetition=rep + 1, target='mean', r2=np.nanmean(r2),
                         corr=np.nanmean(corr), slope=np.nanmedian(slope)))
    return pd.DataFrame(rows)


def parameter_table(res, targets):
    rows = []
    for t, name in enumerate(targets):
        g = lambda k: res[f'selected_{k}'][..., t].ravel()
        rows.append(dict(
            target=name, k_mode=pd.Series(g('k')).mode().iloc[0], k_mean=g('k').mean(),
            rho_mean=g('rho').mean(), l1_mean=g('l1').mean(),
            lambda_frac_mean=g('lambda_frac').mean(),
            n_selected_groups_mean=g('n_groups').mean(),
            n_selected_groups_sd=g('n_groups').std(),
            inner_r2_mean=g('inner_r2').mean()))
    return pd.DataFrame(rows)


def region_table(res, group_label):
    f, nr = res['region_frequency'], res['region_norm']
    return pd.DataFrame({group_label: np.arange(f.shape[1]),
                         'selection_frequency': f.mean(0),
                         'mean_group_norm': nr.mean(0)})


def plot_summary(table, reg, path, title=''):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    per = table.groupby('target')['r2'].agg(['mean', 'std'])
    per = per.drop(index='mean').sort_values('mean').append(per.loc[['mean']]) \
        if hasattr(per, 'append') else pd.concat(
            [per.drop(index='mean').sort_values('mean'), per.loc[['mean']]])
    fig, (a0, a1) = plt.subplots(1, 2, figsize=(13, max(4, 0.3 * len(per) + 1.5)))
    a0.barh(range(len(per)), per['mean'], xerr=per['std'].fillna(0),
            color=['C3' if i == 'mean' else 'C0' for i in per.index], alpha=0.8)
    a0.axvline(0, color='k', lw=0.8)
    a0.set_yticks(range(len(per)))
    a0.set_yticklabels(per.index, fontsize=8)
    a0.set_xlabel('nested outer-CV R²')
    a0.set_title(title, fontsize=9)
    a1.bar(reg.iloc[:, 0], reg['selection_frequency'], width=1.0)
    a1.set_xlabel(reg.columns[0])
    a1.set_ylabel('selection frequency (outer folds)')
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ============================================================
# RUN
# ============================================================

def run(confs, study, phenotypes=('multimodal',), pooling='rms', demean=False,
        subjects_group='test',
        pca=None, pca_group='discovery', pca_mode='stacked',
        pca_max_components=400, standardize=False,
        group_ratios=(0.25, 0.5, 1.), l1_ratios=(0.5,), n_lambdas=20, lambda_ratio=1e-3,
        max_iter=500, tol=1e-4, multioutput=True,
        covariates=('Age', 'Sex', 'Volume'), group='Family_ID', targets=None,
        n_splits=10, n_repeats=5, inner_splits=5, add_back_covariates=False,
        random_state=10, nb_processes=NB_PROC, n_jobs=None, verbose=False):
    """
    pca            : None = raw features. Scalar / list: values >= 1 = numbers
                     of components, values in (0, 1) = explained-variance
                     fractions; a list is cross-validated.
    pca_group      : group on which the PCA is fitted (None = analysed
                     subjects; then the PCA sees the test folds, unsupervised
                     only).
    pca_mode       : 'stacked' (regions share the basis, groups = regions) or
                     'flat' (PCA of the concatenated regions; groups = components).
    standardize    : scale every entry to unit variance (training statistics).
                     Off by default: with PCA it keeps the variance ordering
                     (low-variance components are shrunk more).
    group_ratios   : grid of rho (1 = group lasso, 0 = elastic net).
    l1_ratios      : grid of the L1 share inside the elastic-net term.
    n_lambdas, lambda_ratio : lambda path = lambda_max ... lambda_ratio * lambda_max.
    multioutput    : True = one common region selection for all targets.
    """
    covariates = list(covariates) if covariates else []
    n_jobs = n_jobs or nb_processes
    cfg = dict(group_ratios=[float(r) for r in np.atleast_1d(group_ratios)],
               l1_ratios=[float(r) for r in np.atleast_1d(l1_ratios)],
               n_lambdas=n_lambdas, lambda_ratio=lambda_ratio, max_iter=max_iter,
               tol=tol, multioutput=multioutput, standardize=standardize,
               inner_splits=inner_splits, add_back_covariates=add_back_covariates,
               seed=random_state, pca_mode=pca_mode)

    for conf in confs:
        subjects = np.asarray(helpers.read_subjects(conf, subjects_group)).astype(str)
        df_all, tgt = load_targets(conf, covariates, group, targets)
        for phenotype in phenotypes:
            t0 = time.time()
            tag = f"[SGL, {conf['name']}, {phenotype}, {canon_pooling(pooling) or 'mean'}]"
            X = load_features(conf, subjects, phenotype, pooling, demean, nb_processes)
            pos = {s: j for j, s in enumerate(subjects)}
            df = df_all[df_all['Subject'].isin(pos)].dropna(subset=tgt + covariates)
            X = np.ascontiguousarray(X[[pos[s] for s in df['Subject']]])
            Y = df[tgt].to_numpy(dtype=float)
            C = df[covariates].to_numpy(dtype=float) if covariates else None
            G = (np.array([str(v) if not pd.isna(v) else f'__single_{j}'
                           for j, v in enumerate(df[group])]) if group else None)
            n, R, m = X.shape

            if pca is None:
                Xp, cfg['ks'], cfg['pca_mode'] = np.nan_to_num(X), [m], 'stacked'
                group_label = 'region'
            else:
                ref = (subjects if pca_group is None else
                       np.asarray(helpers.read_subjects(conf, pca_group)).astype(str))
                X_ref = X if pca_group is None else load_features(
                    conf, ref, phenotype, pooling, demean, nb_processes)
                model, cfg['ks'] = fit_joint_pca(X_ref, pca, pca_mode,
                                                 pca_max_components)
                cfg['pca_mode'] = pca_mode
                Xp = pca_transform(X, model, pca_mode)
                group_label = 'region' if pca_mode == 'stacked' else 'component'
                if verbose:
                    cum = np.cumsum(model.explained_variance_ratio_)
                    print(f"{tag} PCA ({pca_mode}) on {len(X_ref)} reference subjects: "
                          f"sizes {cfg['ks']}, variance "
                          f"{[round(float(cum[k - 1]), 3) for k in cfg['ks']]}")
                del X_ref
            del X
            if verbose:
                print(f"{tag} {n} subjects, {R} regions, targets {len(tgt)} "
                      f"({'common selection' if multioutput else 'per target'}); "
                      f"grid: {len(cfg['ks'])} sizes x {len(cfg['group_ratios'])} rho x "
                      f"{len(cfg['l1_ratios'])} l1 x {n_lambdas} lambdas")

            res = cross_validate(Xp, Y, C, G, cfg, n_splits, n_repeats, n_jobs)

            out_dir = os.path.join(conf['save_dir'], 'prediction', study, conf['name'])
            os.makedirs(os.path.join(out_dir, 'figures'), exist_ok=True)
            stem = (f"{phenotype}_{canon_pooling(pooling) or 'mean'}_sgl"
                    + (f"_pca{pca_mode}" if pca is not None else '')
                    + ('_multioutput' if multioutput else '_univariate'))
            table = results_table(res, tgt)
            reg = region_table(res, group_label)
            table.to_csv(os.path.join(out_dir, f'{stem}_results.csv'), index=False)
            parameter_table(res, tgt).to_csv(
                os.path.join(out_dir, f'{stem}_parameters.csv'), index=False)
            reg.to_csv(os.path.join(out_dir, f'{stem}_regions.csv'), index=False)
            np.savez_compressed(
                os.path.join(out_dir, f'{stem}_predictions.npz'),
                y_pred=res['pred'].astype(np.float32),
                y_true=res['y_true'].astype(np.float32),
                subjects=np.asarray(df['Subject'], dtype=str),
                targets=np.asarray(tgt, dtype=str), ks=np.asarray(cfg['ks']),
                region_frequency=res['region_frequency'],
                region_norm=res['region_norm'],
                **{f'selected_{k}': res[f'selected_{k}'] for k in
                   ('k', 'rho', 'l1', 'lambda_frac', 'inner_r2', 'n_groups')})
            plot_summary(table, reg, os.path.join(
                out_dir, 'figures', f'{stem}_summary.png'),
                f"{conf['name']} / {phenotype}")

            if verbose:
                d = table[table['target'] == 'mean']
                print(f"{tag} nested: mean R2 = {d['r2'].mean():.4f} "
                      f"(sd {d['r2'].std():.4f}) | mean r = {d['corr'].mean():.4f} "
                      f"| median slope = {d['slope'].mean():.2f}")
                print(f"    selected {group_label}s per fold: "
                      f"{res['selected_n_groups'].mean():.1f}; "
                      f"pca size: {pd.Series(res['selected_k'].ravel()).value_counts().to_dict()}")
                print(f"    duration: {time.time() - t0:.1f} s")
            del Xp, res


if __name__ == '__main__':
    check_against_sklearn()
    confs = config.load_confs(['glasser', 'glasser-individual'])
    run(confs, study='group_lasso_enet', phenotypes=['multimodal'], pooling='mean',
        standardize=False,
        pca=[0.5, 0.8, 0.95], pca_group='discovery', pca_mode='stacked',
        group_ratios=(0.25, 0.5, 1.0), l1_ratios=(0.5,),
        multioutput=True, n_splits=10, n_repeats=10, inner_splits=5,
        nb_processes=10, verbose=True)
