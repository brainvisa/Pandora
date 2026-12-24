import os
import time
import numpy as np
from pandora.core import helpers
from pandora.core import inout
from pandora.core import config
from sklearn.metrics.pairwise import paired_cosine_distances
from joblib import Parallel, delayed
from scipy.linalg import orthogonal_procrustes
from sklearn.decomposition import PCA, KernelPCA


NB_PROC = max(1, int(os.cpu_count() / 4))

def labels_to_indices(nom, exclude_labels):
    lookup = {label: i for i, label in enumerate(nom)}
    indices = []
    for label in exclude_labels:
        if label not in lookup:
            raise ValueError(f"label {label!r} not in GIFTI_labels_table")
        indices.append(lookup[label])
    return indices


# def double_center(data, mode='connectome'):
#     """
#     connectome: K_c = K - row_means - col_means + grand_mean   (= H K H)
#     features:   Z_c = Z - mean over regions (axis 0)           (= H Z, so Z_c Z_cᵀ = H G H)
#     NaN regions (NaN rows/cols) are ignored in the means and stay NaN.
#     """
#     data = np.asarray(data, dtype=np.float32)

#     if mode == 'connectome':
#         if data.ndim != 2 or data.shape[0] != data.shape[1]:
#             raise ValueError(f"Connectome must be square, got {data.shape}")
#         row = np.nanmean(data, axis=1, keepdims=True)
#         col = np.nanmean(data, axis=0, keepdims=True)
#         grand = np.nanmean(data)
#         return data - row - col + grand

#     # features (R, m): centering over regions only
#     return data - np.nanmean(data, axis=0, keepdims=True)


def load_data(conf, subject, phenotype, mode='profiles',
              exclude=[], rank=None, pca=None, R=None, pooling=None):
    if mode == 'connectome':
        append = '_connectome'
    elif mode == 'features':
        append = '_features'
    else:
        append = '_profiles'
    if pooling is not None:
        append += f'_{pooling}'
    data = inout.read_matrix(conf, phenotype, subject, append=append,
                             template=False, ext='nii')
    if R is not None:
        data = data @ R
    if rank is not None:
        data = data[:, :rank]
    if pca is not None:
        data = pca.transform(np.nan_to_num(data))
    if len(exclude) > 0:
        nom = helpers.get_nomenclature(conf)
        indices = labels_to_indices(nom, exclude)
        indices = np.asarray(indices, dtype=int)
        data = np.delete(data, indices, axis=0)
        if mode == 'connectome':
            data = np.delete(data, indices, axis=1)
    return data


def load_mean(conf, subjects_group, phenotype, exclude=[], rank=None):
    mean = inout.read_matrix(conf, phenotype, 'mean', append=f'_{subjects_group}',
                             template=True, ext='npz')
    data = mean['features']
    if rank is not None:
        data = data[:, :rank]
    if len(exclude) > 0:
        nom = helpers.get_nomenclature(conf)
        indices = labels_to_indices(nom, exclude)
        indices = np.asarray(indices, dtype=int)
        data = np.delete(data, indices, axis=0)
    return data


def compute_alignment(conf, subjects_group, phenotype1, phenotype2):
    mask = inout.load_mask(conf)
    mean1 = load_mean(conf, subjects_group, phenotype1)
    mean2 = load_mean(conf, subjects_group, phenotype2)
    R, scale = orthogonal_procrustes(mean2[mask], mean1[mask])
    return R


def vectorize_connectome(connectome):
    """Upper triangle (diagonal excluded) of a square connectome."""
    connectome = np.asarray(connectome, dtype=np.float32)

    if connectome.ndim != 2:
        raise ValueError(
            f"Connectome must be 2D, got shape {connectome.shape}"
        )
    n_x, n_y = connectome.shape
    if n_x != n_y:
        raise ValueError(
            f"Connectome must be square, got shape {connectome.shape}"
        )
    return connectome[np.triu_indices(n_x, k=1)].astype(np.float32)


# Connectome kernel
def connectome_kernel(data):
    # Vectorize each subject once: (n, P)
    X = np.stack([vectorize_connectome(d) for d in data]).astype(np.float64)

    if np.isfinite(X).all():                      # fast path
        return np.corrcoef(X)

    # Pairwise-complete correlation (same semantics as your NaN handling), via matmuls
    M = np.isfinite(X).astype(np.float64)
    X0 = np.where(M > 0, X, 0.0)
    N   = M @ M.T                                 # valid count per pair
    Sa  = X0 @ M.T                                # sum of a over pair-valid entries
    Saa = (X0 ** 2) @ M.T
    Sab = X0 @ X0.T
    with np.errstate(divide='ignore', invalid='ignore'):
        cov = Sab - Sa * Sa.T / N
        va = Saa - Sa ** 2 / N
        K = cov / np.sqrt(va * va.T)
    K[(N < 2) | ~np.isfinite(K)] = 0.0
    return K


def connectome_cross_kernel(data1, data2):
    """
    Cross-kernel between two configurations of the same subjects.
    data1, data2: sequences of per-subject connectomes (same subject order).
    Returns K of shape (n1, n2), K[i, j] = pairwise-complete Pearson
    correlation between vec(data1[i]) and vec(data2[j]).
    The diagonal is the within-subject cross-configuration similarity.
    """
    X1 = np.stack([vectorize_connectome(d) for d in data1]).astype(np.float64)  # (n1, P)
    X2 = np.stack([vectorize_connectome(d) for d in data2]).astype(np.float64)  # (n2, P)
    if X1.shape[1] != X2.shape[1]:
        raise ValueError(f"Feature mismatch: {X1.shape[1]} vs {X2.shape[1]}")

    M1 = np.isfinite(X1).astype(np.float64)
    M2 = np.isfinite(X2).astype(np.float64)

    # Fast path: no NaNs -> z-score rows, one matmul
    if M1.all() and M2.all():
        P = X1.shape[1]
        Z1 = X1 - X1.mean(1, keepdims=True)
        Z2 = X2 - X2.mean(1, keepdims=True)
        s1 = np.sqrt((Z1 ** 2).sum(1, keepdims=True))
        s2 = np.sqrt((Z2 ** 2).sum(1, keepdims=True))
        with np.errstate(divide='ignore', invalid='ignore'):
            K = (Z1 / s1) @ (Z2 / s2).T
        K[~np.isfinite(K)] = 0.0
        return K

    # Pairwise-complete: for pair (i, j), use only features valid in BOTH x1_i and x2_j
    X10 = np.where(M1 > 0, X1, 0.0)
    X20 = np.where(M2 > 0, X2, 0.0)

    N   = M1 @ M2.T                 # (n1, n2) valid count per pair
    Sa  = X10 @ M2.T                # sum of x1_i over pair-valid entries
    Sb  = M1 @ X20.T                # sum of x2_j over pair-valid entries
    Saa = (X10 ** 2) @ M2.T
    Sbb = M1 @ (X20 ** 2).T
    Sab = X10 @ X20.T

    with np.errstate(divide='ignore', invalid='ignore'):
        cov = Sab - Sa * Sb / N
        va  = Saa - Sa ** 2 / N
        vb  = Sbb - Sb ** 2 / N
        K = cov / np.sqrt(va * vb)

    K[(N < 2) | ~np.isfinite(K)] = 0.0
    return K


# Fingerprint kernel
def _prep_profiles(data, kernel):
    X = np.stack(data).astype(np.float32)                  # (n, R, F)

    valid = np.isfinite(X).all(axis=2)                     # (n, R) False for NaN rows
    X = np.where(valid[..., None], X, 0.0)                 # neutralize NaNs for the matmul

    if kernel == 'correlation':
        cnt = np.maximum(valid.sum(axis=1), 1)[:, None, None]
        mean = X.sum(axis=1, keepdims=True) / cnt          # mean over valid regions only
        X = (X - mean) * valid[..., None]                  # NaN rows stay exactly 0

    if kernel in ('cosine', 'correlation'):
        norms = np.linalg.norm(X, axis=2, keepdims=True)
        X /= np.where(norms == 0, 1, norms)

    return X, valid


# def profiles_kernel(data, kernel='correlation'):
#     X, valid = _prep_profiles(data, kernel)

#     Xr = np.ascontiguousarray(X.transpose(1, 0, 2))        # (R, n, F)
#     K = np.matmul(Xr, Xr.transpose(0, 2, 1)).transpose(1, 2, 0)   # (n, n, R)

#     # NaN wherever either subject has an empty region
#     pair_valid = valid[:, None, :] & valid[None, :, :]
#     return np.where(pair_valid, K, np.nan)


def profiles_kernel(data, kernel='correlation', gamma=None):
    """
    kernel: 'linear' | 'cosine' | 'correlation'
            Preprocessing and base similarity (Gram matrix per region).
    gamma:  None   -> return the base similarity as is.
            'auto' -> RBF on top of the base kernel with gamma = 1 / F.
            float  -> RBF with this gamma.
    """
    X, valid = _prep_profiles(data, kernel)

    Xr = np.ascontiguousarray(X.transpose(1, 0, 2))        # (R, n, F)
    K = np.matmul(Xr, Xr.transpose(0, 2, 1))               # (R, n, n)

    if gamma is not None:
        if gamma == 'auto':
            gamma = 1.0 / X.shape[2]
        sq = np.einsum('rnf,rnf->rn', Xr, Xr)              # (R, n) = diag(K)
        K *= -2.0
        K += sq[:, :, None]
        K += sq[:, None, :]
        np.maximum(K, 0.0, out=K)                          # clip float error
        K *= -gamma
        np.exp(K, out=K)

    K = K.transpose(1, 2, 0)                               # (n, n, R)

    pair_valid = valid[:, None, :] & valid[None, :, :]
    return np.where(pair_valid, K, np.nan)


def profiles_kernel_flat(data, kernel='correlation'):
    """
    Kernel on flattened profiles: each subject is one vector of length R*F.
    Empty regions (any NaN in the region's F features) are treated as missing,
    and the kernel is pairwise-complete: for a pair (i, j) only regions valid
    in BOTH subjects are used. Returns K of shape (n, n); NaN only where a pair
    has no jointly valid region.
    """
    X = np.stack(data).astype(np.float64)                  # (n, R, F)
    n, R, F = X.shape

    valid = np.isfinite(X).all(axis=2)                     # (n, R)
    X = np.where(valid[..., None], X, 0.0)                 # neutralize NaNs
    V = valid.astype(np.float64)

    Xf = X.reshape(n, R * F)                               # flatten (region-major)
    Sab = Xf @ Xf.T                                        # (n, n) pairwise dot products

    n_common = V @ V.T                                     # jointly valid regions per pair
    no_common = n_common == 0

    if kernel == 'linear':
        K = Sab

    elif kernel in ('cosine', 'correlation'):
        # Per-region sums, so the pair-restricted sums are cheap matmuls
        Qreg = (X ** 2).sum(axis=2)                        # (n, R)
        Saa = Qreg @ V.T                                   # sum of x_i^2 over regions valid in j

        with np.errstate(divide='ignore', invalid='ignore'):
            if kernel == 'cosine':
                K = Sab / np.sqrt(Saa * Saa.T)
            else:
                N = F * n_common                           # valid feature count per pair
                Sreg = X.sum(axis=2)                       # (n, R)
                Sa = Sreg @ V.T                            # sum of x_i over pair-valid entries
                cov = Sab - Sa * Sa.T / N
                va = Saa - Sa ** 2 / N
                K = cov / np.sqrt(va * va.T)

        K[~np.isfinite(K)] = 0.0                           # zero-norm / zero-variance -> 0
    else:
        raise ValueError(f"Unknown kernel: {kernel!r}")

    K[no_common] = np.nan
    return K


def profiles_cross_kernel(data1, data2, kernel='correlation'):
    """
    Cross-kernel between two configurations of the same subjects.
    data1, data2: sequences of per-subject arrays of shape (R, F).
    Returns K of shape (n1, n2, R); K[i, j, r] = similarity between
    region r of data1[i] and region r of data2[j]. NaN where either
    region is empty. Each configuration is centered/normalized on its own.
    """
    X1, valid1 = _prep_profiles(data1, kernel)         # (n1, R, F), (n1, R)
    X2, valid2 = _prep_profiles(data2, kernel)         # (n2, R, F), (n2, R)
    print(X1.shape, X2.shape)

    if X1.shape[1:] != X2.shape[1:]:
        raise ValueError(f"Shape mismatch (R, F): {X1.shape[1:]} vs {X2.shape[1:]}")

    X1r = np.ascontiguousarray(X1.transpose(1, 0, 2))      # (R, n1, F)
    X2r = np.ascontiguousarray(X2.transpose(1, 2, 0))      # (R, F, n2)
    K = np.matmul(X1r, X2r).transpose(1, 2, 0)             # (n1, n2, R)

    # NaN wherever either subject has an empty region
    pair_valid = valid1[:, None, :] & valid2[None, :, :]   # (n1, n2, R)
    return np.where(pair_valid, K, np.nan)


def run(confs, phenotypes, modes='profiles', kernel='correlation', flat=False,
        rank=None, nb_processes=NB_PROC, verbose=False):
    if type(phenotypes) is list:
        phenotypes = {phenotype:phenotype for phenotype in phenotypes}
    for conf in confs:
        t = time.time()
        subjects = helpers.read_subjects(conf, 'default')
        subjects_pca = helpers.read_subjects(conf, 'discovery')
        exclude_labels = helpers.get_exclude_labels(conf)
        nomenclature = helpers.get_nomenclature(conf, exclude_labels)
        if nomenclature is not None:
            labels = list(sorted(nomenclature))
        else:
            parcellation = inout.load_parcellation(conf, 'default')
            labels = list(np.unique(parcellation))
        for i, (phenotype1, phenotype2) in enumerate(phenotypes.items()):
            if type(modes) is list:
                mode = modes[i]
            else:
                mode = modes
            if phenotype1 == phenotype2:
                # Load data
                phenotype = phenotype1
                # PCA
                data = Parallel(n_jobs=nb_processes, prefer='processes')(
                    delayed(load_data)(conf, s, phenotype, mode, exclude_labels, None)
                    for s in subjects_pca
                )
                # pca = KernelPCA(rank, kernel=kernel)
                pca = PCA(rank)
                data = np.concatenate(data, axis=0)
                pca.fit(np.nan_to_num(data))
                data = Parallel(n_jobs=nb_processes, prefer='processes')(
                    delayed(load_data)(conf, s, phenotype, mode, exclude_labels, None, pca)
                    for s in subjects
                )
                append = ''
                if mode == 'connectome':
                    K = connectome_kernel(data)
                else:  # profiles and features: per-region (n, n, R) kernel
                    if rank is not None:
                        append += f'_rank{rank}'
                    if flat:
                        K = profiles_kernel_flat(data, kernel)
                        append += '_flat'
                    else:
                        K = profiles_kernel(data, kernel)
                        inout.write_kernel(conf, phenotype, mode, kernel, append=f'_regions' + append,
                                           data=K, subjects=np.asarray(subjects),
                                           labels=np.asarray(labels))
                        K = np.nanmean(K, axis=2)
                inout.write_kernel(conf, phenotype, mode, kernel, append=append,
                                data=K, subjects=np.asarray(subjects))
            else:
                # Cross-kernel
                phenotype = f'{phenotype1}-{phenotype2}'
                # Compute alignment if needed
                if mode == 'features':
                    R = compute_alignment(conf, 'discovery', phenotype1, phenotype2)
                # Load data
                data1 = Parallel(n_jobs=nb_processes, prefer='processes')(
                    delayed(load_data)(conf, s, phenotype1, mode, exclude_labels, rank)
                    for s in subjects
                )
                data2 = Parallel(n_jobs=nb_processes, prefer='processes')(
                    delayed(load_data)(conf, s, phenotype2, mode, exclude_labels, rank, R=R)
                    for s in subjects
                )
                append = ''
                if mode == 'connectome':
                    K = connectome_cross_kernel(data1, data2)
                else:  # profiles and features: per-region (n, n, R) kernel
                    if rank is not None:
                        append += f'_rank{rank}'
                    K = profiles_cross_kernel(data1, data2, kernel)
                    inout.write_kernel(conf, phenotype, mode, kernel, append=f'_regions' + append,
                                    data=K, subjects=np.asarray(subjects),
                                    labels=np.asarray(labels))
                    K = np.nanmean(K, axis=2)
                inout.write_kernel(conf, phenotype, mode, kernel, append=append,
                                data=K, subjects=np.asarray(subjects))
            if verbose:
                print(f"[Kernel, {conf['name']}, {phenotype}, {mode}, {kernel}] Duration:",
                    time.time() - t)


if __name__ == '__main__':
    confs = config.load_confs(['glasser', 'glasser-individual'])
    # run(confs, 'multimodal', 'connectome', 'correlation', nb_processes=20, verbose=True)
    # run(confs, 'multimodal', 'profiles', 'cosine', nb_processes=20, verbose=True)
    # run(confs, 'multimodal', 'profiles', 'linear', nb_processes=20, verbose=True)
    phenotypes = {'multimodal_rs1': 'multimodal_rs2',
                  'multimodal_rs1': 'multimodal_fsl_rs2',
                  }
    # phenotypes = ['multimodal']
    run(confs, phenotypes, 'features', 'cosine', flat=False, rank=10, nb_processes=20, verbose=True)
    # run_vertexwise(confs, 'multimodal', nb_processes=20, verbose=True)

    