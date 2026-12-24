import os
import gc
import time
import warnings
import numpy as np
import pandas as pd
from multiprocessing.pool import ThreadPool
from pandora.core import helpers
from pandora.core import inout
from soma import aims, aimsalgo
from scipy import stats, integrate, special
from scipy.spatial import cKDTree as KDTree
from scipy.sparse import coo_matrix, diags, eye
from scipy.sparse.linalg import eigsh
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer, Normalizer, StandardScaler
from sklearn.metrics.pairwise import pairwise_distances


NB_THREADS = int(os.environ.get("OMP_NUM_THREADS", 6))


# General processing
def kernel_weights(mesh, sigma=3.):
    neighbors_graph = aims.SurfaceManip.surfaceNeighbours(mesh)
    weights = {}
    for vertex in range(neighbors_graph.size()):
        neighbors = list(neighbors_graph[vertex])
        neighbors.append(vertex)
        neighbors_positions = mesh.vertex().np[neighbors]
        vertex_position = mesh.vertex()[vertex].np
        dist = pairwise_distances(neighbors_positions,
                                  vertex_position.reshape(1, -1),
                                  metric='euclidean')
        vweights = np.exp(-np.square(dist / sigma) / 2)
        vweights /= np.nansum(vweights)
        weights[vertex] = vweights.flatten()
    return weights


def smoothing_worker(vertex, data, smoothed, neighbors_graph, weights, axis):
    neighbors = list(neighbors_graph[vertex])
    neighbors.append(vertex)
    if axis == 0:
        average = np.average(data[neighbors],
                             weights=weights[vertex],
                             axis=axis)
        smoothed[vertex] = average
    elif axis == 1:
        average = np.average(data[:, neighbors],
                             weights=weights[vertex],
                             axis=axis)
        smoothed[:, vertex] = average


def smoothing_approx(data, mesh, axis=0, fwhm=3., niter=20,
                     verbose=False):
    """
    https://doi.org/10.1016/j.neuroimage.2004.12.052
    """
    sigma = fwhm / (2 * np.sqrt(np.log(4)))
    effective_sigma = sigma / np.sqrt(niter)
    if verbose:
        t = time.time()
        print('[Smoothing] FWHM:', fwhm, 'mm')
        print('[Smoothing] Effective kernel sigma:', effective_sigma)
    # Compute weights field
    neighbors_graph = aims.SurfaceManip.surfaceNeighbours(mesh)
    weights = kernel_weights(mesh, effective_sigma)
    data = np.nan_to_num(data)
    for k in range(niter):
        smoothed = np.zeros_like(data)
        # args = []
        for vertex in range(neighbors_graph.size()):
            smoothing_worker(vertex, data, smoothed, neighbors_graph,
                             weights, axis)
        #     args.append([vertex, data, smoothed, neighbors_graph,
        #                  weights, axis])
        # with ThreadPool(NB_THREADS) as pool:
        #     pool.starmap(smoothing_worker, args)
        # Updata initial data
        data = smoothed
    if verbose:
        print('[Smoothing] Duration:', time.time() - t)
    return data


def cotangent(u, v, eps=1e-8):
    area2 = np.linalg.norm(np.cross(u, v))
    if area2 < eps:
        return 0.0
    return np.dot(u, v) / area2


def cotangent_laplacian(vertices, faces, mass_matrix=False):
    """
    Compute cotangent Laplacian.

    vertices: (N,3)
    faces: (M,3)

    returns:
        sparse NxN Laplacian
    """

    I, J, V = [], [], []
    area = np.zeros(vertices.shape[0], dtype=np.float64)

    for tri in faces:
        i, j, k = tri
        vi, vj, vk = vertices[i], vertices[j], vertices[k]
        # edge vectors
        a = vj - vi
        b = vk - vi
        c = vk - vj
        # cotangents of opposite angles
        cot_i = cotangent(a, b)
        cot_j = cotangent(-a, c)
        cot_k = cotangent(-b, -c)
        if mass_matrix:
            # Areas
            tri_area = 0.5 * np.linalg.norm(
                np.cross(vj - vi, vk - vi)
            )
            a = tri_area / 3.0
            area[i] += a
            area[j] += a
            area[k] += a

        for p, q, w in [
            (j, k, cot_i / 2),
            (k, i, cot_j / 2),
            (i, j, cot_k / 2)
        ]:
            I.extend([p, q])
            J.extend([q, p])
            V.extend([w, w])

    W = coo_matrix(
        (V, (I, J)),
        shape=(len(vertices), len(vertices))
    ).tocsr()
    D = diags(np.array(W.sum(axis=1)).ravel())
    # Laplacian: diagonal - weights (stiffness)
    if mass_matrix:
        A = np.maximum(area, 1e-12)  # lumped mass matrix
        L = diags(1.0 / A) @ (D - W)
    else:
        L = D - W
    return L


def make_heat_kernel(L, fwhm, tau=0.005, threshold=0.00001,
                     niter_threshold=1500, debug=False, subject='unknown_id'):
    """
    Compute explicit heat smoothing matrix:
        S = (I - tau L)^niter

    Parameters
    ----------
    L : scipy.sparse matrix
        Laplacian
    tau : float
        Diffusion step
    niter : int
        Number of iterations
    threshold : float
        Remove small coefficients

    Returns
    -------
    S : scipy.sparse matrix
        Heat smoothing operator
    """
    lam_max = eigsh(L, k=1, which="LM",
                    return_eigenvectors=False)[0]

    tau = min(
        0.9 * 2.0 / lam_max,   # stability
        tau                    # desired maximum
    )
    niter = min(int(fwhm**2 / (16*np.log(2)*tau)), niter_threshold)
    if debug or niter == niter_threshold:
        # niter == niter_thershold may be an issue so we print
        efwhm =  np.sqrt(16 * np.log(2) * tau * niter)
        print(f'[make_heat_kernels, {subject}] Parameters:', f'fwhm={fwhm}',
              f'tau={tau}', f'niter={niter}', f'effective_fwhm={efwhm}')
    n = L.shape[0]
    Is = eye(n, format='csr')
    S = Is - tau * L

    for _ in range(niter - 1):
        S = S @ (Is - tau * L)

        if threshold > 0:
            S.data[np.abs(S.data) < threshold] = 0
            S.eliminate_zeros()

    return S


def heat_smooth(X, L, tau=0.005, niter=100, threshold=1e-5):
    X = X.copy()

    for _ in range(niter):
        X -= tau * (L @ X)

        if threshold > 0:
            X[np.abs(X) < threshold] = 0

    return X


def smoothing(data, mesh=None, fwhm=3., tau=0.005, niter_threshold=1500,
              heat_kernel=None, verbose=False, debug=False, subject='unknown_id'):
    """
    Smooth vertices with heat kernel diffusion
    (n_vertices, n_features)
    Give kernel or mesh
    """
    # while tau > 0.02:
    #     niter *= 2
    #     tau = fwhm**2 / (16*np.log(2)*niter)
    if verbose:
        t = time.time()
    data = np.nan_to_num(data)
    if heat_kernel is not None:
        smoothed = heat_kernel @ data
    elif mesh is not None:
        vertices = mesh.vertex().np
        faces = mesh.polygon().np
        laplacian = cotangent_laplacian(vertices, faces)
        heat_kernel = make_heat_kernel(
            laplacian, fwhm, tau,
            niter_threshold=niter_threshold,
            debug=debug, subject=subject)
        smoothed = heat_kernel @ data
        # lam_max = eigsh(laplacian, k=1, which="LM",
        #                 return_eigenvectors=False)[0]
        # tau = min(
        #     0.9 * 2.0 / lam_max,   # stability
        #     tau                    # desired maximum
        # )
        # niter = min(int(fwhm**2 / (16*np.log(2)*tau)), niter_threshold)
        # if verbose or niter == niter_threshold:
        #     # niter == niter_thershold may be an issue so we print
        #     efwhm =  np.sqrt(16 * np.log(2) * tau * niter)
        #     print('[Smoothing] Parameters:', f'fwhm={fwhm}',
        #           f'tau={tau}', f'niter={niter}', f'effective_fwhm={efwhm}')
        # smoothed = heat_smooth(data, laplacian, tau, niter)
    else:
        raise Exception('[Smoothing] Give either mesh or kernel')
    if verbose:
        print('[Smoothing] Duration:', time.time() - t)
    return smoothed.astype(data.dtype, copy=False)


def aims_smoothing(data, mesh, fwhm=3., dt=0.001, verbose=False):
    """
    Input should be the desired FWHM, everything else will be computed.
    dt is equivalent to tau in other diffusion implementation,
    only tweak if you know what you are doing.
    """
    niter = int(fwhm * fwhm / (8. * np.log(2)) / dt)
    weights = aimsalgo.AimsMeshWeightFiniteElementLaplacian(mesh, 0.98)
    smoothing_coeffs = aimsalgo.makeLaplacianSmoothingCoefficients(weights,
                                                                   niter,
                                                                   dt, 0.0001)
    aimsalgo.applyLaplacianMatrix(data, smoothing_coeffs)


def propagate(profiles, mesh):
    t = time.time()
    propagated = profiles.copy()
    neighbors_graph = aims.SurfaceManip.surfaceNeighbours(mesh)
    nan_vertices = np.flatnonzero(np.all(np.isnan(profiles), axis=1))
    for vertex in nan_vertices:
        neighbors = list(neighbors_graph[vertex])
        patch = profiles[neighbors]
        # remove neighbors that are entirely NaN
        valid_neighbors = ~np.all(np.isnan(patch), axis=1)
        if np.any(valid_neighbors):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                mean = np.nanmean(patch[valid_neighbors], axis=0)
            propagated[vertex, :] = mean
    return propagated


# Matrix reduction/Pooling
def reduce_indicesV1(matrix, indices, axis=None, mode='sum'):
    if axis == 0:
        data = matrix[indices, :]
    elif axis == 1:
        data = matrix[:, indices]
    else:
        data = matrix[indices, indices]
    if np.isnan(data).all():
        rdata = np.void
    else:
        if mode == 'mean':
            rdata = np.nanmean(data, axis=axis)
        elif mode == 'sqrt':
            n = np.sum(~np.isnan(data), axis=axis)
            with np.errstate(divide='ignore', invalid='ignore'):
                rdata = np.nansum(data, axis=axis) / np.sqrt(n)
        else:  # sum
            rdata = np.nansum(data, axis=axis)
    return rdata


def _masked_mean(data, mask, axis):
    """Mean of `data` over entries where `mask` is True (NaN if none)."""
    total = np.sum(np.where(mask, data, 0.0), axis=axis)
    count = np.sum(mask, axis=axis)
    with np.errstate(divide='ignore', invalid='ignore'):
        return total / count


def reduce_indices(matrix, indices, axis=None, mode='sum'):
    if axis == 0:
        data = matrix[indices, :]
    elif axis == 1:
        data = matrix[:, indices]
    else:
        data = matrix[np.ix_(indices, indices)]
    if np.isnan(data).all():
        return np.void

    if mode == 'mean':
        rdata = np.nanmean(data, axis=axis)
    elif mode == 'sqrt':
        n = np.sum(~np.isnan(data), axis=axis)
        with np.errstate(divide='ignore', invalid='ignore'):
            rdata = np.nansum(data, axis=axis) / np.sqrt(n)
    elif mode == 'rms':
        rdata = np.sqrt(_masked_mean(data ** 2, ~np.isnan(data), axis))
    elif mode == 'pos':
        rdata = _masked_mean(data, data > 0, axis)  # NaN > 0 is False
    elif mode == 'neg':
        rdata = -_masked_mean(data, data < 0, axis)
    elif mode == 'relu_pos':
        rdata = np.nanmean(np.maximum(data, 0), axis=axis)
    elif mode == 'relu_neg':
        rdata = np.nanmean(np.maximum(-data, 0), axis=axis)
    elif mode == 'sum':
        rdata = np.nansum(data, axis=axis)
    else:
        raise ValueError(f"Unknown mode '{mode}'. Expected one of 'sum', "
                         "'mean', 'sqrt', 'rms', 'pos', 'neg', "
                         "'relu_pos', 'relu_neg'.")
    return rdata


def reduce_matrix_worker(matrix, rmatrix, i, indices, axis=None, mode='sum'):
    rdata = reduce_indices(matrix, indices, axis, mode)
    if rdata is not np.void:
        if axis == 0:
            rmatrix[i, :] = rdata
        elif axis == 1:
            rmatrix[:, i] = rdata
        else:
            rmatrix[i, i] = rdata


def reduce_matrix(matrix, parcellation, nomenclature=None, axis=None,
                  mode='sum', exclude=[], nb_threads=NB_THREADS):
    """
    Reduces a matrix according to a parcellation and labels.
    Axis of reduction may be specified. Different modes supported.

    Parameters
    ----------
    matrix : array-like
        The complete matrix to reduce.
    parcellation : array-like
        The parcellation used for reduction.
    nomenclature : list, default=None
        The nomenclature to use for reduction. Will reduce with parcellation
        labels if not provided.
    axis : int, default=None
        Axis of reduction: if nothing is provided it will reduce
        rows and columns, 0 will reduce rows whereas 1 will reduce columns.
    mode : {'sum', 'mean', 'sqrt', 'rms', 'pos', 'neg', 'relu_pos', 'relu_neg'},
           default='sum'
        Mode to use for matrix reduction. NaNs are ignored in all modes.

        - 'sum'      : sum of values.
        - 'mean'     : mean of values.
        - 'sqrt'     : sum divided by sqrt(number of valid values).
        - 'rms'      : root mean square, sqrt(mean(x**2)).
        - 'pos'      : mean over strictly positive values only
                       (NaN if there are none).
        - 'neg'      : mean magnitude of strictly negative values,
                       i.e. -mean(x[x < 0]) >= 0 (NaN if there are none).
        - 'relu_pos' : mean of max(x, 0) over all valid values, i.e.
                       (fraction of positive values) * 'pos'. Equals 0
                       when there are no positive values.
        - 'relu_neg' : mean of max(-x, 0) over all valid values, i.e.
                       (fraction of negative values) * 'neg' >= 0.
                       Equals 0 when there are no negative values.

        'relu_pos' - 'relu_neg' == 'mean' exactly, and
        'relu_pos' + 'relu_neg' == mean(|x|).
    exclude: list, default=[]
        Labels dimension to exclude.
        Only suitable for parcellation-based reduction.

    Returns
    -------
    rmatrix : array-like
        Reduced matrix.
    """
    if nomenclature is not None:
        labels = list(sorted(nomenclature))
    else:
        labels = list(np.unique(parcellation))
    # Prepare reduced matrix acording to axis
    dim = len(labels) - len(exclude)
    if axis == 0:
        rmatrix = np.ones((dim, matrix.shape[1]))
    elif axis == 1:
        rmatrix = np.ones((matrix.shape[0], dim))
    else:
        rmatrix = np.ones((dim, dim))
    rmatrix *= np.nan  # Init to nan in case region is not in parcellation
    # Prepare args
    args = []
    i = 0
    for label in labels:
        if label not in exclude:
            indices = np.where(parcellation == int(label))[0]
            if indices.size != 0:
                args.append((matrix, rmatrix, i, indices, axis, mode))
            i += 1
    # Compute reduction
    with ThreadPool(nb_threads) as pool:
        pool.starmap(reduce_matrix_worker, args)
    return rmatrix


def reduce_label(matrix, parcellation, label, axis=None,
                 mode='sum'):
    indices = np.where(parcellation == int(label))[0]
    rdata = reduce_indices(matrix, indices, axis, mode)
    return rdata


def compute_mean_matrix(conf, phenotype, append=''):
    subjects = helpers.read_subjects(conf)
    nom = helpers.get_nomenclature(conf)
    first = True
    for subject in subjects:
        mat = inout.read_matrix(conf, phenotype, subject, append)
        if mat is not np.void:
            if first:
                nb_mat = np.ones_like(mat)
                nb_mat[np.isnan(mat)] = 0.
                mat[np.isnan(mat)] = 0.
                sum_mat = np.copy(mat)
                # nb = 1
                first = False
            else:
                if mat.shape == sum_mat.shape:
                    nb = np.ones_like(mat)
                    nb[np.isnan(mat)] = 0.
                    nb_mat += nb
                    mat[np.isnan(mat)] = 0.
                    sum_mat += mat
                    # nb += 1
    sum_mat /= nb_mat
    # Create volume matrix
    inout.write_matrix(conf, sum_mat, phenotype, 'mean', nom, append)


def adjust(matrix, result, feature):
    feat = np.sqrt(np.asarray(result.sort_values(by='label')[feature]))
    adjusted_mat = (matrix * feat).T * feat
    return adjusted_mat


def demean(mat):
    """
    (nsubjects, ntimepoints)
    """
    mean = np.nanmean(mat, axis=1, keepdims=True)
    std = np.nanstd(mat, axis=1, ddof=1, keepdims=True)
    return (mat - mean) / std


def outlier_mask(dataset, threshold=3.):
    """
    Description

    Parameters
    ----------
    param1 : type
        Description
    param2 : type
        Description

    Returns
    -------
    return1 : type
        Description
    """
    # Outliers inside a region
    zscore = (dataset - np.nanmean(dataset)) / np.nanstd(dataset)
    mask = (np.abs(zscore) > threshold)
    return mask


def normalizer(data):
    # data_sign = np.sign(data)
    # data_abs = np.abs(data)
    dataset = data.flatten()
    # Reject outliers
    mask = outlier_mask(dataset, threshold=3.)
    # Compute min-max normalization
    mi = np.nanmin(dataset[~mask])
    ma = np.nanmax(dataset[~mask])
    data = (data - mi) / (ma - mi)
    data[data < 0.] = 0.
    data[data > 1.] = 1.
    return data


def normalization(profiles, kind='spherical'):
    """
    Hyperspherical normalization. Handles scikit-learn normalizations and sum.
    """
    if profiles.ndim == 1:
        # One sample
        nprofiles = profiles.reshape(1, -1)
    if kind == 'spherical':
        nprofiles -= np.nanmean(profiles, axis=1).reshape(-1, 1)  # centering
        nprofiles = np.nan_to_num(nprofiles)  # handle nan values
        nprofiles = Normalizer(norm='l2').fit_transform(nprofiles)  # unit norm
    elif kind == 'sum':
        # profiles = np.nan_to_num(profiles, nan=1e-6)
        sum = np.nansum(profiles, axis=1)
        sum[sum == 0.] = 1e-6
        nprofiles = (profiles.T / sum).T
    elif kind == 'density':
        # Normalize columns to make densities
        sum = np.nansum(profiles, axis=0)
        sum[sum == 0.] = 1e-6
        nprofiles = profiles / sum
    elif kind == 'standard':
        scaler = StandardScaler()
        nprofiles = scaler.fit_transform(profiles)
    else:
        nprofiles = np.nan_to_num(profiles)
        nprofiles = Normalizer(norm=kind).fit_transform(nprofiles)
    return nprofiles


def dice_LR(parcellation, label1, label2):
    size1 = parcellation[parcellation == label1].size
    size2 = parcellation[parcellation == label2].size
    left, right = np.split(parcellation, 2)
    idx = np.where(left == label1)[0]
    inter = np.where(right[idx] == label2)[0].size
    score = 2 * inter / (size1 + size2)
    return score


# Contrasts
def KLdivergence(x, y):
    """
    Compute the Kullback-Leibler divergence between two multivariate samples.
    Obtained from https://gist.github.com/atabakd/ed0f7581f8510c8587bc2f41a094b518

    Parameters
    ----------
    x : 2D array (n,d)
    Samples from distribution P, which typically represents the true
    distribution.
    y : 2D array (m,d)
    Samples from distribution Q, which typically represents the approximate
    distribution.
    Returns
    -------
    out : float
    The estimated Kullback-Leibler divergence D(P||Q).
    References
    ----------
    Pérez-Cruz, F. Kullback-Leibler divergence estimation of
    continuous distributions IEEE International Symposium on Information
    Theory, 2008.
    """

    # Check the dimensions are consistent
    x = np.atleast_2d(x)
    y = np.atleast_2d(y)

    n, d = x.shape
    m, dy = y.shape

    assert (d == dy)

    # Build a KD tree representation of the samples and find the nearest
    # neighbour of each point in x.
    xtree = KDTree(x)
    ytree = KDTree(y)

    # Get the first two nearest neighbours for x, since the closest one is the
    # sample itself.
    r = xtree.query(x, k=2, eps=.01, p=2)[0][:, 1]
    s = ytree.query(x, k=1, eps=.01, p=2)[0]

    # There is a mistake in the paper. In Eq. 14, the right side misses a
    # negative sign on the first term of the right hand side.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        kl = -np.log(r/s).sum() * d / n + np.log(m / (n - 1.))
    return kl


def overlap(pdf1, pdf2):
    """
    Description

    Parameters
    ----------
    param1 : type
        Description
    param2 : type
        Description

    Returns
    -------
    return1 : type
        Description
    """
    pdf1 /= pdf1.sum()
    pdf2 /= pdf2.sum()
    y = np.min((pdf1, pdf2), axis=0)
    ovl = integrate.simpson(y)
    return abs(ovl)


def support(kdes):
    """
    Description

    Parameters
    ----------
    param1 : type
        Description
    param2 : type
        Description

    Returns
    -------
    return1 : type
        Description
    """
    mins = []
    maxs = []
    nbs = []
    dims = []
    for kde in kdes:
        dataset = kde.dataset
        # Mask outliers inside the dataset
        mask = outlier_mask(dataset, threshold=3)
        dataset = np.ma.MaskedArray(dataset,
                                    mask=mask)
        mins.append(np.ma.min(dataset, axis=1))
        maxs.append(np.ma.max(dataset, axis=1))
        nbs.append(kde.n)
        dims.append(dataset.shape[0])
    max_arr = np.concatenate([maxs], axis=1)
    min_arr = np.concatenate([mins], axis=1)
    # Compute support
    width = np.max(max_arr, axis=0) - np.min(min_arr, axis=0)
    lower = np.min(min_arr, axis=0) - 0.1 * width
    upper = np.max(max_arr, axis=0) + 0.1 * width
    nb = 1000  # nb points per dimension
    x = np.linspace(lower, upper, num=nb, axis=1)
    return x


def interpolation(dim, niter=5000, min_points=40, max_points=3000):
    """
    Description

    Parameters
    ----------
    param1 : type
        Description
    param2 : type
        Description

    Returns
    -------
    return1 : type
        Description
    """
    df = random_pdf_data(dim, niter, min_points, max_points)
    n = np.asarray(df['n'])
    ovls = np.asarray(df['ovl'])
    model = make_pipeline(SplineTransformer(n_knots=3, degree=2,
                                            extrapolation='linear'),
                          Ridge(alpha=1e-3))
    model.fit(n.reshape(-1, 1), ovls)
    return model


def random_pdf_data(dim, niter=5000, min_points=40, max_points=3000):
    """
    Description

    Parameters
    ----------
    param1 : type
        Description
    param2 : type
        Description

    Returns
    -------
    return1 : type
        Description
    """
    mean = np.zeros(dim)
    cov = np.diag(np.ones(dim))
    results = {'n': [], 'ovl': []}
    for k in range(niter):
        n = np.random.randint(min_points, max_points)
        m = int(min_points / 2)
        n1 = np.random.randint(m, n-(m-1))
        g1 = np.random.multivariate_normal(mean, cov, n1)
        g2 = np.random.multivariate_normal(mean, cov, n-n1)
        k1 = stats.gaussian_kde(g1.T)
        k2 = stats.gaussian_kde(g2.T)
        x = support([k1, k2])
        pdf1 = k1.pdf(x)
        pdf2 = k2.pdf(x)
        ovl = overlap(pdf1, pdf2)
        results['n'].append(n)
        results['ovl'].append(ovl)
    df = pd.DataFrame(data=results)
    df.sort_values(by='n', inplace=True)
    return df


def contrast(kde1, kde2, type='gcnr', interpolation=None):
    x = support([kde1, kde2])
    pdf1 = kde1.pdf(x)
    pdf2 = kde2.pdf(x)
    # Compute sums of PDFs
    s1 = pdf1.sum()
    s2 = pdf2.sum()
    if s1 == 0. or s2 == 0.:
        # Impossible to evaluate one PDF on the common support
        c = np.nan
    else:
        # Normalize PDFs
        pdf1 /= s1
        pdf2 /= s2
        random = 0.
        if type == 'mind':
            # KL divergence is not symmetric
            kl1 = max(0., special.kl_div(pdf1, pdf2).sum())
            kl2 = max(0., special.kl_div(pdf2, pdf1).sum())
            # Mind-based contrast
            c = 1 / (1 + kl1 + kl2)
        elif type == 'gcnr':
            # Compute overlap between the two PDFs
            ovl = overlap(pdf1, pdf2)
            # gCNR contrast
            c = (1 - ovl)
            if interpolation is not None:
                npoints = int(kde1.n + kde2.n)
                # Use interpolation
                random_ovl = float(interpolation.predict(
                    np.array(npoints).reshape(-1, 1)))
                random = 1 - random_ovl
                # Adjustment for random partitions
                c = max(0., (c - random) / (1 - random))
    return c


def remove_diagonal(A):
    """
    Description

    Parameters
    ----------
    param1 : type
        Description
    param2 : type
        Description

    Returns
    -------
    return1 : type
        Description
    """
    return A[~np.eye(A.shape[0], dtype=bool)].reshape(A.shape[0], -1)


def compute_contrast(kdes, type='gcnr', aggregates='mean', interpolation=None):
    """
    Handles multiple contrast: gCNR, KL-divergence, Wasserstein.
    """
    """
    Description

    Parameters
    ----------
    param1 : type
        Description
    param2 : type
        Description

    Returns
    -------
    return1 : type
        Description
    """
    # Compute weights:
    weights = np.zeros(len(kdes))
    for i in range(len(kdes)):
        weights[i] = kdes[i].n
    # Create distance matrix
    distances = np.zeros((len(kdes), len(kdes)))
    for i in range(len(kdes)):
        for j in range(i+1, len(kdes)):
            c = contrast(kdes[i], kdes[j], type, interpolation)
            distances[i, j] = c
            distances[j, i] = c
            # x = support([kdes[i], kdes[j]])
            # pdf1 = kdes[i].pdf(x)
            # pdf2 = kdes[j].pdf(x)
            # # Compute sums of PDFs
            # s1 = pdf1.sum()
            # s2 = pdf2.sum()
            # if s1 == 0. or s2 == 0.:
            #     # Impossible to evaluate one PDF on the common support
            #     distances[i, j] = np.nan
            #     distances[j, i] = np.nan
            # else:
            #     # Normalize PDFs
            #     pdf1 /= s1
            #     pdf2 /= s2
            #     random = 0.
            #     if type == 'mind':
            #         # KL divergence is not symmetric
            #         kl1 = max(0., special.kl_div(pdf1, pdf2).sum())
            #         kl2 = max(0., special.kl_div(pdf2, pdf1).sum())
            #         # Mind-based contrast
            #         c = 1 / (1 + kl1 + kl2)
            #     elif type == 'gcnr':
            #         # Compute overlap between the two PDFs
            #         ovl = overlap(pdf1, pdf2)
            #         # gCNR contrast
            #         c = (1 - ovl)
            #         if interpolation is not None:
            #             npoints = int(weights[i] + weights[j])
            #             # Use interpolation
            #             random_ovl = float(interpolation.predict(
            #                 np.array(npoints).reshape(-1, 1)))
            #             random = 1 - random_ovl
            #             # Adjustment for random partitions
            #             c = max(0., (c - random) / (1 - random))
            #    distances[i, j] = c
            #    distances[j, i] = c
    results = {}
    # TODO keep best aggregation method
    if aggregates == 'mean':
        d = remove_diagonal(distances)
        contrasts = np.nanmean(d, axis=1)
        mcontrasts = np.ma.MaskedArray(contrasts, mask=np.isnan(contrasts))
        results['mean'] = np.ma.average(mcontrasts)
        results['weighted'] = np.ma.average(mcontrasts, weights=weights)
    elif aggregates == 'min':
        d = remove_diagonal(distances)
        contrasts = np.nanmin(d, axis=1)
        results['mean'] = np.average(contrasts)
        results['weighted'] = np.average(contrasts, weights=weights)
    elif aggregates == 'weighted':
        sum_weights = np.nansum(weights) - np.copy(weights)
        d = remove_diagonal(distances * weights)
        contrasts = np.nansum(d, axis=1) / sum_weights
        mcontrasts = np.ma.MaskedArray(contrasts, mask=np.isnan(contrasts))
        results['mean'] = np.ma.average(mcontrasts)
        results['weighted'] = np.ma.average(mcontrasts, weights=weights)
    else:
        raise Exception('Wrong aggregating type for contrast')
    return results


# Homogeneity
def compute_homogeneity(profiles, mesh, metric='correlation',
                        aggregate='mean'):
    """
    nb_vertices = profiles.shape[0]
    aggregate over neighbouring vertices
    """
    nb_vertices = profiles.shape[0]
    homogeneity = np.zeros(nb_vertices)
    neighbors_graph = aims.SurfaceManip.surfaceNeighbours(mesh)
    if neighbors_graph is not None:
        for vertex in range(nb_vertices):
            patch = list(neighbors_graph[vertex])
            patch_profiles = profiles[patch, :]
            profile = profiles[vertex, :].reshape(1, -1)
            sim = pairwise_distances(profile, patch_profiles,
                                     metric=metric)
            if metric == 'correlation':
                sim = 1 - sim
            if np.isnan(sim).all():
                h = 0.
            else:
                if aggregate == 'mean':
                    h = np.nanmean(sim)
                elif aggregate == 'min':
                    h = np.nanmin(sim)
                elif aggregate == 'max':
                    h = np.nanmax(sim)
                else:
                    raise Exception('Aggregation type not handled')
            homogeneity[vertex] = h
    return homogeneity


def compute_geometry(profiles, mesh):
    h = compute_homogeneity(profiles, mesh,
                            metric='correlation',
                            aggregate='min')
    norm = np.linalg.norm(np.nan_to_num(profiles), axis=1)
    return norm, h


def compute_parcel_homogeneity(profiles, parcellation):
    homogeneity = {}
    labels = np.unique(parcellation)
    for label in labels:
        sim = 1 - pairwise_distances(profiles[parcellation == label],
                                     metric='correlation')[0]
        homogeneity[label] = sim
    return homogeneity


def compute_dissimilarity(profiles, parcellation, mean_profiles, metric='cosine'):
    labels = np.unique(parcellation)
    inter = np.nanmean(pairwise_distances(mean_profiles, metric=metric), axis=1)
    inter_areal = np.zeros_like(parcellation, dtype=np.float)
    intra_areal = np.zeros_like(parcellation, dtype=np.float)
    for i, label in enumerate(labels):
        dist = pairwise_distances(profiles[parcellation == label],
                                  mean_profiles[i].reshape(1, -1),
                                  metric=metric).mean()
        intra_areal[parcellation == label] = dist
        inter_areal[parcellation == label] = inter[i]
    return intra_areal, inter_areal


def compute_dissimilarityV0(profiles, parcellation, mean_profiles, metric='cosine'):
    labels = np.unique(parcellation)
    # Mean distance to all other areal mean profiles
    distances = pairwise_distances(mean_profiles, metric=metric,
                                   ensure_all_finite='allow-nan')
    inter = np.nanmean(distances, axis=1)
    intra_areal = np.zeros(len(parcellation), dtype=float)
    intra_areal_parcel = np.zeros(len(parcellation), dtype=float)
    inter_areal = np.zeros(len(parcellation), dtype=float)
    for i, label in enumerate(labels):
        mask = parcellation == label
        # Mean distance of each profile to its areal mean
        dist = pairwise_distances(
            profiles[mask],
            mean_profiles[i].reshape(1, -1),
            metric=metric,
            ensure_all_finite='allow-nan',
        ).ravel()
        intra_areal[mask] = dist
        intra_areal_parcel[mask] = dist.mean()
        inter_areal[mask] = inter[i]
    return intra_areal, intra_areal_parcel, inter_areal


def compute_dissimilarity(profiles, parcellation, mean_profiles,
                          metric='cosine', labels=None, exclude=None):
    labels = np.unique(parcellation) if None else labels
    exclude = [] if exclude is None else exclude

    # Parcels to include
    valid = ~np.isin(labels, exclude)

    # Check parcel means
    valid &= np.isfinite(mean_profiles).all(axis=1)
    if metric == 'cosine':
        valid &= np.linalg.norm(mean_profiles, axis=1) > 0

    intra_areal = np.full(len(parcellation), np.nan)
    intra_areal_parcel = np.full(len(parcellation), np.nan)
    inter_areal = np.full(len(parcellation), np.nan)

    # Inter-parcel dissimilarity
    distances = pairwise_distances(
        mean_profiles[valid], metric=metric
    )
    np.fill_diagonal(distances, np.nan)

    inter = np.full(len(labels), np.nan)
    inter[valid] = np.nanmean(distances, axis=1)

    # Intra-parcel dissimilarity
    for i, label in enumerate(labels):
        if not valid[i]:
            continue

        mask = parcellation == label
        parcel_profiles = profiles[mask]

        valid_profiles = np.isfinite(parcel_profiles).all(axis=1)
        if metric == 'cosine':
            valid_profiles &= np.linalg.norm(parcel_profiles, axis=1) > 0

        if not valid_profiles.any():
            continue

        dist = pairwise_distances(
            parcel_profiles[valid_profiles],
            mean_profiles[i].reshape(1, -1),
            metric=metric
        ).ravel()

        indices = np.flatnonzero(mask)[valid_profiles]
        intra_areal[indices] = dist
        intra_areal_parcel[mask] = dist.mean()
        inter_areal[mask] = inter[i]

    return intra_areal, intra_areal_parcel, inter_areal

# Kernel
def vmf_kernel(X, Y, kappa=1.0):
    """
    Von Mises-Fisher kernel.

    Parameters:
    X, Y: Arrays of unit vectors (shape: [n_samples, n_features])
    kappa: Concentration parameter (float)

    Returns:
    Kernel matrix (shape: [n_samples_X, n_samples_Y])
    """
    # Ensure inputs are unit vectors
    X = X / np.linalg.norm(X, axis=1, keepdims=True)
    Y = Y / np.linalg.norm(Y, axis=1, keepdims=True)
    return np.exp(kappa * np.dot(X, Y.T))

# Surface features
def get_surface_features(mesh, parcellation):
    """
    Loads surface features given a mesh and a parcellation using aims.

    Parameters
    ----------
    mesh : aims.AimsTimeSurface_3
        The aims mesh of the subject.
    parcellation : array-like
        The parcellation of the subject.

    Returns
    -------
    tfeat : dict
        The result dictionnary containing surface data features.
    """
    # Get parcellation texture to numpy array
    # Convert to TimeTexture_S16 to prevent error
    t = parcellation.astype(np.int16)
    tex = aims.TimeTexture(t)
    # Get surface features
    tfeat = aims.texturetools.parcels_surface_features(
        mesh, tex, tex_index=0, as_csv_table=False)
    return tfeat


def correlation_profiles(data, mask, landmarks, chunk_size=4096):
    """
    Compute Pearson correlations between masked vertices
    and landmark vertices.

    Returns
    -------
    profiles : (n_vertices, n_landmarks), float32
    """

    data = np.asarray(data, dtype=np.float32)
    np.nan_to_num(data, copy=False, nan=0., posinf=0., neginf=0.)

    mask = np.asarray(mask, dtype=bool)

    n_vertices = data.shape[0]
    n_landmarks = landmarks[landmarks].size

    # Normalize landmarks
    T = data[landmarks].copy()
    T -= T.mean(axis=1, keepdims=True)

    T_norm = np.linalg.norm(T, axis=1, keepdims=True)
    T_norm[T_norm < 1e-12] = np.inf
    T /= T_norm

    del T_norm

    # Allocate output
    profiles = np.zeros(
        (n_vertices, n_landmarks),
        dtype=np.float32
    )

    mask_idx = np.flatnonzero(mask)

    # Process chunks
    for start in range(0, len(mask_idx), chunk_size):

        idx = mask_idx[start:start + chunk_size]

        X = data[idx].copy()
        X -= X.mean(axis=1, keepdims=True)

        X_norm = np.linalg.norm(X, axis=1, keepdims=True)
        X_norm[X_norm < 1e-12] = np.inf
        X /= X_norm

        profiles[idx] = X @ T.T

        del X, X_norm

    np.clip(profiles, -1., 1., out=profiles)

    # Release large input data
    del data, T, mask_idx
    gc.collect()

    return profiles


def nystrom_features(C, W, tol=1e-6):
    W = 0.5 * (np.asarray(W, dtype=np.float64) + np.asarray(W, dtype=np.float64).T)
    lam, V = np.linalg.eigh(W)
    order = np.argsort(lam)[::-1]  # Highest eigenvals in first columns
    lam, V = lam[order], V[:, order]

    # Safety checks
    if lam[0] <= 0:
        raise ValueError("W has no positive eigenvalues.")
    if lam[-1] < -tol * lam[0]:
        raise ValueError(
            "W is not positive semidefinite: "
            f"minimum eigenvalue = {lam[-1]}"
        )

    keep = lam > tol * lam[0]
    W_inv_sqrt = V[:, keep] / np.sqrt(lam[keep])  # m x r projection, W^(-1/2) on the kept subspace
    Z = np.asarray(C, dtype=np.float64) @ W_inv_sqrt
    return Z, W_inv_sqrt


def nystrom_inverse(W, tol=1e-6):
    W = 0.5 * (np.asarray(W, dtype=np.float64) + np.asarray(W, dtype=np.float64).T)
    lam, V = np.linalg.eigh(W)
    order = np.argsort(lam)[::-1]  # Highest eigenvals in first columns
    lam, V = lam[order], V[:, order]

    # Safety checks
    if lam[0] <= 0:
        raise ValueError("W has no positive eigenvalues.")
    if lam[-1] < -tol * lam[0]:
        raise ValueError(
            "W is not positive semidefinite: "
            f"minimum eigenvalue = {lam[-1]}"
        )

    keep = lam > tol * lam[0]
    W_inv_sqrt = V[:, keep] / np.sqrt(lam[keep])  # m x r projection, W^(-1/2) on the kept subspace
    return W_inv_sqrt


def nystrom_features_denoised(C, W, var=0.99, return_rank=False):
    """
    Nyström features keeping the leading eigen-directions of W that
    explain `var` of its total variance (0 < var <= 1).
    """
    W = np.asarray(W, dtype=np.float64)
    W = 0.5 * (W + W.T)
    lam, V = np.linalg.eigh(W)
    order = np.argsort(lam)[::-1]
    lam, V = lam[order], V[:, order]

    # Negative eigenvalues (non-PSD W) carry no usable variance
    lam_pos = np.clip(lam, 0.0, None)
    ratio = np.cumsum(lam_pos) / lam_pos.sum()
    r = int(np.searchsorted(ratio, var) + 1)
    r = min(r, int((lam > 0).sum()))          # never keep a non-positive one

    W_inv_sqrt = V[:, :r] / np.sqrt(lam[:r])           # m x r
    Z = np.asarray(C, dtype=np.float64) @ W_inv_sqrt
    if return_rank:
        return Z, W_inv_sqrt, r, ratio[r - 1]
    else:
        return Z, W_inv_sqrt


def kernel_from_relu(pos, neg, alpha=1.0):
    """
    Kernel between subjects from relu-pooled Nystrom features.

    Parameters
    ----------
    pos, neg : array-like, shape (n_subjects, n_features)
        'relu_pos' and 'relu_neg' pooled features, in the same Nystrom
        basis for all subjects. For several regions, flatten them to
        (n_subjects, n_regions * m): the kernel is then the sum of
        the per-region kernels. pos, neg >= 0.
    alpha : float in [-1, 1], default=1.0
        Weight of the cross-sign terms. 1 gives the mean-pooled kernel,
        0 keeps only same-sign terms. alpha=-1: kernel of mean |x|.

    Returns
    -------
    K : array-like, shape (n_subjects, n_subjects)
        Positive semi-definite kernel.
    """
    if not -1.0 <= alpha <= 1.0:
        raise ValueError('alpha must lie in [-1, 1] to keep K PSD.')
    cross = pos @ neg.T
    return pos @ pos.T + neg @ neg.T - alpha * (cross + cross.T)
