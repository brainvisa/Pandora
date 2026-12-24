"""
This module extracts various phenotypes given a parcellation scheme.
"""
import os
from multiprocessing.pool import ThreadPool
import time
import numpy as np
import pandas as pd
from multiprocessing import Pool, cpu_count, Manager
from scipy import stats
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.pipeline import make_pipeline
from sklearn.metrics import calinski_harabasz_score
from sklearn.metrics import davies_bouldin_score
from pandora.core import helpers
from pandora.core import config
from pandora.core import inout
from pandora.core import processing


# Empty data definition
def empty_results(dim=1):
    """
    Creates empty results dictionnary according for further use.
    Returns results dictionnary with keys: ('IID', 'label', 'mean', 'std',
    'sample_size', 'sem', 'cv', 'snr').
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
    if dim == 1:
        results = {'IID': [], 'label': [], 'sample_size': [],
                   'mean': [], 'std': [], 'sem': [], 'snr': []}
    else:
        results = {'IID': [], 'label': [], 'sample_size': [], 'rho': []}
        for i in range(dim):
            for key in ['mean', 'std', 'sem']:
                results[f'{key}_{i}'] = []
    return results


def empty_scores():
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
    return {'IID': [], 'ch': [], 'db': []}


def select_data(tab, where=None, anatomical=True):
    """
    Conditions applied to select relevant data.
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
    conditions = []
    if where is not None:
        conditions.append(np.tile(where, (tab.shape[1], 1)).T)
    # Remove nan and inf
    conditions.append(np.isfinite(tab))
    if anatomical:
        # Remove null and negative values as anatomically implausible
        conditions.append(tab > 0.)
    # Compute boolean results
    bool_mat = np.concatenate(conditions, axis=1)
    bool_tab = bool_mat.all(axis=1)
    return bool_tab


# PCA handling
def compute_pca(data, cum_variance=.95):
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
    # scaler = StandardScaler().fit(data[select_data(data)])
    # standard_data = scaler.transform(data[select_data(data)])
    # pca = PCA(cum_variance).fit(standard_data)
    pca = make_pipeline(StandardScaler(), PCA(cum_variance))
    pca.fit(data[select_data(data)])
    return pca


def get_pca_data(conf, phenotype, nb_subjects=100):
    pname = helpers.get_name(phenotype)
    dir = os.path.join(conf['save_dir'], 'utils')
    path = os.path.join(dir, f'{pname}_pca_data.npy')
    if os.path.exists(path):
        pca_data = np.load(path)
    else:
        r_subjects = helpers.read_subjects(conf, 'discovery')
        if r_subjects == []:
            subjects = helpers.read_subjects(conf, 'default')
            r_subjects = np.random.choice(subjects, nb_subjects, replace=False)
        pca_subjects = []
        pca_list = []
        for subject in r_subjects:
            data = get_data(conf, phenotype, subject)
            if not inout.is_empty(data):
                # if pca_data is None:
                #     pca_data = data
                # else:
                #     pca_data += data
                pca_list.append(data)
                pca_subjects.append(subject)
        pca_data = np.nanmean(pca_list, axis=0)
        os.makedirs(dir, exist_ok=True)
        np.save(path, pca_data)
        with open(os.path.join(dir, f'{pname}_pca_subjects.txt'), 'w') as file:
            file.write(repr(pca_subjects))
    return pca_data


def load_pca(conf, phenotype, cum_variance=.95):
    data = get_pca_data(conf, phenotype)
    pca = compute_pca(data, cum_variance)
    return pca


def apply_pca(pca, data, select_data=False):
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
    # return pca[0].transform(pca[1].transform(data))
    if select_data:
        data = data[select_data(data)]
    return pca.transform(data)


# Extraction functions
def extract(phenotype_tab, parcellation, subject='default',
            nomenclature=None, exclude=[], min_sample_size=2,
            pca=None, mode='stats'):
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
    if inout.is_empty(phenotype_tab):
        return pd.DataFrame()
    if pca is not None:
        dim = pca['pca'].n_components_
    else:
        dim = phenotype_tab.shape[1]
    if nomenclature is not None:
        labels = list(sorted(nomenclature))
    else:
        labels = list(sorted(np.unique(parcellation)))
    results = empty_results(dim=dim)
    rmatrix = np.nan * np.ones((len(labels), dim))
    for i, label in enumerate(labels):
        # Get useful data
        where = (parcellation == label)
        data = phenotype_tab[select_data(phenotype_tab, where)]
        sample_size = data.shape[0]
        # Compute statistics
        if label in exclude or (sample_size < min_sample_size):
            mean = np.ones(dim) * np.nan
            std = np.ones(dim) * np.nan
            sem = np.ones(dim) * np.nan
            snr = np.ones(dim) * np.nan
            rho = np.nan
        else:
            if pca is not None:
                # data = pca[0].transform(pca[1].transform(data))
                data = apply_pca(pca, data)
            mean = np.mean(data, axis=0)
            if mode == 'profile':
                # Fill reduced matrix
                rmatrix[i, :] = mean
            elif mode == 'stats':
                std = np.std(data, axis=0, ddof=1)
                sem = std / np.sqrt(sample_size)
                if dim == 1 and std[0] != 0.:
                    snr = mean / std
                elif dim > 1:
                    # Compute pairwise pearson correlation across vertices
                    with np.errstate(divide="ignore", invalid="ignore"):
                        corr_mat = np.corrcoef(data)
                        np.fill_diagonal(corr_mat, np.nan)
                        rho = np.nanmean(corr_mat)
                else:
                    snr = np.ones(dim) * np.nan
        if mode == 'stats':
            # Append results
            results['IID'].append(subject)
            results['label'].append(label)
            results['sample_size'].append(sample_size)
            if dim == 1:
                results['mean'].append(mean[0])
                results['std'].append(std[0])
                results['sem'].append(sem[0])
                results['snr'].append(snr[0])
            else:
                results['rho'].append(rho)
                for i in range(dim):
                    results[f'mean_{i}'].append(mean[i])
                    results[f'std_{i}'].append(std[i])
                    results[f'sem_{i}'].append(sem[i])
    # TODO merge and write rmatrix on disk
    if mode == 'profile':
        return rmatrix
    elif mode == 'stats':
        return pd.DataFrame(data=results)


@DeprecationWarning
def extract_surface(mesh, parcellation, subject):
    """
    Extracts surface features given the individual mesh and parcellation.
    Returns results dictionnary: results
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
    # TODO implement exclude
    results = empty_results('surface')
    # Load data
    tfeat = processing.get_surface_features(mesh, parcellation)
    labels = list(tfeat['areas'].keys())
    # Reformat results
    results['IID'] = [subject for i in range(len(labels))]
    results['label'] = labels
    results['area'] = list(tfeat['areas'].values())
    results['length'] = list(tfeat['lengths'].values())
    # Extract number of vertices
    vertices = []
    for label in labels:
        vertices.append(parcellation[parcellation == label].size)
    results['sample_size'] = vertices
    return results


@DeprecationWarning
def extract_old(phenotype, data, parcellation, subject, exclude=[], pca=None):
    """
    Function to use the right extraction method according to phenotype.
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
    if inout.is_empty(data, phenotype):
        return pd.DataFrame()
    else:
        results = extract(data, parcellation, subject=subject,
                          exclude=exclude, pca=pca)
    return pd.DataFrame(data=results)


# Clustering scores
def scores(phenotype_tab, parcellation, subject='default',
           exclude=[]):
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
    labels = list(sorted(np.unique(parcellation)))
    results = empty_scores()
    # Get useful data
    where = ~np.isin(parcellation, exclude)
    bool_tab = select_data(phenotype_tab, where)
    data = phenotype_tab[bool_tab]
    labels = parcellation[bool_tab]
    # Compute scores
    if np.unique(labels).size > 1:
        ch = calinski_harabasz_score(data, labels)
        db = davies_bouldin_score(data, labels)
    else:
        ch, db = np.nan, np.nan
    # Append results
    results['IID'].append(subject)
    results['ch'].append(ch)
    results['db'].append(db)
    return pd.DataFrame(data=results)


# Estimation functions
def estimate(phenotype_tab, parcellation,
             min_sample_size=30, exclude=[], pca=None):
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
    if inout.is_empty(phenotype_tab):
        return {}
    labels = list(sorted(np.unique(parcellation)))
    for label in exclude:
        if label in labels:
            labels.remove(label)
    results = {}
    for label in labels:
        where = (parcellation == label)
        data = phenotype_tab[select_data(phenotype_tab, where)]
        if data.shape[0] >= min_sample_size:
            if pca is not None:
                # data = pca[0].transform(pca[1].transform(data))
                data = apply_pca(pca, data)
            # Compute KDE estimation
            kde = stats.gaussian_kde(data.T)  # ndims, ndata
            results[label] = kde
    return results


# def estimate_old(phenotype, data, parcellation,
#              min_sample_size=30, exclude=[], pca=None):
#     """
#     Function to use the right extraction method according to phenotype.
#     """
#     """
#     Description

#     Parameters
#     ----------
#     param1 : type
#         Description
#     param2 : type
#         Description

#     Returns
#     -------
#     return1 : type
#         Description
#     """
#     if inout.is_empty(data, phenotype):
#         return {}
#     else:
#         results = estimate_phenotype(data, parcellation,
#                                      min_sample_size, exclude, pca)
#     return results


def get_data(conf, phenotype, subject, debug=False):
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
    # Multimodal
    if type(phenotype) is list:
        datalist = []
        for p in phenotype:
            if ('shared_preloaded' in globals() and
                    shared_preloaded[p] is not None and
                    subject in shared_preloaded[p]):
                # Get the tab values of the subject
                datalist.append(shared_preloaded[p][subject])
            else:
                # Default processing
                path = helpers.get_phenotype_path(conf, p)
                data = inout.load(path, p, subject, debug)
                if inout.is_empty(data):
                    return data
                else:
                    datalist.append(data)
        data = np.concatenate(datalist, axis=1)
    # Unimodal
    else:
        if ('shared_preloaded' in globals() and
                shared_preloaded[phenotype] is not None and
                subject in shared_preloaded[phenotype]):
            # Get the tab values of the subject
            data = shared_preloaded[phenotype][subject]
        else:
            # Default processing
            path = helpers.get_phenotype_path(conf, phenotype)
            data = inout.load(path, phenotype, subject, debug)
    return data


def compute_connectome(phenotype_tab, parcellation,
                       nomenclature=None, exclude=[], min_sample_size=2,
                       pca=None, nb_threads=6):
    """MIND: https://github.com/isebenius/MIND"""
    if nomenclature is not None:
        labels = list(sorted(nomenclature))
    else:
        labels = list(sorted(np.unique(parcellation)))
    connectome = np.nan * np.zeros((len(labels), len(labels)))
    if inout.is_empty(phenotype_tab):
        return connectome
    args = []
    for i in range(len(labels)):
        for j in range(i+1, len(labels)):
            if labels[i] not in exclude and labels[j] not in exclude:
                args.append([phenotype_tab, parcellation, labels, i, j,
                            connectome, min_sample_size, pca])
    with ThreadPool(nb_threads) as pool:
        pool.starmap(connectome_worker, args)
    np.fill_diagonal(connectome, 1.)
    return connectome


def connectome_worker(phenotype_tab, parcellation, labels, i, j, connectome,
                      min_sample_size=2, pca=None):
    # First label
    label1 = labels[i]
    where = (parcellation == label1)
    data1 = phenotype_tab[select_data(phenotype_tab, where)]
    sample_size1 = data1.shape[0]
    # Second label
    label2 = labels[j]
    where = (parcellation == label2)
    data2 = phenotype_tab[select_data(phenotype_tab, where)]
    sample_size2 = data2.shape[0]
    if (sample_size1 >= min_sample_size and sample_size2 >= min_sample_size):
        if pca is not None:
            # data1 = pca[0].transform(pca[1].transform(data1))
            # data2 = pca[0].transform(pca[1].transform(data2))
            data1 = apply_pca(pca, data1)
            data2 = apply_pca(pca, data2)
        # Mind score
        kl1 = max(1e-10, processing.KLdivergence(data1, data2))
        kl2 = max(1e-10, processing.KLdivergence(data2, data1))
        score = min(1., 1 / (kl1 + kl2))
        connectome[i, j] = score
        connectome[j, i] = score


# # TODO: optimize
# def compute_matrix(kdes, nomenclature=None, exclude=[],
#                    type='gcnr', interpolation=None, nb_threads=os.cpu_count()):
#     if nomenclature is not None:
#         labels = sorted(list(nomenclature))
#     else:
#         labels = sorted(list(kdes.keys()))
#     n = len(labels)
#     matrix = np.zeros((n, n))
#     indices = range(int(n * (n-1) / 2))
#     with ThreadPool(nb_threads) as pool:
#         # Freeze args
#         pworker = partial(worker, kdes=kdes, labels=labels, matrix=matrix,
#                           exclude=exclude, type=type,
#                           interpolation=interpolation)
#         pool.map(pworker, indices)
#     np.fill_diagonal(matrix, 1.0)
#     return matrix


# def worker(k, kdes, labels, matrix, exclude=[], type='gcnr',
#            interpolation=None):
#     t = time.time()
#     indices = np.triu_indices(matrix.shape[0], k=1)
#     i = indices[0][k]
#     j = indices[1][k]
#     if i in exclude or j in exclude:
#         similarity = np.nan
#     elif labels[i] not in kdes or labels[j] not in kdes:
#         similarity = np.nan
#     else:
#         c = contrasts.contrast(kdes[i], kdes[j], type, interpolation)
#         similarity = 1 - c
#     matrix[i, j] = similarity
#     matrix[j, i] = similarity
#     print(k, time.time() - t)


# Process definition
def process(conf, phenotype, subject, data, get_connectome=True,
            parcellation=None, nb_threads=6):
    phenotype_name = helpers.get_name(phenotype)
    exclude = helpers.get_exclude_labels(conf)
    nom = helpers.get_nomenclature(conf)
    min_sample_size = helpers.get_min_sample_size(conf)
    if parcellation is None:
        parcellation = inout.load_parcellation(conf, subject)
    if not inout.is_empty(parcellation):
        # Handle pca
        if type(phenotype) is list:
            # TODO chose between computing pca for each subject
            # or load a precomputed pca
            # pca = compute_pca(data)
            pca = load_pca(conf, phenotype)
        else:
            pca = None
        # Extract phenotype
        result = extract(data, parcellation, subject, nom,
                         exclude, min_sample_size, pca, mode='stats')
        if get_connectome:
            # Compute connectome and adjust it
            connectome = compute_connectome(data, parcellation, nom, exclude,
                                            min_sample_size, pca,
                                            nb_threads)
            # adjusted = processing.adjust(connectome, result, 'rho')
            # Write connectome and adjusted connectome matrices
            inout.write_matrix(conf, connectome, phenotype_name, subject,
                               nom, '_connectome')
            # inout.write_matrix(conf, adjusted, phenotype_name, subject,
            #                    nom, '_connectome_adjusted')
        return result
    else:
        return pd.DataFrame()


# Running functions
def srun(conf, phenotype,
        get_connectome=True, estimate_pdf=False, compute_scores=False,
        verbose=False, debug=False):
    """
    Extracts phenotypes given the configuration provided.
    If matrices are given they will be used for extraction.
    Writes result as csv.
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
    t = time.time()
    nb_threads = int(os.environ.get("OMP_NUM_THREADS",
                                    int(os.cpu_count())))
    phenotype_name = helpers.get_name(phenotype)
    # Open subjects
    subjects = helpers.read_subjects(conf)
    results, score_results = [], []
    pdf = {}
    parcellation = None
    for subject in subjects:
        parcellation = inout.load_parcellation(conf, subject)
        data = get_data(conf, phenotype, subject, debug)
        if not inout.is_empty(data):
            result = process(conf, phenotype, subject, data, get_connectome,
                             parcellation, nb_threads)
            results.append(result)
        # if parc is not np.void:
        #     data = get_data(conf, phenotype, subject)
        #     # Handle pca
        #     if type(phenotype) is list:
        #         pca = compute_pca(data)
        #     else:
        #         pca = None
        #     # Extract phenotype
        #     result = extract(data, parc, subject, nom,
        #                      exclude, min_sample_size, pca)
        #     results.append(result)
        #     if get_connectome:
        #         # Compute connectome and adjust it
        #         connectome = compute_connectome(data, parc, nom, exclude,
        #                                         min_sample_size, pca,
        #                                         nb_threads)
        #         adjusted = processing.adjust(connectome, result, 'rho')
        #         # Write connectome and adjusted connectome matrices
        #         inout.write_matrix(conf, connectome, phenotype_name, subject,
        #                            nom, '_connectome')
        #         inout.write_matrix(conf, adjusted, phenotype_name, subject,
        #                            nom, '_connectome_adjusted')
            # # Estimate PDF
            # if estimate_pdf:
            #     pdf_results = estimate(data, parcellation, min_sample_size,
            #                            exclude, pca)
            #     pdf[subject] = pdf_results
            # # Compute clustering scores
            # if compute_scores:
            #     score_result = scores(data, parcellation, subject, exclude)
            #     score_results.append(score_result)
    # Write
    if results != []:
        df = pd.concat(results).sort_values(by=['IID', 'label'])
        helpers.write(conf, phenotype_name, df, 'csv')
        if get_connectome:
            # Compute mean connectivity matrix
            processing.compute_mean_matrix(conf, phenotype_name, '_connectome')
            # processing.compute_mean_matrix(conf, phenotype_name,
            #                                '_connectome_adjusted')
    # if estimate_pdf:
    #     helpers.write(conf, phenotype_name, pdf, 'pickle')
    # if compute_scores and score_results != []:
    #     df = pd.concat(score_results).sort_values(by=['IID'])
    #     helpers.write(conf, phenotype_name, df, 'scores')
    if verbose:
        print('[%s, %s] Duration:' % (conf['name'], phenotype),
              time.time() - t)


def run_worker(conf, phenotype, subject, results, get_connectome=True,
                nb_threads=6, verbose=False, debug=False):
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
    t = time.time()
    # Handle multimodal phenotype
    name = conf['name']
    phenotype_name = helpers.get_name(phenotype)
    parcellation = None
    data = get_data(conf, phenotype, subject, debug)
    if not inout.is_empty(data):
        result = process(conf, phenotype, subject, data, get_connectome,
                         parcellation, nb_threads)
        results[name][phenotype_name].append(result)
    # if parc is not np.void:
    #     data = get_data(conf, phenotype, subject)
    #     # Handle pca
    #     if type(phenotype) is list:
    #         pca = compute_pca(data)
    #     else:
    #         pca = None
    #     # if first:
    #     #     interp = contrasts.interpolation(dim, 5000)
    #     #     first = False
    #     # Extract phenotype
    #     t = time.time()
    #     result = extract(data, parc, subject, nom,
    #                      exclude, min_sample_size, pca)
    #     # Compute connectome and adjust it
    #     connectome = compute_connectome(data, parc, nom, exclude,
    #                                     min_sample_size, pca,
    #                                     nb_threads)
    #     adjusted = processing.adjust(connectome, result, 'rho')
    #     # Write connectome and adjusted connectome matrices
    #     inout.write_matrix(conf, connectome, phenotype_name, subject,
    #                        nom, '_connectome')
    #     inout.write_matrix(conf, adjusted, phenotype_name, subject,
    #                        nom, '_connectome_adjusted')
    #     # # Estimate PDF
    #     # if estimate_pdf:
    #     #     pdf_results = estimate(phenotype_name, data, parc,
    #     #                            min_sample_size,
    #     #                            exclude, pca)
    #     #     pdfs[conf['name']][subject] = pdf_results
    #     #     ty = 'gcnr_adjusted'
    #     #     matrix = compute_matrix(pdf_results,
    #     #                             nom, exclude, ty, interp,
    #     #                             nb_threads)
    #     #     inout.write_matrix(conf, matrix, phenotype_name, subject,
    #     #                        nom, append=ty)
    if verbose:
        print(f'[{name}, {phenotype_name}, {subject}] Duration:',
              time.time() - t)


def run(confs, phenotypes, nb_processes=int(cpu_count() / 6),
         preloading=True, get_connectome=True,
         subjects=None, verbose=False, debug=False):
    """
    Parallelization on subjects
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
    subjects = helpers.read_subjects(confs[0]) if subjects is None else subjects
    # subjects = np.random.choice(subjects, size=100,
    #                             replace=True)
    nb_threads = int(os.environ.get("OMP_NUM_THREADS",
                                    int(os.cpu_count() / nb_processes)))
    if verbose:
        t = time.time()
        print('Parcellations:', set([c['name'] for c in confs]))
        print('Phenotypes:', phenotypes)
        print('Get connectome:', get_connectome)
        print('Preloading mode:', preloading)
        print('Number of processes:', nb_processes)
        print('Number of threads by process:', nb_threads)
    # Init data according to preloading mode
    t = time.time()
    preloaded_dict = {}
    for phenotype in phenotypes:
        if type(phenotype) is list:  # multimodal
            for p in phenotype:
                if not preloading:
                    preloaded_dict[p] = None
                elif p not in preloaded_dict:
                    preloaded = inout.preload(confs[0], p,
                                              nb_processes, debug)
                    preloaded_dict[p] = preloaded
        else:
            if not preloading:
                preloaded_dict[phenotype] = None
            elif phenotype not in preloaded_dict:
                preloaded = inout.preload(confs[0], phenotype,
                                          nb_processes, debug)
                preloaded_dict[phenotype] = preloaded
    if verbose and preloading:
        print('Preloading duration:', time.time() - t)
    results = {}
    with Manager() as manager:
        for conf in confs:
            # Init results
            results[conf['name']] = {}
            for phenotype in phenotypes:
                pname = helpers.get_name(phenotype)
                results[conf['name']][pname] = manager.list()
        args = []
        for conf in confs:
            for phenotype in phenotypes:
                pname = helpers.get_name(phenotype)
                for subject in subjects:
                    args.append((conf, phenotype, subject, results,
                                get_connectome, nb_threads, verbose, debug))

        # Define initialization pool
        def init(dict):
            global shared_preloaded
            shared_preloaded = dict

        # Error callback
        def custom_error_callback(error):
            print('[ERROR]', f'{type(error).__name__}:', error)

        # Launch pool
        with Pool(nb_processes, init, (preloaded_dict,)) as pool:
            result = pool.starmap_async(run_worker, args,
                                        error_callback=custom_error_callback)
            result.wait()
            if result.ready():
                if result.successful():
                    print('[SUCCESS]')
                else:
                    if debug:
                        result.get()
                    else:
                        print('[ERROR]')
        # Write results
        for conf in confs:
            for phenotype in phenotypes:
                # Write csv
                pname = helpers.get_name(phenotype)
                res = list(results[conf['name']][pname])
                df = pd.concat(res).sort_values(by=['IID', 'label'])
                helpers.write(conf, pname, df, 'csv')
                # if get_connectome:
                #     # Compute mean connectivity matrix
                #     processing.compute_mean_matrix(conf, pname, '_connectome')
                    # processing.compute_mean_matrix(conf, pname,
                    #                                '_connectome_adjusted')
    if verbose:
        print('Architecture pipeline duration:', time.time() - t)


def run_old(confs, phenotypes, nb_processes=None, preloading=True,
             get_connectome=True, estimate_pdf=False, compute_scores=False,
             verbose=False, debug=False):
    """
    Launches parallel runs using a pool.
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
    # Handles max number of processes in pool
    if nb_processes is None:
        if verbose:
            print('Pool sizes defaulting to half CPUs')
        max_pool_preloading = int(cpu_count() / 2)
        max_pool_running = int(cpu_count() / 2)
    elif isinstance(nb_processes, int):
        max_pool_preloading = nb_processes
        max_pool_running = nb_processes
    else:
        max_pool_preloading = nb_processes[0]
        max_pool_running = nb_processes[1]
    if verbose:
        parcellations = set([c['name'] for c in confs])
        print('Parcellations:', parcellations)
        print('Phenotypes:', phenotypes)
        print('Preloading mode:', preloading)
        if preloading:
            print('Pool sizes preloading/running:',
                  f'{max_pool_preloading} / {max_pool_running}')
        else:
            print(f'Pool size: {max_pool_running}')
        print('Extract phenotype:', get_connectome)
        print('Estimate PDF:', estimate_pdf)
        print('Compute clustering scores:', compute_scores)
    # Init data according to preloading mode
    t = time.time()
    preloaded_dict = {}
    # for phenotype in phenotypes:
    #     if not preloading or phenotype in ['surface']:
    #         preloaded_dict[phenotype] = None
    #     elif type(phenotype) is list:  # multimodal
    #         for p in phenotype:
    #             if p not in preloaded_dict:
    #                 preloaded = inout.preload(confs[0], p,
    #                                           max_pool_preloading)
    #                 preloaded_dict[p] = preloaded
    #     elif phenotype not in preloaded_dict:
    #         preloaded = inout.preload(confs[0], phenotype,
    #                                   max_pool_preloading)
    #         preloaded_dict[phenotype] = preloaded
    for phenotype in phenotypes:
        if type(phenotype) is list:  # multimodal
            for p in phenotype:
                if not preloading:
                    preloaded_dict[p] = None
                elif p not in preloaded_dict:
                    preloaded = inout.preload(confs[0], p,
                                              nb_processes)
                    preloaded_dict[p] = preloaded
        else:
            if not preloading:
                preloaded_dict[phenotype] = None
            elif phenotype not in preloaded_dict:
                preloaded = inout.preload(confs[0], phenotype,
                                          nb_processes)
                preloaded_dict[phenotype] = preloaded
    t1 = time.time() - t
    t = time.time()
    if verbose and preloading:
        print("Duration preloading:", t1)
    # Create arguments list
    args = []
    for phenotype in phenotypes:
        for conf in confs:
            # Arguments
            args.append((conf, phenotype,
                         get_connectome, estimate_pdf, compute_scores,
                         verbose))

    # Define initialization pool
    def init(dict):
        global shared_preloaded
        shared_preloaded = dict

    # Error callback
    def custom_error_callback(error):
        print('[ERROR]', f'{type(error).__name__}:', error)

    # Launch pool
    with Pool(max_pool_running, init, (preloaded_dict,)) as pool:
        result = pool.starmap_async(srun, args,
                                    error_callback=custom_error_callback)
        result.wait()
        if result.ready():
            if result.successful():
                print('[SUCCESS]')
            else:
                if debug:
                    result.get()
                else:
                    print('[ERROR]')
    if verbose:
        t2 = time.time() - t
        print('Duration parallel running:', t2)
        print('Total duration:', t1 + t2)


if __name__ == '__main__':
    phenotypes = ['thickness', 'thicknesscorr',
                  'myelin', 'ndi', 'odi', 'fa', 'md',  'volume']
    # multimodal = ['thickness', 'thicknesscorr', 'myelin',
    #               'ndi', 'odi', 'fa', 'md',  'volume']
    multimodal = ['thicknesscorr', 'myelin',
                  'ndi', 'odi', 'fa', 'md']
    # Constellation regions
    # confs = []
    # for name in ['constel-regions-cleaned',
    #              'constel-regions-atlas-cleaned',
    #              'constel-regions-mrtrix-cleaned',
    #              'constel-regions-mrtrix-atlas-cleaned']:
    #     conf = config.load_conf(name)
    #     confs.extend(config.create_constel_confs(conf))
    # run(confs, [multimodal2], max_pools=[10, 20],
    #      extraction=True, estimate_pdf=True, compute_scores=True,
    #      verbose=1, debug=True)

    # Voronois
    # conf = config.load_conf('voronoi')
    # confs = []
    # seeds = [68, 148, 192, 360] + [x for x in range(100, 1100, 100)]
    # for nb_seeds in seeds:
    #     confs.extend(config.create_voronoi_confs(conf, nb_seeds, 1000))
    # run(confs, ['random_thickness'],
    #      max_pools=[10, 20], preloading=True, extraction=True,
    #      estimate_pdf=False, compute_scores=False,
    #      verbose=True, debug=False)

    # All that are not ignored
    # confs = config.load_confs(exclude=['voronoi'])
    # confs = config.load_confs(keys=['constellation-fsl',
    #                           'constellation-fsl-atlas',
    #                           'constellation-mrtrix',
    #                           'constellation-mrtrix-atlas',
    #                           'glasser'])
    # confs = config.load_confs(exclude=['constellation-fsl',
    #                              'constellation-fsl-atlas',
    #                              'constellation-mrtrix',
    #                              'constellation-mrtrix-atlas',
    #                              'glasser', 'voronoi'])
    # confs = config.load_confs(keys=['schaefer100'])
    # phenotypes = ['random']

    # confs = config.load_confs(keys=['constellation-mrtrix'])
    # confs = config.load_confs(keys=['schaefer600',
    #                           'schaefer700'])
    confs = config.load_confs(['pandora-individual',
                         'glasser-individual',
                         'constellation-individual',
                         'schaefer400-individual',])
    # confs = config.load_confs(keys=['constellation-fsl', 'constellation-fsl-atlas',
    #                           'schaefer100', 'schaefer200', 'schaefer300',
    #                           'schaefer500', 'schaefer800', 'schaefer900',
    #                           'schaefer1000'])
    # template_conf = config.load_conf('voronoi')
    # confs = config.create_voronoi_confs(template_conf, 400, 100)
    phenotypes = [multimodal]
    # nproc = min(30, len(confs) * len(phenotypes))
    # run(confs, phenotypes, nb_processes=[20, nproc],
    #      extraction=True, estimate_pdf=False, compute_scores=False,
    #      verbose=True, debug=False)
    # srun(confs[0], multimodal, extraction=True, estimate_pdf=False,
    #     compute_scores=False, verbose=True)
    run(confs, phenotypes, nb_processes=20, preloading=True,
         get_connectome=True, verbose=True, debug=True)
