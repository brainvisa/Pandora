"""
This module extracts resting state phenotype given a parcellation scheme.
"""
import os
import time
import warnings
import numpy as np
import pandas as pd
from multiprocessing import Pool, Manager
from multiprocessing.pool import ThreadPool
from pandora.core import helpers
from pandora.core import config
from pandora.core import inout
from pandora.core import processing


# Empty data definition
def empty_results():
    """
    Creates empty results dictionnary according for further use.
    Returns results dictionnary.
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
    results = {'IID': [], 'label': [], 'sample_size': [],
               'rho': [], 'rho_mean': []}
    return results


# Extraction functions
def extract_worker(data, parcellation, label, i, results, reduced_matrix,
                   subject='default', exclude=[], min_sample_size=2,
                   mode='stats'):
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
    sample_size = parcellation[parcellation == label].size
    if label in exclude or sample_size <= min_sample_size:
        rho_pairwise = np.nan
        rho_mean = np.nan
    else:
        # Compute scores on time series and average across time
        mean = np.mean(data, axis=1, where=[parcellation == label])
        # Compute pairwise pearson correlation and average across vertices
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            if mode == 'profile':
                reduced_matrix[:, i] = mean
                rho_pairwise = np.nan
                rho_mean = np.nan
            else:
                reduced_matrix[:, i] = mean
                corr_mat = np.corrcoef(data.T[parcellation == label], mean)
                pairwise_corr = corr_mat[:-1, :-1]
                corr_with_mean = corr_mat[-1, :-1]
                np.fill_diagonal(pairwise_corr, np.nan)
                rho_pairwise = np.nan if np.all(np.isnan(pairwise_corr))\
                    else np.nanmean(pairwise_corr)
                rho_mean = np.nan if np.all(np.isnan(corr_with_mean))\
                    else np.nanmean(corr_with_mean)
    # Append results
    results['IID'].append(subject)
    results['label'].append(label)
    results['sample_size'].append(sample_size)
    results['rho'].append(rho_pairwise)
    results['rho_mean'].append(rho_mean)


def extract(data, parcellation, subject='default', nomenclature=None,
            exclude=[], min_sample_size=2,
            nb_threads=int(os.environ.get("OMP_NUM_THREADS", 6)),
            mode='stats'):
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
    if inout.is_empty(data):
        return pd.DataFrame(), inout.empty_data()
    if nomenclature is not None:
        labels = list(sorted(nomenclature))
    else:
        labels = list(sorted(np.unique(parcellation)))
    args = []
    rsdict = empty_results()
    reduced_matrix = np.zeros((data.shape[0], len(labels)))
    for i, label in enumerate(labels):
        args.append((data, parcellation, label, i, rsdict, reduced_matrix,
                     subject, exclude, min_sample_size, mode))
    with ThreadPool(nb_threads) as pool:
        pool.starmap(extract_worker, args)
    results = {}
    for key in rsdict:
        results[key] = list(rsdict[key])
    return pd.DataFrame(data=results), reduced_matrix


def get_data(conf, phenotype, subject, debug):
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
    path = helpers.get_phenotype_path(conf, phenotype)
    data = inout.load(path, phenotype, subject, debug)
    return data


def compute_connectome(matrix):
    return np.corrcoef(matrix)


# Process definition
def process(conf, phenotype, subject, data, get_connectome=True,
            parcellation=None,
            nb_threads=int(os.environ.get("OMP_NUM_THREADS", 6))):
    exclude = helpers.get_exclude_labels(conf)
    nomenclature = helpers.get_nomenclature(conf)
    min_sample_size = helpers.get_min_sample_size(conf)
    if parcellation is None:
        parcellation = inout.load_parcellation(conf, subject)
    if not inout.is_empty(parcellation):
        # Extract phenotype
        result, rmatrix = extract(data, parcellation, subject, nomenclature,
                                  exclude, min_sample_size, nb_threads,
                                  'stats')
        if not inout.is_empty(rmatrix) and get_connectome:
            inout.write_matrix(conf, rmatrix, phenotype, subject,
                               nomenclature)
            fc = compute_connectome(rmatrix.T)
            inout.write_matrix(conf, fc, phenotype, subject,
                               nomenclature, append='_connectome')
            # adjusted_mat = processing.adjust(fc, result, 'rho')
            # inout.write_matrix(conf, adjusted_mat, phenotype, subject,
            #                    nomenclature, append='_connectome_adjusted')
        return result
    else:
        return pd.DataFrame()


# Running functions
def srun(conf, phenotype, get_connectome=True, verbose=False, debug=False):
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
    if verbose:
        t = time.time()
        name = conf['name']
    nb_threads = int(os.environ.get("OMP_NUM_THREADS",
                                    int(os.cpu_count())))
    # Open subjects
    subjects = helpers.read_subjects(conf)
    results = []
    parcellation = None
    for subject in subjects:
        parcellation = inout.load_parcellation(conf, subject)
        data = get_data(conf, phenotype, subject, debug)
        if not inout.is_empty(data):
            result = process(conf, phenotype, subject, data, get_connectome,
                             parcellation, nb_threads)
            if not result.empty:
                results.append(result)
    # Write
    if results != []:
        df = pd.concat(results).sort_values(by=['IID', 'label'])
        helpers.write(conf, phenotype, df, 'csv')
    if get_connectome:
        processing.compute_mean_matrix(conf, phenotype, '')
        processing.compute_mean_matrix(conf, phenotype, '_connectome')
    if verbose:
        print(f'[{name}, {phenotype}] Duration:', time.time() - t)


def run_worker(confs, phenotype, subject, results, get_connectome=True,
                nb_threads=6, verbose=False, debug=False):
    if verbose:
        t = time.time()
    parcellation = None
    data = get_data(confs[0], phenotype, subject, debug)
    if not inout.is_empty(data):
        for conf in confs:
            result = process(conf, phenotype, subject, data, get_connectome,
                             parcellation, nb_threads)
            if not result.empty:
                results[conf['name']].append(result)
    if verbose:
        print(f'[{phenotype}, {subject}] Duration:', time.time() - t)


def run(confs, phenotype, nb_processes=int(os.cpu_count() / 6),
         get_connectome=True, subjects=None, verbose=False, debug=False):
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
    subjects = helpers.read_subjects(confs[0]) if subjects is None else subjects
    nb_threads = int(os.environ.get("OMP_NUM_THREADS",
                                    int(os.cpu_count() / nb_processes)))
    if verbose:
        t = time.time()
        print('Parcellations:', set([c['name'] for c in confs]))
        print('Phenotypes:', phenotype)
        print('Get connectome:', get_connectome)
        print('Number of processes:', nb_processes)
        print('Number of threads by process:', nb_threads)
    results = {}
    with Manager() as manager:
        for conf in confs:
            # Init results and nomenclature labels
            results[conf['name']] = manager.list()
        args = []
        for subject in subjects:
            args.append((confs, phenotype, subject, results,
                         get_connectome, nb_threads, verbose, debug))

        # Error callback
        def custom_error_callback(error):
            print('[ERROR]', f'{type(error).__name__}:', error)
        # Launch pool
        with Pool(nb_processes) as pool:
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
        for conf in confs:
            # Write csv
            res = list(results[conf['name']])
            df = pd.concat(res).sort_values(by=['IID', 'label'])
            helpers.write(conf, phenotype, df, 'csv')
        # if get_connectome:
        #     for conf in confs:
        #         # Compute mean connectivity matrix
        #         processing.compute_mean_matrix(conf, phenotype, '')
        #         processing.compute_mean_matrix(conf, phenotype, '_connectome')
                # processing.compute_mean_matrix(conf, phenotype,
                #                                '_connectome_adjusted')
    if verbose:
        print('Functional connectivity pipeline duration:', time.time() - t)


if __name__ == '__main__':
    # confs = config.load_confs(keys=['chimaera', 'glasser',
    #                           'constellation-mrtrix-atlas',
    #                           'schaefer400'])
    # confs = config.load_confs(keys=['constellation-fsl', 'constellation-fsl-atlas',
    #                           'schaefer100', 'schaefer200', 'schaefer300',
    #                           'schaefer500', 'schaefer800', 'schaefer900',
    #                           'schaefer1000'])
    # confs = config.load_confs(exclude='voronoi')
    # template_conf = config.load_conf('voronoi')
    # confs = config.create_voronoi_confs(template_conf, 400, 100)
    confs = config.load_confs(['pandora', 'kong400', 'schaefer400-multimodal_rs1',
                               'pandora-multimodal_rs1'])
    run(confs, 'rs_all', nb_processes=20, get_connectome=False,
         verbose=True, debug=True)
