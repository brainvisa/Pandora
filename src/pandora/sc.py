"""
This module handles structural connectivity based reductions and
extraction of data.
It is experimental for now, use it at your own risks...
"""

import os
import numpy as np
import time
import pandas as pd
from multiprocessing import Pool, Manager
from multiprocessing.pool import ThreadPool
from pandora.core import helpers
from pandora.core import config
from pandora.core import inout
from pandora.core import processing


def extract_worker(rmatrix, parcellation, label, results, subject='default',
                   exclude=[], min_sample_size=2):
    idx = np.where(parcellation == label)[0]
    sample_size = idx.size
    if label in exclude or sample_size <= min_sample_size:
        rho = np.nan
    else:
        data = rmatrix[idx]  # shape: (nvertex, nregions)
        if not np.all(data == 0):
            # Compute pairwise correlation of profiles
            with np.errstate(divide="ignore", invalid="ignore"):
                pairwise_corr = np.corrcoef(data)
            np.fill_diagonal(pairwise_corr, np.nan)
            rho = np.nanmean(pairwise_corr)
    results['IID'].append(subject)
    results['label'].append(label)
    results['sample_size'].append(sample_size)
    results['rho'].append(rho)


def extract_mult(rmatrix, parcellation, subject='default',  nomenclature=None,
                 exclude=[], min_sample_size=2, nb_threads=os.cpu_count()):
    scdict = {'IID': [], 'label': [], 'sample_size': [], 'rho': []}
    if nomenclature is not None:
        labels = list(sorted(nomenclature))
    else:
        labels = list(sorted(np.unique(parcellation)))
    args = []
    for label in labels:
        args.append([rmatrix, parcellation, label, scdict, subject,
                     exclude, min_sample_size])
    with ThreadPool(nb_threads) as pool:
        pool.starmap(extract_worker, args)
    results = {}
    for key in scdict:
        results[key] = list(scdict[key])
    return pd.DataFrame(data=results)


def extract(rmatrix, parcellation, subject='default', nomenclature=None,
            exclude=[], min_sample_size=2):
    """
    Extract pairwise correlation of structural profiles given a semi-reduced
    matrix and a parcellation.

    Parameters
    ----------
    rmatrix : array-like
        A semi-reduced matrix of shape (nvertex, nregions).
    parcellation : array-like
        The parcellation array to apply.
    subject : default='default'
        The ID of the subject.

    Returns
    -------
    return : pd.DataFrame
        Result dataframe.
    """
    results = {'IID': [], 'label': [], 'sample_size': [], 'rho': [], 'valid_pairs': []}
    if nomenclature is not None:
        labels = list(sorted(nomenclature))
    else:
        labels = list(sorted(np.unique(parcellation)))
    for label in labels:
        idx = np.where(parcellation == label)[0]
        sample_size = idx.size
        rho = np.nan
        valid_pairs = np.nan
        if label not in exclude and sample_size >= min_sample_size:
            data = rmatrix[idx]  # shape: (nvertex, nregions)
            # Remove columns containing any NaNs
            data = data[:, ~np.isnan(data).any(axis=0)]
            if not np.all(data == 0) and data.shape[0] >= 2 and data.shape[1] != 0:
                # Compute pairwise correlation of profiles
                with np.errstate(divide="ignore", invalid="ignore"):
                    pairwise_corr = np.corrcoef(data)
                np.fill_diagonal(pairwise_corr, np.nan)
                # rho = np.nanmean(pairwise_corr)
                valid = pairwise_corr[~np.isnan(pairwise_corr)]
                valid_pairs = valid.size
                if valid.size > 0:
                    rho = np.mean(valid)
        results['IID'].append(subject)
        results['label'].append(label)
        results['sample_size'].append(sample_size)
        results['valid_pairs'].append(valid_pairs)
        results['rho'].append(rho)
    return pd.DataFrame(data=results)


def compute_connectome(matrix, mode='profile_similarity'):
    # connectome = np.corrcoef(matrix)
    if mode == 'nb_streamlines':
        connectome = matrix / np.nansum(matrix)
    if mode == 'streamline_density':
        connectome = matrix / np.nansum(matrix, axis=1)
        connectome += connectome.T
        connectome /= 2
    if mode == 'profile_similarity':
        connectome = np.zeros_like(matrix)
        n, m = matrix.shape
        for i in range(n-1):
            for j in range(i+1, m):
                x = matrix[i, :]
                y = matrix[j, :]
                # Assign direct connections between the two regions
                x[i] = x[j]
                # Delete internal connections
                corr = np.corrcoef(np.delete(x, j), np.delete(y, j))[0, 1]
                connectome[i, j] = corr
                connectome[j, i] = corr
        np.fill_diagonal(connectome, 1.)
    return connectome


# Process definition
def process(conf, phenotype, subject, matrix, get_connectome=True,
            parcellation=None):
    """
    How to process things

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
    exclude = helpers.get_exclude_labels(conf)
    nom = helpers.get_nomenclature(conf)
    min_sample_size = helpers.get_min_sample_size(conf)
    if parcellation is None:
        parcellation = inout.load_parcellation(conf, subject)
    if parcellation is not np.void:
        # Reduce columns
        rmatrix = processing.reduce_matrix(matrix, parcellation,
                                           nom, axis=1, mode='sum')
        # Extract homogeneity of profile
        result = extract(rmatrix, parcellation, subject, nom,
                         exclude, min_sample_size)
        if get_connectome:
            # Reduce rows
            rrmatrix = processing.reduce_matrix(rmatrix, parcellation,
                                                nom, axis=0, mode='sum')
            # Write individual reduced matrices
            inout.write_matrix(conf, rrmatrix, phenotype, subject, nom)
            # Compute connectome and adjust it
            # connectome = compute_connectome(rrmatrix)
            connectome = compute_connectome(rrmatrix)
            # adjusted = processing.adjust(connectome, result, 'rho')
            # Write connectome and adjusted connectome matrices
            inout.write_matrix(conf, connectome, phenotype, subject,
                               nom, append='_connectome')
            # inout.write_matrix(conf, adjusted, phenotype, subject,
            #                    nom, append='_connectome_adjusted')
        return result
    else:
        return pd.DataFrame()


# Running functions
def srun(conf, phenotype, get_connectome=True, verbose=False, debug=False):
    """
    1 conf, 1 phenotype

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
    subjects = helpers.read_subjects(conf)
    results = []
    parcellation = None
    for subject in subjects:
        parcellation = inout.load_parcellation(conf, subject)
        matrix = inout.load_matrix(conf, phenotype, subject, debug=debug)
        if not inout.is_empty(matrix):
            result = process(conf, phenotype, subject, matrix,
                             get_connectome, parcellation=parcellation)
            results.append(result)
    # Write
    if results != []:
        df = pd.concat(results).sort_values(by=['IID', 'label'])
        helpers.write(conf, phenotype, df, 'csv')
    if get_connectome:
        # Compute mean connectivity matrix
        processing.compute_mean_matrix(conf, phenotype)
        processing.compute_mean_matrix(conf, phenotype, '_connectome')
    if verbose:
        print(f'[{name}, {phenotype}] Duration:', time.time() - t)


def run_worker(confs, phenotype, subject, results, get_connectome=True,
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
    if verbose:
        t = time.time()
    matrix = inout.load_matrix(confs[0], phenotype, subject, debug=debug)
    if not inout.is_empty(matrix):
        for conf in confs:
            result = process(conf, phenotype, subject, matrix, get_connectome)
            results[conf['name']].append(result)
    if verbose:
        print(f'[{phenotype}, {subject}] Duration:', time.time() - t)


def run(confs, phenotype, nb_processes=int(os.cpu_count() / 6),
         get_connectome=True, subjects=None, verbose=False, debug=False):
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
        print('Phenotype:', phenotype)
        print('Get connectome:', get_connectome)
        print('Number of processes:', nb_processes)
        print('Number of threads by process:', nb_threads)
    results = {}
    with Manager() as manager:
        for conf in confs:
            # Init results
            results[conf['name']] = manager.list()
        args = []
        for subject in subjects:
            args.append([confs, phenotype, subject, results,
                        get_connectome, nb_threads, verbose, debug])

        # Error callback
        def custom_error_callback(error):
            print('[ERROR]', f'{type(error).__name__}:', error)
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
        # Write csv
        for conf in confs:
            res = list(results[conf['name']])
            df = pd.concat(res).sort_values(by=['IID', 'label'])
            helpers.write(conf, phenotype, df, 'csv')
        # Compute mean connectivity matrix
        # if get_connectome:
        #     for conf in confs:
        #         processing.compute_mean_matrix(conf, phenotype, '')
        #         processing.compute_mean_matrix(conf, phenotype, '_connectome')
                # processing.compute_mean_matrix(conf, phenotype,
                #                                '_connectome_adjusted')
    if verbose:
        print('Structural connectivity pipeline duration:', time.time() - t)


if __name__ == '__main__':
    # confs = config.load_confs(exclude=['voronoi'])
    # confs = config.load_confs(keys=['chimaera', 'glasser',
    #                           'constellation-mrtrix-atlas',
    #                           'constellation-fsl-atlas',
    #                           'constellation-mrtrix',
    #                           'constellation-fsl',
    #                           'schaefer400', 'schaefer600', 'schaefer700'])
    # confs = config.load_confs(keys=['schaefer100', 'schaefer200', 'schaefer300',
    #                           'schaefer500', 'schaefer800', 'schaefer900',
    #                           'schaefer1000'])
    # template_conf = config.load_conf('voronoi')
    # confs = config.create_voronoi_confs(template_conf, 400, 100)
    confs = config.load_confs(keys=['glasser_individual'])
    # srun(confs[0], 'sc_fsl', get_connectome=True, verbose=True, debug=True)
    # run(confs, 'sc_mrtrix', nb_processes=10,
    #      get_connectome=True, verbose=True, debug=True)
    run(confs, 'sc_fsl', nb_processes=10,
         get_connectome=True, verbose=True, debug=True)
