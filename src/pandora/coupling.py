import numpy as np
import pandas as pd
import os
import time
from functools import reduce
from warnings import catch_warnings, simplefilter
from multiprocessing import Pool, Manager
from scipy.spatial import distance
from sklearn.metrics.pairwise import pairwise_distances

from pandora.core import helpers
from pandora.core import inout
from pandora.core import config

NB_THREADS = int(os.environ.get("OMP_NUM_THREADS", 6))
NB_PROC = int(os.cpu_count() / 12)
ARCHITECTURE_PHENOTYPES = ['architecture']
SC_PHENOTYPES = ['sc', 'sc_mrtrix', 'sc_fsl']
FC_PHENOTYPES = ['fc', 'rs']


def get_connectome(conf, phenotype, subject, mode='profile_similarity',
                   exclude=[], debug=False):
    try:
        if mode == 'nb_streamlines':
            conn = inout.read_matrix(conf, phenotype, subject, append='',
                                     ext='nii')
            if inout.is_empty(conn):
                return conn
            total = np.nansum(conn)
            if total > 0:
                conn = conn / total
            else:
                conn[:] = np.nan
        elif mode == 'streamline_density':
            conn = inout.read_matrix(conf, phenotype, subject, append='',
                                     ext='nii')
            if inout.is_empty(conn):
                return conn
            # conn /= np.nansum(conn, axis=1)
            # conn += conn.T
            # conn /= 2
            row_sum = np.nansum(conn, axis=1)
            conn = np.divide(
                conn,
                row_sum[:, None],
                out=np.full_like(conn, np.nan, dtype=float),
                where=row_sum[:, None] != 0
            )
            conn = (conn + conn.T) / 2
        else:
            conn = inout.read_matrix(conf, phenotype, subject,
                                     append='_connectome', ext='nii')
            if inout.is_empty(conn):
                return conn
        if exclude != []:
            nom = helpers.get_nomenclature(conf)
            for label in exclude:
                i = nom.keys().index(label)
                conn[i, :] = np.nan
                conn[:, i] = np.nan
    except OSError as e:
        conn = inout.empty_data()
        if debug:
            print(f'[{subject}]', e)
    return conn


def coupling(x, y):
    mask = np.isfinite(x) & np.isfinite(y)
    if mask.any():
        res = 1 - pairwise_distances(x[mask].reshape(1, -1),
                                     y[mask].reshape(1, -1),
                                     metric='correlation')[0, 0]
    else:
        res = np.nan
    return res


def compute_coupling(conn1, conn2, subject, metric='profile_similarity',
                     nomenclature=None, exclude=[]):
    assert conn1.shape == conn2.shape, (
        f"Connectome dimensions differ: {conn1.shape} vs {conn2.shape}"
    )
    if nomenclature is not None:
        result = {'ID': [], 'sc_metric':[], 'label': [], 'region': [], 'res': []}
        for i, (label, region) in enumerate(nomenclature.items()):
            if label not in exclude:
                res = coupling(conn1[i], conn2[i])
                result['ID'].append(subject)
                result['sc_metric'].append(metric)
                result['label'].append(label)
                result['region'].append(region['Label'])
                result['res'].append(res)
    else:
        result = {'ID': [], 'sc_metric':[], 'label': [], 'res': []}
        for i in range(conn1.shape[0]):
            if i not in exclude:
                # Will exclude index of label,
                # be careful is some labels are missing
                # such as region 181 in Glasser nomenclature
                res = coupling(conn1[i], conn2[i])
                result['ID'].append(subject)
                result['sc_metric'].append(metric)
                result['label'].append(label)
                result['res'].append(res)
    return pd.DataFrame(result)


def process(conf, phenotypes_dict, subject, metrics=['profile_similarity'],
            results=[], debug=False):
    nomenclature = helpers.get_nomenclature(conf)
    exclude = helpers.get_exclude_labels(conf)
    all_metrics = []
    for metric in metrics:
        couplings = []
        conn_dict = {}
        for key in phenotypes_dict.keys():
            phenotype = helpers.get_name(phenotypes_dict[key])
            if key in SC_PHENOTYPES:
                mode = metric
            else:
                mode = key
            conn = get_connectome(
                conf, phenotype, subject,
                mode=mode,
                debug=debug
            )
            if not inout.is_empty(conn):
                conn_dict[key] = conn
        for i, (key1, conn1) in enumerate(conn_dict.items()):
            for j, (key2, conn2) in enumerate(list(conn_dict.items())[i+1:]):
                coupling_name = '-'.join([key1, key2])
                coupling_res = compute_coupling(conn1, conn2, subject, metric,
                                                nomenclature, exclude)
                coupling_res.rename(columns={'res': coupling_name}, inplace=True)
                couplings.append(coupling_res)
        # Merge couplings in one dataframe
        if nomenclature is not None:
            merge_on = ['ID', 'sc_metric', 'label', 'region']
        else:
            merge_on = ['ID', 'sc_metric', 'label']
        if couplings:
            result = reduce(lambda left, right: pd.merge(left, right,
                                                        on=merge_on,
                                                        how="outer",
                                                        suffixes=(None, None)),
                            couplings)
            all_metrics.append(result)
    if all_metrics:
        r = pd.concat(all_metrics, ignore_index=True)
        results.append(r)


def srun(conf, phenotypes_dict, metrics=['profile_similarity'],
        verbose=False, debug=False):
    """
    Pairwise coupling
    """
    t = time.time()
    subjects = helpers.read_subjects(conf)
    results = []
    for subject in subjects:
        process(conf, phenotypes_dict, subject, metrics, results, debug=debug)
    if results == []:
        print('No coupling results')
    else:
        df = pd.concat(results).sort_values(by=['ID', 'label'])
        coupling_name = '-'.join(list(phenotypes_dict.values()))
        dir = os.path.join(conf['save_dir'], 'coupling', coupling_name)
        os.makedirs(dir, exist_ok=True)
        filename = 'coupling_' + conf['name'] + '.csv'
        df.to_csv(os.path.join(dir, filename), index=False)
    if verbose:
        print('[coupling, %s, %s] Duration:' % (conf['name'],
                                                list(phenotypes_dict.keys())),
              time.time() - t)


def run(confs, phenotypes_dict, metrics=['profile_similarity'],
         nb_processes=NB_PROC, verbose=False, debug=False):
    """
    Pairwise coupling
    """
    t = time.time()
    subjects = helpers.read_subjects(confs[0])
    for conf in confs:
        with Manager() as manager:
            results = manager.list()
            args = []
            for subject in subjects:
                args.append((conf, phenotypes_dict, subject, metrics, results, debug))
            helpers.plaunch(process, args, nb_processes, verbose, debug)
            results = list(results)
        if results == []:
            print('No coupling results')
        else:
            df = pd.concat(results).sort_values(by=['ID', 'label'])
            coupling_name = '-'.join(list(phenotypes_dict.values()))
            dir = os.path.join(conf['save_dir'], 'coupling', coupling_name)
            os.makedirs(dir, exist_ok=True)
            filename = 'coupling_' + conf['name'] + '.csv'
            df.to_csv(os.path.join(dir, filename), index=False)
        if verbose:
            print('[coupling, %s, %s] Duration:' % (conf['name'],
                                                    list(phenotypes_dict.keys())),
                  time.time() - t)
    if verbose:
        print('[coupling] Duration:', time.time() - t)


if __name__ == '__main__':
    confs = config.load_confs(['constellation-mrtrix', 'constellation', 'schaefer400',
                         'constellation-fsl-atlas', 'constellation-fsl', 'kong400', 'glasser'])
    # confs = config.load_confs('constellation-mrtrix', 'constellation-mrtrix-atlas')
    archi = ['thicknesscorr', 'myelin', 'ndi', 'odi', 'fa', 'md']
    archi_initial = ['thickness', 'thicknesscorr', 'myelin', 'ndi', 'odi',
                     'fa', 'md', 'volume']
    phenotypes_dict = {'architecture': archi_initial,
                       'sc': 'sc_fsl', 'fc': 'rs'}
    metrics = ['nb_streamlines', 'streamline_density', 'profile_similarity']
    run(confs, phenotypes_dict, metrics, nb_processes=20, verbose=True, debug=True)
