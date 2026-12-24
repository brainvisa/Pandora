"""
Useful functions that can be used in various modules.
"""
import os
import json
import time
import pandas as pd
import pickle
from multiprocessing import get_context

# Aliases
# NODDI_PHENOTYPES = ['ndi', 'intracellular_fraction_th2',
#                     'odi', 'orientation_dispersion_th2']
# FREESURFER_PHENOTYPES = ['thickness', 'volume', 'surface',
#                          'thicknesscorr', 'thickness.c']
# SURFACE_PHENOTYPES = ['surface', 'surf']
# RS_PHENOTYPES = ['rs', 'resting-state']

NB_PROC = int(os.cpu_count() / 12)


# Getters
def get_exclude_labels(conf):
    """
    Get the labels to exclude in extraction and analysis from configuration.

    Parameters
    ----------
    conf : dict
        The configuration dictionnary.

    Returns
    -------
    exclude : list
        The list of labels to exclude.
    """
    if 'exclude_labels' in conf.keys():
        exclude = conf['exclude_labels']
    else:
        exclude = []
    return exclude


def get_min_sample_size(conf):
    """
    Get the minimum sample size to apply from configuration.

    Parameters
    ----------
    conf : dict
        The configuration dictionnary.

    Returns
    -------
    min_sample_size : int
        The minimum sample size.
    """
    if 'min_sample_size' in conf.keys():
        min_sample_size = conf['min_sample_size']
    else:
        min_sample_size = 0
    return min_sample_size


def get_neighborhood(conf):
    if 'input' in conf and 'nb_seeds' in conf:
        path = conf['neighborhood'].format(nb_seeds=conf['nb_seeds'],
                                           input=conf['input'])
    else:
        path = conf['neighborhood']
    with open(path, 'r') as file:
        table = eval(file.readline())
    return table


def get_parcellation_path(conf, subject):
    """
    Get the path of a parcellation from the 'texture' key
    in the configuration, then the subject id is evaluated.
    For individual parcellations, '{subject}' should be specified in 'texture'.

    Parameters
    ----------
    conf : dict
        The configuration dictionnary.
    subject : string
        The subject id to evaluate in texture path.

    Returns
    -------
    path : path-like
        The path of the parcellation of the subject.
    """
    path = os.path.join(conf['texture'].format(subject=subject))
    return path


def get_individual_path(conf, subject, iter,
                        append=None, create_dir=False, ext='gii'):
    name = conf['name']
    if append is not None:
        filename = f'{subject}_{name}_{append}.{ext}'
    else:
        filename = f'{subject}_{name}.{ext}'
    if type(iter) is int:
        dir = os.path.join(conf['save_dir'], 'individual',
                           subject, f'iter{iter}', name)
    else:
        # Used to write in a new directory for convenience
        dir = os.path.join(conf['save_dir'], 'individual',
                           subject, iter, name)
    if create_dir:
        os.makedirs(dir, exist_ok=True)
    return os.path.join(dir, filename)


def get_matrix_dir(conf, phenotype, subject, template, create_dir=True):
    matrices_dir = os.path.join(conf['save_dir'], 'phenotypes', phenotype,
                                'matrices', subject)
    if not template:  # Comment if old version
        matrices_dir = os.path.join(matrices_dir, conf['name'])
    if create_dir:
        os.makedirs(matrices_dir, exist_ok=True)
    return matrices_dir


def get_matrix_filename(conf, phenotype, subject,
                        append='', create_dir=False, template=False,
                        ext='nii'):
    matrices_dir = get_matrix_dir(conf, phenotype, subject, template, create_dir)
    if template:
        name = f'{append}.{ext}'
    else:
        name = '_' + conf['name'] + f'{append}.{ext}'
    filename = os.path.join(matrices_dir,
                            '_'.join([subject, phenotype]) + name)
    return filename


def get_kernel_dir(conf, phenotype, kernel='correlation', create_dir=True):
    kernel_dir = os.path.join(conf['save_dir'], 'kernels', kernel,
                              phenotype, conf['name'])
    if create_dir:
        os.makedirs(kernel_dir, exist_ok=True)
    return kernel_dir


def get_kernel_filename(conf, phenotype, mode='profiles',
                        kernel='correlation', append='', create_dir=True):
    kernel_dir = get_kernel_dir(conf, phenotype, kernel, create_dir)
    filename = os.path.join(kernel_dir,
                            '_'.join([mode, 'kernel']) + append + '.npz')
    return filename
    

def get_texture_filename(conf, phenotype, subject,
                         append='', create_dir=False):
    texture_dir = os.path.join(conf['save_dir'], 'phenotypes', phenotype,
                                'textures', subject, conf['name'])
    if create_dir:
        os.makedirs(texture_dir, exist_ok=True)
    filename = os.path.join(texture_dir,
                            '_'.join([subject, phenotype]) + f'{append}.gii')
    return filename


def get_phenotype_path(conf, phenotype):
    """
    Get the path of a phenotype from the 'phenotype' key in the configuration.

    Parameters
    ----------
    conf : dict
        The configuration dictionnary.
    phenotype : string
        The phenotype to get the path.

    Returns
    -------
    path : path-like
        The path of the phenotype.
    """
    if phenotype in conf['phenotypes']:
        path = conf['phenotypes'][phenotype]
    else:
        raise KeyError("No path provided for phenotype: %s" % phenotype)
    return path


def get_write_dir(conf, phenotype, mode='csv'):
    """
    Get path of the directory to write data.
    Handles different directories according to mode: extraction measures
    will be stored in 'data' directory, estimations measures in 'pdf' directory
    and clustering scores in 'scores' directory.
    If 'voronoi' in configuration 'name', creates particular path.

    Parameters
    ----------
    conf : dict
        The configuration dictionnary.
    phenotype : string
        The phenotype to write data for.
    mode : string, default='csv'
        The mode to use to create the writing directory.
        This can be 'csv', 'pickle' or 'scores'.

    Returns
    -------
    phenotype_dir : path-like
        The path of the directory to write data.
    """
    # Select mode
    if mode == 'csv':
        d = 'data'
    elif mode == 'pickle':
        d = 'pdf'
    elif mode == 'scores':
        d = 'scores'
    # get right path
    if 'voronoi' in conf['name']:
        phenotype_dir = os.path.join(conf['save_dir'], 'phenotypes',
                                     phenotype, d,
                                     'voronois', conf['method'],
                                     conf['nb_seeds'])
    elif 'multiscale' in conf.keys():
        phenotype_dir = os.path.join(conf['save_dir'], 'phenotypes',
                                     phenotype, d,
                                     conf['multiscale'], conf['region'])
    else:
        phenotype_dir = os.path.join(conf['save_dir'], 'phenotypes',
                                     phenotype, d)
    # os.makedirs(phenotype_dir, exist_ok=True)
    return phenotype_dir


def get_filename(conf, phenotype, mode='csv', create_dir=True):
    """
    Get filename to use to write data according to phenotype.
    Handles different directories according to mode: extraction measures
    will be stored in 'data' directory, estimations measures in 'pdf' directory
    and clustering scores in 'scores' directory.
    If 'constel-region' in configuration 'name', append 'region' and 'nb_seeds'

    Parameters
    ----------
    conf : dict
        The configuration dictionnary.
    phenotype : string
        The phenotype to write data for.
    mode : string, default='csv'
        The mode to use to create the writing directory.
        This can be 'csv', 'pickle' or 'scores'.
        If mode is 'score' it will be converted to 'csv' after the directory
        has been created.
    create_dir: boolean, default='True'
        This will create the writing directory if True.

    Returns
    -------
    filename : path-like
        The filename to use to write data.
    """
    # Get the directory name according to configuration type
    phenotype_dir = get_write_dir(conf, phenotype, mode)
    if create_dir:
        os.makedirs(phenotype_dir, exist_ok=True)
    # Rename mode when scores:
    if mode == 'scores':
        mode = 'csv'
    # Use region name if regional constellation is detected
    if 'constel-regions' in conf['name']:
        name = conf['region'] + '.' + conf['nb_seeds']
    else:
        name = conf['name']
    filename = os.path.join(phenotype_dir,
                            '_'.join([phenotype, name]) + '.' + mode)
    return filename


def get_nomenclature(conf, exclude_labels=[], keep_labels=None):
    try:
        nom = read_nomenclature(conf['nomenclature'], exclude_labels,
                                keep_labels)
    except KeyError:
        nom = None
    return nom


# Readers
def read_nomenclature(nomenclature_path, exclude_labels=[], keep_labels=None):
    """
    Reads a nomenclature file. Labels to exclude can be specified.
    Format of the text file should be: `label name`.
    Format of the json file should be {label: name} or {label: {'Label': name}}

    Parameters
    ----------
    nomenclature_path : path-like
        The path of the nomenclature file.
    exclude_labels : list, default=[]
        Labels to exclude from the nomenclature.

    Returns
    -------
    nom : dict
        The nomenclature dictionnary.
        Format is {label: {'Label': region}}
    """
    ext = os.path.splitext(nomenclature_path)[1]
    if ext == '.txt':
        nom = {}
        with open(nomenclature_path, 'r') as file:
            for line in file.readlines():
                label, name = line.strip().split(' ')
                # if label not in exclude_labels and\
                #         int(label) not in exclude_labels:
                if keep_labels is not None:
                    if label in keep_labels or int(label) in keep_labels:
                        nom[int(label)] = {'Label': name}
                else:
                    nom[int(label)] = {'Label': name}
    elif ext == '.json':
        nom = {}
        with open(nomenclature_path, 'r') as file:
            d = json.load(file)
        # Modify to match internal nomenclature structure
        for label in d.keys():
            val = d[label]
            if 'Label' in val:
                # already right format
                name = val['Label']
            else:
                # Assume a simple format
                name = val
            if keep_labels is not None:
                if label in keep_labels or int(label) in keep_labels:
                    nom[int(label)] = {'Label': name}
            else:
                nom[int(label)] = {'Label': name}
    for label in exclude_labels:
        if int(label) in nom:
            del nom[int(label)]
    return nom


def read_subjects(conf, key='default'):
    """
    Reads a list of subjects according to the name of the pipeline provided.

    Parameters
    ----------
    conf : dict
        The configuration dictionnary.
    key : string, default='default'
        Name of the configuration key given to the list of subjects.

    Returns
    -------
    subjects : list
        List of subjects.
    """
    if key not in conf['subjects']:
        # print(f'Subject key `{key}` not in configuration, using default group')
        # key = 'default'
        return []
    with open(conf['subjects'][key], 'r') as file:
        subjects = eval(file.readline())
    return subjects


def get_group_name(conf, key='default'):
    # group = conf[pipeline]['group']
    if key not in conf['subjects']:
        print(f'Subject key `{key}` not in configuration, using default group')
        key = 'default'
    path = conf['subjects'][key]
    group = os.path.splitext(os.path.basename(path))[0]
    return group


def read(conf, phenotype, mode='csv', filter=True):
    """
    Reads data written by the `write` method according to mode.
    Extraction measures (mode='csv') are stored in 'data' directory,
    estimations measures (mode='pickle') in 'pdf' directory and clustering
    scores (mode='scores') in 'scores' directory.
    If 'min_sample_size' and 'exclude_labels' are provided in configuration,
    they will be applied to the result DataFrame in 'csv' mode.

    Parameters
    ----------
    conf : dict
        The configuration dictionnary.
    phenotype : string
        The phenotype to read data from.
    mode : string, default='csv'
        The mode to use to write data.
        This can be 'csv', 'pickle' or 'scores'.
    filter : bool, default=True
        If True will exclude labels and regions smaller than `min_sample_size`.

    Returns
    -------
    data : pandas.DataFrame, scipy.stats.gaussian_kde
        The data, either a `DataFrame` or a `gaussian_kde`.
    """
    # Get the filename according to configuration type
    filename = get_filename(conf, phenotype, mode, create_dir=False)
    if mode == 'csv':
        data = pd.read_csv(filename)
        if filter:
            # Exclude labels
            exclude = get_exclude_labels(conf)
            data = data[~data['label'].isin(exclude)]
            # Apply min sample size
            min_sample_size = get_min_sample_size(conf)
            data = data[data['sample_size'] >= min_sample_size]
    elif mode == 'pickle':
        with open(filename, 'rb') as file:
            data = pickle.load(file)
    elif mode == 'scores':
        data = pd.read_csv(filename)
    return data


# Writers
def write(conf, phenotype, data, mode='csv'):
    """
    Writes results at the right place as a csv or pickle according to mode.
    Extraction measures (mode='csv') will be stored in 'data' directory,
    estimations measures (mode='pickle') in 'pdf' directory and clustering
    scores (mode='scores') in 'scores' directory.

    Parameters
    ----------
    conf : dict
        The configuration dictionnary.
    phenotype : string
        The phenotype to write data for.
    data : pd.DataFrame, scipy.stats.gaussian_kde
        The data to write, either a result `DataFrame` or a `gaussian_kde`.
    mode : string, default='csv'
        The mode to use to write data.
        This can be 'csv', 'pickle' or 'scores'.
    """
    # Get the filename according to configuration type
    filename = get_filename(conf, phenotype, mode, create_dir=True)
    if mode == 'csv':
        # Create dataframe
        data.to_csv(filename, index=False)
    elif mode == 'pickle':
        with open(filename, 'wb') as file:
            pickle.dump(data, file)
    elif mode == 'scores':
        data.to_csv(filename, index=False)


def get_name(phenotype):
    if type(phenotype) is list:
        return '-'.join(phenotype)
    else:
        return phenotype


def get_classifier_filename(conf, model_type='linear', phenotype='',
                            create_dir=False):
    name = conf['name']
    dir = os.path.join(conf['save_dir'], 'models', 'classifiers')
    if create_dir:
        os.makedirs(dir, exist_ok=True)
    if phenotype == '':
        filename = os.path.join(dir, f'{name}_{model_type}.pth')
    else:
        filename = os.path.join(dir, f'{name}_{model_type}_{phenotype}.pth')
    return filename


# Parallel launching
def error_callback(error):
    print('[ERROR]', f'{type(error).__name__}:', error)


def plaunch(func, args, nb_processes=NB_PROC,
            verbose=False, debug=False, context='fork',
            initializer=None, initargs=()):
    """
    Convenience function
    """
    if verbose:
        t = time.time()
        print(f'[{func.__name__}] Start with {nb_processes} processes')
    ctx = get_context(context)
    with ctx.Pool(nb_processes, initializer, initargs) as pool:
        result = pool.starmap_async(func, args,
                                    error_callback=error_callback)
        # result.wait()
        # if result.ready():
        #     if not result.successful():
        #         if debug:
        #             result.get()
        #         else:
        #             print('[ERROR]')
        try:
            result.get()
        except Exception as e:
            if debug:
                raise e
            else:
                print('[ERROR]')
    if verbose:
        print(f'[{func.__name__}] Duration:', time.time() - t)
