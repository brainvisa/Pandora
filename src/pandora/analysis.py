import os
import time
import numpy as np
import pandas as pd
from copy import deepcopy
from multiprocessing import Pool
from statsmodels.stats import weightstats
from pandora.core import helpers
from pandora.core import inout
from pandora.core import config
from pandora.core import processing
from soma import aims  # type: ignore


# Useful functions
def get_value(label, d, default_value=np.nan):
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
    if label in d.keys():
        return float(d[label])
    else:
        return default_value


def get_values(parc, df, feature, subject,
               bg_label=None):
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
    subj = df[df['IID'] == int(subject)]
    d = pd.Series(subj[feature].values, index=subj['label']).to_dict()
    w = pd.Series(subj['sample_size'].values, index=subj['label']).to_dict()
    if bg_label is not None:
        d[bg_label] = np.nan
    values = np.vectorize(get_value)(parc, d, np.nan)
    weights = np.vectorize(get_value)(parc, w, 0)
    return values, weights


# PDF processing
def get_pdf_write_dir(conf, phenotype):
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
    d = os.path.join(conf['save_dir'], phenotype,
                     'analysis', 'pdf')
    return d


def get_pdf_filename(conf, phenotype, create_dir=True):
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
    group = helpers.get_group_name(conf, key='analysis')
    scheme = conf['name']
    d = get_pdf_write_dir(conf, phenotype)
    if create_dir:
        os.makedirs(d, exist_ok=True)
    filename = os.path.join(d, '_'.join([phenotype, scheme,
                                         group, 'pdf']) + '.csv')
    return filename


def write_pdf(conf, phenotype, data):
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
    filename = get_pdf_filename(conf, phenotype, create_dir=True)
    data = data.sort_values(['IID', 'region', 'kmax'])
    data.to_csv(filename, index=False)


def read_pdf(conf, phenotype):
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
    filename = get_pdf_filename(conf, phenotype, create_dir=False)
    data = pd.read_csv(filename)
    return data


def write_bootstrap(conf, phenotype, bootstrap):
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
    group = helpers.get_group_name(conf, key='analysis')
    scheme = conf['name']
    d = get_pdf_write_dir(conf, phenotype)
    os.makedirs(d, exist_ok=True)
    filename = os.path.join(d, '_'.join([phenotype, scheme,
                                         group, 'bootstrap']) + '.csv')
    bootstrap.to_csv(filename, index=True)


def pdf_bootstrapping(conf, phenotype, niter=1000, verbose=0):
    """
    https://duchesnay.github.io/pystatsml/statistics/stat_montecarlo.html#bootstrapping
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
        group = helpers.get_group_name(conf, key='analysis')
        name = conf['name']
        print(f'[{phenotype}, {group}, {name}] Bootstrapping')
    data = read_pdf(conf, phenotype)
    subjects = pd.unique(data['IID'])
    means = []
    for k in range(niter):
        random_subjects = np.random.choice(subjects, size=len(subjects),
                                           replace=True)
        # Select subjects in DataFrame
        df = data[data['IID'].isin(random_subjects)]
        # Compute bootstrap estimate
        means.append(df.groupby(['label', 'region', 'kmax']).mean())
    # Create bootstrap df
    bootstrap_df = pd.concat(means).drop(columns=['IID'])
    write_bootstrap(conf, phenotype, bootstrap_df)
    if verbose:
        print(f'[{phenotype}, {group}, {name}] Bootstrapping time:',
              time.time() - t)


# Voronoi processing
def update_distribution(distrib, tab, df, feature, subjects, mode='add', k=-1):
    """
    Auxilliary function to update a distribution with information
    from a specific voronoi parcellation projected onto a subjects list.
    Returns updated distribution.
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
    if distrib.shape[0] != len(subjects):
        raise Exception("Distribution size and number of subjects dont match")
    # Project parcellation texture on subjects
    for i, subject in enumerate(subjects):
        values, _ = get_values(tab, df, feature, subject, bg_label=-1)
        # Update the distribution with values according to mode
        if mode == 'add':
            # mean
            distrib[i, :, 0] += values
            # std
            distrib[i, :, 1] += np.square(values)
        elif mode == 'append':
            if k == -1:
                raise Exception("In append mode, index k is needed")
            else:
                distrib[i, :, k] = values


def get_distrib_write_dir(conf, phenotype, feature):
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
    write_dir = os.path.join(conf['save_dir'], phenotype, 'analysis',
                             'vertex', 'features', feature,
                             conf['group'], 'distribs', 'voronois')
    return write_dir


def write_distribution(distrib, conf, phenotype, feature):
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
    write_dir = get_distrib_write_dir(conf, phenotype, feature)
    os.makedirs(write_dir, exist_ok=True)
    mean_file = '_'.join([phenotype, feature,
                         'voronoi', conf['nb_seeds'], 'avg']) + '.gii'
    sem_file = '_'.join([phenotype, feature,
                         'voronoi', conf['nb_seeds'], 'se']) + '.gii'
    # Save distribution as Gifti for further use
    mean_tex = aims.TimeTexture(distrib[:, :, 0].T)
    aims.write(mean_tex, os.path.join(write_dir, mean_file))
    sem_tex = aims.TimeTexture(distrib[:, :, 1].T)
    aims.write(sem_tex, os.path.join(write_dir, sem_file))


def get_distribution(conf, nb_seeds, phenotype, feature):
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
    write_dir = get_distrib_write_dir(conf, phenotype, feature)
    mean_file = '_'.join([phenotype, feature,
                         'voronoi', str(nb_seeds), 'avg']) + '.gii'
    distrib = aims.read(os.path.join(write_dir, mean_file))
    return distrib


def voronoi_distribution(conf, phenotype, feature, verbose=0):
    """
    Computes a matrix (nb_subjects, 64984, 2) for comparison purposes.
    Mean and standard error are computed.
    Each row correspond to the associated vertex value of the phenotype of a
    subject averaged across all voronoi parcellations.
    Write distribution as 2 gifti files.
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
    name = conf['name']
    if verbose:
        print('[%s, %s, %s] Start' % (name, phenotype, feature))
    subjects = helpers.read_subjects(conf, 'analysis')
    distrib = np.zeros((len(subjects), 64984, 2))
    n = conf['nb_inputs']
    cconf = deepcopy(conf)
    for i in range(n):
        config.set(cconf, 'name', '_'.join([name, str(i)]))
        df = helpers.read(cconf, phenotype, 'csv')
        tex = aims.read(cconf['texture'])
        parc = deepcopy(tex[0].np)
        # Update distribution
        update_distribution(distrib, parc, df, feature, subjects, 'add')
    # Mean accross n voronois
    distrib[:, :, 0] /= n
    # Standard error
    distrib[:, :, 1] = np.sqrt(distrib[:, :, 1] / n
                               - np.square(distrib[:, :, 0])) / np.sqrt(n)
    # Write results as numpy archive
    write_distribution(distrib, conf, phenotype, feature)
    if verbose:
        print('[%s, %s, %s] Time:' % (name, phenotype, feature),
              time.time() - t)


# T-test functions
def ttest(v1, v2, weights=(None, None), alternative='two-sided'):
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
    w1, w2 = weights
    if w1 is None:
        w1 = np.ones_like(v1)
    if w2 is None:
        w2 = np.ones_like(v2)
    # Remove nans
    x1 = v1[~np.isnan(v1)]
    wx1 = w1[~np.isnan(v1)]
    x2 = v2[~np.isnan(v2)]
    wx2 = w2[~np.isnan(v2)]
    tstat, pvalue, _ = weightstats.ttest_ind(x1, x2,
                                             alternative=alternative,
                                             usevar='unequal',
                                             weights=(wx1, wx2),
                                             value=0)
    return tstat, pvalue


def compare(conf1, conf2, phenotype, feature, alternative='less',
            weighted=False, correction='bonferroni', verbose=0):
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
    name1 = conf1['name']
    name2 = conf2['name']
    if type(phenotype) is list:
        phenotype_name = '-'.join(phenotype)
    else:
        phenotype_name = phenotype
    if verbose:
        print(f'[{phenotype_name}, {feature}, {alternative}]\
              {name1} vs {name2}')
    path1 = conf1['analysis']['subjects_path']
    path2 = conf2['analysis']['subjects_path']
    group1 = conf1['analysis']['group']
    group2 = conf2['analysis']['group']
    if path1 == path2 and group1 == group2:
        subjects = helpers.read_subjects(conf1, 'analysis')
    else:
        raise Exception('Configurations should have the same subject group')
    # Read phenotype csv
    filename1 = helpers.get_filename(conf1, phenotype_name)
    df1 = pd.read_csv(filename1)
    filename2 = helpers.get_filename(conf2, phenotype_name)
    df2 = pd.read_csv(filename2)
    values1, values2, weights1, weights2 = [], [], [], []
    for i, subject in enumerate(subjects):
        if i == 0 or conf1['type'] == 'individual':
            parc1 = inout.load_parcellation(conf1, subject)
            if parc1 is np.void:
                parc1 = np.ones(conf1['nb_vertices']) * np.nan
        if i == 0 or conf2['type'] == 'individual':
            parc2 = inout.load_parcellation(conf2, subject)
            if parc2 is np.void:
                parc2 = np.ones(conf2['nb_vertices']) * np.nan
        # Get values
        tab1, we1 = get_values(parc1, df1, feature, subject)
        tab2, we2 = get_values(parc2, df2, feature, subject)
        values1.append(tab1)
        values2.append(tab2)
        weights1.append(we1)
        weights2.append(we2)
    # Convert to numpy array
    v1 = np.asarray(values1)
    v2 = np.asarray(values2)
    w1 = np.asarray(weights1)
    w2 = np.asarray(weights2)
    # Computes ttest scores
    # statistic, pvalue = stats.ttest_ind(v1, v2, axis=0,
    #                                     nan_policy='omit',
    #                                     equal_var=False,
    #                                     alternative=alternative)
    statistic = np.zeros_like(v1[0])
    pval = np.ones_like(v1[0])
    for i in range(v1.shape[1]):
        if weighted:
            weights = (w1[:, i], w2[:, i])
        else:
            weights = (None, None)
        tstat, pvalue = ttest(v1[:, i], v2[:, i],
                              weights,
                              alternative=alternative)
        statistic[i] = tstat
        pval[i] = pvalue
    # Correction
    if correction == 'bonferroni':
        pval *= pval.size
    # Build paths
    path_stats = os.path.join(conf1['save_dir'], phenotype_name, 'analysis',
                              'vertex', 'ttest', feature)
    os.makedirs(path_stats, exist_ok=True)
    # Make textures
    statistic_tex = aims.TimeTexture(statistic)
    pvalue_tex = aims.TimeTexture(pval)
    # Write textures
    if weighted:
        we = 'w'
    else:
        we = ''
    statistic_filename = os.path.join(path_stats,
                                      '_'.join([phenotype_name, group1,
                                                we + feature,
                                                name1, alternative, name2,
                                                'tstat.gii']))
    pvalue_filename = os.path.join(path_stats,
                                   '_'.join([phenotype_name, group1,
                                             we + feature,
                                             name1, alternative, name2,
                                             f'pvalue_{correction}.gii']))
    aims.write(statistic_tex, statistic_filename)
    aims.write(pvalue_tex, pvalue_filename)
    # Remove .minf
    os.remove(statistic_filename + '.minf')
    os.remove(pvalue_filename + '.minf')
    if verbose:
        print(f'[{phenotype_name}, {feature}, {alternative}]\
              {name1} vs {name2}:',
              time.time() - t)


# Analysis
def analysis(conf, phenotype, verbose=0):
    """
    If nb_inputs given in configuration: template mode is used.
    If neighborhood provided in configuration: regional mode is computed.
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
    name = conf['name']
    if type(phenotype) is list:
        phenotype_name = '-'.join(phenotype)
    else:
        phenotype_name = phenotype
    if verbose:
        print(f'[{name}, {phenotype_name}] Start analysis')
    # If nb_inputs provided, use template mode
    if 'nb_inputs' in conf.keys():
        dfs = []
        cconf = deepcopy(conf)
        n = int(conf['nb_inputs'])
        for i in range(n):
            config.set(cconf, 'input', str(i))
            config.set(cconf, 'name', '_'.join([name, str(i)]))
            df = helpers.read(cconf, phenotype_name, 'csv')
            if 'neighborhood' in cconf:
                neighborhood = helpers.get_neighborhood(cconf)
                df['ref_label'] = np.vectorize(
                    neighborhood.__getitem__)(df.label)
            dfs.append(df)
        df = pd.concat(dfs)
    else:
        n = 1
        df = helpers.read(conf, phenotype_name, 'csv')
        if 'neighborhood' in conf:
            neighborhood = helpers.get_neighborhood(conf)
            df['ref_label'] = np.vectorize(neighborhood.__getitem__)(df.label)
    # Group the dataframes according to mode
    grouped_dfs = []
    if 'neighborhood' in conf:
        # Regional mode
        grouped_dfs.append(df.groupby(['IID', 'ref_label']))
    # Wholebrain mode
    grouped_dfs.append(df.drop(columns={'ref_label'},
                               errors='ignore').groupby(['IID']))
    for grouped_df in grouped_dfs:
        # Compute mean and std
        mean_df = grouped_df.mean()
        std_df = grouped_df.std()
        # Insert number of parcels
        count = grouped_df.count().iloc[:, 0]
        idx = mean_df.columns.get_loc("label") + 1
        mean_df.insert(idx, 'nb_parcels', count / n)
        std_df.insert(idx, 'nb_parcels', count / n)
        # Drop irrelevant label column
        mean_df.drop(columns={'label'}, inplace=True)
        std_df.drop(columns={'label'}, inplace=True)
        # Write results
        if 'ref_label' in mean_df.reset_index():
            mode = 'regional'
        else:
            mode = 'wholebrain'
        write_dir = os.path.join(conf['save_dir'], phenotype_name,
                                 'analysis', mode)
        os.makedirs(write_dir, exist_ok=True)
        mean_file = os.path.join(write_dir,
                                 '_'.join([phenotype_name, name,
                                           'mean']) + '.csv')
        std_file = os.path.join(write_dir,
                                '_'.join([phenotype_name, name,
                                          'std']) + '.csv')
        mean_df.to_csv(mean_file)
        std_df.to_csv(std_file)
    if verbose:
        print(f'[{name}, {phenotype_name}] Duration:',
              time.time() - t)


def compute_texture(conf, phenotype, feature, verbose=0):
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
    name = conf['name']
    if type(phenotype) is list:
        phenotype_name = '-'.join(phenotype)
    else:
        phenotype_name = phenotype
    if verbose:
        print(f'[{phenotype_name}, {feature}, {name}] Compute textures')
    group = helpers.get_group_name(conf, key='analysis')
    subjects = helpers.read_subjects(conf, 'analysis')
    # Read phenotype csv
    filename = helpers.get_filename(conf, phenotype_name)
    df = pd.read_csv(filename)
    values = []
    for i, subject in enumerate(subjects):
        parc = inout.load_parcellation(conf, subject)
        if parc is np.void:
            parc = np.ones(64984) * np.nan
        # Get values
        tab, _ = get_values(parc, df, feature, subject)
        values.append(tab)
    # Convert to numpy array
    v = np.asarray(values)
    mean = np.nanmean(v, axis=0)
    norm = processing.normalizer(mean)
    # Build paths
    path_raw = os.path.join(conf['save_dir'], phenotype_name, 'analysis',
                            'vertex', 'textures', feature, 'raw')
    os.makedirs(path_raw, exist_ok=True)
    path_norm = os.path.join(conf['save_dir'], phenotype_name, 'analysis',
                             'vertex', 'textures', feature, 'normalized')
    os.makedirs(path_norm, exist_ok=True)
    path_distrib = os.path.join(conf['save_dir'], phenotype_name, 'analysis',
                                'vertex', 'textures', feature, 'distribution')
    os.makedirs(path_norm, exist_ok=True)
    # Save mean
    mean_tex = aims.TimeTexture(mean)
    filename = os.path.join(path_raw,
                            '_'.join([phenotype_name, group,
                                      feature,
                                      name + '.gii']))
    aims.write(mean_tex, filename)
    os.remove(filename + '.minf')
    # Save normalized
    norm_tex = aims.TimeTexture(norm)
    filename = os.path.join(path_norm,
                            '_'.join([phenotype_name, group,
                                      feature,
                                      name, 'norm.gii']))
    aims.write(norm_tex, filename)
    os.remove(filename + '.minf')
    # Save all subjects
    distrib_tex = aims.TimeTexture(v.T)
    distrib_filename = os.path.join(path_distrib,
                                    '_'.join([phenotype_name, group,
                                              feature,
                                              name, 'distrib.gii']))
    aims.write(distrib_tex, distrib_filename)
    os.remove(filename + '.minf')
    if verbose:
        print(f'[{phenotype_name}, {feature}, {name}] Duration:',
              time.time() - t)


# Constellation specific functions
def constellation_regional(conf, phenotype, verbose=0):
    """
    For constel-regions mode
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
    scheme = conf['name']
    if verbose:
        print(f"[{phenotype}, {scheme}] Start regional analysis")
    t = time.time()
    nom = helpers.read_nomenclature(conf['nomenclature'],
                                    exclude_labels=['-1', '4', '36', '41'])
    means = []
    for label in nom:
        for kmax in range(2, 13):
            conf['nb_seeds'] = str(kmax)
            conf['region'] = nom[label]['Label']
            df = helpers.read(conf, phenotype, 'csv')
            # Compute scores
            wfeatures = []
            for feature in ['snr', 'rho']:
                if feature in df:
                    wfeature = 'w'+feature
                    wfeatures.append(wfeature)
                    df[wfeature] = df.sample_size * df[feature]
            counts = df.groupby('IID').count()
            mean = df.groupby('IID').mean()
            sum = df.groupby('IID').sum()
            for wfeature in wfeatures:
                mean[wfeature] = sum[wfeature] / sum['sample_size']
            # Insert right labels
            mean['label'] = counts['label']
            mean.insert(0, 'kmax', kmax)
            mean.insert(0, 'region', nom[label]['Label'])
            mean.rename(columns={'label': 'keff'}, inplace=True)
            mean.insert(0, 'label', label)
            means.append(mean)
    data = pd.concat(means)
    d = os.path.join(conf['save_dir'], phenotype,
                     'analysis', 'scores')
    os.makedirs(d, exist_ok=True)
    filename = os.path.join(d, '_'.join([phenotype, scheme,
                                         'regional']) + '.csv')
    data = data.sort_values(['IID', 'region', 'kmax'])
    data.to_csv(filename)
    if verbose:
        print(f"[{phenotype}, {scheme}] Regional analysis duration",
              time.time() - t)


def constellation_scores(conf, phenotype, verbose=0):
    """
    For constel-regions mode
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
    scheme = conf['name']
    if verbose:
        print(f"[{phenotype}, {scheme}] Start scores")
    t = time.time()
    nom = helpers.read_nomenclature(conf['nomenclature'],
                                    exclude_labels=['-1', '4', '36', '41'])
    means = []
    for label in nom:
        for kmax in range(2, 13):
            conf['nb_seeds'] = str(kmax)
            conf['region'] = nom[label]['Label']
            df = helpers.read(conf, phenotype, 'scores')
            # Compute scores
            mean = df.mean()
            # Insert columns
            mean.insert(0, 'kmax', kmax)
            mean.insert(0, 'region', nom[label]['Label'])
            mean.insert(0, 'label', label)
            mean.remove(columns=['IID'], inplace=True)
            means.append(mean)
    data = pd.concat(means)
    d = os.path.join(conf['save_dir'], phenotype,
                     'analysis', 'scores')
    os.makedirs(d, exist_ok=True)
    filename = os.path.join(d, '_'.join([phenotype, scheme,
                                         'clustering_scores']) + '.csv')
    data = data.sort_values(['region', 'kmax'])
    data.to_csv(filename)
    if verbose:
        print(f"[{phenotype}, {scheme}] Regional analysis duration",
              time.time() - t)


def constellation_pdf_analysis(conf, phenotype, adjust=True,
                               bootstrapping=True, verbose=0):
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
    if type(phenotype) is list:
        phenotype = '-'.join(phenotype)
    group = helpers.get_group_name(conf, key='analysis')
    name = conf['name']
    if verbose:
        t = time.time()
        print(f'[{phenotype}, {group}, {name}] Start PDF analysis')
    exclude = helpers.get_exclude_labels(conf)
    subjects = helpers.read_subjects(conf, 'analysis')
    nom = helpers.read_nomenclature(conf['nomenclature'],
                                    exclude_labels=['-1', '4', '36', '41'])
    results = {'IID': [], 'label': [], 'region': [], 'kmax': [], 'keff': [],
               'gcnr': [], 'gcnr_adjusted': [], 'mind': []}
    first_time = True
    interp = None
    for label in nom:
        for kmax in range(2, 13):
            conf['nb_seeds'] = str(kmax)
            conf['region'] = nom[label]['Label']
            pdf = helpers.read(conf, phenotype, 'pickle')
            for subject in subjects:
                if subject in pdf:
                    kdes = [pdf[subject][i] for i in pdf[subject].keys()
                            if i not in exclude]
                    # Initialize scores
                    empty = {'mean': np.nan, 'weighted': np.nan}
                    gcnr = empty
                    gcnr_adjusted = empty
                    mind = empty
                    if adjust and first_time:
                        dim = kdes[0].d
                        # Compute interpolation once
                        interp = processing.interpolation(dim, niter=5000)
                        first_time = False
                    keff = len(kdes)
                    if keff > 1:
                        gcnr = processing.compute_contrast(kdes, 'gcnr',
                                                           'mean')
                        if adjust:
                            gcnr_adjusted = processing.compute_contrast(kdes,
                                                                        'gcnr',
                                                                        'mean',
                                                                        interp)
                        mind = processing.compute_contrast(kdes, 'mind',
                                                           'mean')
                    # Append results
                    results['IID'].append(subject)
                    results['label'].append(label)
                    results['region'].append(nom[label]['Label'])
                    results['kmax'].append(kmax)
                    results['keff'].append(keff)
                    results['gcnr'].append(gcnr['mean'])
                    results['gcnr_adjusted'].append(gcnr_adjusted['mean'])
                    results['mind'].append(mind['mean'])
    data = pd.DataFrame(results)
    write_pdf(conf, phenotype, data)
    if verbose:
        print(f"[{phenotype}, {group}, {name}] PDF analysis duration:",
              time.time() - t)
    if bootstrapping:
        pdf_bootstrapping(conf, phenotype, niter=1000, verbose=verbose)


def prun_constellation_analysis(confs, phenotypes, mode='regional',
                                nb_processes=10, adjust=True,
                                bootstrapping=True, verbose=0):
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
    args = []
    t = time.time()
    for conf in confs:
        for phenotype in phenotypes:
            if mode == 'regional':
                args.append((conf, phenotype, verbose))
            elif mode == 'scores':
                args.append((conf, phenotype, verbose))
            elif mode == 'pdf':
                args.append((conf, phenotype, adjust, bootstrapping, verbose))
    with Pool(nb_processes) as pool:
        if mode == 'regional':
            pool.starmap(constellation_regional, args)
        elif mode == 'scores':
            pool.starmap(constellation_scores, args)
        elif mode == 'pdf':
            pool.starmap(constellation_pdf_analysis, args)
    if verbose:
        print(f'[{mode}] Duration analysis:', time.time() - t)


# Parallel run functions
def prun_voronoi_distribution(template_conf, phenotypes,
                              nb_processes=10, verbose=0):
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
    seeds = [68, 148, 192, 360] + [x for x in range(100, 1100, 100)]
    args = []
    t = time.time()
    for nb_seeds in seeds:
        name = '_'.join([template_conf['name'], str(nb_seeds)])
        conf = config.clone_conf(template_conf, {'name': name,
                                                 'nb_seeds': str(nb_seeds)})
        for phenotype in phenotypes:
            for feature in ['sem', 'snr']:
                args.append((conf, phenotype, feature, verbose))
    with Pool(nb_processes) as pool:
        pool.starmap(voronoi_distribution, args)
    if verbose:
        print('Time voronoi distributions:', time.time() - t)


def prun_voronoi_analysis(template_conf, phenotypes, nb_processes=10,
                          verbose=0):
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
    seeds = [68, 148, 192, 360] + [x for x in range(100, 1100, 100)]
    args = []
    t = time.time()
    for nb_seeds in seeds:
        name = '_'.join([template_conf['name'], str(nb_seeds)])
        conf = config.clone_conf(template_conf, {'name': name,
                                                 'nb_seeds': str(nb_seeds)})
        for phenotype in phenotypes:
            args.append((conf, phenotype, verbose))
    with Pool(nb_processes) as pool:
        pool.starmap(analysis, args)
    if verbose:
        print('Time voronoi analysis:', time.time() - t)


def prun_compare(confs, phenotypes, features, alternative='larger',
                 weighted=False, correction='bonferroni', nb_processes=10,
                 verbose=0):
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
    args = []
    for i in range(len(confs)):
        for j in range(i+1, len(confs)):
            for phenotype in phenotypes:
                for feature in features:
                    args.append((confs[i], confs[j], phenotype, feature,
                                 alternative, weighted, correction,
                                 verbose))
    with Pool(nb_processes) as pool:
        pool.starmap(compare, args)


def prun_analysis(confs, phenotypes, nb_processes=10, verbose=0):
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
    args = []
    t = time.time()
    for conf in confs:
        for phenotype in phenotypes:
            args.append((conf, phenotype, verbose))
    with Pool(nb_processes) as pool:
        pool.starmap(analysis, args)
    if verbose:
        print('Time analysis:', time.time() - t)


def prun_compute_texture(confs, phenotypes, feature,
                         nproc=10, verbose=0):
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
    args = []
    for conf in confs:
        for phenotype in phenotypes:
            args.append((conf, phenotype, feature, verbose))
    nb_processes = min(nproc, len(confs) * len(phenotypes))
    with Pool(nb_processes) as pool:
        pool.starmap(compute_texture, args)


if __name__ == '__main__':
    multimodal = ['thickness', 'thicknesscorr', 'myelin',
                  'ndi', 'odi', 'fa', 'md',  'volume']
    multimodal2 = ['thickness', 'thicknesscorr', 'myelin',
                   'ndi', 'odi', 'fa', 'md']
    multimodal_random = ['thickness', 'random_thickness', 'thicknesscorr',
                         'myelin', 'ndi', 'odi', 'fa', 'md',  'volume']
    phenotypes = ['thickness', 'random_thickness',
                  'thicknesscorr', 'myelin',
                  'ndi', 'odi', 'fa', 'md', 'volume'] + [multimodal]
    # Resting state
    # phenotypes = ['rs']
    # conf = config.get_conf('./configs.yaml', 'constel-regions-cleaned')
    # prun_constellation_scores(conf, phenotypes, 1,
    #                           scheme='constel-regions-cleaned', verbose=1)
    # prun_constellation_pdf_analysis(conf, phenotypes, 8,
    #                                 'constel-regions-atlas-cleaned', 1)
    # conf = config.get_conf('./configs.yaml', 'constel-regions-atlas-cleaned')
    # prun_constellation_scores(conf, phenotypes, 1,
    #                           scheme='constel-regions-atlas-cleaned',
    #                           verbose=1)

    # PDF analysis
    # names = ['constel-regions-cleaned',
    #          'constel-regions-atlas-cleaned',
    #          'constel-regions-mrtrix-cleaned',
    #          'constel-regions-mrtrix-atlas-cleaned']
    # confs = config.load_confs(keys=names)
    # prun_constellation_analysis(confs, ['random'], 'pdf',
    #                             nb_processes=4, adjust=True,
    #                             bootstrapping=True,
    #                             verbose=1)

    # Analysis
    # confs = config.load_confs(exclude=['voronoi'])
    # prun_analysis(confs, [multimodal], len(confs), verbose=1)

    # Comparison
    # compare(config.load_conf('glasser'),
    #         config.load_conf('constellation-mrtrix-atlas'),
    #         multimodal, 'rho', alternative='larger', weighted=False,
    #         correction='bonferroni', verbose=1)
    # compare(config.load_conf('schaefer400'),
    #         config.load_conf('constellation-mrtrix-atlas'),
    #         'rs', 'rho', alternative='larger', weighted=False,
    #         correction='bonferroni', verbose=1)
    # compare(config.load_conf('constellation-fsl-atlas'),
    #         config.load_conf('glasser'),
    #         'sc_fsl', 'rho', alternative='larger', weighted=False,
    #         correction='bonferroni', verbose=1)
    # compare(config.load_conf('constellation-fsl-atlas'),
    #         config.load_conf('schaefer400'),
    #         'sc_fsl', 'rho', alternative='larger', weighted=False,
    #         correction='bonferroni', verbose=1)
    # compare(config.load_conf('glasser'),
    #         config.load_conf('schaefer400'),
    #         'sc_fsl', 'rho', alternative='larger', weighted=False,
    #         correction='bonferroni', verbose=1)

    # confs = config.load_confs(keys=['constellation-mrtrix',
    #                           'constellation-mrtrix-atlas',
    #                           'constellation-fsl',
    #                           'constellation-fsl-atlas',
    #                           'glasser',
    #                           'schaefer400'])
    confs = config.load_confs(keys=['glasser',
                              'constellation-mrtrix-atlas',
                              'schaefer400'])
    phenotypes = [multimodal] + ['sc_mrtrix', 'rs']
    prun_compute_texture(confs, phenotypes, 'rho', nproc=10,
                         verbose=1)
