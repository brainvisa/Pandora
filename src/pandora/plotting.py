import os
import shutil
import glob
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

path = '/neurospin/hbp/Users/clanglet/phenotypes'
plot_path = '/neurospin/hbp/Users/clanglet/phenotypes_plotting/'
nom_path  = '/neurospin/hbp/Users/clanglet/constel_utils/nomenclature_desikan_freesurfer.txt'
sns.set_theme()
# pd.options.mode.use_inf_as_na = True


# Auxialliary functions
# def read_nomenclature(nomenclature_path, exclude_labels=[]):
#     if nomenclature_path is not None:
#         nom = {}
#         with open(nomenclature_path, 'r') as file:
#             for line in file.readlines():
#                 label, name = line.strip().split(' ')
#                 if label not in exclude_labels:
#                     nom[label] = name
#     else:
#         nom = None
#     return nom

def read_nomenclature(nomenclature_path, exclude_labels=[]):
    """
    Reads a nomenclature file. Labels to exclude can be specified.
    Format of the file should be: `label name`.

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
    if nomenclature_path is not None:
        nom = {}
        with open(nomenclature_path, 'r') as file:
            for line in file.readlines():
                label, name = line.strip().split(' ')
                if label not in exclude_labels and\
                        int(label) not in exclude_labels:
                    nom[int(label)] = {'Label': name}
    else:
        nom = None
    return nom


def get_region(label):
    if int(label) not in nom:
        return 'default'
    return nom[int(label)]['Label']


def add_regions(df, nom):
    idx = df.columns.get_loc('ref_label') + 1
    df.insert(idx, 'region', np.vectorize(get_region)(df.ref_label))
    return df


def hist(phenotype, feature, threshold=None):
    data_path = os.path.join(path, phenotype, 'data')
    plot_path = os.path.join(path, phenotype, 'plotting', feature)
    os.makedirs(plot_path, exist_ok=True)
    csvs = glob.glob(os.path.join(data_path, '*.csv'))
    for csv in csvs:
        # Set file info
        filename = os.path.splitext(
                    os.path.basename(csv))[0] + '_%s.png' % feature
        # Read data
        df = pd.read_csv(csv)
        if threshold is not None:
            df = df[df[feature] <= threshold]
        # Seaborn
        sns.displot(data=df, x=feature)
        # Customize with matplotlib
        plt.savefig(os.path.join(plot_path, filename))
        plt.close()


def hist_voronois(phenotype, feature, threshold=None, n=10):
    data_path = os.path.join(path, phenotype, 'data', 'voronois')
    plot_path = os.path.join(path, phenotype, 'plotting', feature, 'voronois')
    os.makedirs(plot_path, exist_ok=True)
    for nb_seeds in range(100, 1100, 100):
        for i in range(n):
            # Set file info
            name = '%s_voronoi_%s_%s.csv' % (phenotype, nb_seeds, i)
            csv = os.path.join(data_path, str(nb_seeds), name)
            filename = os.path.splitext(
                        os.path.basename(csv))[0] + '_%s.png' % feature
            # Read data
            df = pd.read_csv(csv)
            if threshold is not None:
                df = df[df[feature] <= threshold]
            # Seaborn
            sns.displot(data=df, x=feature)
            # Customize with matplotlib
            plt.savefig(os.path.join(plot_path, filename))
            plt.close()


def density_comparison(phenotype, feature, threshold=None):
    data_path = os.path.join(path, phenotype, 'data')
    plot_path = os.path.join(path, phenotype, 'plotting', feature)
    os.makedirs(plot_path, exist_ok=True)
    csvs = glob.glob(os.path.join(data_path, '*.csv'))
    fig, ax = plt.subplots()
    for i, csv in enumerate(csvs):
        parcellation = os.path.splitext(csv.split("_")[1])[0]
        print(parcellation)
        # Read data
        df = pd.read_csv(csv)
        if threshold is not None:
            df = df[df[feature] <= threshold]
        # Seaborn
        sns.kdeplot(data=df, x=feature)
    # Set file info
    filename = phenotype + '_comparison_' + feature + '.png'
    # Customize with matplotlib
    plt.savefig(os.path.join(plot_path, filename))
    plt.close()


# Regional plotting
def regional_scores(phenotype, x, nom,
                    schemes=['voronoi'],
                    parcellations=[],
                    use_cache=False, remove=False, verbose=0):
    # with open('/neurospin/hbp/Users/clanglet/constel_utils/100S.txt', 'r') as file:
    #     subjects = eval(file.readline())
    if phenotype == 'rs':
        score = 'rho'
    else:
        score = 'snr'
    df_list = []
    group = '1004S'
    names = schemes + parcellations
    s = '_'.join(names)
    if verbose:
        print(f'[{phenotype}, {s}] Plotting regional mode')
    # Directory management
    plot_dir = os.path.join(path, phenotype, 'plotting', 'regional',
                            'scores')
    image_dir = os.path.join(plot_dir, 'images', 'comparison', s)
    if remove and os.path.exists(image_dir):
        shutil.rmtree(image_dir)
    os.makedirs(image_dir, exist_ok=True)
    if 'voronoi' in schemes:
        csv = os.path.join(plot_dir, '_'.join([phenotype, 'voronoi',
                                               f'{group}.csv']))
        if use_cache and os.path.exists(csv):
            v_df = pd.read_csv(csv)
        else:
            seeds = [x for x in range(100, 1100, 100)]
            for nb_seeds in seeds:
                filename = os.path.join(path, phenotype, 'analysis', 'regional',
                                        '_'.join([phenotype, 'voronoi',
                                                  str(nb_seeds), 'mean.csv']))
                df = pd.read_csv(filename)
                df.insert(1, 'nb_seeds', nb_seeds)
                # df_list.append(df.loc[subjects])
                df_list.append(df)
            v_df = pd.concat(df_list).sort_values(['IID', 'nb_seeds'])
            v_df = add_regions(v_df, nom)
            v_df.reset_index()
            v_df.to_csv(csv, index=False)
        schemes.remove('voronoi')
        plot_voronoi = True
    else:
        plot_voronoi = False
    dfs = {}
    for scheme in schemes:
        csv = os.path.join(path, phenotype, 'analysis', 'scores',
                           '_'.join([phenotype, scheme,
                                     'scores.csv']))
        df = pd.read_csv(csv)
        dfs[scheme] = df
    for parcellation in parcellations:
        csv = os.path.join(path, phenotype, 'analysis', 'regional',
                           '_'.join([phenotype, parcellation,
                                     'mean.csv']))
        df = pd.read_csv(csv)
        df = add_regions(df, nom)
        df.rename(columns={'nb_parcels': x}, inplace=True)
        dfs[parcellation] = df
    labels = nom.keys()
    for label in labels:
        region = nom[label]['Label']
        # Plotting
        f, ax = plt.subplots(1, 1, constrained_layout=True)
        if plot_voronoi:
            plot_df = v_df[v_df['ref_label'] == int(label)]
            plot_df = plot_df.groupby(['nb_seeds']).mean()
            plot_df.rename(columns={'nb_parcels': x}, inplace=True)
            sns.lineplot(data=plot_df, x=x, y=score, label='voronois',
                         color='red', err_style='band', errorbar='sd', ax=ax)
        for key in dfs.keys():
            df = dfs[key]
            df = df[df['region'] == region]
            if 'kmax' in df:
                mean_df = df.groupby(['region', 'kmax']).mean()
                std_df = df.groupby(['region', 'kmax']).std()
                snr_df = mean_df / std_df
            else:
                mean_df = df.groupby(['region']).mean()
                std_df = df.groupby(['region']).std()
                snr_df = mean_df / std_df
            sns.scatterplot(data=mean_df, x=x, y=score,
                            label=key, ax=ax)
            # TODO
            # sns.scatterplot(data=snr_df, x=x, y='wsnr',
            #                 label=key, ax=ax[1])
        n = len(schemes) + len(parcellations) + 1
        sns.move_legend(ax, "upper left", bbox_to_anchor=(1, 1),
                        title='parcellations', frameon=False,
                        fontsize='x-small')
        # sns.move_legend(ax, "lower center", bbox_to_anchor=(.5, 1),
        #                 ncol=n, title=None, frameon=False,
        #                 fontsize='x-small')
        filename = os.path.join(image_dir, '_'.join([phenotype, 'comparison',
                                                     group, f'{region}.png']))
        f.suptitle(region)
        plt.savefig(filename)
        plt.close()


def voronois_regional_multiple(phenotypes, x, nom=None, use_cache=False):
    seeds = [x for x in range(100, 1100, 100)]
    # with open('/neurospin/hbp/Users/clanglet/constel_utils/100S.txt', 'r') as file:
    #     subjects = eval(file.readline())
    group = '1004S'
    if use_cache and nom is not None:
        labels = nom.keys()
        for label in labels:
            region = nom[label]['Label']
            csv_dir = os.path.join(plot_path, 'csvs')
            csv = os.path.join(csv_dir, '_'.join(['voronoi', group,
                                                  region + '.csv']))
            plot_df = pd.read_csv(csv)
            image_dir = os.path.join(plot_path, 'regional', 'voronoi')
            for feature in ['sem', 'moe', 'snr']:
                g = sns.FacetGrid(plot_df, col="phenotype")
                # plot = sns.catplot(data=plot_df, kind='box', x='nb_seeds', y=feature)
                # plot = sns.relplot(data=plot_df, kind='line', x='nb_seeds', y=feature,
                #                     errorbar='sd')
                # g.map(sns.relplot, 'nb_seeds', 'snr', kind='line', errorbar='sd')
                g.map(sns.lineplot, x, feature, errorbar='sd')
                filename = os.path.join(image_dir, '_'.join(['voronoi', group, region,
                                                            feature + '.png']))
                g.figure.savefig(filename)
                plt.close(g.figure)
    else:
        df_list = []
        for phenotype in phenotypes:
            for nb_seeds in seeds:
                filename = os.path.join(path, phenotype, 'analysis', 'regional',
                                        '_'.join([phenotype, 'voronoi',
                                                  str(nb_seeds), 'mean.csv']))
                df = pd.read_csv(filename)
                df['phenotype'] = phenotype
                df['nb_seeds'] = nb_seeds
                df.set_index('IID')
                # df_list.append(df.loc[subjects])
                df_list.append(df)
        df = pd.concat(df_list).sort_values(['IID', 'nb_seeds', 'phenotype'])
        df['moe'] = 196 * df['sem']
        labels = pd.unique(df.ref_label)
        for label in labels:
            plot_df = df[df['ref_label'] == label]
            if nom is not None:
                region = nom[label]['Label']
            else:
                region = str(label)
            # Directory management
            csv_dir = os.path.join(plot_path, 'csvs')
            os.makedirs(csv_dir, exist_ok=True)
            csv = os.path.join(csv_dir, '_'.join(['voronoi', group,
                                                  region + '.csv']))
            plot_df.to_csv(csv, index=False)
            # Plotting
            image_dir = os.path.join(plot_path, 'regional', 'voronoi')
            os.makedirs(image_dir, exist_ok=True)
            for feature in ['sem', 'moe', 'snr']:
                g = sns.FacetGrid(plot_df, col="phenotype")
                # plot = sns.catplot(data=plot_df, kind='box', x='nb_seeds', y=feature)
                # plot = sns.relplot(data=plot_df, kind='line', x='nb_seeds', y=feature,
                #                     errorbar='sd')
                # g.map(sns.relplot, 'nb_seeds', 'snr', kind='line', errorbar='sd')
                g.map(sns.lineplot, x, feature, errorbar='sd')
                filename = os.path.join(image_dir, '_'.join(['voronoi', group,
                                                             region,
                                                             feature + '.png']))
                g.figure.savefig(filename)
                plt.close(g.figure)


def constellation_hist(phenotype, nom, schemes=['constel-regions'],
                       group='1004S', remove=False, verbose=0):
    subjects_path = f'/neurospin/hbp/Users/clanglet/constel_utils/subjects_lists/fsl/{group}.txt'
    with open(subjects_path) as file:
        subjects = list(map(int, eval(file.readline())))
    s = '_'.join(schemes)
    if verbose:
        print(f'[{phenotype}, {s}] Plotting constellation histograms')
    # Directory management
    plot_dir = os.path.join(path, phenotype, 'plotting', 'regional',
                            'scores')
    image_dir = os.path.join(plot_dir, 'images', 'histograms', s, group)
    if remove and os.path.exists(image_dir):
        shutil.rmtree(image_dir)
    os.makedirs(image_dir, exist_ok=True)
    dfs = []
    for scheme in schemes:
        csv = os.path.join(path, phenotype, 'analysis', 'scores',
                           '_'.join([phenotype, scheme,
                                     'scores.csv']))
        df = pd.read_csv(csv)
        df = df[df['IID'].isin(subjects)]
        df['scheme'] = scheme
        dfs.append(df)
    df = pd.concat(dfs)
    # labels = pd.unique(df.ref_label)
    labels = nom.keys()
    for label in labels:
        region = nom[label]['Label']
        plot_df = df[df['region'] == region]
        # Plotting
        # f, ax = plt.subplots(1, 1, constrained_layout=False)
        g = sns.FacetGrid(plot_df, col='kmax', col_wrap=4, hue="scheme")
        g.map(sns.histplot, "snr", alpha=.7)
        g.add_legend()
        filename = os.path.join(image_dir, '_'.join([phenotype, 'constel',
                                                     group, f'{region}.png']))
        # f.suptitle(region)
        g.figure.subplots_adjust(top=0.9)
        g.figure.suptitle(region)
        plt.savefig(filename)
        plt.close()


# Discern rate plotting
def voronois_discern_rate(phenotype, nom, use_cache=False, verbose=0):
    seeds = [x for x in range(100, 1100, 100)]
    df_list = []
    group = '1004S'
    if verbose:
        print(f'[{phenotype}] Plotting voronoi discern rate')
    # Directory management
    plot_dir = os.path.join(path, phenotype, 'plotting', 'regional', 'd-rate')
    image_dir = os.path.join(plot_dir, 'images')
    os.makedirs(image_dir, exist_ok=True)
    csv = os.path.join(plot_dir, '_'.join([phenotype, 'voronoi',
                                          group, 'd-rate.csv']))
    if use_cache and os.path.exists(csv):
        v_df = pd.read_csv(csv)
    else:
        for nb_seeds in seeds:
            filename = os.path.join(path, phenotype, 'analysis', 'd-rate',
                                    '_'.join([phenotype, 'voronoi',
                                              str(nb_seeds),
                                              'd-rate']) + '.csv')
            df = pd.read_csv(filename)
            # df = df.groupby('ref_label').mean()
            # df.reset_index()
            # print(df)
            df_list.append(df)
        v_df = pd.concat(df_list).sort_values(['ref_label', 'nb_seeds'])
        v_df.to_csv(csv, index=False)
    labels = nom.keys()
    for label in labels:
        region = nom[label]['Label']
        plot_df = v_df[v_df['ref_label'] == int(label)]
        f, ax = plt.subplots(1, 1, constrained_layout=True)
        sns.lineplot(data=plot_df, x='nb_seeds', y='rate', label='voronois',
                     color='red', err_style='band', errorbar='sd')
        filename = os.path.join(image_dir, '_'.join([phenotype, 'd-rate',
                                                     group, f'{region}.png']))
        f.suptitle(region)
        plt.savefig(filename)
        plt.close()


def voronois_discern_rate_multiple(phenotypes, use_cache=False, verbose=0):
    seeds = [x for x in range(100, 1100, 100)]
    df_list = []
    group = '1004S'
    if verbose:
        print('Plotting wholebrain multiple voronoi discern rate')
    # Directory management
    plot_dir = os.path.join(plot_path, 'wholebrain', 'd-rate')
    os.makedirs(plot_dir, exist_ok=True)
    csv = os.path.join(plot_dir, '_'.join(['voronoi',
                                          group, 'd-rate.csv']))
    if use_cache and os.path.exists(csv):
        v_df = pd.read_csv(csv)
    else:
        for phenotype in phenotypes:
            for nb_seeds in seeds:
                filename = os.path.join(path, phenotype, 'analysis', 'd-rate',
                                        '_'.join([phenotype, 'voronoi',
                                                  str(nb_seeds),
                                                  'd-rate']) + '.csv')
                df = pd.read_csv(filename)
                df = df.groupby('ref_label').mean()
                df.reset_index()
                df['phenotype'] = phenotype
                df_list.append(df)
            v_df = pd.concat(df_list).sort_values(['ref_label', 'nb_seeds',
                                                   'phenotype'])
            v_df.to_csv(csv, index=False)
    g = sns.FacetGrid(v_df, col="phenotype")
    g.map(sns.lineplot, 'nb_seeds', 'rate', errorbar='sd')
    filename = os.path.join(plot_dir, '_'.join(['voronois', group,
                                                'd-rate.png']))
    g.figure.savefig(filename)


# Wholebrain plotting
def voronois_wholebrain(phenotype):
    seeds = [x for x in range(100, 1100, 100)]
    # with open('/neurospin/hbp/Users/clanglet/constel_utils/100S.txt', 'r') as file:
    #     subjects = eval(file.readline())
    df_list = []
    group = '1004S'
    for nb_seeds in seeds:
        filename = os.path.join(path, phenotype, 'analysis', 'wholebrain',
                                '_'.join([phenotype, 'voronoi', str(nb_seeds),
                                          'mean.csv']))
        df = pd.read_csv(filename)
        # df_list.append(df.loc[subjects])
        df_list.append(df)
    plot_df = pd.concat(df_list).sort_values(['IID', 'nb_seeds'])
    # Directory management
    plot_dir = os.path.join(path, phenotype, 'plotting', 'wholebrain')
    image_dir = os.path.join(plot_dir, 'images')
    csv_dir = os.path.join(plot_dir, 'csvs')
    os.makedirs(image_dir, exist_ok=True)
    os.makedirs(csv_dir, exist_ok=True)
    csv = os.path.join(csv_dir, '_'.join([phenotype, 'voronoi',
                                          group, 'wholebrain.csv']))
    plot_df.to_csv(csv, index=False)
    # Plotting
    for feature in ['std']:  # 'snr', 'sem'
        # plot = sns.catplot(data=plot_df, kind='box', x='nb_seeds', y=feature)
        plot = sns.relplot(data=plot_df, kind='line', x='nb_seeds', y=feature,
                           errorbar='sd')
        filename = os.path.join(image_dir, '_'.join([phenotype, 'voronoi',
                                                     group,
                                                     feature + '.png']))
        plot.figure.savefig(filename)


def voronois_wholebrain_multiple(phenotypes, feature, use_cache=None):
    seeds = [x for x in range(100, 1100, 100)]
    # with open('/neurospin/hbp/Users/clanglet/constel_utils/100S.txt', 'r') as file:
    #     subjects = eval(file.readline())
    df_list = []
    group = '1004S'
    if use_cache is None:
        for phenotype in phenotypes:
            for nb_seeds in seeds:
                filename = os.path.join(path, phenotype, 'analysis', 'wholebrain',
                                        '_'.join([phenotype, 'voronois', str(nb_seeds),
                                                  'mean.csv']))
                df = pd.read_csv(filename)
                df['phenotype'] = phenotype
                df['nb_seeds'] = nb_seeds
                df.set_index('IID')
                # df_list.append(df.loc[subjects])
                df_list.append(df)
        plot_df = pd.concat(df_list).sort_values(['IID', 'nb_seeds', 'phenotype'])
        # Directory management
        csv_dir = os.path.join(plot_path, 'csvs')
        os.makedirs(csv_dir, exist_ok=True)
        csv = os.path.join(csv_dir, '_'.join(['voronois',
                                              group, 'wholebrain.csv']))
        plot_df.to_csv(csv, index=False)
    else:
        plot_df = pd.read_csv(use_cache)
    # Plotting
    image_dir = os.path.join(plot_path, 'wholebrain')
    os.makedirs(image_dir, exist_ok=True)
    # plot_df[feature] = np.log(plot_df[feature])
    plot_df.rename
    g = sns.FacetGrid(plot_df, col="phenotype")
    # plot = sns.catplot(data=plot_df, kind='box', x='nb_seeds', y=feature)
    # plot = sns.relplot(data=plot_df, kind='line', x='nb_seeds', y=feature,
    #                     errorbar='sd')
    # g.map(sns.relplot, 'nb_seeds', 'snr', kind='line', errorbar='sd')
    g.map(sns.lineplot, 'nb_seeds', feature, errorbar='sd')
    filename = os.path.join(image_dir, '_'.join(['voronois', group,
                                                 feature + '.png']))
    g.figure.savefig(filename)


# PDF analysis plotting
def constellation_pdf(phenotype, features,
                      schemes=['constel-regions'],
                      bootstrapped=True,
                      rename_table=None,
                      group='100S',
                      remove=False, verbose=0):
    if bootstrapped:
        mode = 'bootstrap'
        group = '1065S'
    else:
        mode = 'pdf'
        group = '100S'
    subjects_path = f'/neurospin/hbp/Users/clanglet/constel_utils/subjects_lists/common/{group}.txt'
    with open(subjects_path) as file:
        subs = eval(file.readline())
    subjects = []
    for sub in subs:
        subjects.append(int(sub))
    s = '_'.join(schemes)
    if type(phenotype) is list:
        phenotype = '-'.join(phenotype)
    if verbose:
        print(f'[{phenotype}, {s}] Plotting constellation PDF')
    dfs = {}
    for scheme in schemes:
        csv = os.path.join(path, phenotype, 'analysis', 'pdf',
                           '_'.join([phenotype, scheme,
                                     f'1065S_{mode}.csv']))
        df = pd.read_csv(csv)
        if mode == 'pdf':
            df = df[df['IID'].isin(subjects)]
        df['mind'] = 1 - df['mind']
        dfs[scheme] = df
    regions = list(pd.unique(df['region']))
    regions.insert(0, 'Wholebrain')
    # Directory management
    d = f'{path}/{phenotype}/plotting'
    image_dir_regional = os.path.join(d, 'regional', 'pdf')
    image_dir_wholebrain = os.path.join(d, 'wholebrain', 'pdf')
    if os.path.exists(image_dir_regional) and remove:
        shutil.rmtree(image_dir_regional)
    if os.path.exists(image_dir_wholebrain) and remove:
        shutil.rmtree(image_dir_wholebrain)
    os.makedirs(os.path.join(image_dir_regional, s), exist_ok=True)
    os.makedirs(image_dir_wholebrain, exist_ok=True)
    for region in regions:
        # Plotting
        nrows = 2
        ncols = len(schemes)
        f, ax = plt.subplots(nrows, ncols, constrained_layout=True)
        for i, scheme in enumerate(schemes):
            scheme_name = rename(scheme, rename_table)
            plot_df = dfs[scheme]
            if region != 'Wholebrain':
                plot_df = plot_df[plot_df['region'] == region]
            for feature in features:
                feature_name = rename(feature, rename_table)
                sns.lineplot(plot_df, x='kmax', y=feature, label=feature_name,
                             err_style='bars', errorbar='ci', ax=ax[0, i])
            sns.lineplot(plot_df, x='kmax', y='keff', color='brown',
                         err_style='band', errorbar='sd', ax=ax[1, i])
            ax[0, i].set_title(scheme_name)
            ax[0, i].set_xlabel('')
            ax[0, i].set_ylabel('')
            ax[0, i].get_legend().remove()
            ax[1, i].set_ylabel('')
        ax[0, 0].set_ylabel('Scores')
        ax[1, 0].set_ylabel('keff')
        ax[0, len(schemes)-1].legend(bbox_to_anchor=(1, 1),
                                     loc='upper left')
        f.suptitle(region)
        if region == 'Wholebrain':
            filename = os.path.join(image_dir_wholebrain,
                                    '_'.join([phenotype, s,
                                              group, f'{mode}.png']))
        else:
            filename = os.path.join(image_dir_regional, s,
                                    '_'.join([phenotype, 'constel',
                                              group, region, f'{mode}.png']))
        plt.savefig(filename)
        plt.close()


def constellation_pdf_multiple(phenotypes, features,
                               schemes=['constel-regions'],
                               bootstrapped=True,
                               remove=False, verbose=0):
    if bootstrapped:
        mode = 'bootstrap'
        group = '1065S'
    else:
        mode = 'pdf'
        group = '100S'
    subjects_path = f'/neurospin/hbp/Users/clanglet/constel_utils/subjects_lists/common/{group}.txt'
    with open(subjects_path) as file:
        subs = eval(file.readline())
    subjects = []
    for sub in subs:
        subjects.append(int(sub))
    s = '_'.join(schemes)
    if verbose:
        print(f'[{phenotypes}, {features}, {s}, {mode}] Plotting constellation regional PDF')
    dfs = {}
    for phenotype in phenotypes:
        if type(phenotype) is list:
            phenotype = '-'.join(phenotype)
            name = 'multimodal'
        else:
            name = phenotype
        dfs[name] = {}
        for scheme in schemes:
            csv = os.path.join(path, phenotype, 'analysis', 'pdf',
                               '_'.join([phenotype, scheme,
                                         f'1065S_{mode}.csv']))
            df = pd.read_csv(csv)
            if mode == 'pdf':
                df = df[df['IID'].isin(subjects)]
            df['mind'] = 1 - df['mind']
            dfs[name][scheme] = df
    regions = pd.unique(df['region'])
    # Directory management
    d = f'{plot_path}/regional/pdf'
    image_dir = os.path.join(d, s)
    if os.path.exists(image_dir) and remove:
        shutil.rmtree(image_dir)
    os.makedirs(image_dir, exist_ok=True)
    for region in regions:
        # Plotting
        nrows = len(phenotypes)+1
        ncols = len(schemes)
        width = 6.4 * ncols
        height = 4.8 * (nrows - 2)
        f, ax = plt.subplots(nrows, ncols, figsize=(width, height),
                             constrained_layout=False)
        for j, scheme in enumerate(schemes):
            ax[0, j].set_title(scheme)
            for i, phenotype in enumerate(phenotypes):
                if type(phenotype) is list:
                    # phenotype = '-'.join(phenotype)
                    phenotype_name = 'multimodal'
                else:
                    phenotype_name = phenotype
                plot_df = dfs[phenotype_name][scheme]
                plot_df = plot_df[plot_df['region'] == region]
                # mean_df = plot_df.groupby(['kmax', 'region']).mean()
                # std_df = plot_df.groupby(['kmax', 'region']).std()
                # snr_df = mean_df / std_df
                for feature in features:
                    sns.lineplot(plot_df, x='kmax', y=feature, label=feature,
                                 err_style='bars', errorbar='ci', ax=ax[i, j])
                if j != 0:
                    ax[i, j].set_ylabel('')
                elif i != nrows - 1:
                    ax[i, j].set_ylabel(phenotype_name)
                ax[i, j].set_xlabel('')
                ax[i, j].get_legend().remove()
            sns.lineplot(plot_df, x='kmax', y='keff', color='brown',
                         err_style='band', errorbar='sd', ax=ax[nrows-1, j])
            ax[nrows-1, j].set_ylabel('')
        filename = os.path.join(image_dir, '_'.join(['constel',
                                                     group, region,
                                                     f'{mode}.png']))
        # plt.subplots_adjust(right=0.7)
        # ax[0, 0].set_ylabel('Scores')
        ax[nrows-1, 0].set_ylabel('keff')
        # ax[0, 0].legend(loc='upper left')
        ax[0, len(schemes)-1].legend(bbox_to_anchor=(1, 1), loc='upper left')
        f.suptitle(region)
        plt.savefig(filename)
        plt.close()
        print(region)


def rename(key, rename_table):
    if rename_table is not None and key in rename_table:
        return rename_table[key]
    else:
        return key


if __name__ == '__main__':
    nom = read_nomenclature(nom_path, ['-1', '4', '36', '41'])
    multimodal = ['thickness', 'thicknesscorr',
                  'myelin', 'ndi', 'odi', 'fa', 'md',  'volume']
    phenotypes = ['thickness', 'random', 'thicknesscorr',
                  'myelin', 'ndi', 'odi',
                  'fa', 'md', 'volume'] + [multimodal]
    features = ['gcnr', 'gcnr_adjusted', 'mind']
    parcellations = ['glasser', 'destrieux',
                     'schaefer400', 'schaefer1000']
    rename_table = {'constel-regions-cleaned': 'Constellation FSL',
                    'constel-regions-atlas-cleaned': 'Constellation FSL atlas',
                    'constel-regions-mrtrix-cleaned': 'Constellation MRtrix',
                    'constel-regions-mrtrix-atlas-cleaned': 'Constellation MRtrix atlas',
                    'mind': 'MIND contrast',
                    'gcnr': 'gCNR',
                    'gcnr_adjusted': 'Adjusted gCNR'}
    phenotypes = ['random']
    for phenotype in phenotypes:
        # regional_scores(phenotype, 'kmax', nom,
        #                 ['constel-regions-cleaned',
        #                  'constel-regions-atlas-cleaned'],
        #                 [],
        #                 use_cache=True, remove=False, verbose=1)
        # voronois_discern_rate(phenotype, nom, use_cache=True, verbose=1)
        # constellation_hist(phenotype, nom,
        #                    ['constel-regions-cleaned',
        #                     'constel-regions-atlas-cleaned'],
        #                    group='1004S',
        #                    remove=False, verbose=1)
        # constellation_pdf(phenotype, features,
        #                   ['constel-regions-cleaned',
        #                    'constel-regions-atlas-cleaned'],
        #                   bootstrapped=True,
        #                   rename_table=rename_table,
        #                   group='1065S', remove=False, verbose=1)
        for names in [['constel-regions-cleaned', 'constel-regions-atlas-cleaned'],
                      ['constel-regions-mrtrix-cleaned', 'constel-regions-mrtrix-atlas-cleaned']]:
            constellation_pdf(phenotype, features,
                              names,
                              bootstrapped=True,
                              rename_table=rename_table,
                              group='1065S', remove=False, verbose=1)
    # voronois_wholebrain_multiple(phenotypes, 'std', '/neurospin/hbp/Users/clanglet/phenotypes_plotting/csvs/voronois_1004S_wholebrain.csv')
    # voronois_regional_multiple(phenotypes, 'sample_size', nom, True)
    # voronois_discern_rate_multiple(phenotypes, use_cache=False, verbose=1)

    # constellation_pdf_multiple(phenotypes, features,
    #                            ['constel-regions-cleaned',
    #                             'constel-regions-mrtrix-cleaned',
    #                             'constel-regions-atlas-cleaned',
    #                             'constel-regions-mrtrix-atlas-cleaned'],
    #                            bootstrapped=True,
    #                            remove=False, verbose=1)
