import os
import sys
import time
import warnings
import numpy as np
import pandas as pd
from pandora.core import helpers
from pandora.core import inout
from pandora.core import config
from pandora.core import processing
from contextlib import contextmanager
from sklearn.metrics.pairwise import pairwise_distances
from multiprocessing import Manager
from soma import aims
from soma.aimsalgo import AimsMeshLabelConnectedComponent

NB_THREADS = int(os.environ.get("OMP_NUM_THREADS", 6))
NB_PROC = int(os.cpu_count() / 12)
ARCHITECTURE_PHENOTYPES = ['architecture']
SC_PHENOTYPES = ['sc', 'sc_mrtrix', 'sc_fsl']
FC_PHENOTYPES = ['fc', 'rs', 'fc1', 'fc2']


# Remove annoying printing
@contextmanager
def suppress_stdout():
    sys.stdout.flush()
    with open(os.devnull, "w") as devnull:
        old = os.dup(1)
        os.dup2(devnull.fileno(), 1)
        try:
            yield
        finally:
            os.dup2(old, 1)
            os.close(old)


# General
def get_exclude_dict(conf, subject='default'):
    exclude_labels = helpers.get_exclude_labels(conf)
    parc = inout.load_parcellation(conf, subject)
    # idx = np.where(np.isin(parc, exclude_labels))[0]
    exclude_dict = {}
    for label in exclude_labels:
        idx = np.where(parc == label)[0]
        exclude_dict[label] = idx
    return exclude_dict


# Hyperbolic functions # TODO change location
def logmap0(x, eps=1e-15):
    """
    Logarithmic map at origin for the Poincare ball (c=1).
    x: (n_samples, n_features)
    returns: (n_samples, n_features)
    """
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    # Avoid division by zero
    scale = np.zeros_like(norm)
    mask = norm > eps
    scale[mask] = 2.0 * np.arctanh(norm[mask]) / norm[mask]

    return scale * x


def expmap0(v, eps=1e-15):
    """
    Exponential map at origin for the Poincare ball (c=1).
    v: (n_samples, n_features)
    returns: (n_samples, n_features)
    """
    norm = np.linalg.norm(v, axis=1, keepdims=True)
    scale = np.zeros_like(norm)
    mask = norm > eps
    scale[mask] = np.tanh(norm[mask] / 2.0) / norm[mask]

    return scale * v


def hyperbolic_mean(r1):
    x = expmap0(r1)  # Euclidean -> Poincare ball
    mean = np.mean(x, axis=0, keepdims=True)
    return expmap0(mean)


def poincare_distance(x, y):
    x2 = np.sum(x*x)
    y2 = np.sum(y*y)

    diff2 = np.sum((x-y)**2)

    z = 1 + 2 * diff2 / ((1-x2)*(1-y2))

    return np.arccosh(z)


# FOV handling
def get_subject_fov(fov, table, clusters, subject):
    # TODO handle when no cluster given
    if clusters.empty:
        subject_clusters = pd.DataFrame()
    else:
        subject_clusters = clusters[clusters['ID'] == subject]
    subject_fov = fov.copy()
    subject_fov['ID'] = subject
    subject_fov['archetypes'] = {}
    for fov_label in fov['fov_labels']:
        fov_region = fov['fov_region'][fov_label]
        # Retrieve ids of the archetypes
        if not subject_clusters.empty:
            if fov_region in subject_clusters:
                cluster_id = subject_clusters[fov_region].iloc[0]
                ids = table[(table['fov_region'] == fov_region) &
                            (table['cluster_id'] == cluster_id)]['id']
                subject_fov['archetypes'][fov_label] = list(ids)
        else:
            ids = table[table['fov_region'] == fov_region]['id']
            subject_fov['archetypes'][fov_label] = list(ids)
    return subject_fov


def apply_vertex_fov(subject_fov, vertex):
    # TODO handle vertex in exclude labels
    fov_labels = subject_fov['vertex'][vertex]
    # archetype_ids = set()
    archetype_ids = []
    for fov_label in fov_labels:
        # archetype_ids.update(subject_fov['archetypes'][fov_label])
        archetype_ids.extend(subject_fov['archetypes'][fov_label])
    return archetype_ids


# Archetypes handling
def get_clusters(conf):
    if 'clusters' in conf:
        df = pd.read_csv(conf['clusters'])
        df['ID'] = df['ID'].astype(str)  # to be sure
    else:
        df = pd.DataFrame()
    return df


def get_fov_name(conf):
    if 'fov_name' in conf:
        fov_name = conf['fov_name']
    elif 'fov' in conf:
        fov_name = os.path.splitext(os.path.basename(conf['fov']))[0]
    else:
        fov_name = 'no_fov'
    return fov_name


def create_archetype_dir(conf, fov_region, cluster_id, label,
                         iter, nomenclature=None):
    fov_name = get_fov_name(conf)
    if nomenclature is not None:
        region = nomenclature[label]['Label']
    else:
        region = str(label)
    dir = os.path.join(conf['save_dir'], 'archetypes',
                       fov_name, fov_region, str(cluster_id),
                       conf['name'], region, f'iter{iter}')
    os.makedirs(dir, exist_ok=True)
    return dir


def get_archetype_dir(conf, archetype, iter, create_dir=False):
    fov_name = get_fov_name(conf)
    fov_region = archetype['fov_region']
    cluster_id = archetype['cluster_id']
    if 'region' in archetype:
        region = archetype['region']
    else:
        region = str(archetype['label'])
    dir = os.path.join(conf['save_dir'], 'archetypes', fov_name,
                       fov_region, str(cluster_id),
                       conf['name'], region, f'iter{iter}')
    if create_dir:
        os.makedirs(dir, exist_ok=True)
    return dir


def generate_archetype_name(archetype):
    if 'region' in archetype:
        region_name = archetype['region']
    else:
        region_name = archetype['label']
    name = '_'.join([archetype['fov_region'],
                     str(archetype['cluster_id']), region_name])
    return name


def get_archetype_subjects(conf, archetype):
    if 'clusters' in conf:
        df = get_clusters(conf)
        fov_region = archetype['fov_region']
        cluster_id = archetype['cluster_id']
        subjects = list(df[df[fov_region] == cluster_id]['ID'].astype(str))
    else:
        # Default to all subjects
        subjects = helpers.read_subjects(conf)
    return subjects


def get_archetypes(conf, fov=None, iter=0, phenotypes_dict=None):
    """
    If fov is not None, use it
    If phenotypes_dict is not None, load profiles
    """
    archetypes_dict = {}
    exclude = helpers.get_exclude_labels(conf)
    nomenclature = helpers.get_nomenclature(conf)
    if nomenclature is not None:
        all_labels = list(sorted(nomenclature))
    else:
        parcellation = inout.load_parcellation(conf, 'default')
        all_labels = list(np.unique(parcellation))
    id = 0
    # Get FOV data
    if fov is None:
        # Default
        fov_labels = ['no_fov']
    else:
        fov_labels = fov['fov_labels']
    clusters = get_clusters(conf)
    # Get archetypes
    for fov_label in fov_labels:
        # Default
        fov_region = 'no_fov'
        clusters_list = ['no_clusters']
        if fov_label == 'no_fov':
            labels = all_labels
        else:
            labels = fov['labels'][fov_label]
            fov_region = fov['fov_region'][fov_label]
            if fov_region in clusters:
                clusters_list = pd.unique(clusters[fov_region])
        for cluster in clusters_list:
            for label in labels:
                if label not in exclude:
                    dir = create_archetype_dir(conf, fov_region, cluster,
                                               label, iter, nomenclature)
                    archetype = {
                        'id': id,
                        'fov_label': fov_label,
                        'fov_region': fov_region,
                        'cluster_id': cluster,
                        'label': label,  # label in nomenclature
                        'ilabel': all_labels.index(label),  # index when computing matrices #TODO keep ??
                    }
                    if nomenclature is not None:
                        archetype['region'] = nomenclature[label]['Label']
                    archetype['name'] = generate_archetype_name(archetype)
                    if phenotypes_dict is not None:
                        # Load profiles into the archetype dictionnary
                        for key in phenotypes_dict:
                            profile = np.load(
                                os.path.join(dir, f'{key}_profile.npy'))
                            archetype[key] = profile
                    # Archetypes are referenced with id  # TODO chose with archetype_name
                    archetypes_dict[id] = archetype
                    id += 1
    return archetypes_dict


def load_archetypes_data(conf, phenotypes_dict, archetypes_dict, iter,
                         verbose=False):
    # TODO compute barycenter for projection cleaning
    if verbose:
        t = time.time()
    for id, archetype in archetypes_dict.items():
        dir = get_archetype_dir(conf, archetype, iter)
        # Load similarity distribution data
        # df = pd.read_csv(os.path.join(dir, 'similarity.csv'))
        # zstd = np.arctanh(df.drop(columns='ID')).std(ddof=1).to_numpy()
        # np.save(os.path.join(dir, 'zstd.npy'), zstd)
        meanz = np.load(os.path.join(dir, 'meanz.npy'))
        stdz = np.load(os.path.join(dir, 'stdz.npy'))
        archetype['meanz'] = meanz
        archetype['stdz'] = stdz
        # Load profiles into the archetype dictionnary
        for key in phenotypes_dict:
            path = os.path.join(dir, f'{key}_profile.npy')
            if os.path.exists(path):
                profile = np.load(path)
                archetype[key] = profile
            else:
                print(f'No {key} profile found for',
                      generate_archetype_name(archetype))
    if verbose:
        print('[load_archetypes_data] Duration:', time.time() - t)


# fingerprints handling
def get_fingerprints_dir(conf, create_dir=False):
    dir = os.path.join(conf['save_dir'], 'fingerprints', conf['name'])
    if create_dir:
        os.makedirs(dir, exist_ok=True)
    return dir


def get_fingerprints_path(conf, phenotype, create_dir=False):
    name = conf['name']
    fingerprints_dir = get_fingerprints_dir(conf, create_dir=create_dir)
    path = os.path.join(fingerprints_dir, f'{phenotype}_{name}_fingerprints.npz')
    return path



def read_fingerprints(conf, phenotype):
    path = get_fingerprints_path(conf, phenotype, False)
    if os.path.exists(path):
        return np.load(path)
    else:
        return inout.empty_data()


def write_fingerprintsV0(conf, phenotype, fingerprints, labels):
    path = get_fingerprints_path(conf, phenotype, True)
    np.savez(path, fingerprints=fingerprints, labels=np.asarray(labels))


def write_fingerprints(conf, phenotype, profiles, features, labels, W, W_inv_sqrt):
    path = get_fingerprints_path(conf, phenotype, True)
    np.savez(path, profiles=profiles, features=features, labels=np.asarray(labels),
             landmarks_kernel=W, inv_sqrt=W_inv_sqrt)

# Features
def get_features_path(conf, phenotype, create_dir=False):
    name = conf['name']
    fingerprints_dir = get_fingerprints_dir(conf, create_dir=create_dir)
    path = os.path.join(fingerprints_dir, f'{phenotype}_{name}_features.npz')
    return path


def read_features(conf, phenotype):
    path = get_features_path(conf, phenotype, False)
    if os.path.exists(path):
        return np.load(path)
    else:
        return inout.empty_data()


def write_features(conf, phenotype, Z, labels, W_inv_sqrt):
    path = get_features_path(conf, phenotype, True)
    np.savez(path, features=Z, labels=np.asarray(labels),
             landmarks_kernel_inv_sqrt=W_inv_sqrt)


# Archetypes training
def reduce_profiles(conf, phenotypes_dict, subject, profiles_dict,
                    iter, append=None,
                    use_existing=False, verbose=False):
    if verbose:
        t = time.time()
    if iter == 0:
        parcellation = inout.load_parcellation(conf, subject)
    else:
        parcellation = inout.read_individual_texture(conf, subject,
                                                     iter, append)
    nomenclature = helpers.get_nomenclature(conf)
    subject_profiles = {}
    all_profiles = True
    for key in phenotypes_dict:
        mean_profiles = inout.empty_data()
        phenotype = helpers.get_name(phenotypes_dict[key])
        if use_existing:
            mean_profiles = inout.read_matrix(conf, phenotype, subject,
                                              append=f'_profiles{iter}',
                                              ext='nii')
        if not inout.is_empty(mean_profiles):
            subject_profiles[key] = mean_profiles
        else:
            # Get profiles
            profiles = inout.read_matrix(conf, phenotype, subject,
                                         append='_profiles', template=True,
                                         ext='npy')
            if not inout.is_empty(profiles):
                profiles = processing.reduce_matrix(profiles, parcellation,
                                                    nomenclature,
                                                    axis=0, mode='mean')
                inout.write_matrix(conf, profiles, phenotype, subject,
                                   nomenclature, append=f'_profiles{iter}',
                                   ext='nii')
                # Keep profiles of the phenotype
                subject_profiles[key] = profiles
            else:
                all_profiles = False
                break
    if all_profiles:
        profiles_dict[subject] = subject_profiles
    if verbose:
        print(f'[{subject}] Reducing profiles duration', time.time() - t)


def get_profiles_dict(conf, phenotypes_dict, iter=0, subjects=None,
                      append=None, nb_processes=NB_PROC,
                      use_existing=False, verbose=False, debug=False):
    if subjects is None:
        subjects = helpers.read_subjects(conf, 'default')
    with Manager() as manager:
        # Compute reduced profiles of subjects
        profiles_dict = manager.dict()
        args = []
        for subject in subjects:
            args.append((conf, phenotypes_dict, subject, profiles_dict,
                         iter, append, use_existing, False))
        helpers.plaunch(reduce_profiles, args, nb_processes, verbose, debug)
        profiles_dict = dict(profiles_dict)
    return profiles_dict


def get_multimodal_profiles(conf, phenotypes_dict, subjects=None, iter=0,
                            append=None, nb_processes=NB_PROC,
                            use_existing=False, verbose=False, debug=False):
    if subjects is None:
        subjects = helpers.read_subjects(conf)
    profiles_dict = get_profiles_dict(conf, phenotypes_dict, iter, subjects,
                                      append, nb_processes, use_existing,
                                      verbose, debug)
    mprofiles = {}
    for subject in profiles_dict:
        profiles_list = []
        for key in phenotypes_dict:
            if key in profiles_dict[subject]:
                profiles_list.append(profiles_dict[subject][key])
        if len(profiles_dict) == len(phenotypes_dict):
            mprofiles[subject] = np.asarray(profiles_list)
    return mprofiles


def train_archetype(conf, phenotypes_dict, archetype, profiles_dict, iter,
                    verbose=False):
    if verbose:
        t = time.time()
        name = archetype['name']
    subjects = get_archetype_subjects(conf, archetype)
    archetype_dir = get_archetype_dir(conf, archetype, iter, create_dir=True)
    ilabel = archetype['ilabel']
    archetype_subjects = []
    for k, key in enumerate(phenotypes_dict):
        # Retrieve profiles
        profiles_list = []
        for subject in subjects:
            # Retrieve subject profiles
            if subject in profiles_dict:
                profiles = profiles_dict[subject][key]
                profiles_list.append(profiles[ilabel, :])
                # Add subject
                if k == 0:
                    archetype_subjects.append(subject)
        profiles_mat = np.asarray(profiles_list)
        mean_profile = np.nanmean(profiles_mat, axis=0)  # TODO use median
        # Averaging changed the norm so we need to normalize mean profiles
        mean_profile = processing.normalization(mean_profile, 'l2')
        # Write profile
        np.save(os.path.join(archetype_dir, f'{key}_profile.npy'),
                mean_profile)
        # Compute similarity distribution for later
        if k == 0:
            # Initialize similarity distribution
            sim_df = pd.DataFrame(data={'ID': archetype_subjects})
        sim_df[key] = 1 - pairwise_distances(profiles_mat,
                                             mean_profile.reshape(1, -1),
                                             metric='correlation')
    similarity = sim_df.drop(columns='ID')
    # Compute individual mean similarity
    mean = np.mean(similarity, axis=1)
    sim_df['mean'] = mean
    # Compute individual zmean similarity
    zsimilarity = np.arctanh(similarity)
    meanz = np.mean(zsimilarity, axis=0)
    stdz = np.std(zsimilarity, axis=0, ddof=1)
    # Standardized (but not centered) z distribution
    zsim = (zsimilarity - meanz) / stdz + meanz
    zmean = np.mean(zsim, axis=1)
    sim_df['zmean'] = zmean
    # Save for later
    np.save(os.path.join(archetype_dir, 'meanz.npy'), meanz)
    np.save(os.path.join(archetype_dir, 'stdz.npy'), stdz)
    sim_df.to_csv(os.path.join(archetype_dir, 'similarity.csv'), index=False)
    if verbose:
        print(f'[{name}] Archetype training duration:', time.time() - t)


def compute_confidence(tab):
    tab = tab[tab > 0.]
    if tab.size >= 2:
        confidence = tab[np.argsort(tab)][-1] / tab[np.argsort(tab)][-2]
        # print(tab[np.argsort(tab)][-2], tab[np.argsort(tab)][-1], confidence)
    elif tab.size == 1:
        confidence = np.nan
    else:
        confidence = 0.
    return confidence


def compute_homogeneity_filter(conf, phenotypes_dict, subject):
    hlist = []
    for key in phenotypes_dict:
        phenotype = helpers.get_name(phenotypes_dict[key])
        h = inout.read_homogeneity(conf, phenotype, subject,
                                   append='_homogeneity')
        if not inout.is_empty(h):
            hlist.append(h)
        else:
            # Need all data
            return inout.empty_data()
    # Prepare homogeneity filter
    homogeneity = np.asarray(hlist)  # (n_phenotypes, n_vertices)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        homogeneity = np.arctanh(homogeneity)  # better to use fisher z
    homogeneity[~np.isfinite(homogeneity)] = 0.
    homogeneity /= np.sum(homogeneity, axis=0)
    return homogeneity


def clean_nan(parcellation, bg_label=-1):
    parcellation[np.isnan(parcellation)] = bg_label
    return parcellation.astype(np.int16)


def get_projection_profiles(archetypes_ids, archetypes_dict, subject_profiles,
                            mean_profiles_dict=None):
    # Build dictionnary of archetypes profiles
    projection_profiles = {}
    labels_list = []
    for id in archetypes_ids:
        archetype = archetypes_dict[id]
        if archetype['label'] not in labels_list:
            if mean_profiles_dict:
                keys = list(mean_profiles_dict.keys())
            else:
                keys = list(subject_profiles.keys())
            for key in keys:
                if key not in projection_profiles:
                    # Initialize
                    projection_profiles[key] = []
                if mean_profiles_dict is not None:
                    # Use provided mean profiles
                    ilabel = archetype['ilabel']
                    mean_profile = mean_profiles_dict[key][ilabel, :]
                    projection_profiles[key].append(mean_profile)
                else:
                    # Use archetype profiles
                    projection_profiles[key].append(archetype[key])
            labels_list.append(archetype['label'])
    # Convert lists to numpy array
    for key in projection_profiles:
        prof_list = projection_profiles[key]
        # Depends on mean_profile shape
        if mean_profiles_dict is not None:
            mean_profiles = np.asarray(prof_list)
        else:
            mean_profiles = np.concatenate(prof_list)
        if mean_profiles.ndim == 1:
            # Security
            mean_profiles = mean_profiles.reshape(1, -1)
        projection_profiles[key] = mean_profiles
    return projection_profiles


def compute_similarity(vertex, key, subject_profiles, projection_profiles):
    """
    Return similarity.
    """
    mean_profiles = projection_profiles[key]
    profile = subject_profiles[key][vertex, :]
    sim = 1 - pairwise_distances(profile.reshape(1, -1),
                                 mean_profiles,
                                 metric='correlation')
    return sim


def update_projection(parcellation, confidence_map, sim, vertex,
                      archetypes_dict, archetypes_ids):
    """
    Update projection.
    """
    # Modality projection
    id = archetypes_ids[np.nanargmax(sim)]
    archetype = archetypes_dict[id]
    parcellation[vertex] = archetype['label']
    confidence = compute_confidence(sim)
    confidence_map[vertex] = confidence


def project_archetypes(subject_fov, subject_profiles, archetypes_dict,
                       homogeneity, bg_label=-1):
    # Initialize parcellations
    parcellations_dict, confidence_maps = {}, {}
    for key in subject_profiles:
        nb_vertices = subject_profiles[key].shape[0]
        parcellations_dict[key] = bg_label * np.ones(nb_vertices,
                                                     dtype='int16')
        confidence_maps[key] = np.zeros(nb_vertices)
    parcellations_dict['mean'] = bg_label * np.ones(nb_vertices,
                                                    dtype='int16')
    parcellations_dict['average'] = bg_label * np.ones(nb_vertices,
                                                       dtype='int16')
    confidence_maps['mean'] = np.zeros(nb_vertices)
    confidence_maps['average'] = np.zeros(nb_vertices)
    for vertex in range(nb_vertices):
        # Apply FOV
        if vertex in subject_fov['vertex']:
            archetypes_ids = apply_vertex_fov(subject_fov, vertex)
        else:
            archetypes_ids = []
        if archetypes_ids != []:
            # Build dictionnary of archetypes profiles
            projection_profiles = get_projection_profiles(archetypes_ids,
                                                          archetypes_dict,
                                                          subject_profiles,
                                                          None)
            # Modality_projection
            sim_list = []
            for key in subject_profiles:
                sim = compute_similarity(vertex, key, subject_profiles,
                                         projection_profiles)
                sim_list.append(sim)
                update_projection(parcellations_dict[key],
                                  confidence_maps[key],
                                  sim, vertex, archetypes_dict, archetypes_ids)
            similarity = np.concatenate(sim_list).T
            # Mean
            mean = np.mean(similarity, axis=1)
            average = np.average(similarity, axis=1,
                                 weights=homogeneity[:, vertex])
            # Log similarity equivalent to geometric mean
            # similarity[similarity <= 0.] = 1e-6
            # logsim = np.log(similarity)
            # mean = np.mean(logsim, axis=1)
            # average = np.average(logsim, axis=1,
            #                      weights=homogeneity[:, vertex])
            # TODO choose projection method
            # Mean projection
            update_projection(parcellations_dict['mean'],
                              confidence_maps['mean'],
                              mean, vertex, archetypes_dict, archetypes_ids)
            # Average projection
            update_projection(parcellations_dict['average'],
                              confidence_maps['average'],
                              average, vertex, archetypes_dict, archetypes_ids)
    return parcellations_dict, confidence_maps


def filtering(parcellation, confidence_map, threshold=1.05,
              min_sample_size=30, bg_label=-1):
    """
    Filtering with percentile of confidence
    """
    labels = np.unique(parcellation)
    new_parc = np.copy(parcellation)
    new_parc[confidence_map < threshold] = bg_label
    for label in labels:
        # Retrieve labels if region too small
        if np.where(new_parc == label)[0].size < min_sample_size:
            cmap = confidence_map[parcellation == label]
            idx = np.argsort(cmap)[::-min_sample_size]
            nparc = new_parc[parcellation == label]
            nparc[idx] = label
    return new_parc


def clean(parcellation, mesh, bg_label=-1, distance_cleaning=False, min_sample_size=30):
    """
    Inspired from Glasser et al., 2016 and Yang et al. 2025
    1/ removing patches smaller than 7 vertices
    2/ ensuring that the remaining pieces were at least 0.33 times the size of the largest piece
    and within 30 mm (can be switched off because it may be long).
    3/ Voronoi
    """
    otex = aims.TimeTexture_S16()
    unique = np.unique(parcellation)
    labels = unique[unique != bg_label]
    for label in labels:
        otex[0].assign((parcellation == label))
        cctex = AimsMeshLabelConnectedComponent(mesh, otex, 0, 0)
        cc = cctex[0].np
        u, c = np.unique(cc, return_counts=True)
        idx = np.argsort(c)
        largest = c[idx][::-1][1]  # largest cc
        others = u[idx][::-1][2:]  # exclude largest cc
        others_count = c[idx][::-1][2:]
        # Proportion
        proportion = others_count / largest
        occ = np.copy(cc)
        # Distance map
        if distance_cleaning:
            cc[cc != largest] = 0
            distmap_tex = aims.meshdistance.MeshDistance(mesh, cctex, False)
            distmap = distmap_tex[0].np
        for i, lab in enumerate(others):
            indices = np.where(occ == lab)[0]
            if indices.size < 7 or proportion[i] < .33:
                parcellation[indices] = bg_label
            if distance_cleaning:
                mindist = np.nanmin(distmap[indices])
                if mindist > 30:
                    parcellation[indices] = bg_label
        # If final parcel < min sample size, remove it
        indices = np.where(parcellation == label)[0]
        if indices.size < min_sample_size:
            parcellation[indices] = bg_label
    # Create artefact tex
    artefacts = np.copy(parcellation)
    artefacts[artefacts != bg_label] = bg_label + 1
    # Apply voronoi to parcellation
    tex = aims.TimeTexture_S16()
    tex[0].assign(parcellation)
    with suppress_stdout():
        vor = aims.meshdistance.MeshVoronoi(mesh, tex, -1, -2, float('inf'),
                                            False, True)
    parcellation = np.copy(vor[0].np)
    return parcellation, artefacts


def relabel(parcellation, dict):
    for label in dict:
        idx = dict[label]
        parcellation[idx] = label
    return parcellation


def finetuning(parcellation, projection_key, subject_fov, subject_profiles,
               archetypes_dict, homogeneity, nomenclature=None, bg_label=-1):
    mean_profiles_dict = {}
    if projection_key in subject_profiles:
        # Only one modality
        keys = [projection_key]
    else:
        # Multimodal
        keys = list(subject_profiles.keys())
    for key in keys:
        profiles = processing.reduce_matrix(subject_profiles[key],
                                            parcellation,
                                            nomenclature,
                                            axis=0, mode='mean')
        # Averaging changed the norm so we need to normalize profiles
        profiles = processing.normalization(profiles, 'l2')
        mean_profiles_dict[key] = profiles
    confidence_map = np.zeros_like(parcellation, dtype=np.float64)
    vertices = np.where(parcellation == bg_label)[0]
    for vertex in list(vertices):
        # Apply FOV
        if vertex in subject_fov['vertex']:
            archetypes_ids = apply_vertex_fov(subject_fov, vertex)
        else:
            archetypes_ids = []
        if archetypes_ids != []:
            # Build dictionnary of archetypes profiles
            projection_profiles = get_projection_profiles(archetypes_ids,
                                                          archetypes_dict,
                                                          subject_profiles,
                                                          mean_profiles_dict)
            # Modality_projection
            sim_list = []
            for key in keys:
                sim = compute_similarity(vertex, key, subject_profiles,
                                         projection_profiles)
                sim_list.append(sim)
            if len(sim_list) > 1:
                # Multimodal
                similarity = np.concatenate(sim_list).T
                if projection_key == 'mean':
                    sim = np.mean(similarity, axis=1)
                elif projection_key == 'average':
                    sim = np.average(similarity, axis=1,
                                     weights=homogeneity[:, vertex])
            update_projection(parcellation, confidence_map, sim, vertex,
                              archetypes_dict, archetypes_ids)
    return parcellation, confidence_map


def project(conf, subject, phenotypes_dict, fov, archetypes_dict,
            archetypes_table, iter, bg_label=-1, verbose=False):
    if verbose:
        t = time.time()
    subject_profiles = {}
    all_profiles = True
    clusters = get_clusters(conf)
    exclude_dict = get_exclude_dict(conf, subject)
    table = inout.read_label_table(conf, subject)
    mesh = inout.load_mesh(conf, subject)
    # Get subject profiles
    for key in phenotypes_dict:
        phenotype = helpers.get_name(phenotypes_dict[key])
        profiles = inout.read_matrix(conf, phenotype, subject,
                                     append='_profiles', template=True,
                                     ext='npy')
        if not inout.is_empty(profiles):
            subject_profiles[key] = profiles
        else:
            all_profiles = False
            break
    # Get homogeneity filter
    homogeneity = compute_homogeneity_filter(conf, phenotypes_dict, subject)
    # If all profiles were loaded
    if all_profiles and not inout.is_empty(homogeneity):
        subject_fov = get_subject_fov(fov, archetypes_table, clusters, subject)
        # Project archetypes on vertices
        parcellations_dict, confidence_maps = \
            project_archetypes(subject_fov, subject_profiles, archetypes_dict,
                               homogeneity, bg_label)
        # Write first steps
        for key in parcellations_dict:
            parcellation = parcellations_dict[key].astype('int16')
            confidence_map = confidence_maps[key]
            inout.write_individual_texture(conf, parcellation,
                                           subject, iter, table,
                                           append=f'{key}')
            inout.write_individual_texture(conf, confidence_map,
                                           subject, iter,
                                           append=f'{key}_confidence')
            cleaned, _ = clean(parcellation, mesh, bg_label)
            cleaned = relabel(cleaned, exclude_dict)
            inout.write_individual_texture(conf, cleaned,
                                           subject, iter, table,
                                           append=f'{key}_cleaned')
        #     # Filtering step
        #     parcellation = filtering(parcellation, confidence_map,
        #                              threshold=threshold,
        #                              min_sample_size=min_sample_size,
        #                              bg_label=bg_label)
        #     parcellations_dict[key] = parcellation
        #     inout.write_individual_texture(conf, parcellation,
        #                                    subject, iter, table,
        #                                    append=f'{key}_step2')
        # # Finetuning step
        # for key in parcellations_dict:
        #     parcellation = parcellations_dict[key]
        #     parcellation, confidence_map =\
        #         finetuning(parcellation, key, subject_fov, subject_profiles,
        #                    archetypes_dict, homogeneity,
        #                    nomenclature, bg_label)
        #     print(key, parcellation.shape, bg_label, parcellation[parcellation == bg_label].size)
        #     inout.write_individual_texture(conf, parcellation,
        #                                    subject, iter, table,
        #                                    append=f'{key}_step3')
        #     inout.write_individual_texture(conf, confidence_map,
        #                                    subject, iter,
        #                                    append=f'{key}_step3_confidence')
    if verbose:
        if all_profiles:
            print(f'[project, {subject}] Duration:',
                  time.time() - t)
        else:
            print(f'[project, {subject}] Lacking profiles for projection')


def get_parcellations_dict(conf, iter, subjects=None):
    # TODO refactor
    if subjects is None:
        subjects = helpers.read_subjects(conf)
    parcellations_dict = {}
    for subject in subjects:
        parcellation = inout.read_individual_texture(conf, str(subject),
                                                     iter, 'average')
        parcellations_dict[str(subject)] = parcellation
    return parcellations_dict


def compute_probmap(conf, archetype, parcellations, iter):
    dir = get_archetype_dir(conf, archetype, iter)
    df = pd.read_csv(os.path.join(dir, 'similarity.csv'))
    df['ID'] = df['ID'].astype(str)
    # subjects = df['ID']
    # Compute gaussian probability
    meanz = df['zmean'].mean()
    stdz = df['zmean'].std(ddof=1)
    df['prob'] = (df.zmean - meanz) / stdz
    df['prob'] = np.exp(-np.square(df.prob) / 2)
    df['prob'] /= np.sqrt(2 * np.pi * stdz * stdz)
    total_prob = 0.
    first = True
    for subject in parcellations.keys():
        parcellation = parcellations[subject]
        if not inout.is_empty(parcellation):
            if first:
                probmap = np.zeros_like(parcellation, dtype=np.float32)
                first = False
            idx = np.where(parcellation == archetype['label'])[0]
            # Weighting by gaussian probability
            prob = df[df.ID == subject]['prob'].dropna()
            if not prob.empty:
                total_prob += prob.iloc[0]
                probmap[idx] += prob.iloc[0]
    probmap /= total_prob
    filename = os.path.join(dir, 'probmap.gii')
    tex = aims.TimeTexture(probmap)
    aims.write(tex, filename)


def compute_probmap_from_clusters(conf):
    fov = inout.read_fov(conf)
    clusters = pd.read_csv('/neurospin/dico/clanglet/champollion/kmeans_hcp/clustering/champollion_clusters.csv')
    parcellations = {}
    clusters['ID'] = clusters['ID'].astype(str)
    subjects = clusters['ID']
    table = None
    for subject in subjects:
        path = f'/neurospin/hbp/Users/clanglet/pandora_test/individual_profiles1/{subject}/iter1/{subject}_glasser_average.gii'
        if os.path.exists(path):
            tex = aims.read(path)
            if table is None:
                table = tex.header()['GIFTI_labels_table']
            parcellation = tex[0].np
            parcellations[subject] = np.copy(parcellation)
    for fov_label in fov['fov_labels']:
        fov_region = fov['fov_region'][fov_label]
        labels = fov['labels'][fov_label]
        prob_dict = {}
        for label in labels:
            probmaps = {}
            total_prob = {}
            for subject in subjects:
                if subject in parcellations:
                    parcellation = parcellations[subject]
                else:
                    parcellation = inout.empty_data()
                if not inout.is_empty(parcellation):
                    cluster = clusters[clusters['ID'] == subject][fov_region].iloc[0]
                    if cluster not in probmaps:
                        probmap = np.zeros_like(parcellation, dtype=np.float32)
                        idx = np.where(parcellation == label)[0]
                        probmap[idx] += 1
                        probmaps[cluster] = probmap
                        total_prob[cluster] = 1
                    else:
                        idx = np.where(parcellation == label)[0]
                        probmaps[cluster][idx] += 1
                        total_prob[cluster] += 1
            for cluster_id in probmaps:
                probmap = probmaps[cluster_id]
                probmap /= total_prob[cluster_id]
                tex = aims.TimeTexture(probmap)
                path = os.path.join('/neurospin/hbp/Users/clanglet/scratch/probmaps', fov_region, str(label))
                os.makedirs(path, exist_ok=True)
                filename = os.path.join(path, f'probmap_{str(cluster_id)}')
                aims.write(tex, filename)
                if cluster_id not in prob_dict:
                    prob_dict[cluster_id] = [probmap]
                else:
                    prob_dict[cluster_id].append(probmap)
        for cluster_id in prob_dict:
            probmaps = np.asarray(prob_dict[cluster_id])
            mask = ~(probmaps == 0.).all(axis=0)
            mpm_idx = np.argmax(probmaps[:, mask], axis=0)
            mpm = np.nan * np.ones_like(mask)
            mpm[mask] = np.vectorize(index_to_label, excluded=[1])(mpm_idx,
                                                                   labels)
            m = np.nanmin(mpm)
            mpm[~mask] = m - 1  # TODO default value, to change
            tex = aims.TimeTexture_S16()
            tex[0].assign(mpm)
            if table is not None:
                tex.header()['GIFTI_labels_table'] = table
            filename = os.path.join('/neurospin/hbp/Users/clanglet/scratch/probmaps', fov_region, f'mmp_{cluster_id}.gii')
            aims.write(tex, filename)


def index_to_label(i, labels):
    return labels[i]


def compute_mpm(conf, fov, iter, verbose=False):
    if verbose:
        t = time.time()
    fov_labels = fov['fov_labels']
    fov_name = get_fov_name(conf)
    nomenclature = helpers.get_nomenclature(conf)
    for fov_label in fov_labels:
        fov_region = fov['fov_region'][fov_label]
        clusters = get_clusters(conf)
        if not clusters.empty:
            cluster_ids = pd.unique(clusters[fov_region])
        else:
            cluster_ids = ['no_clusters']
        for cluster_id in cluster_ids:
            probmaps_list = []
            dir = os.path.join(conf['save_dir'], 'archetypes', fov_name,
                               fov_region, str(cluster_id),
                               conf['name'])
            labels = fov['labels'][fov_label]
            for label in labels:
                if nomenclature is not None:
                    region = nomenclature[label]['Label']
                else:
                    region = str(label)
                path = os.path.join(dir, region, f'iter{iter}',
                                    'probmap.gii')
                probmap = aims.read(path)
                probmaps_list.append(probmap)
            probmaps = np.concatenate(probmaps_list, axis=0)
            mask = ~(probmaps == 0.).all(axis=0)
            mpm_idx = np.argmax(probmaps[:, mask], axis=0)
            mpm = np.nan * np.ones_like(mask)
            mpm[mask] = np.vectorize(index_to_label, excluded=[1])(mpm_idx,
                                                                   labels)
            m = np.nanmin(mpm)
            mpm[~mask] = m - 1  # TODO default value, to change
            tex = aims.TimeTexture_S16()
            tex[0].assign(mpm)
            if nomenclature is not None:
                tex.header()['GIFTI_labels_table'] = nomenclature
            filename = os.path.join(dir,
                                    f'{fov_region}_{cluster_id}_iter{iter}')
            aims.write(tex, filename)
    if verbose:
        print('[compute_mpm] Duration:', time.time() - t)


def train_archetypes(conf, phenotypes_dict, nb_processes=NB_PROC,
                     use_existing=False, verbose=False, debug=False):
    """
    Retrieve profiles computed by the preprocessing method
    Reduce individual profiles with the parcellation
    Compute mean profiles across subjects
    Compute distribution of subjects profiles similarities
    Save archetype data
    """
    if verbose:
        t = time.time()
        print('Start training archetypes')
    subjects = helpers.read_subjects(conf, key='train')
    # Performance loop with update
    # Loop multiple archetypes
    fov = inout.read_fov(conf)
    archetypes_dict = get_archetypes(conf, fov)
    archetypes_table = pd.DataFrame.from_dict(archetypes_dict,
                                              orient='index')
    archetypes_table.to_csv('/neurospin/hbp/Users/clanglet/scratch/archetypes_table.csv', index=False)
    niter = 1
    for iter in range(niter):
        if iter == 0:
            if verbose:
                print('Initialization')
            # Initialization with parcellations from atlas
            # Compute reduced profiles of subjects
            profiles_dict = get_profiles_dict(conf, phenotypes_dict,
                                              iter, subjects, None,
                                              nb_processes, use_existing,
                                              verbose, debug)
            # Train archetypes
            args = []
            for archetype in archetypes_dict.values():
                args.append((conf, phenotypes_dict, archetype, profiles_dict,
                             iter, False))
            helpers.plaunch(train_archetype, args, nb_processes, verbose,
                            debug)
        if verbose:
            print('Iteration:', f'{iter+1}/{niter}')
        # TODO compute_normalization_factors()
        # Load data into archetypes
        load_archetypes_data(conf, phenotypes_dict, archetypes_dict,
                             iter, verbose)
        # Projection on subjects of the group
        args = []
        for subject in subjects:
            args.append((conf, subject, phenotypes_dict, fov, archetypes_dict,
                         archetypes_table, iter+1, -1, verbose))
        helpers.plaunch(project, args, nb_processes, verbose, debug)
        # Compute reduced profiles of subjects
        profiles_dict = get_profiles_dict(conf, phenotypes_dict,
                                          iter+1, subjects,
                                          'average',
                                          nb_processes, use_existing,
                                          verbose, debug)
        # Train archetypes
        args = []
        for archetype in archetypes_dict.values():
            args.append((conf, phenotypes_dict, archetype, profiles_dict,
                         iter+1, False))
        helpers.plaunch(train_archetype, args, nb_processes, verbose, debug)
        # Compute probmaps for each archetype
        parcellations_dict = get_parcellations_dict(conf, iter+1)
        args = []
        for archetype in archetypes_dict.values():
            args.append([conf, archetype, parcellations_dict, iter+1])
        helpers.plaunch(compute_probmap, args, nb_processes, verbose, debug)
        # Compute MPM
        compute_mpm(conf, fov, iter+1, verbose)
        # Update archetypes
    if verbose:
        print('Archetype training duration:', time.time() - t)


# Miscellaneaous
def compute_dice_LR(parcellation, nomenclature, subject='default'):
    inv_nom = {}
    scores = {'label': [], 'region': [], 'dice': []}
    for label in nomenclature.keys():
        region = nomenclature[label]['Label']
        inv_nom[region] = label
    for l_label in nomenclature.keys():
        l_region = nomenclature[l_label]['Label']
        if 'L_' in l_region:
            r_region = l_region.replace('L_', 'R_')
            if r_region in inv_nom:
                r_label = inv_nom[r_region]
                dice = processing.dice_LR(parcellation, l_label, r_label)
                scores['ID'].append(subject)
                scores['label'].append(l_label)
                scores['region'].append(l_region)
                scores['dice'].append(dice)
    return pd.DataFrame(data=scores)


# Fingerprints based projection
def compute_mean_subject(conf, phenotype, subjects_group='discovery', 
                         nb_subjects=100):
    # Get subjects
    subjects = helpers.read_subjects(conf, key=subjects_group)
    if subjects == []:
        subjects_group = 'auto'
        subjects = helpers.read_subjects(conf, key='default')
        nb_subjects = min(nb_subjects, len(subjects))
        subjects = np.random.choice(subjects, nb_subjects, replace=False)
    # Compute mean
    C = inout.empty_data()
    W = inout.empty_data()
    profiles_subjects = []
    for subject in subjects:
        profiles = inout.read_matrix(conf, phenotype, subject,
                                     append='_profiles', template=True,
                                     ext='npy')
        if not inout.is_empty(profiles):
            # profiles = processing.normalization(profiles, 'l2') # do that ?
            kernel = inout.read_matrix(conf, phenotype, subject,
                                     append='_landmarks_kernel', template=True,
                                     ext='npy')
            if inout.is_empty(C):
                C = profiles
                W = kernel
            else:
                C += profiles
                W += kernel
            # Add subject
            profiles_subjects.append(subject)
    C /= len(profiles_subjects)
    W /= len(profiles_subjects)
    # mean = processing.normalization(mean, 'l2')  # do that ?
    inout.write_matrix(conf, None, phenotype, 'mean', append=f'_{subjects_group}',
                       template=True, ext='npz', profiles=C, landmarks_kernel=W,
                       subjects=profiles_subjects)
    # inout.write_matrix(conf, np.asarray(profiles_subjects),
    #                    phenotype, 'mean',
    #                    append=f'_{subjects_group}_subjects',
    #                    template=True, ext='npy')
    return C, W


def compute_fingerprintsV1(conf, phenotype, subjects_group='discovery',
                         use_existing=True, verbose=False):
    if verbose:
        t = time.time()
    # profiles_subjects = []
    parcellation = inout.load_parcellation(conf, 'default')
    nom = helpers.get_nomenclature(conf)
    if nom is not None:
        labels = list(sorted(nom))
    else:
        labels = list(np.unique(parcellation))
    # mean = inout.empty_data()
    # if use_existing:
    #     data = inout.read_matrix(conf, phenotype, 'mean', append=f'_{subjects_group}',
    #                              template=True, ext='npz')
        # Z = data['features']
        # W = data['landmarks_kernel']
    # if inout.is_empty(data):
    # mean = data['fingerprints']
    C, W = compute_mean_subject(conf, phenotype, subjects_group)
    C_r = processing.reduce_matrix(C, parcellation, nomenclature=nom,
                                   axis=0, mode='mean')
    Z, W_inv_sqrt = processing.nystrom_features(C_r, W)
    # write_fingerprints(conf, phenotype, fingerprints, labels)
    write_features(conf, phenotype, Z, labels, W_inv_sqrt)
    if verbose:
        print(f'[compute_fingerprints, {phenotype}] Duration:', time.time() - t)


def compute_fingerprints(conf, phenotype, subjects_group='discovery',
                         verbose=False):
    if verbose:
        t = time.time()
    # profiles_subjects = []
    parcellation = inout.load_parcellation(conf, 'default')
    nom = helpers.get_nomenclature(conf)
    if nom is not None:
        labels = list(sorted(nom))
    else:
        labels = list(np.unique(parcellation))
    mean = inout.read_matrix(
        conf, phenotype, 'mean',
        append=f'_{subjects_group}',
        template=True, ext='npz')
    if inout.is_empty(mean):
        if verbose:
            print(f'No mean subject {subjects_group} found, defaulting to auto')
        mean = inout.read_matrix(
            conf, phenotype, 'mean', append='_auto',
            template=True, ext='npz')
        if inout.is_empty(mean):
            raise Exception('No mean subject group found')
    C = mean['profiles']
    C_r = processing.reduce_matrix(C, parcellation, nomenclature=nom,
                                    axis=0, mode='mean')
    Z = mean['features']
    Z_r = processing.reduce_matrix(Z, parcellation, nomenclature=nom,
                                   axis=0, mode='mean')
    write_fingerprints(conf, phenotype, C_r, Z_r, labels,
                       mean['landmarks_kernel'], mean['inv_sqrt'])
    if verbose:
        print(f'[compute_fingerprints, {phenotype}] Duration:', time.time() - t)


def compute_projectionV1(conf, phenotype, subject,
                       bg_label=-1, use_existing=False, verbose=False):
    """
    If use_existing, load similarity matrices.
    Compute when needed.
    """
    if verbose:
        t = time.time()
    # Propagate table from group parcellation
    table = inout.read_label_table(conf)
    # Project if does not exist
    sim = inout.empty_data()
    path = helpers.get_individual_path(conf, subject, 'cleaned', create_dir=False)
    if not use_existing or not os.path.exists(path):
        # Get subject profiles
        profiles = inout.read_matrix(conf, phenotype, subject,
                                     append='_profiles', template=True,
                                     ext='npy')
        if not inout.is_empty(profiles):
            mask = inout.load_mask(conf)
            # Read fingerprints
            # fingerprints = read_fingerprints(conf, phenotype)
            #  labels = fingerprints['labels']
            # Uncorrelated fingerprints
            # Methode 1
            # landmarks, _ = inout.load_template(conf)
            # W = profiles[landmarks]
            # inout.write_matrix(conf, W, phenotype, subject, nom=None,
            #                      append='_landmarks_kernel', template=True, ext='npy',
            #                      dtype=np.float32)
            # TODO Read directly
            # W = inout.read_matrix(conf, phenotype, subject,
            #                              append='_landmarks_kernel', template=True,
            #                              ext='npy')
            # data, W_inv_sqrt = processing.nystrom_features(profiles[mask],
            #                                                W)
            # mean = fingerprints['fingerprints'] @ W_inv_sqrt
            # TODO method 2 choose
            fingerprints = read_fingerprints(conf, phenotype)
            mean = fingerprints['features']
            W_inv_sqrt = fingerprints['inv_sqrt']
            data = profiles[mask] @ W_inv_sqrt
            labels = fingerprints['labels']
            metric = 'cosine'
            # V0
            # data = profiles[mask]
            # mean = fingerprints['fingerprints']
            # metric = 'correlation'
            # Compute similarity matrix
            sim = 1 - pairwise_distances(data, mean,
                                         metric=metric)
            parc = np.nanargmax(sim, axis=1)
            # Rename with label instead of index of label
            parc = labels[parc]
            # Create final parcellation
            parcellation = bg_label * np.ones(profiles.shape[0], dtype='int16')
            parcellation[mask] = parc
            # Force labelization of excluded labels mainly corresponding to mask
            exclude_dict = get_exclude_dict(conf)
            parcellation = relabel(parcellation, exclude_dict)
            inout.write_individual_texture(conf, parcellation,
                                            subject, 'raw', table=table,
                                            append=f'{phenotype}_raw')
            # Clean parcellation
            mesh = inout.load_mesh(conf, subject)
            cleaned, artefacts = clean(parcellation, mesh, bg_label)
            inout.write_individual_texture(conf, artefacts,
                                           subject, 'artefacts',
                                           append=f'{phenotype}_artefacts')
            inout.write_individual_texture(conf, cleaned,
                                           subject, 'cleaned', table=table,
                                           append=f'{phenotype}')
            # Create and write boundary mesh
            tex = aims.TimeTexture_S16()
            tex[0].assign(cleaned)
            filar = aims.SurfaceManip.meshTextureBoundary(mesh, tex, -1)
            path = helpers.get_individual_path(conf, subject, 'cleaned',
                                               append=f'{phenotype}_boundaries', create_dir=True,
                                               ext='mesh')
            aims.write(filar, path)
            inflated = inout.load_mesh(conf, subject, inflated=True)
            if not inout.is_empty(inflated):
                filar = aims.SurfaceManip.meshTextureBoundary(inflated, tex, -1)
                path = helpers.get_individual_path(conf, subject, 'cleaned',
                                                append=f'{phenotype}_boundaries_inflated', create_dir=True,
                                                ext='mesh')
                aims.write(filar, path)

    if verbose:
        name = conf['name']
        print(f'[compute_projection, {name}, {phenotype}, {subject}] Duration:',
              time.time() - t)


def compute_projection(conf, phenotype, subject, projection_type='features',
                       bg_label=-1, use_existing=False, verbose=False):
    """
    If use_existing, load similarity matrices.
    Compute when needed.
    """
    if verbose:
        t = time.time()
    # Propagate table from group parcellation
    table = inout.read_label_table(conf)
    # Project if does not exist
    sim = inout.empty_data()
    path = helpers.get_individual_path(conf, subject, 'cleaned', create_dir=False)
    if not use_existing or not os.path.exists(path):
        # Get subject profiles
        profiles = inout.read_matrix(conf, phenotype, subject,
                                     append='_profiles', template=True,
                                     ext='npy')
        if not inout.is_empty(profiles):
            mask = inout.load_mask(conf)
            # Read fingerprints
            fingerprints = read_fingerprints(conf, phenotype)
            if projection_type == 'features':
                mean = fingerprints['features']
                W_inv_sqrt = fingerprints['inv_sqrt']
                data = profiles[mask, :] @ W_inv_sqrt
                metric = 'cosine'  # Should be the same as correlation
            elif projection_type == 'profiles':
                mean = fingerprints['profiles']
                data = profiles[mask, :]
                metric = 'correlation'
            else:
                raise Exception(f'Projection type {projection_type} unknown, use `features` or `profiles`')
            labels = fingerprints['labels']
            # Project
            sim = 1 - pairwise_distances(data, mean,
                                         metric=metric)
            parc = np.nanargmax(sim, axis=1)
            # Rename with label instead of index of label
            parc = labels[parc]
            # Create final parcellation
            parcellation = bg_label * np.ones(profiles.shape[0], dtype='int16')
            parcellation[mask] = parc
            # Force labelization of excluded labels mainly corresponding to mask
            exclude_dict = get_exclude_dict(conf)
            parcellation = relabel(parcellation, exclude_dict)
            inout.write_individual_texture(conf, parcellation,
                                            subject, 'raw', table=table,
                                            append=f'{phenotype}_raw')
            # Clean parcellation
            mesh = inout.load_mesh(conf, subject)
            cleaned, artefacts = clean(parcellation, mesh, bg_label)
            inout.write_individual_texture(conf, artefacts,
                                           subject, 'artefacts',
                                           append=f'{phenotype}_artefacts')
            inout.write_individual_texture(conf, cleaned,
                                           subject, 'cleaned', table=table,
                                           append=f'{phenotype}')
            # Create and write boundary mesh
            tex = aims.TimeTexture_S16()
            tex[0].assign(cleaned)
            filar = aims.SurfaceManip.meshTextureBoundary(mesh, tex, -1)
            path = helpers.get_individual_path(conf, subject, 'cleaned',
                                               append=f'{phenotype}_boundaries', create_dir=True,
                                               ext='mesh')
            aims.write(filar, path)
            inflated = inout.load_mesh(conf, subject, inflated=True)
            if not inout.is_empty(inflated):
                filar = aims.SurfaceManip.meshTextureBoundary(inflated, tex, -1)
                path = helpers.get_individual_path(conf, subject, 'cleaned',
                                                append=f'{phenotype}_boundaries_inflated', create_dir=True,
                                                ext='mesh')
                aims.write(filar, path)

    if verbose:
        name = conf['name']
        print(f'[compute_projection, {name}, {phenotype}, {projection_type}, {subject}] Duration:',
              time.time() - t)


def process(conf, phenotypes_dict, nb_processes=NB_PROC, use_existing=False,
            verbose=False, debug=False):
    """
    Process individual projections #TODO change name
    """
    if verbose:
        t = time.time()
        name = conf['name']
        print(f'[{name}] Start fingerprints projection')
    bg_label = -1
    subjects = helpers.read_subjects(conf, key='default')
    for key in phenotypes_dict:
        # Get fingerprints
        phenotype = helpers.get_name(phenotypes_dict[key])
        compute_fingerprints(conf, phenotype, 'discovery', verbose)
        args = []
        for subject in subjects:
            args.append((conf, phenotype, subject, 'features',
                         bg_label, use_existing, verbose))
        helpers.plaunch(compute_projection, args, nb_processes, verbose,
                        debug)
    if verbose:
        print(f'[{name}] Fingerprints projection duration:', time.time() - t)


def prun(confs, phenotypes_dict, nb_processes=NB_PROC, use_existing=False, verbose=False, debug=False):
    for conf in confs:
        process(conf, phenotypes_dict, nb_processes=nb_processes,
                use_existing=use_existing, verbose=verbose, debug=debug)


if __name__ == '__main__':
    conf = config.load_conf('pandora')
    confs = config.load_confs(keys=['glasser', 'constellation', 'schaefer400'])
    archi = ['thicknesscorr', 'myelin', 'ndi', 'odi', 'fa', 'md']
    archi2 = ['thickness', 'myelin', 'ndi', 'odi', 'fa', 'md']
    phenotypes_dict = {'architecture': archi,
                       'sc': 'sc_mrtrix', 'fc': 'rs'}
    phenotypes_dict2 = {'fc1': 'rs1', 'fc2': 'rs2', 'fc': 'rs_all'}
    # multimodal = ['thickness', 'thicknesscorr', 'myelin',
    #               'ndi', 'odi', 'fa', 'md', 'volume']
    # phenotypes_dict = {'architecture': archi, 'architecture2': archi2}
    # run(conf, phenotypes_dict2, nb_processes=20,
    #     use_existing=True, verbose=True, debug=True)
    # prun(confs, phenotypes_dict, nb_processes=10,
    #      use_existing=True, verbose=True, debug=True)
    # projection(conf, phenotypes_dict, 1.05, nb_processes=10, verbose=True, debug=True)
    # compute_probmap_from_clusters(conf)

    # subject = '160931'
    # phenotype = 'sc_mrtrix'
    # profiles = inout.read_matrix(conf, phenotype, subject,
    #                 append='_profiles')
    # # homogeneity = inout.empty_data()
    # # if use_existing:
    # #     homogeneity = inout.read_homogeneity(conf, phenotype, subject,
    # #                                          append='_homogeneity')
    # filename = helpers.get_texture_filename(conf, phenotype,
    #                                         subject, '_homogeneity', False)
    # mesh = inout.load_mesh(conf, subject)
    # homogeneity = processing.compute_homogeneity(profiles, mesh)
    # inout.write_homogeneity(conf, homogeneity, phenotype, subject,
    #                         append='_homogeneity')
    # apply_multimodal(conf, phenotypes_dict, 40, True, True)
    # process_multimodal(conf, phenotypes_dict, model, '100206', verbose=True)
    # compute_multimodal(conf, phenotypes_dict, nb_processes=20,
    #                    verbose=True, debug=True)
    # phenotypes_dict = {'multimodal': 'multimodal'}
    phenotypes_dict = {
        'multimodal': 'multimodal',
        'multimodal_fsl': 'multimodal_fsl',
        'multimodal_rs1': 'multimodal_rs1',
        'multimodal_rs2': 'multimodal_rs2',
        'multimodal_fsl_rs2': 'multimodal_fsl_rs2'}
    phenotypes_dict = {'multimodal': 'multimodal'}
    print(conf['save_dir'])
    # phenotypes_dict = {'multimodal_fsl_rs2': 'multimodal_fsl_rs2'}
    prun([conf], phenotypes_dict, nb_processes=20,
         use_existing=False, verbose=True, debug=True)
