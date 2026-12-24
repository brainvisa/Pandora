import os
import time
import numpy as np
import pandas as pd
from pandora.core import helpers
from soma import aims  # type: ignore
from soma import aimsalgo  # type: ignore
from pandora.core import config
from pandora.core import inout
from pandora.core import processing
import warnings
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from joblib import Parallel, delayed


NB_THREADS = int(os.environ.get("OMP_NUM_THREADS", 6))
NB_PROC = int(os.cpu_count() / 12)
ARCHITECTURE_PHENOTYPES = ['architecture']
SC_PHENOTYPES = ['sc', 'sc_mrtrix', 'sc_fsl']
FC_PHENOTYPES = ['fc', 'rs']



###############################
#  Fusion
###############################
def frobenius_normalize(C, eps=1e-12):
    C = np.asarray(C, dtype=np.float64)

    # 1. Center over all vertices (sample centering)
    # HKH = (HC)W+(HC)t
    mean = C.mean(axis=0, keepdims=True)
    C_centered = C - mean

    # 2. Frobenius normalization
    scale = np.linalg.norm(C_centered, ord="fro")
    if scale < eps:
        raise ValueError("Cross-kernel has near-zero norm")

    C_normalized = C_centered / scale

    # 3. Extract W from the exact same transformed C
    #W_normalized = C_normalized[S, :]

    return C_normalized, mean.squeeze(), scale


@DeprecationWarning
def standardize(C):
    scaler = StandardScaler()
    C_normalized = scaler.fit_transform(C)
    return C_normalized, scaler


def center_normalize_features(Z):
    # HKH = (HZ)(HZ)t
    mu = Z.mean(axis=0, keepdims=True)
    Zc = Z - mu
    # ||Zc^T Zc|| == ||Zc Zc^T||
    scale = np.linalg.norm(Zc.T @ Zc, 'fro')
    return Zc / np.sqrt(scale), mu.squeeze(), scale


@DeprecationWarning
def multimodal_fusionV1(
        conf, phenotypes_dict, subject,
        fusion_name='multimodal',
        strategy='froebenius',
        denoise_variance=.99,
        verbose=False):
    """
    This function performs early fusion of the modalities
    by computing the mean profiles first and then reconstructing
    the Nystrom feature map.
    --------------
    Alternatives:
    Early fusion: PCA-denoise each Ci, normalize, average, then Nyström reconstruct.
    Late fusion: PCA-denoise each Ci, independently Nyström reconstruct,
    normalize, then concatenate the feature maps.
    """
    if verbose:
        t = time.time()
    mean, scale, name, modality = [], [], [], []
    C = inout.empty_data()
    mask = inout.load_mask(conf)
    landmarks, _ = inout.load_template(conf)
    for key in phenotypes_dict:
        phenotype = helpers.get_name(phenotypes_dict[key])
        profiles = inout.read_matrix(
            conf, phenotype, subject, append='_profiles',
            template=True, ext='npy')
        if not inout.is_empty(profiles):
            # Denoising
            if denoise_variance != 1.:
                pca = PCA(denoise_variance)
                denoised = pca.fit_transform(profiles)
                profiles = pca.inverse_transform(denoised)
            # Normalization
            if strategy == 'standardize':
                profiles, scaler = standardize(profiles)
                mean.append(scaler.mean_)
                scale.append(scaler.scale_)
            elif strategy == 'froebenius':
                profiles, mu, norm = frobenius_normalize(profiles)
                mean.append(mu)
                scale.append(norm)
            else:
                raise Exception(f'Strategy {strategy} not implemented')
            if inout.is_empty(C):
                # Handle medial wall
                C = np.zeros((mask.shape[0], profiles.shape[1]))
                C[mask] = profiles
                W = profiles[landmarks, :]
            else:
                C[mask] += profiles
                W += profiles[landmarks, :]
            # Reconstruction data
            modality.append(key)
            name.append(phenotype)
        else:
            Zs = []
            break
    if not inout.is_empty(C):
        inout.write_matrix(
            conf, C, fusion_name,
            subject, nom=None, append='_profiles',
            template=True, ext='npy', dtype=np.float32)
        # Reconstruction data
        inout.write_matrix(conf, None, fusion_name, subject,
                           None, append='_recon', template=True,
                           ext='npz', mean=np.asarray(mean), scale=np.asarray(scale),
                           modality=np.asarray(modality), name=np.asarray(name))
        # mesh = inout.load_mesh(conf, subject)
        # norm, h = processing.compute_geometry(profiles, mesh)
        # inout.write_homogeneity(conf, norm, fusion_name, subject,
        #                         append='_norm')
        # inout.write_homogeneity(conf, h, fusion_name, subject,
        #                         append='_homogeneity')
    if verbose:
        print(f'[fusion, {fusion_name}, {subject}] Duration:',
              time.time() - t)


def multimodal_fusion(conf, phenotypes_dict, subject, fusion_name='multimodal',
                      strategy='early', verbose=False):
    """
    This function performs  fusion of the modalities feature maps
    using Nystrom approximations.
    Early fusion: averaging kernels (here optimized to not compute the full kernels)
    Late fusion: concatenating features
    """
    if verbose:
        t = time.time()
    mask = inout.load_mask(conf)  # bool, full space
    landmarks, _ = inout.load_template(conf)  # bool, full space
    assert mask[landmarks].all(), "landmarks must lie inside the mask"
    lm = landmarks[mask]  # landmarks in masked space

    C_fusion = None
    Zs, name, modality = [], [], []
    recon = {}
    M = len(phenotypes_dict)
    for key in phenotypes_dict:
        phenotype = helpers.get_name(phenotypes_dict[key])
        profiles = inout.read_matrix(conf, phenotype, subject, append='_profiles',
                                     template=True, ext='npy')
        if inout.is_empty(profiles):
            return
        profiles = np.asarray(profiles, dtype=np.float64)
        # We first need to find the Z for each modality to center and normalize it
        Z, W_inv_sqrt = processing.nystrom_features(profiles[mask],
                                                    profiles[landmarks])  # C, W
        Z, mu, s = center_normalize_features(Z)
        Z_landmarks = Z[lm]
        if strategy == 'early':
            # Then we need to average the new similarities (C, W)
            if C_fusion is None:
                C_fusion = Z @ Z_landmarks.T / M
            else:
                C_fusion += Z @ Z_landmarks.T / M
            # This part is not needed as W_fusion is embedded in C_fusion
            # if W_fusion is None:
            #     W_fusion = Z_landmarks @ Z_landmarks.T / M
            # else:
            #     W_fusion += Z_landmarks @ Z_landmarks.T / M
        else:                                    
            # late: keep all feature maps
            Zs.append(Z)
        recon[f'W_inv_sqrt_{key}'] = W_inv_sqrt
        recon[f'mean_{key}'] = mu
        recon[f'scale_{key}'] = s
        modality.append(key)
        name.append(phenotype)
    # if strategy == 'early':
    #     Z_fusion, W_inv_sqrt = nystrom_features(C_fusion, W_fusion)  # n_mask x m
    if strategy == 'late':
        Z_fusion = np.hstack(Zs) / np.sqrt(M)  # n_mask x (M*m), exact
        Z_full = np.zeros((mask.shape[0], Z_fusion.shape[1]))
        Z_full[mask] = Z_fusion
        inout.write_matrix(conf, Z_full, fusion_name, subject, nom=None,
                           append='_features', template=True, ext='npy',
                           dtype=np.float32)
    else:
        # W_fusion = C_fusion[lm, :]  # no need its in C
        C_full = np.zeros((mask.shape[0], C_fusion.shape[1]))
        C_full[mask] = C_fusion
        W = C_full[landmarks]
        inout.write_matrix(conf, C_full, fusion_name, subject, nom=None,
                           append='_profiles', template=True, ext='npy',
                           dtype=np.float32)
        inout.write_matrix(conf, W, fusion_name, subject, nom=None,
                           append='_landmarks_kernel', template=True, ext='npy',
                           dtype=np.float32)
    inout.write_matrix(conf, None, fusion_name, subject,
                       None, append='_recon', template=True,
                       ext='npz',
                       modality=np.asarray(modality),
                       name=np.asarray(name),
                       **recon)
    if verbose:
        print(f'[fusion, {fusion_name}, {subject}] Duration:',
                time.time() - t)


def _load_subject_matrices(conf, phenotype, subject):
    """Load fingerprint and landmark kernel for one subject."""

    profiles = inout.read_matrix(
        conf, phenotype, subject,
        append='_profiles',
        template=True,
        ext='npy'
    )

    kernel = inout.read_matrix(
        conf, phenotype, subject,
        append='_landmarks_kernel',
        template=True,
        ext='npy'
    )

    if inout.is_empty(profiles) or inout.is_empty(kernel):
        return None

    return subject, profiles, kernel


def compute_mean(conf, phenotype, subjects_group='discovery', nb_subjects=100,
                 verbose=False, n_jobs=8, batch_size=None):
    if verbose:
        t = time.time()
    # Get subjects
    subjects = helpers.read_subjects(
        conf, key=subjects_group
    )

    if len(subjects) == 0:
        subjects_group = 'auto'
        subjects = helpers.read_subjects(
            conf, key='default'
        )

        nb_subjects = min(nb_subjects, len(subjects))

        subjects = np.random.choice(
            subjects,
            nb_subjects,
            replace=False
        )

    # Configure batch size
    if batch_size is None:
        batch_size = max(1, n_jobs * 2)

    # Initialize accumulators
    C = inout.empty_data()
    W = inout.empty_data()
    fsubjects = []

    # Parallel loading in batches
    for start in range(0, len(subjects), batch_size):
        batch_subjects = subjects[start:start + batch_size]
        results = Parallel(n_jobs=n_jobs, backend='threading', verbose=0
        )(
            delayed(_load_subject_matrices)(
                conf, phenotype, subject
            )
            for subject in batch_subjects
        )

        # Accumulate matrices sequentially
        for result in results:
            if result is None:
                continue
            subject, profiles, kernel = result
            if inout.is_empty(C):
                C = profiles.copy()
                W = kernel.copy()
            else:
                C += profiles
                W += kernel
            fsubjects.append(subject)
        if verbose:
            print(
                f'Loaded {min(start + batch_size, len(subjects))}'
                f'/{len(subjects)} subjects'
            )

    # Check that at least one valid subject was loaded
    if len(fsubjects) == 0:
        raise ValueError(
            f'No valid fingerprint/kernel pairs found '
            f'for phenotype {phenotype}'
        )

    # Compute mean
    C /= len(fsubjects)
    W /= len(fsubjects)

    # Compute Nyström features
    Z, W_inv_sqrt = processing.nystrom_features(C, W)

    # Save results
    inout.write_matrix(
        conf,
        None,
        phenotype,
        'mean',
        append=f'_{subjects_group}',
        template=True,
        ext='npz',
        profiles=C,
        features=Z,
        landmarks_kernel=W,
        inv_sqrt=W_inv_sqrt,
        subjects=fsubjects
    )
    if verbose:
        print(
            f'[compute_mean, {phenotype}, {subjects_group}] '
            f'Duration: {time.time() - t:.2f} seconds '
            f'({len(fsubjects)} subjects)'
        )


def compute_features(conf, phenotype, subject, subjects_group='discovery', verbose=False):
    if verbose:
        t = time.time()
    profiles = inout.read_matrix(conf, phenotype, subject,
                                     append='_profiles',
                                     template=True, ext='npy')
    if not inout.is_empty(profiles):
        mean = inout.read_matrix(conf, phenotype, 'mean',
                                append=f'_{subjects_group}',
                                template=True, ext='npz')
        if inout.is_empty(mean):
            if verbose:
                print(f'No mean subject {subjects_group} found, defaulting to auto')
            mean = inout.read_matrix(conf, phenotype, 'mean',
                                     append='_auto',
                                    template=True, ext='npz')
            if inout.is_empty(mean):
                raise Exception('No mean subject group found')
        W_inv_sqrt = mean['inv_sqrt']
        features = profiles @ W_inv_sqrt
        inout.write_matrix(conf, features, phenotype, subject, nom=None,
                           append='_features', template=True, ext='npy',
                           dtype=np.float32)
    if verbose:
        print(f'[compute_features, {phenotype}, {subject}] Duration:',
                time.time() - t)


def multimodal_connectivity(confs, phenotype, subject, subjects_group='discovery',
                            verbose=False):
    if verbose:
        t = time.time()
    profiles = inout.read_matrix(confs[0], phenotype, subject,
                                     append='_profiles',
                                     template=True, ext='npy')
    if not inout.is_empty(profiles):
        # mask = inout.load_mask(confs[0])
        # W = inout.read_matrix(confs[0], phenotype, subject,
        #                       append='_landmarks_kernel', template=True, ext='npy')
        mean = inout.read_matrix(
            confs[0], phenotype, 'mean',
            append=f'_{subjects_group}',
            template=True, ext='npz')
        if inout.is_empty(mean):
            if verbose:
                print(f'No mean subject {subjects_group} found, defaulting to auto')
            mean = inout.read_matrix(
                confs[0], phenotype, 'mean', append='_auto',
                template=True, ext='npz')
            if inout.is_empty(mean):
                raise Exception('No mean subject group found')
        W_inv_sqrt = mean['inv_sqrt']
        for conf in confs:
            parcellation = inout.load_parcellation(conf, subject)
            # print(subject, conf['name'], parcellation.shape)
            nom = helpers.get_nomenclature(conf)
            if nom is not None:
                labels = list(sorted(nom))
            else:
                labels = list(np.unique(parcellation))
            exclude = helpers.get_exclude_labels(conf)
            # Multimodal profiles
            rprofiles = processing.reduce_matrix(
                profiles, parcellation,
                nomenclature=nom,
                axis=0,
                mode='mean')
            inout.write_matrix(conf, rprofiles, phenotype, subject, nom=nom,
                                append='_profiles', template=False,
                                ext='nii')
            # Compute intra areal and inter areal dissimilarity for profiles
            intra, intra_parcel, inter = processing.compute_dissimilarity(
                profiles, parcellation, rprofiles, 'correlation', labels, exclude)
            inout.write_texture(conf, intra, phenotype, subject, append='_profiles_dissimilarity_intra')
            inout.write_texture(conf, intra_parcel, phenotype, subject, append='_profiles_dissimilarity_intra_parcel')
            inout.write_texture(conf, inter, phenotype, subject, append='_profiles_dissimilarity_inter')
            # Multimodal features
            Z = rprofiles @ W_inv_sqrt
            inout.write_matrix(conf, Z, phenotype, subject,
                            nom=nom, append='_features', template=False,
                            ext='nii', dtype=np.float32)
            # Compute intra areal and inter areal dissimilarity for features
            features = profiles @ W_inv_sqrt
            intra, intra_parcel, inter = processing.compute_dissimilarity(
                features, parcellation, Z, 'cosine', labels, exclude)
            inout.write_texture(conf, intra, phenotype, subject, append='_dissimilarity_intra')
            inout.write_texture(conf, intra_parcel, phenotype, subject, append='_dissimilarity_intra_parcel')
            inout.write_texture(conf, inter, phenotype, subject, append='_dissimilarity_inter')
            # Multimodal connectome
            conn = Z @ Z.T
            inout.write_matrix(conf, conn, phenotype, subject,
                               nom=nom, append='_connectome', template=False,
                               ext='nii', dtype=np.float32)
    if verbose:
        print(f'[multimodal_connectivity, {phenotype}, {subject}] Duration:',
              time.time() - t)


def multimodal_connectivity_pooling(confs, phenotype, subject, subjects_group='discovery',
                                    verbose=False):
    if verbose:
        t = time.time()
    profiles = inout.read_matrix(confs[0], phenotype, subject,
                                     append='_profiles',
                                     template=True, ext='npy')
    if not inout.is_empty(profiles):
        mean = inout.read_matrix(
            confs[0], phenotype, 'mean',
            append=f'_{subjects_group}',
            template=True, ext='npz')
        if inout.is_empty(mean):
            if verbose:
                print(f'No mean subject {subjects_group} found, defaulting to auto')
            mean = inout.read_matrix(
                confs[0], phenotype, 'mean', append='_auto',
                template=True, ext='npz')
            if inout.is_empty(mean):
                raise Exception('No mean subject group found')
        W_inv_sqrt = mean['inv_sqrt']
        # Multimodal features
        Z = profiles @ W_inv_sqrt
        for conf in confs:
            parcellation = inout.load_parcellation(conf, subject)
            nom = helpers.get_nomenclature(conf)
            # Muliple pooling types
            # for mode in ['rms', 'pos', 'neg']:
            for mode in ['relu_pos', 'relu_neg', 'pos', 'neg']:
                rfeatures = processing.reduce_matrix(
                    Z, parcellation,
                    nomenclature=nom,
                    axis=0,
                    mode=mode)
                inout.write_matrix(conf, rfeatures, phenotype, subject, nom=nom,
                                append=f'_features_{mode}', template=False,
                                ext='nii')
    if verbose:
        print(f'[multimodal_connectivity_pooling, {phenotype}, {subject}] Duration:',
              time.time() - t)


def prun_connectivity(confs, phenotype, nb_processes=NB_PROC,
                      verbose=False, debug=False):
    subjects = helpers.read_subjects(confs[0], key='default')
    args = []
    for subject in subjects:
        args.append((confs, phenotype, subject, 'discovery', verbose))
    helpers.plaunch(multimodal_connectivity, args, nb_processes, verbose,
            debug)
    helpers.plaunch(multimodal_connectivity_pooling, args, nb_processes, verbose,
                debug)


def run(conf, phenotypes_dict, fusion_name='multimodal', strategy='early',
        nb_processes=NB_PROC, verbose=False, debug=False):
    # Multimodal fusion
    subjects = helpers.read_subjects(conf, key='default')
    args, features_args = [], []
    for subject in subjects:
        args.append((conf, phenotypes_dict, subject, fusion_name,
                     strategy, verbose))
        features_args.append((conf, fusion_name, subject, 'discovery', verbose))
    helpers.plaunch(multimodal_fusion, args, nb_processes, verbose,
                    debug)
    compute_mean(conf, fusion_name, 'discovery', 100, verbose, nb_processes)
    # helpers.plaunch(compute_features, features_args, nb_processes,
    #                 verbose, debug)


if __name__ == '__main__':
    conf = config.load_conf('pandora')
    confs = config.load_confs(['glasser', 'constellation',
                         'schaefer400', 'glasser-individual',
                         'constellation-individual',
                         'schaefer400-individual'])
    archi = ['thicknesscorr', 'myelin', 'ndi', 'odi', 'fa', 'md']
    # archi2 = ['thickness', 'myelin', 'ndi', 'odi', 'fa', 'md']
    phenotypes_dict = {'architecture': archi,
                       'sc': 'sc_mrtrix', 'fc': 'rs_all'}
    # Launch multimodal pipeline
    run(conf, phenotypes_dict, fusion_name='multimodal', strategy='early',
        nb_processes=20, verbose=True, debug=True)
    # phenotypes_dict = {'architecture': archi,
    #                    'sc': 'sc_fsl', 'fc': 'rs_all'}
    # run(conf, phenotypes_dict, fusion_name='multimodal_fsl', nb_processes=40,
    #     verbose=True, debug=True)
    # phenotypes_dict = {'architecture': archi,
    #                    'sc': 'sc_mrtrix', 'fc': 'rs1'}
    # run(conf, phenotypes_dict, fusion_name='multimodal_rs1', nb_processes=20,
    #     verbose=True, debug=True)
    # phenotypes_dict = {'architecture': archi,
    #                    'sc': 'sc_mrtrix', 'fc': 'rs2'}
    # run(conf, phenotypes_dict, fusion_name='multimodal_rs2', nb_processes=20,
    #     verbose=True, debug=True)
    # phenotypes_dict = {'architecture': archi,
    #                    'sc': 'sc_fsl', 'fc': 'rs2'}
    # run(conf, phenotypes_dict, fusion_name='multimodal_fsl_rs2', nb_processes=20,
    #     verbose=True, debug=True)
    # confs = config.load_confs(['pandora','pandora-multimodal',
    #                      'glasser', 'glasser-multimodal', 
    #                      'constellation-mrtrix-atlas', 'constellation-mrtrix-multimodal', 
    #                      'schaefer400', 'schaefer400-multimodal'])
    confs = config.load_confs([
        # 'pandora-individual',
        'glasser-individual', 
        'constellation-individual', 
        'schaefer400-individual',
        'schaefer300-individual',
        'schaefer300'])
    confs = config.load_confs(['pandora', 'pandora-individual'])
    prun_connectivity(confs, 'multimodal', nb_processes=30, verbose=True, debug=True)
    # confs = config.load_confs(['pandora','pandora-multimodal_rs2'])
    # prun_connectivity(confs, 'multimodal_fsl', nb_processes=20, verbose=True, debug=True)
    # confs = config.load_confs(['pandora','pandora-multimodal_fsl'])
    # prun_connectivity(confs, 'multimodal_rs1', nb_processes=20, verbose=True, debug=True)
    # confs = config.load_confs(['pandora','pandora-multimodal_fsl_rs2'])
    # prun_connectivity(confs, 'multimodal_fsl_rs2', nb_processes=20, verbose=True, debug=True)

