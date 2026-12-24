"""
Module that acts as the entrypoint of Pandora processing. 
Retrieve similarity profiles for each modality.
"""
import os
import time
import numpy as np
import pandas as pd
from pandora.core import helpers
from pandora.core import inout
from pandora.core import config
from pandora.core import processing
from pandora import architecture
from pandora import fc
from sklearn.metrics.pairwise import pairwise_distances
from multiprocessing import Manager

NB_THREADS = int(os.environ.get("OMP_NUM_THREADS", 6))
NB_PROC = int(os.cpu_count() / 12)
ARCHITECTURE_PHENOTYPES = ['architecture']
SC_PHENOTYPES = ['sc', 'sc_mrtrix', 'sc_fsl']
FC_PHENOTYPES = ['fc', 'rs', 'fc1', 'fc2']


def compute_profilesV1(conf, phenotypes_dict, key, subject,
                     parcellation, exclude=[],
                     debug=False):
    """
    This function places each vertex in a space of dimensions nregions
    where each axes represents the similarity to a region's phenotype.
    Inspired from Yeo 2011.
    """
    phenotype = phenotypes_dict[key]
    # Init empty data in case
    data = inout.empty_data()
    profiles = inout.empty_data()
    if key in ARCHITECTURE_PHENOTYPES:
        # Using MSN Seidlitz 2018
        data = architecture.get_data(conf, phenotype, subject,
                                     debug)
        mask = ~np.isnan(data).any(axis=1)  # Some subjects may have nan
        # pca = architecture.compute_pca(data[mask])  # individual PCA
        pca = architecture.load_pca(conf, phenotype)
        nadata = architecture.apply_pca(pca, data[mask])
        # Propagate nan
        data = np.nan * np.ones((data.shape[0], nadata.shape[1]))
        data[mask, :] = nadata
    elif key in SC_PHENOTYPES:
        data = inout.load_matrix(conf, phenotype, subject, parcellation,
                                 exclude=exclude, nb_threads=NB_THREADS,
                                 debug=debug)
        if not inout.is_empty(data):
            # Normalize columns to make densities
            data = processing.normalization(data, kind='density')
            # Normalize each vertex (rows) before averaging
            data = processing.normalization(data, kind='l2')
    elif key in FC_PHENOTYPES:
        # Inspired from Yeo 2011
        data = fc.get_data(conf, phenotype, subject, debug=debug)
        if not inout.is_empty(data):
            if data.shape[0] < data.shape[1]:
                # Assume nvertices > nb_timepoints
                # We want shape (nvertices, nb_timepoints)
                data = data.T
    else:
        raise Exception('Phenotype not recognized')
    if not inout.is_empty(data):
        # Common processing for all modalities inspired from Yeo 2011
        template = processing.reduce_matrix(data, parcellation,
                                            None, axis=0,
                                            mode='mean', exclude=exclude)
        data = np.nan_to_num(data)
        profiles = 1 - pairwise_distances(data, template,
                                          metric='correlation',
                                          ensure_all_finite=False)
    return profiles


def compute_profiles(conf, phenotypes_dict, key, subject,
                     smoothing={}, exclude=[],
                     debug=False):
    """
    This function places each vertex in a space of dimensions n_landmarks
    where each axes represents the similarity to a landmarks's phenotype.
    It is inspired from Yeo 2011, and equivalent to a low rank approximation
    of the kernel (Nystrom) induced by each modality.
    """
    # Load_template
    landmarks, patch = inout.load_template(conf)
    mesh = inout.load_mesh(conf, subject)
    phenotype = phenotypes_dict[key]
    # Init empty data in case
    data = inout.empty_data()
    profiles = inout.empty_data()
    if key in ARCHITECTURE_PHENOTYPES:
        # Using MSN Seidlitz 2018
        data = architecture.get_data(conf, phenotype, subject,
                                     debug)
        mask = ~np.isnan(data).any(axis=1)  # Some subjects may have nan
        # pca = architecture.compute_pca(data[mask])  # individual PCA
        pca = architecture.load_pca(conf, phenotype)
        nadata = architecture.apply_pca(pca, data[mask])
        # Propagate nan
        data = np.nan * np.ones((data.shape[0], nadata.shape[1]))
        data[mask, :] = nadata
    elif key in SC_PHENOTYPES:
        data = inout.load_matrix(conf, phenotype, subject, patch,
                                 exclude=exclude, nb_threads=NB_THREADS,
                                 debug=debug)
        # if not inout.is_empty(data):
            # Normalize columns to make densities
            # data = processing.normalization(data, kind='density')
            # Normalize each vertex (rows) before averaging
            # data = processing.normalization(data, kind='l2')
    elif key in FC_PHENOTYPES:
        data = fc.get_data(conf, phenotype, subject, debug=debug)
        if not inout.is_empty(data):
            if data.shape[0] < data.shape[1]:
                # Assume nvertices > nb_timepoints
                # We want shape (nvertices, nb_timepoints)
                data = data.T
    else:
        raise Exception('Phenotype not recognized')
    if not inout.is_empty(data):
        # Common preprocessing for all modalities
        if key in smoothing and smoothing[key] != 0.:
            if 'KERNELS' in globals() and subject in KERNELS:
                kernel = KERNELS[subject]
            else:
                kernel = None
            data = processing.smoothing(
                                data, mesh,
                                fwhm=smoothing[key],
                                tau=0.005,
                                niter_threshold=1500,
                                debug=debug,
                                heat_kernel=kernel,
                                subject=subject
                            )
        # mask = inout.load_mask(conf)
        # data = np.nan_to_num(data)
        # template = data[landmarks, :]  # Nystrom approximation equivalent
        # profiles = 1 - pairwise_distances(data[mask], template,
        #                                   metric='correlation',
        #                                   ensure_all_finite=False)
        # fprofiles = np.zeros((data.shape[0], profiles.shape[1]), dtype=np.float32)
        # fprofiles[mask, :] = profiles

        mask = inout.load_mask(conf)
        profiles = processing.correlation_profiles(data, mask, landmarks)
    return profiles


def preprocess_kernel(conf, subject, fwhm, kernels, debug=False):
    if debug:
        t = time.time()
    tau = 0.005  # arbitrary, higher is faster but should be < 0.022
    mesh = inout.load_mesh(conf, subject)
    vertices = mesh.vertex().np
    faces = mesh.polygon().np
    laplacian = processing.cotangent_laplacian(vertices, faces)
    kernel = processing.make_heat_kernel(laplacian, fwhm, tau,
                                         niter_threshold=1500,
                                         debug=debug, 
                                         subject=subject)
    kernels[subject] = kernel
    if debug:
        print(f'[preprocess_kernel, {subject}] Duration:',
              time.time() - t)


def preprocess_profiles(conf, phenotypes_dict, key, subject,
                        exclude=[], smoothing={}, use_existing=False,
                        verbose=False, debug=False):
    if verbose:
        t = time.time()
    phenotype = helpers.get_name(phenotypes_dict[key])
    profiles = inout.empty_data()
    sprofiles = inout.empty_data()
    mesh = inout.load_mesh(conf, subject)
    filename = helpers.get_matrix_filename(conf, phenotype, subject,
                                           append='_profiles',
                                           create_dir=False,
                                           template=True, ext='npy')
    if not os.path.exists(filename) or not use_existing:
        profiles = compute_profiles(conf, phenotypes_dict, key, subject,
                                    smoothing, exclude, debug)
        if not inout.is_empty(profiles):
            # inout.write_matrix(conf, profiles, phenotype, subject,
            #                    None, append='_rawprofiles', template=True,
            #                    ext='npy')
            # Clip so that we can apply Fisher Z in a float32 equivalent precision
            # This should correspond to +/- 0.99999994 so +/- 8.66 after arctanh
            lower = np.nextafter(-np.float32(1.0), np.float32(0.0))
            upper = np.nextafter(np.float32(1.0), np.float32(0.0))
            profiles = np.clip(profiles, lower, upper)
            # Apply Fisher Z transform before smoothing
            profiles = np.arctanh(profiles)
            # if fwhm != 0.:
            #     if 'KERNELS' in globals() and subject in KERNELS:
            #         kernel = KERNELS[subject]
            #     else:
            #         kernel = None
            #     profiles = processing.smoothing(profiles, mesh,
            #                                     fwhm=fwhm, tau=0.005,
            #                                     niter_threshold=1500,
            #                                     heat_kernel=kernel,
            #                                     verbose=False)
            # sprofiles = np.zeros_like(profiles)
            # mask = inout.load_mask(conf)
            # scaler = StandardScaler()
            # sprofiles[mask, :] = scaler.fit_transform(profiles[mask])
            inout.write_matrix(conf, profiles, phenotype, subject,
                               None, append='_profiles', template=True,
                               ext='npy', dtype=np.float32)
            # Reconstruction data
            # inout.write_matrix(conf, None, phenotype, subject,
            #                    None, append='_recon', template=True,
            #                    ext='npz', dtype=np.float64,
            #                    mean=scaler.mean_, std=scaler.scale_)
    if verbose:
        print(f'[preprocessing, {phenotype}, {subject}] Duration:', time.time() - t)


def run(conf, phenotypes_dict, smoothing={},
        nb_processes=NB_PROC, use_existing=False,
        verbose=False, debug=False):
    if verbose:
        t = time.time()
        print('Start preprocessing profiles')
        for key in smoothing:
            print(f'[Smoothing, {key}] Equivalent Gaussian FWHM:',
                    smoothing[key], 'mm')
    subjects = helpers.read_subjects(conf, key='default')
    exclude = [0]  # label 0 of the patch template
    with Manager() as manager:
        # if fwhm != 0.:
        #     kernels = manager.dict()
        #     args = []
        #     for subject in subjects:
        #         args.append((conf, subject, fwhm, kernels, False))
        #     helpers.plaunch(preprocess_kernel, args, nb_processes, verbose,
        #                     debug)
        # else:
        #     kernels = {}
        kernels = {}

        args = []
        for key in phenotypes_dict:
            for subject in subjects:
                args.append((conf, phenotypes_dict, key, subject,
                            exclude, smoothing,
                            use_existing, verbose, debug))

        # Launch subjects preprocessing
        def init(kernels):
            global KERNELS
            KERNELS = kernels
        helpers.plaunch(preprocess_profiles, args, nb_processes, verbose,
                        debug, initializer=init, initargs=(kernels,))
    if verbose:
        print('Preprocessing duration:', time.time() - t)


if __name__ == '__main__':
    conf = config.load_conf('glasser')
    archi = ['thicknesscorr', 'myelin', 'ndi', 'odi', 'fa', 'md']
    phenotypes_dict = {'sc': 'sc_mrtrix', 'fc': 'rs_all', 'architecture': archi}
    smoothing = {'architecture': 3., 'sc': 3., 'fc': 2.24}  # FWHM gaussian equivalent # resting state was smoothed 2mm
    run(conf, phenotypes_dict, smoothing, nb_processes=20,
        use_existing=False, verbose=True, debug=True)
