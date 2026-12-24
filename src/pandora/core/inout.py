import os
import numpy as np
from pandora.core import helpers
from multiprocessing import Manager
from multiprocessing.pool import ThreadPool
from soma import aims  # type: ignore
from scipy.sparse import csr_array, save_npz, load_npz
from importlib.resources import files, as_file
from pathlib import Path

NB_THREADS = int(os.environ.get("OMP_NUM_THREADS", 6))
TEMPLATES = files("pandora").joinpath("templates")

# Empty data definition
def empty_data(phenotype=''):
    """
    Generates empty data according to phenotype.

    Parameters
    ----------
    phenotype : string, default=''
        The phenotype used to generate empty data.

    Returns
    -------
    data : np.void, aims.AimsTimeSurface_3_VOID
        The empty data with right type.
    """
    if phenotype == 'surface':
        return aims.AimsTimeSurface_3_VOID()
    else:
        return np.void


def is_empty(data, phenotype=''):
    """
    Test if data is empty according to phenotype.

    Parameters
    ----------
    data : array-like, aims.AimsTimeSurface_3
        The data to test.
    phenotype : string, default=''
        The phenotype used to compare the data.

    Returns
    -------
    bool
        Returns if data is empty.
    """
    if phenotype == 'surface':
        return data == empty_data('surface')  # 'is' doesnt work here
    else:
        return data is empty_data(phenotype)


# Loading functions
def load_parcellation(conf, subject='default'):
    """
    Loads parcellation of a subject according to configuration.
    If 'constel-regions' is in the name of configuration,
    index of the texture is conf['nb_seeds'] - 2.
    If the file is not found, it will return an array of NaN.

    Parameters
    ----------
    conf : dict
        The configuration dictionnary from which the parcellation texture
        is obtained.
    subject : string, default='default'
        The subject id to evaluate in path.

    Returns
    -------
    parc : array-like (n_vertices,)
        The parcellation of the subject with size n_vertices.
    """
    path = helpers.get_parcellation_path(conf, subject)
    if os.path.exists(path):
        parc_tex = aims.read(path)
        if 'constel-regions' in conf['name']:
            index = int(conf['nb_seeds']) - 2
            parc = parc_tex[index].np
        else:
            parc = parc_tex[0].np
        return parc.copy()
    else:
        return empty_data()


def load(path, phenotype, subject, debug=False):
    """
    Loads data of a subject for a particular phenotype given the path provided.
    Handles different loading methods according to phenotype.
    The shape of the returned array is (n_vertices, n_features).

    Parameters
    ----------
    path : path-like
        The path used to load data. If '{subject}' is not specified,
        a warning will occur.
    phenotype : string
        The phenotype of the data. Handles different loading methods.
    subject : string
        The subject id to evaluate in path.

    Returns
    -------
    data : array-like (n_vertices, n_features), aims.AimsTimeSurface_3
        The phenotype data of the subject.
        If the phenotype is 'surface', this will return an aims mesh.
        Else this will return a numpy array.
    """
    if '{subject}' not in path:
        print("[Warning] '{subject}' should be specified in phenotype path")
    try:
        if phenotype == 'surface':
            data = aims.read(path.format(subject=subject))
        else:
            # Get phenotype to numpy array
            tex = aims.read(path.format(subject=subject))
            # First dimension of data array should be number of vertices
            data = np.asarray(tex).T
    # except FileNotFoundError:
    #     if debug:
    #         print('[FileNotFoundError]', phenotype,
    #               path.format(subject=subject))
    #     data = empty_data(phenotype)
    # except OSError:
    #     if debug:
    #         print('[OSError]', phenotype,
    #               path.format(subject=subject))
    #     data = empty_data(phenotype)
    except Exception as e:
        if debug:
            print(f'[{e.__class__.__name__}]', e)
        data = empty_data(phenotype)
    return data


def resource_path(path):
    return Path(path) if isinstance(path, str) else path


def load_template(conf):
    template_conf = conf.get("template", {})
    landmarks_path = template_conf.get("landmarks") or TEMPLATES.joinpath(
        "averagebrain.white.seeds_mask_2016.gii")
    patch_path = template_conf.get("patch") or TEMPLATES.joinpath(
        "averagebrain.white.voronoi_2016.gii")
    with as_file(resource_path(landmarks_path)) as path:
        landmarks_tex = aims.read(str(path))
        landmarks = np.copy(landmarks_tex[0].np).astype(bool)
    with as_file(resource_path(patch_path)) as path:
        patch_tex = aims.read(str(path))
        patch = np.copy(patch_tex[0].np)
    return landmarks, patch


def load_mask(conf, apply=True):
    template_conf = conf.get("template", {})
    mask_path = template_conf.get("mask") or TEMPLATES.joinpath(
        "fsLR_mask.gii")
    with as_file(resource_path(mask_path)) as path:
        mask_tex = aims.read(str(path))
        mask = np.copy(mask_tex[0].np).astype(bool)
    if not apply:
        return np.ones_like(mask, dtype=bool)
    return mask


# Preloading functions
def preload_worker(phenotype_dict, path, phenotype, subject, debug=False):
    """
    Preloading worker. See `preload` for more information.

    Parameters
    ----------
    phenotype_dict : dict
        The dictionnary of the phenotype. Keys are subject names and
        values are subject data.
    path : path-like
        The path used to load data. If '{subject}' is not specified,
        a warning will occur.
    phenotype : string
        The phenotype of the data. Handles different loading methods.
    subject : string
        The subject id to evaluate in path.
    """
    data = load(path, phenotype, subject, debug)
    phenotype_dict[subject] = data


def preload(conf, phenotype, max_pool=1, debug=False):
    """
    Preloading function to prevent too many I/O.
    Returns a dictionnary for the specified phenotype whose keys
    are subject names and values are subject data.

    Parameters
    ----------
    conf : dict
        The configuration dictionnary to use.
    phenotype : string
        The phenotype of the data. Handles different loading methods.
    max_pool : int, default=1
        The maximum number of processes to use in parallelization.

    Returns
    -------
    phenotype_dict : dict
        The dictionnary of the phenotype. Keys are subject names and
        values are subject data.
    """
    # Open subjects
    subjects = helpers.read_subjects(conf, 'default')
    path = helpers.get_phenotype_path(conf, phenotype)
    with Manager() as manager:
        fdict = manager.dict()
        args = []
        for subject in subjects:
            args.append((fdict, path, phenotype, subject, debug))
        with manager.Pool(max_pool) as pool:
            pool.starmap(preload_worker, args)
        phenotype_dict = dict(fdict)
    return phenotype_dict


# Writing
def write_matrix(conf, matrix, phenotype, subject, nom=None, append='',
                 template=False, ext='nii', dtype=np.float64, **kwargs):
    # Write matrix in matrices dir
    filename = helpers.get_matrix_filename(conf, phenotype,
                                           subject, append, True,
                                           template, ext)
    if ext == 'nii':
        vol = aims.Volume(matrix)
        if nom is not None:
            vol.header()['GIFTI_labels_table'] = nom
        vol.header()['volumeInterpolation'] = 0
        aims.write(vol, filename)
    elif ext == 'npy':
        matrix = matrix.astype(dtype, copy=False)
        np.save(filename, matrix)
    elif ext == 'sparse':
        sparse = csr_array(matrix)
        save_npz(filename, sparse)
    elif ext == 'npz':
        if not kwargs:
            raise ValueError("At least one named array is required for npz.")
        np.savez(filename, **kwargs)
    elif ext == 'gii':
        tex = aims.TimeTexture(matrix)
        aims.write(tex, filename)
    else:
        raise Exception(f'File extension {ext} not supported')


def read_matrix(conf, phenotype, subject, append='', template=False,
                ext='nii'):
    filename = helpers.get_matrix_filename(conf, phenotype,
                                           subject, append, False,
                                           template, ext)
    if os.path.exists(filename):
        if ext == 'nii':
            matrix = aims.read(filename)
            mat = matrix.np[:, :, 0, 0]
        elif ext == 'npy':
            mat = np.load(filename)
        elif ext == 'sparse':
            sparse = load_npz(filename)
            mat = sparse.toarray()
        elif ext == 'npz':
            mat = np.load(filename)
        elif ext == 'gii':
            matrix = aims.read(filename)
            mat = np.asarray(matrix).T
        else:
            raise Exception(f'File extension {ext} not supported')
    else:
        mat = empty_data()
    return mat


def write_kernel(conf, phenotype, mode='profiles',
                 kernel='correlation', append='', **kwargs):
    # Write matrix in matrices dir
    filename = helpers.get_kernel_filename(
        conf, phenotype, mode=mode,
        kernel=kernel, append=append, create_dir=True)
    np.savez(filename, **kwargs)


def read_kernel(conf, phenotype, mode='profiles', kernel='correlation',
                append=''):
    filename = helpers.get_kernel_filename(
        conf, phenotype, mode=mode,
        kernel=kernel, append=append, create_dir=False)
    kernel = np.load(filename)
    return kernel['data'], kernel['subjects']


def write_texture(conf, tab, phenotype, subject, append=''):
    tex = aims.TimeTexture(tab)
    filename = helpers.get_texture_filename(conf, phenotype,
                                            subject, append, True)
    aims.write(tex, filename)
    os.remove(filename + '.minf')  # useless for us


def read_texture(conf, phenotype, subject, append=''):
    filename = helpers.get_texture_filename(conf, phenotype,
                                            subject, append, False)
    if os.path.exists(filename):
        tex = aims.read(filename)
        tab = tex[0].np
    else:
        return empty_data()
    return np.copy(tab)


def read_label_table(conf, subject='default'):
    path = helpers.get_parcellation_path(conf, subject)
    parc_tex = aims.read(path)
    if 'GIFTI_labels_table' in parc_tex.header():
        table = parc_tex.header()['GIFTI_labels_table']
    else:
        table = helpers.get_nomenclature(conf)
    return table


def write_individual_texture(conf, tab, subject, iter,
                             table=None, append=None):
    if tab.dtype == 'int16':
        # Assume its a parcellation
        tex = aims.TimeTexture_S16()
        tex[0].assign(tab)
        if table:
            tex.header()['GIFTI_labels_table'] = table
    else:
        tex = aims.TimeTexture(tab)
    path = helpers.get_individual_path(conf, subject, iter,
                                       append, create_dir=True)
    aims.write(tex, path)


def read_individual_texture(conf, subject, iter, append=None):
    path = helpers.get_individual_path(conf, subject, iter,
                                       append, create_dir=False)
    if os.path.exists(path):
        tex = aims.read(path)
        tab = tex[0].np
        return tab.copy()
    else:
        return empty_data()


def load_mesh(conf, subject, inflated=False):
    mesh_path = conf['mesh']
    if inflated:
        if '{inflated}' not in mesh_path:
            return empty_data()
        inf = '.inflated'
    else:
        inf = ''
    mesh = aims.read(mesh_path.format(subject=subject, inflated=inf))
    return mesh


# Parcellated structural matrix loading
def load_block(path, patch=None, exclude=[], debug=False):
    """
    Loading of a matrix block according to provided path.
    Memory-efficient when patch or parcellation is provided.
    Uses AIMS library and reads matrix saved in format (.imas).
    Handles multiple errors for which it returns np.void.

    Parameters
    ----------
    path : path-like
        Path towards the matrix block in AIMS format (.imas).
    patch: array-like, default=None
        Patch to which the matrix will be loaded.
    exclude: list, default=[]
        Labels of the patch to exclude
    debug : bool, default=False
        Debug mode.

    Returns
    -------
    data : array-like
        The matrix of size (nregion, nvertex).
    """
    # try:
    mat = aims.read(path)
    data = mat.asDense().np[:, :, 0, 0].T
    if patch is not None:
        patch_labels = np.unique(patch)
        newdata = np.zeros((data.shape[0],
                            patch_labels.size - len(exclude)))
        i = 0
        for label in patch_labels:
            if label not in exclude:
                newdata[:, i] = np.nansum(data[:, patch == label], axis=1)
                i += 1
        data = newdata
    # except AttributeError:
    #     data = np.void
    #     if debug:
    #         print('[AttributeError]', path)
    # except FileNotFoundError:
    #     data = np.void
    #     if debug:
    #         print('[FileNotFoundError]', path)
    # except OSError:
    #     data = np.void
    #     if debug:
    #         print('[OSError]', path)
    return data


def load_worker(matrix, indices, path, patch, exclude=[], debug=False):
    """
    A worker for the load_matrix function.

    Parameters
    ----------
    matrix : array-like
        The complete matrix object to load the block to.
    indices : array-like
        Indices of the region to load.
    path : path-like
        Path towards the matrix block in AIMS format (.imas).
    patch: array-like
        Patch to which the matrix will be loaded.
    exclude: list, default=[]
        Labels of the patch to exclude
    debug : bool, default=False
        Debug mode.
    """
    # try:
    block = load_block(path, patch, exclude, debug)
    if block is not np.void:
        if indices.size != block.shape[0]:
            raise Exception('Sizes do not match')
        matrix[indices] = block
    # except AttributeError:
    #     if debug:
    #         print('[AttributeError]', path)
    # except FileNotFoundError:
    #     if debug:
    #         print('[FileNotFoundError]', path)
    # except OSError:
    #     if debug:
    #         print('[OSError]', path)


def load_matrix(conf, phenotype, subject, patch=None,
                exclude=[], nb_threads=NB_THREADS, debug=False):
    """
    Loads the complete matrix cut in blocks.
    Use patch or parcellation for memory-efficient loading.

    Parameters
    ----------
    conf : dict
        The configuration dictionnary to use.
    phenotype : string
        The phenotype name of the data.
    subject : string
        The subject from which the data is loaded.
    patch: array-like
        Patch to which the matrix will be loaded.
    exclude: list, default=[]
        Labels of the patch to exclude
    nb_threads : int, default=os.cpu_count()
        Number of threads to use.
    debug : bool, default=False
        Debug mode..

    Returns
    -------
    matrix : array-like
        The complete matrix of the subject.
    """
    phenotype_path = helpers.get_phenotype_path(conf, phenotype)
    # Complete matrix is cut in blocks according to Desikan regions
    fs_nom_path = TEMPLATES.joinpath("nomenclature_desikan_freesurfer.txt")
    with as_file(fs_nom_path) as path:
        fs_nom = helpers.read_nomenclature(str(path),
                                           exclude_labels=['-1', '4',
                                                           '36', '41'])
    fs_parc_path = TEMPLATES.joinpath("bh.annot.averagebrain.gii")
    with as_file(fs_parc_path) as path:
        desikan_tex = aims.read(str(path))
        desikan = desikan_tex[0].np
    n = desikan.size
    if patch is not None:
        # Memory-efficient loading using patch or parcellation
        # (nvertices, npatch)
        matrix = np.zeros((n, np.unique(patch).size - len(exclude)),
                          dtype=np.float32)
    else:
        # Full loading
        matrix = np.zeros((n, n), dtype=np.float32)
    args = []
    for label in fs_nom:
        p = phenotype_path.format(subject=subject, region=fs_nom[label]['Label'])
        indices = np.where(desikan == int(label))[0]
        args.append([matrix, indices, p, patch, exclude, debug])
        # load_worker(matrix, indices, p, debug)
    try:
        with ThreadPool(nb_threads) as pool:
            pool.starmap(load_worker, args)
        # Unknown region fibers where loaded only one time
        # Cannot retrieve when using patch, not sure it is useful anyway...
        if patch is None:
            for label in ['-1', '36']:
                idx = np.where(desikan == int(label))[0]
                matrix[idx, :] = matrix[:, idx].T
        if np.all(matrix == 0):
            # Nothing was loaded
            return empty_data()
    except Exception as e:
        matrix = empty_data()
        if debug:
            print(f'[{e.__class__.__name__}]', e)
    return matrix


# FOV
def read_fov(conf):
    """
    Supports atlas or binary masks
    """
    fov = {'fov_labels': [],
           'fov_region': {},
           'labels': {},
           'vertex': {}}
    if 'fov' in conf:
        # TODO handle individual parcellations?
        exclude = helpers.get_exclude_labels(conf)
        parcellation = load_parcellation(conf)
        tex = aims.read(conf['fov'])
        if 'GIFTI_labels_table' in tex.header():
            table = tex.header()['GIFTI_labels_table']
        if len(tex) == 1:
            # Whole brain texture, for example an atlas
            fov_tex = tex[0].np
            fov_labels = np.unique(fov_tex)
            for fov_label in fov_labels:
                fov['fov_labels'].append(fov_label)
                if table and fov_label in table.keys():
                    fov['fov_region'][fov_label] = table[fov_label]['Label']
                else:
                    fov['fov_region'][fov_label] = str(fov_label)
                # Find which vertices are in FOV
                vertices = np.where(fov_tex == fov_label)[0]
                # Find all labels associated with FOV vertices
                labels = np.unique(parcellation[vertices])
                labels = labels[~np.isin(labels, exclude)]
                fov['labels'][fov_label] = labels
                for vertex in vertices:
                    if vertex in fov:
                        fov['vertex'][vertex].append(fov_label)
                    else:
                        fov['vertex'][vertex] = [fov_label]
        else:
            # Multiple binary patches in same texture,
            # for example masks of Champollion
            fov_tex = np.asarray(tex)
            for fov_label in range(fov_tex.shape[0]):
                fov['fov_labels'].append(fov_label)
                if table and fov_label in table.keys():
                    fov['fov_region'][fov_label] = table[fov_label]['Label']
                else:
                    fov['fov_region'][fov_label] = str(fov_label)
                # Find which vertices are in FOV
                vertices = np.where(fov_tex[fov_label, :] > -1)[0]
                # Find all labels associated with FOV vertices
                labels = np.unique(parcellation[vertices])
                labels = labels[~np.isin(labels, exclude)]
                fov['labels'][fov_label] = labels
                for vertex in vertices:
                    if vertex in fov['vertex']:
                        fov['vertex'][vertex].append(fov_label)
                    else:
                        fov['vertex'][vertex] = [fov_label]
    else:
        raise Exception('Must provide a FOV for projection: set `fov` in conf')
    return fov
