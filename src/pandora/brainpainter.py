import numpy as np
import pandas as pd
from soma import aims  # type: ignore
from soma import aimsalgo  # type: ignore


def depile(indexes, parc, layers, mesh_neighbors_vector):
    region = parc[indexes]
    label = np.unique(region)[0]  # one negative label
    neighbors_list = []
    for i in indexes:
        for n in mesh_neighbors_vector[i]:
            n_label = parc[n]
            if n_label != label and n_label >= 0:
                neighbors_list.append(n_label)
    neighbors_labels = np.unique(neighbors_list)
    labels = np.unique(layers[1][indexes])
    for label in labels[labels >= 0]:
        if label in neighbors_labels:
            idx = np.where(layers[1][indexes] == label)[0]
            region[idx] = layers[1][indexes][idx]
    parc[indexes] = region


def dice(parcellations, label1, label2):
    i = label1 // 1000
    j = label2 // 1000
    labeli = label1 - i * 1000
    labelj = label2 - j * 1000
    parc1 = parcellations[i]
    parc2 = parcellations[j]
    size1 = parc1[parc1 == labeli].size
    size2 = parc2[parc2 == labelj].size
    inter = np.where(parc1[parc2 == labelj] == labeli)[0].size
    score = 2 * inter / (size1 + size2)
    return score


def merge_as_island(indexes, parc, parcellations, mesh_neighbors_vector,
                    threshold=0.0, inverse_label=False):
    # Rule: merge with the closest neighbor i.e neighbor
    # with the most vertices in common with the region
    neighbors_list = []
    labels, counts = np.unique(parc[indexes], return_counts=True)
    label = labels[np.argmax(counts)]
    for i in indexes:
        for n in mesh_neighbors_vector[i]:
            n_label = parc[n]
            if n_label not in labels and n_label >= 0:
                neighbors_list.append(n_label)
    neighbors_labels, counts = np.unique(neighbors_list, return_counts=True)
    max_count = 0
    if inverse_label:
        signed_label = -label
    else:
        signed_label = label
    relabel = signed_label
    for n_label in neighbors_labels:
        i = n_label // 1000
        p = parcellations[i][indexes]
        count = p[p == n_label - i * 1000].size
        percentage = count / indexes.size
        if count > max_count and percentage >= threshold:
            max_count = count
            relabel = n_label
    if relabel == signed_label and threshold == 0.0:
        relabel = neighbors_labels[np.argmax(counts)]
    parc[indexes] = relabel


def merge_as_region(indexes, parc, parcellations, mesh_neighbors_vector,
                    threshold=0.):
    # Rule: merge with the closest neighbor i.e neighbor
    # whose initial parcel max overlap initial label parcel
    neighbors_list = []
    max_score = -1
    labels, counts = np.unique(parc[indexes], return_counts=True)
    label = labels[np.argmax(counts)]
    relabel = -label
    for i in indexes:
        for n in mesh_neighbors_vector[i]:
            n_label = parc[n]
            if n_label not in labels and n_label >= 0:
                neighbors_list.append(n_label)
    neighbors_labels = np.unique(neighbors_list)
    # Find the max dice across neighbors
    for n_label in neighbors_labels:
        score = dice(parcellations, label, n_label)
        if score >= threshold and score > max_score:
            max_score = score
            relabel = n_label
    parc[indexes] = relabel


def clean_label(label, parc, layers, mesh, parcellations,
                mesh_neighbors_vector, mode='all'):
    region = np.zeros_like(parc)
    region[parc == int(label)] = -1
    # Cut in components
    tex = aims.TimeTexture_S16()
    tex[0].assign(region)
    ccs_tex = aimsalgo.AimsMeshLabelConnectedComponent(mesh, tex, 0)
    # ccs = ccs_tex[0].np
    cc_labels = np.unique(ccs_tex)
    for cc_label in cc_labels[cc_labels != -1]:
        indexes = np.where(ccs_tex[0].np == cc_label)[0]
        size = indexes.size
        if (mode == 'all' or mode == 'islands') and size < 30:
            merge_as_island(indexes, parc, parcellations,
                            mesh_neighbors_vector, threshold=0.0,
                            inverse_label=True)
        elif (mode == 'all' or mode == 'regions'):
            # Compute frequency
            i = label // 1000
            initial_label = label - i * 1000
            initial_size = np.where(parcellations[i] == initial_label)[0].size
            freq = parc[parc == label].size / initial_size
            # If less than one third of initial region remaining
            if freq <= 1/3:
                # Try to merge with neighbor using dice with min of 0.8
                merge_as_region(indexes, parc, parcellations,
                                mesh_neighbors_vector, threshold=0.8)
                # If it failed try depiling
                if parc[indexes][0] == -label:
                    depile(indexes, parc, layers, mesh_neighbors_vector)


def clean(parc, layers_tex, mesh, parcellations, sorted_labels):
    mesh_neighbors_vector = aims.SurfaceManip.surfaceNeighbours(mesh)
    layers = np.asarray(layers_tex)
    labels = sorted_labels.dropna()['label'][::-1]
    for label in labels:
        clean_label(label, parc, layers, mesh, parcellations,
                    mesh_neighbors_vector, mode='all')
    # Merge unlabeled islands, try to merge unlabeled regions
    for label in np.unique(parc[parc < -1]):
        indexes = np.where(parc == label)[0]
        if parc[indexes].size < 30:
            merge_as_island(indexes, parc, parcellations,
                            mesh_neighbors_vector, threshold=0.0)
        else:
            merge_as_island(indexes, parc, parcellations,
                            mesh_neighbors_vector, threshold=0.8,
                            inverse_label=True)
    # Finally clean eventual remaining labeled islands
    for label in np.unique(parc):
        clean_label(label, parc, layers, mesh, parcellations,
                    mesh_neighbors_vector, mode='islands')
    # Separate left and right cc labels
    idx = np.where(parc == -1)[0]
    parc[idx[idx < parc.size / 2]] = -2
    cleaned_tex = aims.TimeTexture_S16()
    cleaned_tex[0].assign(parc)
    return cleaned_tex


def get_barycenters(tex, mesh):
    vertices = np.asarray(mesh.vertex())
    parc = tex[0].np
    barycenters = {'label': [], 'hemi': [], 'cc': [],
                   'x': [], 'y': [], 'z': []}
    for label in np.unique(parc):
        idx = np.where(parc == label)[0]
        mean = np.mean(vertices[idx], axis=0)
        if label < 0:
            cc = 1
        else:
            cc = 0
        if idx[0] < parc.size / 2:
            hemi = 0
        else:
            hemi = 1
        barycenters['label'].append(label)
        barycenters['hemi'].append(hemi)
        barycenters['cc'].append(cc)
        barycenters['x'].append(mean[0])
        barycenters['y'].append(mean[1])
        barycenters['z'].append(mean[2])
    return pd.DataFrame(data=barycenters)


def relabel(tex, mesh):
    parc = tex[0].np
    labeled = np.zeros_like(parc)
    barycenters = get_barycenters(tex, mesh)
    labels = barycenters.sort_values(by=['hemi', 'cc', 'y'],
                                     ascending=[True, False, False])['label']
    labels_table = {}
    for i, label in enumerate(labels):
        labeled[parc == label] = i
        rgb = [1, 1, 1]
        labels_table[i] = {'Label': f'{label}',
                           'RGB': rgb}
    labeled_tex = aims.TimeTexture_S16()
    labeled_tex[0].assign(labeled)
    labeled_tex.header()['GIFTI_labels_table'] = labels_table
    return labeled_tex


def paint(layers, idx, label):
    for i in range(layers.shape[0]-1, 0, -1):
        layers[i][idx] = layers[i-1][idx]
    layers[0][idx] = label  # Top layer


def run(textures, mesh_path, path_dfs, sortby, ascending=True, exclude_labels=[], relabelling=True):
    parc_list = []
    for texture in textures:
        tex = aims.read(texture)
        tab = tex[0].np
        parc_list.append(np.copy(tab))
    parcellations = np.asarray(parc_list, dtype='int16')
    layers = np.ones_like(parcellations) * -1
    mesh = aims.read(mesh_path)
    dfs = []
    for i, path_df in enumerate(path_dfs):
        df = pd.read_csv(path_df)
        df['label'] += 1000 * i
        dfs.append(df)
    sorted = pd.concat(dfs).sort_values(by=sortby,
                                        ascending=ascending,
                                        na_position='first').reset_index(drop=True)
    for index in sorted.index:
        label = sorted['label'][index]
        i = int(label / 1000)
        parc = parcellations[i]
        initial_label = label - 1000*i
        idx = np.where((parc == initial_label))[0]
        if exclude_labels != [] and initial_label in exclude_labels[i]:
            for i in range(layers.shape[0]):
                layers[i][idx] = -1
        else:
            paint(layers, idx, label)
    layers_tex = aims.TimeTexture(layers.T)
    parcellation = np.copy(layers[0])
    cleaned_tex = clean(parcellation, layers_tex, mesh, parcellations, sorted)
    if relabelling:
        relabeled_tex = relabel(cleaned_tex, mesh)
        return relabeled_tex
    else:
        return cleaned_tex


if __name__ == '__main__':
    textures = ['/neurospin/hbp/Users/clanglet/atlases/glasser/fsLR/bh.r.HCPMMP1.gii',
                '/neurospin/dico/clanglet/parcellations/constellation-2.2/mrtrix/multimodal/constellation-mrtrix-multimodal-2.2.gii',
                '/neurospin/hbp/Users/clanglet/atlases/schaefer/Schaefer2018_400Parcels_Kong2022_17Networks_order.dlabel.gii']
    mesh_path = '/neurospin/hbp/Users/clanglet/meshes/hcp32k_1113_average_brain/averagebrain.white.gii'
    path_dfs = ['/neurospin/hbp/Users/clanglet/scratch/brainpainter/0_rho.csv',
                '/neurospin/hbp/Users/clanglet/scratch/brainpainter/1_rho.csv',
                '/neurospin/hbp/Users/clanglet/scratch/brainpainter/2_rho.csv']

    # filters = ['/neurospin/hbp/Users/clanglet/phenotypes_multimodal/filtered/1065S_glasser_rho_filtered.gii',
    #               '/neurospin/hbp/Users/clanglet/phenotypes_multimodal/filtered/1065S_constellation-mrtrix-2.2-atlas_rho_filtered.gii',
    #               '/neurospin/hbp/Users/clanglet/phenotypes_multimodal/filtered/1065S_schaefer400_rho_filtered.gii']
    # for i, texture in enumerate(textures):
    #     results = {'label': [], 'rho': [], 'sample_size': []}
    #     parc = aims.read(texture)
    #     parcellation = parc[0].np
    #     fdata = aims.read(filters[i])
    #     filterdata = fdata[0].np
    #     for label in np.unique(parcellation):
    #         data = filterdata[parcellation == label]
    #         size = data.size
    #         if size != 0:
    #             mean = np.nanmean(data)
    #         else:
    #             mean = np.nan
    #         results['label'].append(label)
    #         results['rho'].append(mean)
    #         results['sample_size'].append(size)
    #     df = pd.DataFrame(results)
    #     path_df = f'/neurospin/hbp/Users/clanglet/scratch/brainpainter/{i}_rho.csv'
    #     df.to_csv(path_df, index=False)

    tex = run(textures, mesh_path, path_dfs, ['rho', 'sample_size'], ascending=[True, False], exclude_labels=[[0, 182], [0, 211], [0]], relabelling=False)
    aims.write(tex, '/neurospin/hbp/Users/clanglet/scratch/brainpainter/chimaera.gii')
    mesh = aims.read(mesh_path)
    filar = aims.SurfaceManip.meshTextureBoundary(mesh, tex, -2)
    aims.write(filar, '/neurospin/hbp/Users/clanglet/scratch/brainpainter/chimaera_boundaries.mesh')
