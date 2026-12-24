import numpy as np
import pandas as pd
import os
from pandora.core import inout
from pandora.core import config
from pandora.core import helpers
from soma import aims
from soma.aims import texturetools

def get_surface_features(mesh, parcellation):
    """
    Loads surface features given a mesh and a parcellation using aims.

    Parameters
    ----------
    mesh : aims.AimsTimeSurface_3
        The aims mesh of the subject.
    parcellation : array-like
        The parcellation of the subject.

    Returns
    -------
    tfeat : dict
        The result dictionnary containing surface data features.
    """
    # Get parcellation texture to numpy array
    # Convert to TimeTexture_S16 to prevent error
    t = parcellation.astype(np.int16)
    tex = aims.TimeTexture(t)
    # Get surface features
    tfeat = texturetools.parcels_surface_features(
        mesh, tex, tex_index=0, as_csv_table=False)
    return tfeat


def extract_surface(mesh, parcellation, subject):
    """
    Extracts surface features given the individual mesh and parcellation.
    Returns results dictionnary: results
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
    # TODO implement exclude
    results = {}
    # Load data
    tfeat = get_surface_features(mesh, parcellation)
    labels = list(tfeat['areas'].keys())
    # Reformat results
    results['IID'] = [subject for i in range(len(labels))]
    results['label'] = labels
    results['area'] = list(tfeat['areas'].values())
    results['length'] = list(tfeat['lengths'].values())
    # Extract number of vertices
    vertices = []
    for label in labels:
        vertices.append(parcellation[parcellation == label].size)
    results['sample_size'] = vertices
    df = pd.DataFrame(results)
    print(df)
    return df


def run(confs, subjects):
    subjects = helpers.read_subjects(confs[0])
    for conf in confs:
        dfs = []
        for subject in subjects:
            mesh = inout.load_mesh(conf, subject)
            parcellation = inout.load_parcellation(conf, subject)
            dfs.append(extract_surface(mesh, parcellation, subject))
        df = pd.concat(dfs)
        # df.to_csv(os.path.join(outdir, f'{parcellation}_surface.csv'), index=False)
        helpers.write(conf, 'surface', df, mode='csv')


if __name__ == '__main__':
    with open('/neurospin/hbp/Users/clanglet/experiments/prediction/utils/test.txt', 'r') as file:
        subjects = eval(file.readline())
    confs = config.load_confs(['pandora', 'pandora-multimodal', 'glasser','constellation-mrtrix-atlas', 'schaefer400', 'glasser-multimodal', 'constellation-mrtrix-multimodal', 'schaefer400-multimodal'])
    run(confs, subjects)