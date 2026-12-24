import os
from pandora.core import config
from pandora.core import helpers
from pandora import architecture
from pandora import sc
from pandora import fc
from pandora import coupling

NB_THREADS = int(os.environ.get("OMP_NUM_THREADS", 6))
NB_PROC = int(os.cpu_count() / 12)
ARCHITECTURE_PHENOTYPES = ['architecture']
SC_PHENOTYPES = ['sc', 'sc_mrtrix', 'sc_fsl']
FC_PHENOTYPES = ['fc', 'rs', 'fc1', 'fc2']


def run(confs, phenotypes_dict, nb_processes=NB_PROC, get_connectome=True,
        subjects=None, verbose=False, debug=False):
    subjects = helpers.read_subjects(confs[0]) if subjects is None else subjects
    subjects = ['100206']
    for key in phenotypes_dict:
        phenotype = phenotypes_dict[key]
        if key in ARCHITECTURE_PHENOTYPES:
                if verbose:
                      print('---Start architecture pipeline---')
                architecture.run(confs, [phenotype],
                                  nb_processes=nb_processes,
                                  preloading=True,
                                  get_connectome=get_connectome,
                                  subjects=subjects,
                                  verbose=verbose, debug=debug)
        elif key in SC_PHENOTYPES:
                if verbose:
                    print('---Start structural connectivity pipeline---')
                sc.run(confs, phenotype, nb_processes=nb_processes,
                        get_connectome=get_connectome,
                        subjects=subjects, verbose=verbose, debug=debug)
        elif key in FC_PHENOTYPES:
                if verbose:
                    print('---Start functional connectivity pipeline---')
                fc.run(confs, phenotype, nb_processes=nb_processes, get_connectome=get_connectome,
                       subjects=subjects, verbose=verbose, debug=debug)
        else:
              raise Exception('Unknown type of phenotype')
    if verbose:
        print('---Start coupling pipeline---')
    coupling.run(confs, phenotypes_dict, nb_processes=20, verbose=True, debug=True)


if __name__ == '__main__':
    archi = ['thicknesscorr', 'myelin', 'ndi', 'odi', 'fa', 'md']
    phenotypes_dict = {'architecture': archi,
                       'sc': 'sc_mrtrix', 'fc': 'rs_all'}
    confs = config.load_confs([
        'pandora',
        'pandora-individual',
        'glasser',
        'glasser-individual',
        'constellation',
        'constellation-individual',
        'schaefer400',
        'schaefer400-individual',
        'schaefer300',
        'schaefer300-individual',
        'kong400'])
    confs = config.load_confs(['pandora'])
    phenotypes_dict = {'sc': 'sc_mrtrix', 'fc': 'rs_all'}
    run(confs, phenotypes_dict, nb_processes=1,
         get_connectome=True, verbose=True, debug=True)