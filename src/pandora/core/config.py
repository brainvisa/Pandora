"""
This module handles configurations.
"""

import os
import yaml
from copy import deepcopy
from pathlib import Path
from pandora.core import helpers

RESOLVABLE_KEYS = ('name', 'texture', 'nomenclature', 'neighborhood')
# src/pandora/core/config.py -> parents[3] is the repo root
REPO_DIR = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG = REPO_DIR / 'configs' / 'config.yaml'
ATLAS_DIR = REPO_DIR / 'data' / 'atlases'
ENV_VAR = 'PANDORA_CONFIG'


# Load a conf in Pandora modules
def load_conf(key='pandora', path=None):
    """Return the configuration dict of one parcellation."""
    return Config(path).get_conf(key)


def load_confs(keys=(), exclude=(), path=None):
    """Return several configuration dicts (all of them if keys is empty)."""
    return Config(path).get_confs(keys=list(keys), exclude=exclude)


# Config class
class Config:
    """
    A class that stores all configuration dictionnaries.

    Attributes
    ----------
    config : dict
        A dictionnary containing all configurations dictionaries associated
        with each parcellation name.
    """
    def __init__(self, file_path=None):
        """
        Initializes the Config object by setting global keys and
        setting versions.

        Parameters
        ----------
        file_path : path-like
            Path towards the configuration file in format .yaml.
        """
        c = self.read_config(find_config(file_path))
        self.set_parcellation_keys(c)
        self.resolve_keys(c)
        self.config = c

    # Initialization related functions
    def set_parcellation_keys(self, config):
        """
        Sets global keys if not provided in parcellation keys.

        Parameters
        ----------
        config : dict
            The dictionnary read from .yaml configuration file
        """
        for parcellation in config['parcellations']:
            conf = config['parcellations'][parcellation]
            if 'name' not in conf:
                conf['name'] = str(parcellation)
            for key in config:
                if key != 'parcellations' and key not in conf:
                    conf[key] = config[key]

    def resolve_keys(self, config):
        """
        Resolves {save_dir} and {version} in path/name fields.
        Other placeholders ({subject}, {region}, ...) are kept for later.
        """
        for conf in config['parcellations'].values():
            values = {'atlas_dir': str(ATLAS_DIR)}
            if 'save_dir' in conf:
                values['save_dir'] = os.path.expandvars(
                    os.path.expanduser(str(conf['save_dir'])))
            if 'version' in conf:
                values['version'] = conf['version']
            for key in RESOLVABLE_KEYS:
                if key in conf:
                    conf[key] = resolve(conf[key], **values)

    # def set_version(self, config):
    #     """
    #     Sets versions if provided in parcellation definition.

    #     Parameters
    #     ----------
    #     config : dict
    #         The dictionnary read from .yaml configuration file.
    #     """
    #     for parcellation in config['parcellations']:
    #         conf = config['parcellations'][parcellation]
    #         if 'version' in conf:
    #             v = conf['version']
    #             conf['name'] = conf['name'].format(version=v,
    #                                                subject='{subject}')
    #             conf['texture'] = conf['texture'].format(version=v,
    #                                                      subject='{subject}')
    #             conf['nomenclature'] = conf['nomenclature']\
    #                 .format(version=v, subject='{subject}')
    #             if 'neighborhood' in conf:
    #                 nbhood = conf['neighborhood'].format(version=v,
    #                                                      subject='{subject}')
    #                 conf['neighborhood'] = nbhood

    def read_config(self, file_path):
        """
        Reads a configuration from provided path.

        Parameters
        ----------
        file_path : path-like
            Path towards the configuration file in format .yaml.

        Returns
        -------
        config : dict
            The dictionnary read from .yaml configuration file.
        """
        with open(file_path, "r") as f:
            config = yaml.safe_load(f)
        return config

    # Getters
    def get_parcellations(self):
        """
        Gets all parcellation keys inside the configuration object.

        Parameters
        ----------
        param1 : type
            Description
        param2 : type
            Description

        Returns
        -------
        return : list
            List of all parcellation keys.
        """
        return list(self.config['parcellations'].keys())

    def get_conf(self, key):
        """
        Gets a specific configuration dictionary.

        Parameters
        ----------
        key : string
            The parcellation key.

        Returns
        -------
        return : dict
            Configuration dictionary of the parcellation key.
        """
        parcellations = self.config['parcellations']
        return parcellations[key]

    def ignore(self, key):
        """
        Returns if the configuration dictionary should be ignored.

        Parameters
        ----------
        key : string
            The parcellation key.

        Returns
        -------
        return : bool
            The `ignore` value if it exists.
        """
        parcellations = self.config['parcellations']
        if 'ignore' in parcellations[key].keys():
            return parcellations[key]['ignore']
        else:
            return False

    def get_confs(self, keys=[], exclude=[]):
        """
        Gets all configurations dictionary, specific dictionaries
        from key list or all but some dictionaries from key list.

        Parameters
        ----------
        keys : list, default=[]
            Specific keys to load.
        exclude : list, default=[]
            Specific keys to exclude.

        Returns
        -------
        confs : list
            The list of configuration dictionnaries.
        """
        confs = []
        if keys == []:
            keys = self.get_parcellations()
        for key in keys:
            if key not in exclude and not self.ignore(key):
                confs.append(self.get_conf(key))
        return confs

# Helpers
class _KeepMissing(dict):
    """format_map helper: unknown keys are left as '{key}'."""
    def __missing__(self, key):
        return '{' + key + '}'


def resolve(template, **values):
    """Fill only the provided keys, leave other placeholders intact."""
    if not isinstance(template, str):
        return template
    return template.format_map(_KeepMissing(values))


def find_config(path=None):
    """Explicit argument > $PANDORA_CONFIG > <repo>/configs/config.yaml."""
    path = path or os.environ.get(ENV_VAR) or DEFAULT_CONFIG
    path = Path(os.path.expandvars(path)).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(
            f"Config file not found: {path} (pass a path or set ${ENV_VAR})")
    return path

# Advanced functions to create different configuration types
def set(conf, key, value):
    """
    Sets a key:value pair in a conf dictionnary.

    Parameters
    ----------
    conf : dict
        The configuration dictionnary.
    key : any
        The key to set.
    value : any
        The value to set.
    """
    conf[key] = value


def clone_conf(template_conf, set_dict={}):
    """
    Clones a template configuration dictionnary.
    Additional key:value pairs can be provided.

    Parameters
    ----------
    template_conf : dict
        The template configuration dictionnary to clone.
    set_dict : dict, default={}
        A dcitionnary of key:values to add to the cloned dictionnary.

    Returns
    -------
    conf : dict
        The cloned configuration dictionnary.
    """
    conf = deepcopy(template_conf)
    for key in set_dict:
        conf[key] = set_dict[key]
    return conf


def create_voronoi_confs(template_conf, nb_seeds, nb_inputs=None):
    """
    Support function to duplicate a voronoi template configuration.
    Returns a list of configuration dictionaries.

    Parameters
    ----------
    template_conf : dict
        The voronoi template configuration dictionnary to duplicate.
    nb_seeds : int
        The number of seeds of the duplicated voronoi configuration.
    nb_inputs: int, default=None
        The number of duplicated configurations. If not provided, it
        will be read from configuration `nb_inputs` key.

    Returns
    -------
    confs : list
        The list of duplicated voronoi configuration dictionnaries.
    """
    confs = []
    if nb_inputs is None:
        n = template_conf['nb_inputs']
    else:
        n = nb_inputs
    template_name = template_conf['name'] + '_{nb_seeds}_{input}'
    for i in range(n):
        texture = template_conf['texture'].format(nb_seeds=str(nb_seeds),
                                                  input=str(i))
        set_dict = {'name': template_name.format(nb_seeds=str(nb_seeds),
                                                 input=str(i)),
                    'template': template_conf['name'],
                    'nb_seeds': str(nb_seeds),
                    'nb_inputs': n,
                    'texture': texture}
        conf = clone_conf(template_conf, set_dict)
        # conf = deepcopy(template_conf)
        # conf['name'] = template_name\
        #     .format(nb_seeds=str(nb_seeds), input=str(i))
        # conf['template'] = template_conf['name']
        # conf['nb_seeds'] = str(nb_seeds)
        # conf['texture'] = template_conf['texture']\
        #     .format(nb_seeds=str(nb_seeds), input=str(i))
        confs.append(conf)
    return confs


def create_constel_confs(template_conf, labels=None):
    """
    Support function to duplicate a constellation template configuration
    into regional configurations.
    Returns a list of configuration dictionaries.

    Parameters
    ----------
    template_conf : dict
        The template configuration dictionnary to duplicate.

    Returns
    -------
    confs : list
        The list of duplicated constellation configuration dictionnaries.
    """
    confs = []
    nom = helpers.read_nomenclature(template_conf['nomenclature'],
                                    exclude_labels=['-1', '4', '36', '41'],
                                    keep_labels=labels)
    for label in nom:
        region = nom[label]['Label']
        for kmax in range(2, 13):
            name = '.'.join([template_conf['name'],
                            region,
                            str(kmax)])
            texture = template_conf['texture'].format(region=region,
                                                      subject='{subject}')
            set_dict = {'name': name,
                        'template': template_conf['name'],
                        'region': region,
                        'nb_seeds': str(kmax),
                        'texture': texture}
            conf = clone_conf(template_conf, set_dict)
            # constel_conf = deepcopy(template_conf)
            # constel_conf['template'] = template_conf['name']
            # constel_conf['region'] = region
            # constel_conf['nb_seeds'] = str(kmax)
            # constel_conf['name'] = '.'.join([template_conf['name'],
            #                                 constel_conf['region'],
            #                                 constel_conf['nb_seeds']])
            # constel_conf['texture'] = template_conf['texture']\
            #     .format(region=region, subject='{subject}')
            confs.append(conf)
    return confs
