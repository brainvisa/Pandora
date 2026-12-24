# Pandora
Hello there,

Pandora is a package to handle multimodal connectivity, from individual parcellations to connectomes.

It is not perfect, but I have tried to make it accessible and simple to use.

Have fun !

Clément.

## Contacts
Author: Clément LANGLET (clement.langlet@brainresearch.fr)

Maintainer: Denis RIVIERE (denis.riviere@cea.fr)

If you have issues or requests for new functionalities or data type handling, send us an email or post on the [Github discussions](https://github.com/brainvisa/brainvisa.github.io/discussions).

## How to cite

For now:

Clément Langlet, Denis Rivière, Bastien Herlin, Ivy Uszynski, Cyril Poupon, Jean-François Mangin. No individual connectome without individual parcellations. 2026. ⟨hal-05652843⟩

If you use the MIND connectome (architecture pipeline), please cite:

Sebenius, I., Seidlitz, J., Warrier, V. et al. Robust Estimation of Cortical Similarity Networks from Brain MRI. Nat Neurosci 26, 1461–1471 (2023). https://doi.org/10.1038/s41593-023-01376-7

## Download

[Install Pixi](https://pixi.prefix.dev/latest/installation/), for example:

```
curl -fsSL https://pixi.sh/install.sh | sh
```

Download Pandora

```
git clone https://github.com/brainvisa/Pandora
```

Activate Pandora

```
cd Pandora
pixi shell -e cpu
```

## Pandora configuration
So that Pandora knowns how to find your data, you have to provide the paths in the configuration file pandora/configs/config.yaml

Don't worry, you have to do it only once. Everything is explained inside the file.

## Run Pandora
Launch a Pandora pipeline
```
python -m pandora.preprocessing
```

More explanation soon...