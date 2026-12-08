# Molecular Graph Transformer (MGT)

This repository contains the implementation of the Molecular Graph Transformer (MGT) that can 
be used to predic material properties. There are two functionalities provided with this package:

- Train and Test a MGT model for your own dataset
- Run pretrained models to predict material properties for new materials

## Table of Contents
* [Usage and Examples](#-usage-and-examples)
  * [Installation](#-installation)
  * [Dataset](#-dataset)
  * [Preprocessing (graph caching)](#-preprocessing-graph-caching)
  * [Using Pre-Trained Models](#-using-pre-trained-models)
  * [Training and Testing your own model](#-training-and-testing-your-own-model)
  * [Pre-training](#-pre-training)
* [Project structure](#-project-structure)
* [Funding](#-funding)

 <a name="usage"></a>
# Usage and Examples
-------------------------

<a name="install"></a>
## Installation
-------------------------
Python 3.10 - 3.12 is supported. Create and activate a virtual environment (substitute `.venv` 
with your preferred name):

```
python -m venv .venv
source .venv/bin/activate        # Linux/macOS
.venv\Scripts\activate           # Windows
```

Install [PyTorch](https://pytorch.org/) first, from the index matching your hardware:

```
# CPU
pip install torch==2.3.0 --index-url https://download.pytorch.org/whl/cpu
# CUDA (example for CUDA 12.1, use the index matching your CUDA version)
pip install torch==2.3.0 --index-url https://download.pytorch.org/whl/cu121
```

Then install the remaining libraries ([DGL](https://www.dgl.ai/), 
[Lightning Fabric](https://lightning.ai/docs/fabric/stable/), [Pymatgen](https://pymatgen.org/), 
...):

```
pip install -r requirements.txt
```

[requirements.txt](requirements.txt) points DGL to the CPU wheels; for CUDA, change the 
`--find-links` line to the matching `cuXXX` DGL wheel index (e.g. 
`https://data.dgl.ai/wheels/torch-2.3/cu121/repo.html`). DGL 2.2.1 Windows wheels support torch 
<= 2.3. A conda environment can be used instead of venv, as long as the same packages are 
installed.

<a name="dataset"></a>
## Dataset
-------------------------
A user needs the following to set-up a dataset to train, test and run inference using the model 
(all of this should be inside the same directory, the dataset `--root`): 
 
1. `id_prop.csv` (no header) with, for each structure, its id (the file name without extension) 
   followed by the truth value/s, e.g. `ABACUF01_FSR,0.63,1.24,0.61`. For prediction 
   ([run.py](run.py)) only the ids are needed. 
2. `atom_init.json` a file to initialize the feature vector for each atom type. (can be found 
   in examples, see also [utils/make_atom_init.py](utils/make_atom_init.py))
3. A `raw/` folder containing the structure files named `<id>.<ext>` (e.g. `.cif`, `.xyz`, 
   `POSCAR`, any format readable by pymatgen).

```
root/
  id_prop.csv
  atom_init.json
  raw/<id>.cif
```

Structures are periodic by default; for molecules (e.g. `.xyz` files) use `--periodic 0`.
An example dataset can be found in [examples/example_data](examples/example_data), testing and 
training dataset have to be saved in different folders, each with all three components.

<a name="preprocess"></a>
## Preprocessing (graph caching)
-------------------------
By default graphs are built on the fly while training (`--process 1`). To build them once and 
reuse them, pre-compute the graphs into `<root>/processed`:

```
python -m data.preprocess --root ./examples/example_data/ --workers 4
```

The graph arguments (`--max_nei_num`, `--local_radius`, `--periodic`, `--periodic_radius`, 
`--num_pe_fea`) must match the ones later used for training/testing. They are stored in 
`processed/meta.json` together with the hash of `atom_init.json`, and are checked when loading the 
cache. Then train/test with the cache using `--process 0`. Existing graphs are reused unless 
`--overwrite` is given; caches created with an older version of the code must be rebuilt with 
`--overwrite`.

Help: ```python -m data.preprocess -h```

<a name="pretrain"></a>
## Using Pre-Trained Models
-------------------------
Pre-trained models were meant to be stored in a `./pretrained` folder, named after the 
task/dataset on which they were trained. This folder is not included in this repository, and any 
pre-existing checkpoints were trained with the old version of the code, so they are not 
compatible with the current code and would give incorrect results.

The [run.py](run.py) document can be used to get predictions using pre-trained or 
custom-trained models. An example of predicting the BANDGAP, HOMO and LUMO of the files in the 
example dataset (found in [examples/example_data](examples/example_data)) is shown below:

```
python run.py --root ./examples/example_data/ --model_path ./pretrained/ --model_name qmof.ckpt --out_dims 3 --out_names BANDGAP HOMO LUMO 
```

Help for the [run.py](run.py) file and its command line arguments can be obtained using ``` 
python run.py -h ```

<a name="test_train"></a>
## Training and Testing your own model
-------------------------

### Training

To train your own model you'll first need to have made a [custom dataset](#-dataset), you can 
then run the training and validation by running:

```
python training.py --root ./examples/example_data/ --model_path ./saved_models/
```

The train and validation splits are given as fractions of the dataset (defaults 0.8 and 0.2):

```
python training.py --root ./examples/example_data/ --model_path ./saved_models/ --train_split 0.8 --val_split 0.2 
```

Other useful options: `--seed` (random seed, default 123), `--loss_weights` (per-target weights 
of the MSE loss: `auto` uses 1/variance of each target on the training split, or give one 
positive value per target, e.g. `--loss_weights 1 2 1`), `--process 0` (use cached graphs, see 
[Preprocessing](#-preprocessing-graph-caching)). The default accelerator is CUDA with 8 devices; 
to train on CPU use:

```
python training.py --root ./examples/example_data/ --model_path ./saved_models/ --accelerator cpu --n_devices 1
```

after running the [training.py](training.py) file, you will obtain:

- ```end_model.ckpt```: contains the MGT model at the last epoch (stored in the ```--model_path``` directory)
- ```lowest.ckpt```: contains the MGT model with the lowest validation error (stored in the ```--model_path``` directory)
- ```metrics.csv```: contains the training and validation losses/metrics (stored in 
  ```<save_dir>/<run_name>/version_N```, if no ```--save_dir``` is specified ```save_dir``` is 
  ```./output/train/```)

Help for the [training.py](training.py) file and its command line arguments can be obtained using ``` 
python training.py -h ```

### Testing

To test your own model you'll first need to have made a [custom dataset](#-dataset), you can 
then run the testing by running:

```
python testing.py --root ./examples/example_data/ --model_path ./saved_models/ --model_name lowest.ckpt
```

`--model_name` defaults to `lowest.ckpt`. After running the [testing.py](testing.py) file, you 
will obtain:

- ```metrics.csv```: contains the test results (stored in ```<save_dir>/<run_name>/version_N```, 
  if no ```--save_dir``` is specified ```save_dir``` is ```./output/test/```)

Help for the [testing.py](testing.py) file and its command line arguments can be obtained using ``` 
python testing.py -h ```

<a name="pre_training"></a>
## Pre-training
-------------------------
The [pre-training.py](pre-training.py) script pre-trains the model with a masked-atom strategy on 
a dataset (labels are not needed):

```
python pre-training.py --root ./examples/example_data/ --model_path ./saved_models/ --mask_rate 0.2 --n_ckpt 10
```

`--mask_rate` is the fraction of atoms masked and a checkpoint is saved every `--n_ckpt` epochs in 
`--model_path`. Fine-tuning from pre-trained weights (`--load_model 1` in training) is not yet 
implemented. Help: ```python pre-training.py -h```

<a name="structure"></a>
## Project structure
-------------------------
- `data/`: dataset (`dataset.py`), graph construction (`graph.py`), atom features 
  (`atom_features.py`), masking transforms (`transforms.py`) and graph caching (`preprocess.py`)
- `model/`: the MGT model definitions
- `modules/`: building blocks used by the models
- `utils/`: positional encodings (`positional_encoding.py`) and `atom_init.json` generation 
  (`make_atom_init.py`)
- `arguments.py`: command line arguments shared by all scripts
- `training.py`, `pre-training.py`, `testing.py`, `run.py`: entry points
- [ANALYSIS.md](ANALYSIS.md): code analysis notes

<a name="fund"></a>
# Funding
-------------------------
This project is funded by Queen Mary University of London
