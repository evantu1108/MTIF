# Measuring Fine-Grained Relatedness in Multitask Learning via Data Attribution

Code for the TMLR paper "Measuring Fine-Grained Relatedness in Multitask Learning via Data Attribution".

This release focuses on reproducing the experiments in the main text:

- Section 4.1: synthetic and HAR retraining-approximation experiments.
- Section 4.2: MTIF-guided data selection on CelebA10, Office-Home, Office-31, and corrupted Office-31.

Appendix-only experiments and generated artifacts are intentionally excluded from the release surface.

## Environment

All experiments were run inside a conda environment named `dattri` (the same
name used by the `conda activate dattri` line in the commands below). The exact
package set we used is captured by a full `pip freeze` in
[`requirement.txt`](requirement.txt).

Recommended setup:

```bash
conda create -n mtif python=3.10 -y
conda activate mtif
pip install -r requirement.txt
```

Key pinned dependencies (see `requirement.txt` for the full list):

- `torch==2.1.1`, `torchvision==0.16.1`, `torchaudio==2.1.1`, `triton==2.1.0`
- `numpy==1.26.4`, `scipy==1.15.2`, `pandas==2.2.0`, `scikit-learn==1.4.0`,
  `matplotlib==3.8.2`, `seaborn==0.13.2`
- Data attribution / TRAK stack: `dattri==0.2.0`, `traker==0.3.2`,
  `fast_jl==0.1.3`, `torchmetrics==1.3.2`
- Convex / optimization helpers used by the ARMUL experiments: `cvxpy==1.4.1`,
  `clarabel==0.6.0`, `ecos==2.0.12`, `scs==3.2.3`, `osqp==0.6.3`
- HuggingFace stack: `transformers==4.20.0`, `datasets==3.5.0`,
  `tokenizers==0.12.1`, `huggingface-hub==0.29.3`
- Misc: `gdown==5.2.0`, `omnidata-tools==0.0.23`, `loguru==0.7.3`

Notes:

- The frozen file pins the NVIDIA CUDA 11.8 and CUDA 12 wheels that PyTorch 2.1.1
  ships with. If your machine uses a different CUDA toolkit, install a matching
  PyTorch build first (e.g. via the official PyTorch index URL) and then
  re-install the rest with `pip install -r requirement.txt`.
- The vendored `LibMTL/`, `torchinfluence/`, and `ARMUL/` directories are used
  in-tree (added to `sys.path` by the runners), so no separate installation is
  required for them.

## Data Layout

Datasets are not tracked in git. Place or symlink them under `data/`:

```text
data/
  celeba/
  office-31/
  OfficeHomeDataset_10072016/
```

For HAR, place the UCI HAR dataset under:

```text
ARMUL/UCI_HAR_Dataset/
```

The Office-31 and Office-Home split files are kept in `LibMTL/examples/office/data_txt/`.

### Download Data

The image experiments expect the datasets to already exist under `data/`.
The `dattri` environment includes `gdown`, which is useful because the upstream
datasets are hosted on Google Drive.

CelebA can be downloaded through torchvision into the expected `data/celeba/`
layout:

```bash
mkdir -p data

python - <<'PY'
from torchvision.datasets import CelebA

CelebA(root="data", split="all", download=True)
PY
```

If the automatic CelebA download hits a Google Drive quota or integrity error,
download the files from the official CelebA page and place them in
`data/celeba/`. The required files are `img_align_celeba.zip`,
`list_attr_celeba.txt`, `identity_CelebA.txt`, `list_bbox_celeba.txt`,
`list_landmarks_align_celeba.txt`, and `list_eval_partition.txt`; extract
`img_align_celeba.zip` so `data/celeba/img_align_celeba/` exists.

Office-31 images are available from the official Office/domain-adaptation
dataset page. Download the image archive and extract it so the domain folders
land directly under `data/office-31/`:

```bash
mkdir -p data/office-31

gdown --fuzzy "https://drive.google.com/open?id=0B4IapRTv9pJ1WGZVd1VDMmhwdlE" \
  -O data/domain_adaptation_images.tar.gz
tar -xzf data/domain_adaptation_images.tar.gz -C data/office-31
```

After extraction, check that these paths exist:

```text
data/office-31/amazon/images/
data/office-31/dslr/images/
data/office-31/webcam/images/
```

Office-Home images are available from the official Office-Home dataset page.
Download and unzip the archive under `data/`:

```bash
conda activate dattri
mkdir -p data

gdown --fuzzy "https://drive.google.com/file/d/0B81rNlvomiwed0V1YUxQdC1uOTg/view?usp=sharing&resourcekey=0-2SNWq0CDAuWOBRRBL7ZZsw" \
  -O data/OfficeHomeDataset_10072016.zip
unzip data/OfficeHomeDataset_10072016.zip -d data/
```

After extraction, check that `data/OfficeHomeDataset_10072016/` contains
`Art/`, `Clipart/`, `Product/`, and `Real_World/`.

## Main-Text Image Experiments

Run the Section 4.2 image experiments from the repository root. Examples:

```bash
conda activate dattri

python scripts/run_image_experiments.py \
  --config config_celeba.json \
  --stage all \
  --seeds 9 99 999 564 976 \
  --device 0

python scripts/run_image_experiments.py \
  --config config_office_home.json \
  --stage all \
  --seeds 9 99 999 564 976 \
  --device 0

python scripts/run_image_experiments.py \
  --config config_office_31.json \
  --stage all \
  --seeds 9 99 999 564 976 \
  --device 0
```

Corrupted Office-31 uses the same runner with training-label corruption:

```bash
python scripts/run_image_experiments.py \
  --config config_office_31.json \
  --stage all \
  --corrupt-ratio 0.1 \
  --seeds 9 99 999 564 976 \
  --device 0

python scripts/run_image_experiments.py \
  --config config_office_31.json \
  --stage all \
  --corrupt-ratio 0.2 \
  --seeds 9 99 999 564 976 \
  --device 0
```

Results are written to `results/main_text/`. TRAK attribution scores are written to `results/attrs/`, and checkpoints needed by TRAK are written to `checkpoints/`.

For large runs, it is often easier to split the pipeline:

```bash
python scripts/run_image_experiments.py --config config_office_31.json --stage baseline
python scripts/run_image_experiments.py --config config_office_31.json --stage attribution
python scripts/run_image_experiments.py --config config_office_31.json --stage mtif
```

## Synthetic and HAR Experiments

The Section 4.1 synthetic and HAR experiments use the ARMUL-style linear/logistic multitask models:

```bash
conda activate dattri

python ARMUL/exp/run_experiment.py --experiment synthetic --idx-model 1 --idx-seed 1
python ARMUL/exp/run_experiment.py --experiment har --idx-model 1 --idx-seed 1 --device cuda:0
```

The synthetic command runs the soft-sharing linear model used for the main-text retraining approximation. The HAR command runs the binary HAR task setup with participants as tasks.

## Repository Structure

```text
mtl_attrib/                 Core MTIF training and attribution utilities
scripts/run_image_experiments.py
                            Main-text image experiment runner
ARMUL/                      Synthetic and HAR linear/logistic MTL code
LibMTL/                     Vendored LibMTL components used for baselines
torchinfluence/             Vendored influence/TRAK utilities
config_celeba.json          CelebA10 configuration
config_office_31.json       Office-31 configuration
config_office_home.json     Office-Home configuration
```

Generated outputs, datasets, CUDA installers, slurm logs, caches, and checkpoints are ignored by `.gitignore`.
