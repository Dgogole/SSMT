# SSMT

SSMT predicts tooth motion from dental meshes, point clouds, and clinical text.
This repository contains data preprocessing, MeshMAE pretraining, SSMT training,
and evaluation code.

## Dataset split

The release uses **1,831 cases** with the following fixed split:

| Split | Case-ID list | Cases |
| --- | --- | ---: |
| Training | [train.txt](data/ssmt/train.txt) | 1,464 |
| Validation | [val.txt](data/ssmt/val.txt) | 183 |
| Test | [test.txt](data/ssmt/test.txt) | 184 |

The SSMT case-ID lists and MeshMAE pretraining lists are included; prepare the
geometry, clinical records, embeddings, and model checkpoints separately.

## Installation

The code has been tested with Python 3.10, PyTorch 2.3.1, and CUDA 11.8.
A C++ compiler, CMake, and a CUDA 11.8 toolkit are required for the native builds.

```bash
conda create -n ssmt python=3.10
conda activate ssmt

python -m pip install torch==2.3.1 torchvision==0.18.1 \
  --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements.txt

# Set this to the location of your CUDA 11.8 toolkit.
export CUDA_HOME=/usr/local/cuda-11.8
export PATH="$CUDA_HOME/bin:$PATH"
python -m pip install --no-build-isolation ./chamfer_dist

cmake -S Manifold -B Manifold/build -DCMAKE_BUILD_TYPE=Release
cmake --build Manifold/build --target manifold -j 2
```

Run the remaining commands from the repository root.

## Data preparation

The default paths in [config/SSMT.yaml](config/SSMT.yaml) use this layout:

```text
data/
  ssmt/                    # Included case-ID lists
  pretrain/                # Included remeshed-tooth path lists
  teeth/
    single_before/
    single_after/
    aligned_before/
    remesh_before/
    rotation_matrix/
    pcd_before/
    pcd_after/
  clinical_text/
    english_text_features.json
  text_embeddings/         # One [10, 768] tensor per case
```

Set the dataset paths in the configuration if your data is stored elsewhere.
The examples below use:

```bash
export DATA_ROOT="$PWD/data/teeth"
export TEXT_ROOT="$PWD/data/text_embeddings"
export ENGLISH_JSON="$PWD/data/clinical_text/english_text_features.json"
```

### Geometry

Start from paired full-mouth STL files and a tooth-presence CSV. Extract
slot-indexed tooth meshes, register them, sample paired point clouds, and
remesh the pretreatment teeth:

```bash
bash scripts/preprocess/get_mesh.sh \
  --raw-root /path/to/raw_cases \
  --tooth-table /path/to/tooth_presence.csv \
  --output-root "$DATA_ROOT" \
  --manifest "$DATA_ROOT/segmentation_manifest.json" \
  --filename-identifier slot --workers 16

bash scripts/preprocess/register.sh --root "$DATA_ROOT" --workers 16

bash scripts/preprocess/get_pointcloud.sh \
  --mesh-before "$DATA_ROOT/single_before" \
  --mesh-aligned "$DATA_ROOT/aligned_before" \
  --pcd-before "$DATA_ROOT/pcd_before" \
  --pcd-aligned "$DATA_ROOT/pcd_after" \
  --manifest "$DATA_ROOT/pointcloud_manifest.json" \
  --num-points 512 --seed 42 --workers 16

bash scripts/preprocess/remesh.sh \
  --root "$DATA_ROOT" \
  --manifold-bin "$PWD/Manifold/build/manifold"
```

Point-cloud generation depends on the registered `aligned_before` meshes.
Each PLY contains 512 corresponding vertices followed by the surface centroid.
`pcd_after` holds the aligned target. MAPS produces 16,384-face meshes.
See [the data preprocessing guide](scripts/preprocess/README.md) for input
formats and additional options.

### Clinical text

Prepare the ten clinical fields from supplied `step1.json` files and encode
each field independently with PubMedBERT:

```bash
python -m data_preprocess.text_pipeline prepare \
  --case-manifest /path/to/pid_to_step1.csv \
  --structured-dir "$PWD/data/clinical_text/structured_items" \
  --english-json "$ENGLISH_JSON" \
  --manifest "$PWD/data/clinical_text/text_prepare_manifest.json"

python -m data_preprocess.text_pipeline embed \
  --english-json "$ENGLISH_JSON" \
  --output-dir "$TEXT_ROOT" \
  --manifest "$PWD/data/clinical_text/text_embedding_manifest.json" \
  --checkpoint microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract-fulltext \
  --revision '<immutable-commit-hash>' --device cuda:0
```

The model consumes one `[10, 768]` tensor per case. The fixed field order is
defined by `FIELD_ORDER` in
[text_pipeline.py](data_preprocess/text_pipeline.py). Run
`python -m data_preprocess.text_pipeline prepare --help` for input options.
Replace `<immutable-commit-hash>` with a verified checkpoint commit before
encoding; the revision used for the frozen experimental embeddings is unconfirmed.

### Artifact validation

Before training, follow [Dataset Validation](scripts/preprocess/README.md#6-dataset-validation)
to check artifact contents, split integrity, and patient-level group separation.

## MeshMAE pretraining

The included `data/pretrain/train.txt`, `val.txt`, and `test.txt` contain one
remeshed-tooth OBJ path per line, relative to the repository root under
`data/teeth/remesh_before/`. Place the corresponding meshes there, or update
the paths in these lists to match your data location.

Pretraining follows the same case-level split as SSMT: **39,526** training,
**4,970** validation, and **4,944** test meshes. All teeth from one case remain
in its assigned split; only the training list is used for optimization.
Pretrain the encoder with these lists for experiments under this protocol.
Configure [config/pretrain.yaml](config/pretrain.yaml), then run:

```bash
GPU_IDS=0,1 bash scripts/main/pretrain.sh
```

Checkpoints are saved to
`experiments/ssmt_pretrain/<timestamp>/checkpoints/`.

## Train SSMT

```bash
GPU_IDS=0,1 \
ENCODER_CKPTS=/path/to/pretrained_meshmae/ckpt-best.pth \
  bash scripts/main/train.sh
```

Multi-GPU training is supported via Accelerate.

## Evaluate

```bash
GPU_IDS=0 CKPTS=/path/to/trained_ssmt/ckpt-best.pth \
  bash scripts/main/test.sh
```

Evaluation uses the 184-case test list. The SSMT checkpoint contains the mesh
encoder weights. Summary, per-case, and per-tooth metrics are written to
`experiments/ssmt_test/<run_id>/eval/`.

## Acknowledgments

The mesh encoder builds on [MeshMAE](https://github.com/liang3588/MeshMAE).
The bundled [Manifold](Manifold/README.md) sources and Chamfer CUDA extension
retain their original attribution.
