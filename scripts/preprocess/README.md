# Data Preprocessing

This directory provides the offline preprocessing pipeline for SSMT:
Tooth Segmentation → Rigid Registration → Point Cloud Sampling → Mesh Remeshing
→ Clinical Text Encoding → Dataset Validation.

Install the dependencies and native tools described in the
[main README](../../README.md#installation), then run all commands from the
repository root:

```bash
export DATA_ROOT="$PWD/data/teeth"
export TEXT_ROOT="$PWD/data/text_embeddings"
export ENGLISH_JSON="$PWD/data/clinical_text/english_text_features.json"
```

## 1. Tooth Segmentation

**Function:** Extract individual tooth meshes from full-mouth STL files and map
them to 32 predefined tooth slots.

- **Input:** Full-mouth pre/post-treatment STL files and tooth-presence CSV.
- **Output:** `$DATA_ROOT/single_before/`, `$DATA_ROOT/single_after/`, with
  filenames `<PID>_<slot>.obj` for slots 0–31, and a segmentation manifest.

**Execution command:**

```bash
bash scripts/preprocess/get_mesh.sh \
  --raw-root /path/to/raw_cases \
  --tooth-table /path/to/tooth_presence.csv \
  --output-root "$DATA_ROOT" \
  --manifest "$DATA_ROOT/segmentation_manifest.json" \
  --filename-identifier slot --workers 16
```

**Key parameters:** `--filename-identifier slot` matches the dataset loader.
If upper min-z is below lower min-z, both arches rotate 180° about x.
Each stage's upper/lower meshes are jointly centered by their vertex mean and
coordinates are divided by 40 (`--scale`). Connected components are ordered
by descending bounding-box centroid x after removing the largest absolute-volume
component as gingiva.

Scans are organized as `<raw-root>/<PID>/<stage>/*.stl`. By default, pre/post
stage folders contain `初始`/`终末`, and upper/lower filenames contain `上颌`/`下颌`.
The tooth-presence CSV contains the following columns, with FDI tooth lists in
`[upper][lower]` form:

```text
PID,OCR_Pre,OCR_Post,Seg_Pre,Seg_Post
```

## 2. Rigid Registration

**Function:** Estimate tooth-level rigid transformations between pretreatment
and post-treatment meshes using ICP on independently surface-centered meshes.

- **Input:** `$DATA_ROOT/single_before/`, `$DATA_ROOT/single_after/`.
- **Output:** `$DATA_ROOT/aligned_before/`, `$DATA_ROOT/rotation_matrix/`, and
  `$DATA_ROOT/registration_manifest.json`.

**Execution command:**

```bash
bash scripts/preprocess/register.sh --root "$DATA_ROOT" --workers 16
```

**Key parameters:**

| Parameter | Value |
|---|---|
| Scaling | False |
| Reflection | False |
| Threshold | 1e-5 |
| Maximum iterations | 20 |
| Rotation matrix shape | [32, 3, 3] per case |

Aligned meshes retain the full rigid transform, including ICP translation.
Each `<PID>.npy` stores `R.T` for row-vector multiplication, with identity
matrices for unpaired tooth slots.

## 3. Point Cloud Sampling

**Function:** Generate paired point clouds using shared-index farthest point
sampling (FPS).

- **Input:** `$DATA_ROOT/single_before/`, `$DATA_ROOT/aligned_before/`.
- **Output:** `$DATA_ROOT/pcd_before/`, `$DATA_ROOT/pcd_after/`, with filenames
  `<PID>_<slot>.ply`, and a point-cloud manifest.

**Execution command:**

```bash
bash scripts/preprocess/get_pointcloud.sh \
  --mesh-before "$DATA_ROOT/single_before" \
  --mesh-aligned "$DATA_ROOT/aligned_before" \
  --pcd-before "$DATA_ROOT/pcd_before" \
  --pcd-aligned "$DATA_ROOT/pcd_after" \
  --manifest "$DATA_ROOT/pointcloud_manifest.json" \
  --num-points 512 --seed 42 --workers 16
```

**Key parameters:** `--num-points 512` and `--seed 42`. The same FPS indices
select vertices from the pretreatment mesh and its aligned copy. Each PLY
contains 512 sampled points followed by one mesh surface centroid (row 513).
`pcd_after` contains rigidly transformed pretreatment points, rather than
independently sampled post-treatment points; its final row is the aligned-target
centroid used by the dataset loader.

## 4. Mesh Remeshing

**Function:** Generate uniformly structured pretreatment tooth meshes using
Manifold, pyfqmr, and MAPS.

- **Input:** `$DATA_ROOT/single_before/`.
- **Output:** `$DATA_ROOT/remesh_before/`; intermediate meshes are stored under
  `$DATA_ROOT/my_process/`.

**Execution command:**

```bash
bash scripts/preprocess/remesh.sh \
  --root "$DATA_ROOT" \
  --manifold-bin "$PWD/Manifold/build/manifold"
```

**Key parameters:**

| Stage | Parameters |
|---|---|
| Manifold | Octree resolution: int(1.2 × original face count) |
| pyfqmr | Target faces: 256, aggressiveness: 7, preserve border |
| MAPS | Base size: 256, subdivision depth: 3, seed: 42 |
| Output | 16,384 faces per mesh |

## 5. Clinical Text Encoding

**Function:** Normalize structured clinical annotations into predefined English
phrases and extract item-level text embeddings using PubMedBERT.

- **Input:** Supplied `step1.json` files and a `pid,step1_json` CSV mapping each
  case to its source annotation. Reuse across treatment stages must be explicit.
- **Output:** Structured items under `data/clinical_text/structured_items/`,
  `$ENGLISH_JSON`, and one `$TEXT_ROOT/<PID>.pt` tensor per case.

**Execution commands:**

### 5.1 Text Normalization

```bash
python -m data_preprocess.text_pipeline prepare \
  --case-manifest /path/to/pid_to_step1.csv \
  --structured-dir "$PWD/data/clinical_text/structured_items" \
  --english-json "$ENGLISH_JSON" \
  --manifest "$PWD/data/clinical_text/text_prepare_manifest.json"
```

### 5.2 Text Embedding

```bash
python -m data_preprocess.text_pipeline embed \
  --english-json "$ENGLISH_JSON" \
  --output-dir "$TEXT_ROOT" \
  --manifest "$PWD/data/clinical_text/text_embedding_manifest.json" \
  --checkpoint microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract-fulltext \
  --revision '<immutable-commit-hash>' --device cuda:0
```

**Key parameters:** Replace `<immutable-commit-hash>` with a verified checkpoint
commit before encoding; the revision used for the frozen experimental embeddings
is unconfirmed. Tensor rows follow `FIELD_ORDER` in
[text_pipeline.py](../../data_preprocess/text_pipeline.py).

| Parameter | Value |
|---|---|
| Clinical items | 10 |
| Candidate phrases | 31 |
| Feature extraction | Last-layer [CLS] token |
| Embedding shape | [10, 768] per case |

## 6. Dataset Validation

**Function:** Validate generated artifacts, dataset splits, and patient-level
group separation.

- **Input:** Geometry and text artifacts, the fixed SSMT split lists, and a
  de-identified patient-group CSV.
- **Output:** `$DATA_ROOT/artifact_audit.json`.

**Execution command:**

```bash
python -m data_preprocess.validate_artifacts \
  --single-before "$DATA_ROOT/single_before" \
  --single-after "$DATA_ROOT/single_after" \
  --remesh-before "$DATA_ROOT/remesh_before" \
  --point-before "$DATA_ROOT/pcd_before" \
  --point-after "$DATA_ROOT/pcd_after" \
  --rotation-dir "$DATA_ROOT/rotation_matrix" \
  --text-dir "$TEXT_ROOT" \
  --split train=data/ssmt/train.txt \
  --split val=data/ssmt/val.txt \
  --split test=data/ssmt/test.txt \
  --group-map /path/to/deidentified_pid_groups.csv \
  --group-pid-column pid \
  --group-id-column group_id \
  --check-content \
  --report "$DATA_ROOT/artifact_audit.json"
```

**Key parameters:**

- `--group-map` supplies `pid,group_id` for every split case. All stages from
  one patient must share one de-identified group ID and remain in one split.
  Without this mapping, only case-ID separation is checked.
- `--check-content` checks finite values, rotations, 513-point PLYs,
  16,384-face meshes, and `[10, 768]` text tensors.
- `--require-all-paired-teeth` additionally rejects a case when any paired
  tooth lacks a remesh or point-cloud pair.

Invalid artifacts, overlapping case IDs, or missing/cross-split patient groups
in a supplied mapping return a non-zero exit status by default.

## Output Structure

```text
data/
├── ssmt/                    # Included case-ID lists
├── pretrain/                # Included remeshed-tooth path lists
├── teeth/                   # DATA_ROOT
│   ├── single_before/
│   ├── single_after/
│   ├── aligned_before/
│   ├── remesh_before/
│   ├── rotation_matrix/
│   ├── pcd_before/
│   └── pcd_after/
├── clinical_text/
│   └── english_text_features.json  # ENGLISH_JSON
└── text_embeddings/         # TEXT_ROOT: one [10, 768] tensor per case
```

## Notes

- The pipeline starts from a supplied, verified tooth-presence CSV and supplied
  `step1.json` annotations. Extracting these annotations from images or
  prescription PDFs and their clinical review are outside this pipeline.
- Reproducing frozen experimental artifacts bit-for-bit requires the original
  input snapshots and hashes, software/build versions, model/tokenizer revision,
  and random states. Current fixed seeds do not recover unrecorded historical
  settings, and strict validation or normalization can change accepted cases
  or labels.
