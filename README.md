# GraphMatch Bioactivity

GraphMatch scores pairs of molecules for shared target binding learned from bioactivity data. It compares the molecular graphs with bidirectional atom-level attention and can export the regions highlighted by attention or by graph-deletion occlusion. This repository provides training, inference, and fragment extraction. The model scores a pair of ligands using molecular input alone.

## Reproduce the paper

See the [paper reproduction guide](reproducibility/README.md) for frozen LOPO benchmarks, fragment analyses, and structural contact figures (Figure 4 and Figures S8–S9). These figures use archived contact annotations and can be reproduced offline after the initial download. The paper scripts use the same local artifact directory as prediction.

## Installation

### Conda installation on Linux x86-64

Install Conda (Miniconda or Miniforge) and run one of the following options
from the repository root.

**NVIDIA GPU** (driver compatible with CUDA 12.4)

```bash
bash install_cuda.sh
conda activate graphmatch_bioactivity_gpu
graphmatch-bioactivity --help
```

**CPU**

```bash
bash install_cpu.sh
conda activate graphmatch_bioactivity_cpu
graphmatch-bioactivity --help
```

To choose a different environment name, use `--name` or `-n`.

```bash
bash install_cuda.sh --name my_graphmatch
conda activate my_graphmatch
```

Each installer creates a Python 3.11 environment, installs PyTorch 2.6.0 and
GraphMatch, and tests the selected device. Rerun the same command to reuse
the environment. If the name belongs to another environment, choose a new name.

Additional options for either installer include the following.

- `--check-model` downloads or reuses the pretrained model bundle and scores
  all six pairs in `examples/compounds.smi` with the PF00069 ensemble.
  By default, the bundle is downloaded on first use.
- `--paper` installs the additional [reproduction dependencies](reproducibility/README.md).
  The system Cairo library must be available (e.g. `libcairo2` on Ubuntu).
  Paper data are downloaded separately when running the reproduction workflow.

For example, to set up the CPU environment for both workflows and test the
pretrained ensemble, run

```bash
bash install_cpu.sh --paper --check-model
conda activate graphmatch_bioactivity_cpu
```

### Alternative installation

To create the same named environments directly from YAML, run
`conda env create -f environment-cpu.yml` (CPU) or
`conda env create -f environment.yml` (GPU) and use the corresponding
activation command above. Choose either the script or the YAML file
for each environment. Both support strict channel priority.

For an existing Python 3.11 environment, install a compatible
[PyTorch 2.6.0 build](https://pytorch.org/get-started/previous-versions/)
for your platform, then run `python -m pip install -e '.[models,viz]'`.
To check an activated environment, run `python scripts/check_environment.py`
with optional `--device cuda` or `--check-model`. CLI commands default to
`--device auto`. Use `--device cuda` to require GPU execution or
`--device cpu` to force CPU execution.

## Score a SMILES list with pretrained models

```bash
graphmatch-bioactivity predict-smi \
  --input examples/compounds.smi \
  --model PF00069/ensemble/graphmatch-residual-rank \
  --max-tanimoto 0.40 --output outputs/scores.parquet
```

A `.smi` file contains one SMILES per line followed by an optional identifier. Blank lines and lines starting with `#` are ignored. Duplicate canonical structures use the first identifier. An input audit reports duplicates and invalid structures. Invalid SMILES stop prediction by default. Use `--skip-invalid` to score the valid entries.

The command scores each unordered pair once. Omit `--max-tanimoto` to score all pairs. A supplied cutoff is strict (`Tanimoto < cutoff`) and uses 1,024-bit radius-two Morgan fingerprints. Outputs include pair and molecule IDs, input identifiers, canonical SMILES, Tanimoto, model scores, and their standard deviation across ensemble members. Supported formats are Parquet, TSV, and CSV. Inference writes in batches, but the number of comparisons still grows quadratically with the number of distinct molecules.

A family ensemble averages the sigmoid scores of the eligible LOPO checkpoints with equal weight per fold. Collapsed models are omitted. The adjacent run manifest lists ensemble members and exclusions. Family ensembles provide ranking scores. Supply `--threshold` to obtain binary calls. Individual fold IDs such as `PF00069/P28482/graphmatch-residual-rank` use their stored validation threshold when available. The scope of an ensemble is prospective ranking within its training family. Use the matching individual checkpoint for each paper LOPO evaluation because other members of a family ensemble may have seen the held-out protein.

The first command that uses a registered model ID automatically downloads the pretrained bundle from [Hugging Face](https://huggingface.co/gschottlender/graphmatch-bioactivity-models). In a source checkout, it installs the files in [`models/`](models/README.md), which is shared by prediction, explanation, and scripts using the same resolver. Later calls reuse the local weights. Git excludes downloaded artifacts.

To download ahead of time, run `graphmatch-bioactivity models download`. Then `graphmatch-bioactivity models list` shows the available models. Use `--offline` to require the installed copy, install a local archive with `models install --archive FILE`, or pass a local checkpoint to `--model`. Set `--model-home` or the `GRAPHMATCH_BIOACTIVITY_HOME` environment variable to select a different registry. Outside a checkout, a regular installation defaults to the user cache. To score an existing table of pairs, use `predict` instead of `predict-smi`.

### Optional percentile scores

The default for both `predict-smi` and `predict` is `--scoring raw` (0–1).
For a score relative to putative negative pairs, add `--scoring percentile`.

```bash
graphmatch-bioactivity predict-smi \
  --model PF00001/ensemble/graphmatch-residual-rank \
  --input examples/compounds.smi --scoring percentile \
  --output outputs/percentiles.tsv
```

With `--scoring percentile`, `score` is the **fraction of negative reference
pairs with a strictly lower raw score**, on a scale of 0 to 1. For example,
a score of 0.99 means that 99% of controls scored lower and 1% scored at
least as high. The reference stays fixed when you change the input library.
This score does not estimate the probability of binding.

Example output for the command above (CPU, rounded), ordered by decreasing score:

| Pair | `raw_score` | `score` (0–1) | `reference_percentile` | `reference_top_pct` |
|---|---:|---:|---:|---:|
| Quinoline / indole | 0.777119 | 0.96584 | 96.584 | 3.416 |
| Acetanilide / indole | 0.688482 | 0.93319 | 93.319 | 6.681 |
| Acetanilide / quinoline | 0.675946 | 0.92777 | 92.777 | 7.223 |
| Phenol / quinoline | 0.521363 | 0.83844 | 83.844 | 16.156 |
| Phenol / indole | 0.512498 | 0.83219 | 83.219 | 16.781 |
| Phenol / acetanilide | 0.462274 | 0.79457 | 79.457 | 20.543 |

`reference_percentile` reports the same fraction as a percentage (100 × `score`).
`reference_n` counts the controls. `reference_top_pct` is the percentage of
controls scoring at least as high, including all ties. Zero means no observed
control matched or exceeded the score. For older percentile exports on the
0–100 scale, use `reference_percentile / 100` to obtain the current score.
The transformation preserves order but can introduce ties and cannot resolve
scores already rounded to 1. Sort by `raw_score` as a secondary key.
Member scores, `score_std`, stored thresholds, `--threshold`, and binary
predictions stay on the original scale. The `evaluate` command uses
`raw_score` for all metrics when given percentile output. Fragment analysis
continues to use the original model.

**Where the reference comes from**

- **Pretrained family ensembles** use 100,000 pairs per family with Morgan
  Tanimoto below 0.40. Each pair combines a binder with a putative negative
  for the same target. Ligands from the training and validation pools of all
  family folds were excluded. Each member scores the same controls. We average
  the raw scores for each pair before computing its rank.
- **Individual pretrained folds** use the negative pairs from that fold's 1:100
  LOPO test. Use these percentiles for descriptive comparisons only. Keep the
  raw scores for benchmarking and avoid tuning cutoffs on the held-out test.
- **New training runs** with validation automatically save `negative_reference.npz`
  beside the selected checkpoint using its negative validation predictions.
  Keep both files together. Older compatible runs can use their verified
  validation predictions. Local multi-seed ensembles average scores only for
  validation negatives shared across members by pair ID and both SMILES.
  Fewer than 1,000 controls triggers a warning about limited resolution.

For a registered ID, the first percentile prediction downloads the matching
[reference](https://huggingface.co/gschottlender/graphmatch-bioactivity-models/tree/main/percentiles/v1)
and checksum manifest into `models/percentiles/v1/`. Run that command once
online before using `--offline`. Raw scoring does not download references.
The adjacent `.run.json` records the reference source and checkpoint hashes.

**Custom controls.** For a checkpoint without validation or a different
screening population, provide an independent control table with `pair_id`,
`smiles_1` and `smiles_2`. If a binary `label` column is present, only rows
with `label=0` are used. Otherwise every row is treated as a negative.
Use controls representative of the intended application.

```bash
graphmatch-bioactivity build-reference --model runs/my_model \
  --input controls.tsv --output runs/controls.npz
graphmatch-bioactivity predict --model runs/my_model \
  --input pairs.tsv --scoring percentile --reference runs/controls.npz \
  --output outputs/ranked.tsv
```

The reference must match the exact checkpoint or ordered ensemble. If no
suitable reference is available, percentile prediction stops with an error.

In Python, resolve the reference once for a registered model and reuse it
for subsequent batches. Here `pairs` is a DataFrame with the input pair columns.

```python
from graphmatch_bioactivity import predict_pairs, resolve_reference
from graphmatch_bioactivity.models import load_model_reference

model_id = "PF00001/ensemble/graphmatch-residual-rank"
models, _ = load_model_reference(model_id)
reference = resolve_reference(models, identifier=model_id)
predictions, invalid, threshold = predict_pairs(
    pairs, models, scoring="percentile", reference=reference
)
```

## Extract fragments

```bash
graphmatch-bioactivity explain \
  --input outputs/scores.parquet \
  --model PF00069/ensemble/graphmatch-residual-rank \
  --rank-by combined --top-fragments 3 --fragment-radius 2 \
  --save-full-attention --draw --output outputs/fragments
```

- `--rank-by attention` returns the top nonoverlapping fragment correspondences between the two ligands. It ranks atom centers by mutual attention with priority for reciprocal matches. The exported tables include unilateral and joint logit changes.
- `--rank-by occlusion` evaluates every distinct radius-two neighborhood on each ligand. It ranks by the absolute logit change per removed graph node after deleting a neighborhood while leaving its partner intact.
- `--rank-by combined` uses the equal-weight average of within-ligand attention and occlusion percentile ranks. For each fragment, attention is the mean across its atoms of their maximum mutual attention to the partner. Both per-ligand modes exclude deletions that would empty the graph and return up to `K` neighborhoods per ligand.
- With no `--rank-by`, `explain` uses the existing stratified attention/occlusion workflow. It exports all four high/low combinations and separate high-attention/high-positive-occlusion and low-attention/low-occlusion tables.

Outputs include Parquet and TSV tables and recoverable SDF structures with parent atom indices. Use `--save-full-attention` for the directional and mutual attention matrices and `--draw` for SVGs. A positive signed logit change means that deleting the region lowered the shared-binding score. Attention and occlusion characterize model behavior. See [fragment interpretation and formats](docs/FRAGMENTS.md) for details.

## Train from your own ligands

```bash
graphmatch-bioactivity train-smi \
  --positives examples/actives.smi --negatives examples/controls.smi \
  --output outputs/custom --device cpu --epochs 1
```

The example uses synthetic labels to demonstrate the workflow. Supply two files for **one target** in real training. The command splits each class by canonical ligand identity before making pairs, reserving 20% for validation with seed 10. Positive pairs contain two actives. Control pairs contain one active and one control. Each split is balanced and uses strict Tanimoto `<0.40` by default. Supply `--max-tanimoto` to change the limit or `--no-tanimoto-filter` to disable it. The output includes the checkpoint, training and validation pair tables, input audit, metrics, and data provenance. For your own predefined splits, use `train --train TRAIN --validation VALIDATION`.

The default preset is `graphmatch-residual-rank` (BCE plus pairwise ranking) in FP32. Other presets are `graphmatch-bce`, `graphmatch-residual-bce`, and `graphmatch-robust`. Checkpoints are chosen by macro-averaged validation AP by default, and the classification threshold is chosen by validation MCC.

## Train a family model from LigQ2

```bash
graphmatch-bioactivity families list
graphmatch-bioactivity train-family --family PF00069 --device cuda --output outputs/PF00069
```

The family workflow uses LigQ2 records for the annotated binding domain. It retains structurally diverse actives and selects property-matched putative negatives with activity outside the focal domain. It uses 25–100 matched active/control molecules per protein before validation filtering and samples balanced pairs. Whole proteins are held out for validation, with exact validation ligand identities removed from training. Use `--prepare-only` to inspect the pair tables and coverage before training. Each run saves input file hashes. You can select a source with `--repo-id` and `--revision` or provide a local LigQ2 directory with `--data-dir PATH --offline`. A local directory must contain the following files.

- `results_databases/known_binding_data.parquet`
- `results_databases/protein_domains.parquet`
- `sequences/target_sequences.fasta`

### LigQ2 family coverage

The table shows all qualifying families in the source snapshot, ranked by the number of proteins with at least 25 distinct ligand SMILES. The coverage guideline requires at least ten such proteins. These are counts before diversity filtering and negative matching, which determine the final usable training pool. `families list --all` reports every family in the selected snapshot.

| Pfam | Proteins with ≥25 distinct ligand SMILES | Pretrained family ensemble |
| --- | ---: | --- |
| PF00001 | 392 | Yes |
| PF00069 | 254 | Yes |
| PF07714 | 110 | |
| PF00104 | 49 | Yes |
| PF00089 | 46 | Yes |
| PF00067 | 32 | Yes |
| PF00233 | 24 | |
| PF00439 | 23 | |
| PF00194 | 22 | |
| PF00186 | 21 | |
| PF00850 | 20 | |
| PF00026 | 19 | |
| PF00209 | 19 | |
| PF00454 | 19 | |
| PF00135 | 16 | |
| PF00520 | 14 | |
| PF00112 | 13 | |
| PF00413 | 13 | |
| PF07690 | 13 | |
| PF00106 | 12 | |
| PF00060 | 11 | |
| PF00077 | 11 | |
| PF00227 | 11 | |
| PF00433 | 11 | |
| PF01593 | 11 | |
| PF03062 | 11 | |
| PF10613 | 11 | |
| PF02373 | 10 | |

## Evaluate an existing fold

```bash
graphmatch-bioactivity datasets download --family PF00069 --protein P28482 \
  --variant both --destination models/evaluation/v2
graphmatch-bioactivity predict --model PF00069/P28482/graphmatch-residual-rank \
  --input models/evaluation/v2/PF00069/P28482/test_imbalanced_1to100.parquet \
  --output outputs/P28482.parquet
graphmatch-bioactivity evaluate --predictions outputs/P28482.parquet --output outputs/P28482
```

The 25 archived folds have 1:1 and 1:100 test variants. Ratios count positive and putative negative pairs. Artifact downloads are separate from the source repository. See the [model card](MODEL_CARD.md) and [citation file](CITATION.cff) for provenance and usage details.
