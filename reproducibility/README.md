# Reproduce the GraphMatch-CA paper

This directory reproduces the numerical analyses from the manuscript and
supplement. The repository root README describes the prediction, fragment
extraction, and new-model development workflows. This workflow uses frozen
artifacts and performs no fitting.

## Installation and quick start

On Linux x86-64 with Conda and the Cairo system library, run these commands
from the repository root for CPU reproduction.

```bash
bash install_cpu.sh --paper
conda activate graphmatch_bioactivity_cpu
python reproducibility/run_all.py
```

For CUDA 12.4, use `bash install_cuda.sh --paper` and
`conda activate graphmatch_bioactivity_gpu`. Both installers accept
`--name NAME` to select a custom environment.

Alternatively, in a Python 3.11 environment with PyTorch 2.6 (CPU
or a compatible CUDA build) and the Cairo system library, run

```bash
python -m pip install -e . -r reproducibility/requirements.txt
python reproducibility/run_all.py
```

The script downloads and checks the frozen inputs, runs all eight stages
without fitting, and compares the resulting statistics to the paper references.
It returns a non-zero exit status if a stage, numerical check or expected
deliverable fails. It writes a timestamped folder under `paper_results/`
with the figures, TSV tables, `run.log`, `run.json` and `verification.tsv`.
The log includes progress, timings and the main numerical results.
Use `--output DIRECTORY` to choose the destination or `--offline` to use
an existing cache.

Use `run.py download`, `run.py run` and `run.py verify` to execute
individual stages. Supply one or more stage names after the action.
The `run` action also accepts `--no-figures` for tables only.

The [Hugging Face repository](https://huggingface.co/gschottlender/graphmatch-bioactivity-models)
provides the evaluation sets and the versioned paper inputs. The cache is
`models/` in a source checkout and the user cache in an installed environment.
Use `GRAPHMATCH_BIOACTIVITY_HOME` to set a common cache for prediction and
reproduction. A downloaded paper artifact is checked against its manifest
checksum. The loader checks the pinned evaluation manifest and each test file.

## Frozen 1:100 benchmark

The v2 evaluation bundle contains the original 1:1 tests and the expanded
1:100 tests. Training, validation, the held-out proteins, checkpoints and
all positive pairs are unchanged. Each 1:100 test retains every pair from
the earlier 1:10 test and adds 90 distinct active–putative-negative pairs
per positive pair. The ratio counts **pairs**. For example, HTR2A and
OPRM1 reached the pair quota with 9,767 and 8,284 distinct putative
negatives, respectively.

For each active, the selector searched its 4,096 nearest neighbours in
the original scaled nine-property space. It retained the strict Morgan
Tanimoto cutoff of 0.40 (radius 2, 1,024 bits) against the target's
actives and previously selected negatives and enforced negative uniqueness
within each family. The original preference for a new scaffold and limits
on source proteins and families were relaxed in the same order as before
(source family, source protein, then scaffold). When an active exhausted
its candidates, selection continued with the remaining actives. Additional
pairs were sampled without replacement in 0.05-wide Tanimoto bins with
seed 10, filling deficits from the nearest available bins. The archived
pairs and scores fix this sampling for all comparisons.

The performance stage reports AP and EF₂% for each test. On the 1:100
test the positive fraction is 1/101. Since the top 2% contains more
pairs than the total number of positives, the maximum EF₂% is
N / ceil(0.02 N), approximately 50. A random ranking has expected EF₂%
of 1. Target means are averaged within each family before averaging the
five families equally.

The paper manifest in `paper/v2` pins the checksum of `evaluation/v2/manifest.json`.
Entries marked `from_v1` reuse unchanged files under `paper/v1` at the
same Hub revision. Earlier releases remain available in their original
directories. The attention, recurrence, descriptor and contact analyses
retain their original input sets. Only the case-study **ranking libraries**
change with the enlarged test. Each excludes the query and adds the
illustrated partner if absent, subject to the similarity and ChemBERTa
length filters. All methods use the same candidates. The exported ranks
span ties from first to last position. The two GNN-MA columns distinguish
query-first and reversed input order.

## What each stage reproduces

| Stage | Source inputs | Outputs |
|---|---|---|
| `panel` | Archived target roster and the frozen architecture example | Table S1 and Figure S2 |
| `performance` | Test pair parquet files and archived per-pair scores | Figure 1, the companion full 25-target analysis, Table S3 and Figure S4. Includes target-level AP and EF₂%, family-weighted differences and confidence intervals, and the study's family-block permutation and Holm adjustment. |
| `attention` | Per-correspondence attention and logit changes, plus logit changes from each matched deletion | Figure 2, Figure S5, within-target Spearman intervals, family-balanced correlation and the rank-one contrasts. |
| `anchors` | Original selected anchor–partner correspondence IDs, atom memberships and molecules | Figure S6, cross-scaffold and all-partner overlap, connected-subgraph nulls, BH-adjusted values, and consensus summaries. |
| `truncation` | Original pair scores for the intact and reduced ligands, including the three random controls per method | AP, ROC-AUC and EF₂% by test and target and the equally family-weighted results reported in the main text. |
| `shap` | Frozen held-out AUROC and feature-level SHAP attributions | Family AUROC, grouped SHAP effects, the revised Figure 3 and Table S7. See the artifact requirements below. |
| `contacts` | Per-ligand fragment rank summaries, frozen Arpeggio annotations and atom mappings | Figure 4 and Figures S8–S9. Recreates quartile labels, matched fragments, contact counts, HRF/LRF ratios and scaffold-block statistics for the three rankings. |
| `cases` | Fixed candidate scores, 1:100 test scores, selected fragment atoms and verified crystallographic contacts | Numerical inputs to Figure 5 and Figures S10–S11. Reconstructs Top %, rank intervals and common substructures and exports the shared contacts and original fragment occlusion values. |

Figure 1 follows the four-panel caption in the final manuscript and displays
24 noncollapsed runs. `Figure_1_all_25` and the global summary report the full
panel, preserving the observed failure for CYP19A1. Figure S4 compares GNN-MA
and GraphMatch-CA on the imbalanced test for the 24 noncollapsed targets across
five families.

Main figures are saved in `figures/` and supplementary figures and tables
in `figures/supplement/`. Additional plots are grouped by analysis in
`figures/additional/`. The `performance/` subfolder contains the 25-target
comparison and global summary. The `attention/` subfolder contains the
additional forest plot, percentile scatter plot and within-pair rank contrast.
Use a fresh output directory to keep earlier runs separate.

### Reproduce the structural contact figures

Run the download once with internet access. The remaining steps work offline.

```bash
python reproducibility/run.py download contacts
python reproducibility/run.py run contacts --offline
python reproducibility/run.py verify contacts --offline
```

The [pinned contact archive](https://huggingface.co/gschottlender/graphmatch-bioactivity-models/tree/85536114bee94944e521378e9ffe3b6520c9bda8/paper/v1/contacts)
contains Arpeggio contact records, ligand atom mappings and fragment ranks for
ten targets. Reproduction starts from these annotations and requires neither
Arpeggio nor access to the PDB. The script reconstructs the ligand-level counts
and checks them against the archived counts before calculating statistics.
Verification compares all 120 target-by-contact results across the three rankings
with the archived references, including ratios, intervals and Holm-adjusted P values.

| Fragment ranking | Recomputed statistics | Figure (PDF, SVG and PNG) |
|---|---|---|
| Mean attention and occlusion rank | `contacts/mean_rank/statistics.tsv` | `figures/Figure_4` |
| Attention alone | `contacts/attention/statistics.tsv` | `figures/supplement/Figure_S8` |
| Occlusion alone | `contacts/occlusion/statistics.tsv` | `figures/supplement/Figure_S9` |

Each cell shows the ratio of mean contacts per high-relevance fragment (HRF)
to mean contacts per low-relevance fragment (LRF), with equal weight per ligand.
`LRF = 0` indicates contacts only in HRFs. A dash means neither group had contacts.
The original contact figures used Matplotlib 3.9.4 with DejaVu Sans. To match
their typography, include `matplotlib==3.9.4` in the installation command.
Other supported versions can render text slightly differently.

### Reproduce the double-crystal case studies

```bash
python reproducibility/run.py run cases
python reproducibility/run.py verify cases
```

The `cases` stage exports the numerical results for Figure 5 and Figures
S10–S11 without rendering the three-dimensional structures. Panel B uses
`cases/case_top_percent.tsv` for Morgan Tanimoto, ChemBERTa cosine and
GraphMatch-CA. For each query, **Top %** is 100 times the fraction of
candidates scoring at least as high as the illustrated ligand. Lower values
indicate earlier retrieval. This includes the ligand itself and uses the
last position of a tie. For example, a tie at ranks 32–35 among 4,243
candidates gives 100 × 35 / 4,243 = 0.82% after rounding. The tables
preserve full precision. The figures display Top % to two decimal places.

The GraphMatch-CA **pair score** in panel B uses a different reference.
`graphmatch_pair_score` in both tables is the fraction of putative negative
pairs in the target's entire 1:100 test with a strictly lower raw score.
This matches `--scoring percentile` for the corresponding individual fold.
The figures show 0.9928 for ESR1, 0.9999 for thrombin and 0.9594 for RORγ.
`cases/case_metrics.tsv` retains the original `graphmatch` score and the
absolute rank intervals for all methods.

For the crystallographic case studies, RDKit computes the maximum common
substructure of the two highlighted fragments by matching element,
aromaticity and exact bond order, with formal charge ignored. In thrombin
(Figure S10A), the shared amidine motif covers three of five atoms in ligand
157 and three of six atoms in ligand 120.

### Reproduce the GNN-MA comparison

```bash
python reproducibility/run.py run performance
python reproducibility/run.py verify performance
```

The performance stage downloads the archived per-pair GNN-MA scores for both
test conditions from the [pinned Hugging Face release](https://huggingface.co/gschottlender/graphmatch-bioactivity-models/tree/0f428dd92b8807916843e395ce2c5f271bde16a4/paper/v2)
as needed. It verifies pair IDs and labels against the frozen tests, recomputes
AP and EF₂%, and exports `performance/gnn_ma_comparison.tsv` and
`figures/supplement/Figure_S4` in PDF, PNG and SVG. The shaded bottom row of
Figure S4 gives equal weight to the five Pfam families. The workflow uses
scores alone for GNN-MA and runs on CPU.

### Replay the model forward passes

The default metric replay uses the archived score vectors in their original
order, preserving the original ties at EF₂% cutoffs. These scores are
validated against the test IDs and labels. For performance and truncation,
`--source infer --device cuda` also reruns inference for GraphMatch-CA and
historical BSI where applicable, using the original single-fold checkpoints.
It writes the fresh results separately.
GPU inference can move nearly tied scores around the enrichment cutoff.
The `inference_audit.tsv` file records the fresh metrics and maximum score
difference against the archived vectors. The full truncation pass is
substantially slower than metric replay because it scores all deletion probes.

The 1:100 truncation archive preserves all original reduced scores and
adds both selection methods and three size-matched random controls per
method for the new pairs. These scores were computed with the original
validation thresholds and frozen GraphMatch-CA checkpoints. Small numerical
differences between devices or batch sizes can change which atoms survive
a near tie. A different mask can produce a much larger change in a single
truncated prediction or its random controls. For exact table reproduction,
use the default score replay. The optional inference path writes a separate
sensitivity analysis and leaves the reference scores intact.

### Frozen physicochemical and SHAP inputs

The default SHAP stage downloads the frozen replay from
[`shap_analysis/v1` on Hugging Face](https://huggingface.co/gschottlender/graphmatch-bioactivity-models/tree/184ea6afe0c2ffa8cadf226ff25e7a02183734c4/shap_analysis/v1)
into the shared model cache. To run this stage on its own:

```bash
python reproducibility/run.py download shap
python reproducibility/run.py run shap --offline
python reproducibility/run.py verify shap --offline
```

The release contains AUROC for each of the 348 held-out evaluations,
mean absolute SHAP by feature and evaluation, the descriptor grouping,
and the original replay settings and input checksums. The scripts use those
inputs to reproduce the values in both panels of Figure 3, the family AUROC
summaries and the Holm-adjusted contrasts. This workflow requires neither
XGBoost nor SHAP at runtime.

The [original descriptor workflows](https://github.com/elfacu0/Fragment-Physicochemical-Properties/tree/cb1fdb35b2e45b2e1dd42803e1bdd067e00f157e)
define the 217 RDKit descriptors, pairwise transformations and group assignments.
Use `--shap-inputs DIRECTORY` to supply a local frozen copy or alternate inputs.

| File | Required columns |
|---|---|
| `auroc.parquet` | `family, representation, trained_protein, test_protein, n_pairs, auroc` |
| `importance.parquet` | `family, representation, trained_protein, test_protein, feature, mean_abs_shap` |
| `descriptor_map.tsv` | `feature, group, super_category` |

Use the original held-out SHAP feature samples and the complete feature
list for each run. The feature groups assign the mean and absolute
difference of a descriptor to the same group. The archived Figure 3 reference tables correspond to the December 2026
replay with XGBoost CPU 3.2.0 and SHAP 0.51.0. They are used to verify the
recalculated values.

Alternatively, point `--shap-inputs` to the original descriptor project's
directory containing `outputs/family/`, or to that folder directly. The
adapter reads each `metrics.json` and its complete `shap_importance.csv` and
uses the original feature-grouping rules. In this mode, AUROC aggregation
starts with the saved per-evaluation AUROC. To compute those AUROCs directly
from individual scores instead, supply `predictions.parquet` in place of
`auroc.parquet` with columns `family, representation, trained_protein,
test_protein, pair_id, label, score`.

To regenerate the layout of Figure 3 and Table S7 from the archived figure
values without the held-out outputs, run
`python reproducibility/run.py run shap --shap-figure-from-report`. This
records `rendered_from_report` and does not verify the underlying SHAP analysis.
