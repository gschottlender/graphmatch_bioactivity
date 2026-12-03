# Fragment interpretation and export

Give `explain` a Parquet, TSV, or CSV table with `pair_id`, `smiles_1`, and `smiles_2`. Predictions from either scoring command can be used directly. An optional `label` is retained by the correspondence workflow. Subset the table before explanation when working on a large screen.

Mutual attention is the geometric mean of the two directional atom-level attention weights. Occlusion removes graph nodes and all incident edges, retains the original features of the surviving graph, and evaluates the changed graph with the same weights. A signed delta is the intact logit minus the modified logit. For a family ensemble, attention is averaged after computing mutual attention for each member. Signed deltas are averaged across members as well.

## Ranked outputs

`--rank-by attention` writes the same paired fragment tables as `--selection-mode top`, along with the recovered structures. Atom-center ranking gives priority to reciprocal strongest matches. Fragments that overlap an already selected correspondence on either ligand are skipped.

`--rank-by occlusion` and `--rank-by combined` write `ranked_fragments.parquet`, `ranked_fragments.tsv`, and `ranked_fragments.sdf`. These tables contain the ligand side, rank, canonical parent SMILES, parent graph atom indices, the extracted fragment SMILES, attention, the signed logit change, and its signed per-node value. Both rankings keep at most the requested number of neighborhoods on each side. They may overlap. `explained_pairs.parquet` reports how many evaluable fragments were exported for each ligand.

## Stratified outputs

Without `--rank-by`, the standard workflow selects high- and low-attention candidates using the within-pair attention quartiles. It matches low-attention candidates by atom count and boundary size. Occlusion groups use quartiles of absolute joint logit change per removed atom across the explanation run. The positive relevance export also requires a decrease in logit on deletion. Each high/low group can be reused for downstream comparison.

SDF copies may contain dummy attachment atoms. The export normalizes broken aromatic systems for serialization and records that transformation in the SDF. Use the parent SMILES and the saved zero-based parent atom indices to recover the exact graph used for occlusion. Treat a fragment’s rank as conditional on its comparison partner and the selected model.
