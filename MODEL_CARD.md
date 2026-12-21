# Model card: GraphMatch Bioactivity

## Intended use

Ranking or classifying molecular pairs by predicted shared bioactivity within
a protein-family context, with post-hoc atom/fragment explanations.

## Model

Each molecule is encoded by a shared directed message-passing network.
Bidirectional atom-level cross-attention constructs local comparison features.
The pair representation is symmetric under molecule exchange. The recommended
model uses a residual attention projection and BCE plus pairwise ranking loss.

## Pretrained bundle

The v1 bundle contains LOPO BCE and residual-ranking checkpoints for PF00001,
PF00067, PF00069, PF00089 and PF00104. For new data, a family ensemble averages
the sigmoid outputs of eligible checkpoints with equal weight per fold. The
ensemble excludes collapsed models using the archived training and validation
diagnostics. Its outputs are ranking scores, with a binary threshold available
by explicit user input.

Use a single named fold checkpoint for benchmarking its test protein. Other
members of the family ensemble may have trained on that protein.

The same Hub repository contains checksum-verified balanced and 1:100 test
sets for each of the 25 frozen LOPO folds. These files are evaluation-only and
must not be merged into training data when reporting LOPO performance.

## Limitations

- Labels and pseudo-negatives inherit assay noise and database bias.
- Generalization is family dependent.
- A high score is not structural similarity.
- Attention and occlusion are explanations, not experimental pharmacophores or
  physical binding modes.
- The default explanation mode contrasts size-matched high- and low-attention
  fragments and normalizes occlusion magnitude by removed atoms. This reduces,
  but does not eliminate, deletion artifacts or out-of-distribution graphs.
- `positive_relevant` and `negative_relevant` describe evidence used by the
  classifier; they are not experimental activity labels.
- Model weights and source bioactivity data may have terms distinct from the
  MIT license covering this code.
