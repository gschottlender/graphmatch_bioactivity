# Local pretrained models

GraphMatch downloads pretrained weights from Hugging Face the first time you
use a registered model ID. In a source checkout, it installs the bundle here
and reuses it for subsequent commands. The same location is available to scripts
through the model resolver.

Use `graphmatch-bioactivity models download` to install the bundle ahead of
time, or use `--offline` to require the local copy. Git tracks this README
and the ignore rules. Downloaded artifacts stay on your machine.

The dataset commands and paper workflow share `evaluation/v2/` for the
1:1 and 1:100 tests. The paper workflow also uses `paper/v2/`, unchanged
inputs in `paper/v1/` and the separate `shap_analysis/v1/` archive.

Optional percentile scoring caches a checksum manifest and the selected
negative score distribution under `percentiles/v1/`. Run a prediction with
`--scoring percentile` once online for each model or ensemble you plan to
use offline. The standard weight download does not fetch those files.
