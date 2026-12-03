# Local pretrained models

GraphMatch downloads pretrained weights from Hugging Face the first time you
use a registered model ID. In a source checkout, it installs the bundle here
and reuses it for subsequent commands. The same location is available to scripts
through the model resolver.

Use `graphmatch-bioactivity models download` to install the bundle ahead of
time, or use `--offline` to require the local copy. Git tracks this README
and the ignore rules. Downloaded artifacts stay on your machine.
