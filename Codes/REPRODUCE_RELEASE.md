# Reproduce the released checkpoint MAEs

This supplement reproduces the checkpoint MAE table in the project README
(mean 0.854143 and population standard deviation 0.187200 across ten models).
It applies to the ten `checkpoint_*.pth` files in the repository's
`checkpoint/` directory. It describes the released inference run. The exact
normalization statistics used when the weights were originally trained have
not been verified.

## Normalize the 44 acoustic features

Use [normalization_44d.json](normalization_44d.json). Look up the checkpoint
filename under `checkpoints`, then use its `statistics` key to select the
corresponding vectors. Female and male checkpoints for the same descriptor
share one set in this evaluation.

Arrange one recording's features in `feature_columns` order and cast them to
float32. Apply `(x - mean) / scale` feature by feature. The file stores both
the population standard deviation (`std`, `ddof=0`) and the exact float32
denominator (`scale = std + 1e-8`). If you use `scale`, apply it directly.

```python
import json
from pathlib import Path

import numpy as np

config = json.loads(Path("Codes/normalization_44d.json").read_text())
checkpoint = config["checkpoints"]["checkpoint_brightF.pth"]
stats = config["statistics"][checkpoint["statistics"]]
# raw_features maps the extractor's feature names to numeric values.
x = np.asarray([raw_features[key] for key in config["feature_columns"]], dtype=np.float32)
normalized = (x - np.asarray(stats["mean"], dtype=np.float32)) / np.asarray(
    stats["scale"], dtype=np.float32
)
```

These statistics were reconstructed from the saved file-level 44-D input
tables for the reported inference run. For each descriptor, the reference
included all rows with a finite label and finite features before filtering
by gender or selecting the evaluation singers. The JSON records each
reference row count. The reference includes evaluation recordings, so this
table uses corpus-wide normalization. Reuse the supplied vectors for new
recordings. Fitting new statistics on the recordings you are scoring changes
the evaluation.

## Run the evaluation

Copy this supplement into the public repo's `Codes/` directory, alongside
`train_target.py` and `feature_schema.py`. Obtain the original SDVED WAV files
from the dataset provider. Keep the relative filenames in
[release_evaluation_44d.csv](release_evaluation_44d.csv), for example
`LYH/<original filename>.wav`. The CSV supplies the exact raw acoustic
features and reference labels for the 18 evaluated files.
You do not need to extract these features again to reproduce the table.

Install the dependencies described in `Codes/README.md`. Use matching
PyTorch and torchaudio 2.8.0 builds. The reference CPU run used Python 3.13.5,
NumPy 2.2.6, and Amphion commit `d3de90f02e7f1c7dbc24b04d52fe1b8ef438effe`.
From the repository root, run:

```bash
git clone https://github.com/open-mmlab/Amphion.git Codes/Amphion
git -C Codes/Amphion checkout d3de90f02e7f1c7dbc24b04d52fe1b8ef438effe
python Codes/evaluate_release.py --audio-root /path/to/SDVED/audio --checkpoint-dir checkpoint
```

On CPU the evaluation may take several minutes. `--gender F` or `--gender M`
restricts the command to one model group.

If you already have Amphion checked out elsewhere, set `AMPHION_ROOT` to its
path. FACodec weights are downloaded from the pinned Hugging Face revision
specified in the script. The evaluator checks each checkpoint's SHA-256 and
prints the new and reference MAE side by side.

The female evaluation uses `LYR` and `LZQ` (12 files, 510 segments per model).
The male evaluation uses `LYH` (6 files, 256 segments per model). Audio is
mixed to mono, peak-normalized to 0.95 and resampled to 16 kHz. The evaluation
uses non-overlapping two-second segments from the start of each recording,
drops the trailing partial segment for recordings at least two seconds
long, and pads shorter recordings. There is no edge VAD, dereverberation,
or output score mapping. MAE weights each segment equally within a model,
and the aggregate mean and standard deviation weight all ten models equally.
Keep the manifest row order, batch size of 32, and waveform embedding cache
when reproducing these results. In this FACodec revision, the timbre positional
encoding depends on a segment's position within the batch. The evaluator
reproduces the reference batching and reuses the first cached embedding for
waveforms that repeat across batches.
