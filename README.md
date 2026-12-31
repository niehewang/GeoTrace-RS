# GeoTrace-RS

**Local provenance of segmentation outputs in composite remote sensing maps**

Which model supplied a district in a completed land-cover map? GeoTrace tests a
model specified in advance against a bank of registered predictions on the same
scene. It searches for a coherent patch where the product agrees with that
model and few competitors. A label that nobody predicts can lie inside the
patch. A label supported exclusively by competing models blocks the patch.

GeoTrace combines a weighted rectangle scan, several mode-filter sizes, a rank
test and an integer localization step. Its inputs are co-registered categorical
maps with a common class dictionary. The estimated rectangle describes spatial
evidence for output reuse. Registration error and indistinguishable model
predictions can obscure that evidence.

## Run the synthetic example

Use Python 3.11 in a fresh virtual environment. The example runs on a CPU.

~~~sh
python -m pip install -r requirements.txt
python -B demo.py
~~~

The example inserts a 16 × 16 patch into a 32 × 32 map and changes one cell to
a class absent from the predictions. The prespecified model ranks first out
of 20. The recovered half-open box is `[8, 6, 24, 22]` in row and column
coordinates. The second check gives all models identical predictions and
verifies that the rank fraction equals one.

For your own arrays, import `locate` from `demo.py`. Pass a stack of predictions
with shape `(M, H, W)`, a product of shape `(H, W)`, a zero-based model index
and the number of classes. Use consecutive integer labels starting at zero.
The function returns the conservative rank fraction, selected mode-filter
size and estimated box. The rank fraction counts scores at least as large
as the nominee's within tolerance 1e-8, including ties.

## Check the implementation

~~~sh
python -B scripts/check.py
~~~

This command checks source files and exercises the synthetic example,
rectangle search, map comparisons, sampling, aggregation and translation.
On Linux, run `sh build.sh` first with a C++17 compiler to include the native
kernel tests. PyTorch enables the additional U-Net checks. The core example
and reference calculations run without the compiled kernels.

## Reproduce the experiments

The [reproduction guide](docs/reproduction.md) lists the four remote sensing
datasets, encoder weights, auxiliary natural images, GPU requirements, seeds
and commands for training, evaluation and analysis.

| Entry | Role |
| --- | --- |
| [src/trace.py](src/trace.py) | GeoTrace scores and strict matching |
| [src/boxmax.cpp](src/boxmax.cpp) | Weighted rectangle scan |
| [src/exact_integer.py](src/exact_integer.py) | Integer box estimation |
| [src/holdout_data.py](src/holdout_data.py) | Geographic splits and sampling |
| [src/routes.py](src/routes.py) | Source substitutions and label edits |
| [src/panel_score.py](src/panel_score.py) | Comparisons on fixed outputs |
| [replay.py](replay.py) | Model training and evaluation |
| [tools](tools) | Statistical summaries, diagnostics and plots |
| [tests](tests) | Synthetic examples and independent checks |

## Citation

Hewang Nie and Xuemei Yuan. *GeoTrace-RS. Tracing Local Reuse of Segmentation
Model Outputs in Composite Remote Sensing Maps.* Software. Cite the commit
used in your experiment. Machine-readable metadata are in [CITATION.cff](CITATION.cff).

## License and third-party material

No software license has been granted for this repository. Contact the authors
for permission to reuse the code. Obtain images and pretrained weights from
their providers under the respective terms. The repository contains source
code and synthetic tests. It distributes no imagery, model weights or fonts.
See [SECURITY.md](SECURITY.md) for safe use and reporting.
