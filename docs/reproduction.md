# Reproducing the map experiments

The synthetic example and unit tests need no external datasets. The full
experiment trains 448 predictors on four datasets and evaluates paired maps.
For each positive map, a corresponding control uses a different local supplier
on the same scene, with the same host, footprint and transformation.

## Inputs

Create `assets/` at the repository root. Use authorized copies of the following
archives. The left column gives the expected local names. Preserve member paths
and encoded image bytes.

| Input below `assets/` | Source |
| --- | --- |
| `LandCover.zip` | [LandCover.ai](https://landcover.ai.linuxpolska.com/download/landcover.ai.v1.zip) |
| `Mass.zip` | [Massachusetts Buildings, PNG layout](https://www.kaggle.com/datasets/balraj98/massachusetts-buildings-dataset) and [original data](https://www.cs.toronto.edu/~vmnih/data/) |
| `DeepEarthMY.zip` | [DeepEarthMY v2](https://zenodo.org/records/14242124) |
| `LoveDA_Train.zip` and `LoveDA_Val.zip` | [LoveDA](https://zenodo.org/records/5706578) |
| `imagenetv2-matched-frequency.tar.gz` | [ImageNetV2](https://github.com/modestyachts/ImageNetV2) |
| `weights/resnet50-11ad3fa6.pth` | [ResNet-50](https://download.pytorch.org/models/resnet50-11ad3fa6.pth) |
| `weights/convnext_tiny-983f1562.pth` | [ConvNeXt-Tiny](https://download.pytorch.org/models/convnext_tiny-983f1562.pth) |

Create `assets/checksums.json` as a JSON object mapping the five ZIP basenames
to their independently verified lowercase SHA-256 digests. The loader checks
the exact key set, archive digests, decoded shapes, class counts, duplicate
RGB data and split sizes. The digest for ImageNetV2 is in `src/panel_fit.py`.
Both weight digests are in `src/segmodels.py`.

The launcher uses the upstream ZIP layouts. The study accessed
[LandCover.ai revision 2](https://www.kaggle.com/datasets/adrianboguszewski/landcoverai/versions/2)
and mirrors of [LoveDA](https://www.kaggle.com/datasets/hinlphmhng/loveda-zenodo-mirror/versions/2)
and [DeepEarthMY](https://www.kaggle.com/datasets/alienxc137/deepearthmy-satellite-segmentaion-dataset/versions/1).
Mirror members were matched to upstream names, uncompressed sizes and CRC32
values. Use the upstream archives for the commands below. Compare decoded
image and label digests and sample order when evaluating alternative sources.

## Training environment

Use Linux with Python 3.10.20, a C++17 compiler, Bash, and one CUDA device
with more than 60 GiB free. Keep substantially more than 45 GB of free
storage in addition to the inputs. The loader and training code use assertions.
Run every command from the repository root with assertions enabled.

~~~sh
python -m pip install numpy==2.2.6 scipy==1.15.1 Pillow==12.2.0
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
sh build.sh
python -B scripts/check.py
python -B replay.py inputs
python -B replay.py train
python -B replay.py hagen
sh reports.sh
~~~

Use a fresh `out/` directory for each run. The training command requires
PyTorch 2.5.1+cu121 and torchvision 0.20.1+cu121. It reads all map archives
again, then uses the two pretrained encoders and the auxiliary natural images.

| Dataset | Classes | Training inputs | Evaluation chips |
| --- | ---: | ---: | ---: |
| LandCover.ai | 5 | 800 | 120 |
| Massachusetts Buildings | 2 | 1,233 | 90 |
| DeepEarthMY | 7 | 2,344 | 112 |
| LoveDA | 7 | 2,522 | 120 |

LoveDA uses its released validation split for evaluation. The primary bank
and its independent repeat use a frozen ResNet-50. A third bank uses a frozen
ConvNeXt-Tiny. Each has a learned decoder. The fourth trains a small U-Net
from scratch. Every bank has 20 registered and eight outside models. Within
the primary bank each evaluation chip supplies two distinct nominees. Each
main condition therefore has 884 paired products. The auxiliary check reuses
100 ImageNetV2 photographs across the four primary banks.

The dataset codes are 0, 1, 2 and 3 in the table order. Model seeds start at
130001 + 1000 times the dataset code. `src/panel_fit.py` applies bank and
model offsets. Route seeds start at 150000 + 1000 times the code and add the
chip index. The serial launcher retains six scoring workers. Preserve the
training and inference batch sizes because GPU arithmetic can change the
winning class for close logits.

## Analysis

Read `out/report/methods.csv` for dataset and equal-weight summaries. The
primary group uses `R50`. Use `mode3` for 3 × 3 mode filtering and `noise64`
for the same filter followed by independent random edits with probability
1/64 per cell. Method `F` denotes GeoTrace and `D` the strict scan. Gated
IoU assigns zero overlap to missed detections. The statistical summaries
use 10,000 cluster resamples.

The grid comparison uses fixed windows. The shared comparison adds proposals
from every registered model. Both compare raw and standardized responses.
AKH, FBI, SAC and ModelDiff are adaptations to fixed categorical predictions.
AKH, FBI, the source-error form of SAC and error consistency use reference
labels. The exploratory Hagen comparison checks spatial similarity.
`out/align/summary.csv` reports the separate translation experiment.

For optional plots install Matplotlib, SciencePlots, PyMuPDF and XeLaTeX
with PGF, fontspec and a licensed Times New Roman font. Run `sh plots.sh`
after the numerical reports. Retain the original data terms when using
plots that contain map imagery.

The launcher reconstructs the training and scoring sequence. It has been
tested on synthetic inputs. A full cross-machine rerun remains unverified.
The separate timing experiments, earlier pilot and conceptual artwork are
outside these commands.
