[MiMS](../README.md) / [Pretraining](../README.md#pretraining)

# <img src="../assets/icons/sample.svg" width="36" height="36" align="absmiddle" alt=""> Pretraining sample

The [quick start](../README.md#quick-start) trains on **155 univariate segments**
from four datasets. The sample ships with the repository and needs no download.
Use it to compare masking strategies or check a training run before switching
to a larger corpus.

## <img src="../assets/icons/pretraining.svg" width="24" height="24" align="absmiddle" alt=""> Inside the sample

Each row in [`pretrain_sample/`](pretrain_sample/) holds one segment.
Lengths include missing values, so adjacent positions stay one time step apart.

| Frequency | Segments | Steps per segment | Total steps | Missing |
| :--- | ---: | ---: | ---: | ---: |
| Minute (`T`) | 62 | 1,248–8,064 | 260,448 | 5 |
| Hour (`H`) | 25 | 192 | 4,800 | 159 |
| Day (`D`) | 53 | 1,024–4,544 | 118,336 | 517 |
| Month start (`MS`) | 15 | 1,120–5,888 | 47,616 | 0 |
| **Total** | **155** | **192–8,064** | **431,200** | **681** |

The `item_id` identifies a segment within this sample. All segments use
`1970-01-01` as a placeholder for `start`. Use `freq` to interpret the spacing
between values in `target`, a sequence of 32-bit floats.

## <img src="../assets/icons/quick-start.svg" width="24" height="24" align="absmiddle" alt=""> Inspect a segment

Run this from the repository root in your [quick start environment](../README.md#quick-start).

```python
import numpy as np
from datasets import load_from_disk

sample = load_from_disk("data/pretrain_sample")
row = sample[0]
values = np.asarray(row["target"], dtype=np.float32)

print(row["item_id"], row["freq"])
print(f"{values.size:,} steps, {np.isnan(values).sum():,} missing")
```

The [training pipeline](../src/uni2ts/model/TSFM/encoder/pretrain.py) records
which values are observed before filling gaps and forming patches.

<details>
<summary><strong>How we selected the segments</strong></summary>

We compared baseline and MiMS masks on the same candidate segments using
Mix masking, 32 observations per patch, a mask ratio of 15–50% and a BulkCal
threshold multiplier of 4. We selected segments to illustrate how mask choice
affects normalization. For the full training setup, see [Pretraining](../README.md#pretraining).

</details>

## <img src="../assets/icons/license.svg" width="24" height="24" align="absmiddle" alt=""> Sources and attribution

The segments retain the original values. Each source dataset has its own
terms of use, separate from the [code license](../LICENSE.txt).

| Source dataset | Credit | Access |
| :--- | :--- | :--- |
| Rideshare with missing values | Godahewa et al. | [Zenodo · 5122114](https://doi.org/10.5281/zenodo.5122114) |
| Wind Farms with missing values | Godahewa et al. | [Zenodo · 4654909](https://doi.org/10.5281/zenodo.4654909) |
| Bitcoin with missing values | Godahewa et al. | [Zenodo · 5121965](https://doi.org/10.5281/zenodo.5121965) |
| BeijingPM25Quality | UTSD collection | [Hugging Face · thuml/UTSD](https://huggingface.co/datasets/thuml/UTSD) |

The three Zenodo datasets are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
The [UTSD dataset card](https://huggingface.co/datasets/thuml/UTSD) lists
[Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0).
For this sample, we extracted univariate segments, assigned local identifiers,
replaced start times with a common placeholder and stored the data in Arrow format.
