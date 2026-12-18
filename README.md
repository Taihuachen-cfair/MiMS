<p align="center">
  <img src="assets/mims-logo.svg" width="156" alt="MiMS — Mismatch-Guided Mask Sampling">
</p>

<p align="center">
  <strong>Before the Target Is Made: Reducing Mask-Induced Target-Coordinate Mismatch in Time-Series Pretraining</strong>
</p>

<p align="center">
  Taihua&nbsp;Chen · Tailin&nbsp;Zhan · Wenhao&nbsp;Li · Yixin&nbsp;Zhang · Xuanbing&nbsp;Zhu · Xiang&nbsp;Ma
</p>

<p align="center">
  <a href="#citation"><img src="assets/aaai.svg" alt="AAAI 2027" height="24"></a>
</p>

<p align="center">
  <a href="#quick-start"><img src="assets/quick-start.svg" alt="Quick start" height="42"></a>
  <a href="#reference-checkpoints"><img src="assets/reference-checkpoints.svg" alt="Checkpoints" height="42"></a>
  <a href="#pretraining"><img src="assets/pretraining.svg" alt="Pretraining" height="42"></a>
  <a href="#evaluation"><img src="assets/evaluation.svg" alt="Evaluation" height="42"></a>
  <a href="#citation"><img src="assets/citation.svg" alt="Citation" height="42"></a>
</p>

**What happens when a mask hides a spike?** The visible series may look almost flat. Using its mean and scale to normalize the hidden spike can make the target appear far more extreme. Mismatch-Guided Mask Sampling (MiMS) accounts for this effect when choosing what to mask.

![Figure 2 from the paper. MiMS scores candidate masks before target construction. BulkCal transforms the normalized targets afterward.](assets/mims-framework.png)

*Figure 2 from the paper · How MiMS and BulkCal work together during pretraining.*

- **Before target construction**, MiMS favors masks that keep the visible mean and scale close to those of the full series.
- **After target construction**, BulkCal keeps the central range linear and compresses values beyond a threshold that adapts to the number of hidden observations.

<details>
<summary><strong>How the sampler chooses a mask</strong></summary>

The reference model assigns 60% of the risk score to scale mismatch and 40% to mean shift. The sampling weight is proportional to $\exp(-\lambda\,\mathrm{risk})$ with λ = 4. Mix chooses between masking random patches and masking a contiguous window.

[Mask scoring and sampling](src/uni2ts/transform/task.py) · [Encoder training](src/uni2ts/model/TSFM/encoder/pretrain_mims.py) · [MiMS settings](cli/conf/pretrain/model/mims.yaml)

</details>

## <a name="quick-start"></a><img src="assets/icons/quick-start.svg" width="27" height="27" align="absmiddle" alt=""> Quick start

Run from the repository root with Bash and Python 3.10. Choose one environment below. Both examples train for two steps on the [included sample](data/README.md) and export the weights locally.

### <a name="train-with-cuda"></a><img src="assets/icons/gpu.svg" width="22" height="22" align="absmiddle" alt=""> Train with CUDA

Use an NVIDIA GPU with a driver compatible with [CUDA 12.1](https://pytorch.org/get-started/previous-versions/#v241).

```bash
python3.10 -m venv .venv-cuda
source .venv-cuda/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.4.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -e .

python -m cli.train trainer.accelerator=gpu run_name=demo
```

### <a name="try-it-on-cpu"></a><img src="assets/icons/cpu.svg" width="22" height="22" align="absmiddle" alt=""> Try it on CPU

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.4.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e .

python -m cli.train trainer.accelerator=cpu run_name=demo
```

### <a name="optional-forecast"></a><img src="assets/icons/forecast.svg" width="22" height="22" align="absmiddle" alt=""> Optional forecast

After either run, use the exported weights in the same environment.

```bash
python examples/inference.py --checkpoint outputs/pretrain/mims/mix/demo/HF_checkpoints/last
```

The [inference example](examples/inference.py) prints the forecast shape and the first seven median predictions. The four axes are **batch size × number of quantiles × forecast horizon × number of target variables**. The horizon counts future time steps.

## <a name="reference-checkpoints"></a><img src="assets/icons/reference-checkpoints.svg" width="27" height="27" align="absmiddle" alt=""> Reference checkpoints

Download the [**MiMS-Mix-128M reference checkpoints**](https://huggingface.co/EINK/MiMS-Mix-128M) from Hugging Face. All five checkpoints come from the same training run used for the MiMS + Mix results in the paper.

| Encoder | Hidden size | Patch size | Token limit | BulkCal |
| :--- | ---: | ---: | ---: | :--- |
| 128M · 10 layers | 1,024 | 32 | 512 | k = 4, α = 0.5 |

Each directory contains `config.json` and `model.safetensors`. The paths below are relative to the [model repository root](https://huggingface.co/EINK/MiMS-Mix-128M/tree/main).

| Training step | Checkpoint directory |
| ---: | :--- |
| **100,000 · final** | `.` |
| 80,000 | `checkpoints/step-80000` |
| 60,000 | `checkpoints/step-60000` |
| 40,000 | `checkpoints/step-40000` |
| 20,000 | `checkpoints/step-20000` |

### <a name="forecast-with-the-paper-model"></a><img src="assets/icons/forecast.svg" width="22" height="22" align="absmiddle" alt=""> Forecast with the paper model

From the MiMS repository root, use your [Quick start](#quick-start) environment to download only the final checkpoint and run inference.

```bash
hf download EINK/MiMS-Mix-128M config.json model.safetensors --local-dir checkpoints/MiMS-Mix-128M
python examples/inference.py --checkpoint checkpoints/MiMS-Mix-128M
```

The [inference example](examples/inference.py) uses 512 daily observations to forecast the next 32 days. Here are the first seven median predictions from the final checkpoint on CPU.

```text
Forecast shape (1, 9, 32, 1)
First seven median forecasts [15.8357525 16.05969   15.419209  14.654789  14.146256  14.409505
 15.1932535]
```

For GPU inference, activate the [CUDA environment](#train-with-cuda) and pass `--device cuda`.

## <a name="pretraining"></a><img src="assets/icons/pretraining.svg" width="27" height="27" align="absmiddle" alt=""> Pretraining

### Datasets

The training scripts use [155 sample segments](data/README.md) by default. To train on your own Hugging Face Dataset, match the [sample schema](data/pretrain_sample/dataset_info.json), save it with `Dataset.save_to_disk()` and pass `data.storage_path=/path/to/dataset` to a training script.

Our pretraining corpus draws on these public datasets.

- **Main sources** — [LOTSA](https://huggingface.co/datasets/Salesforce/lotsa_data) and [UTSD](https://huggingface.co/datasets/thuml/UTSD).
- **For GIFT-Eval** — Use [GIFT-Eval Pretrain](https://huggingface.co/datasets/Salesforce/GiftEvalPretrain) in place of the full LOTSA archive. This subset excludes datasets reserved for GIFT-Eval.

**MiMS trains on univariate time series.** For multivariate data, split each channel into its own series. We recommend following the preprocessing algorithm in **Appendix B** of our paper to remove duplicates and exclude sources shared with evaluation benchmarks such as GIFT-Eval and TIME.

### Training scripts

Choose a sampler and masking pattern. Each script defaults to `size=small` and accepts Hydra overrides.

| Sampler | Mix | Block |
| :--- | :--- | :--- |
| **MiMS** | [mims_mix.sh](cli/script/pretrain/mims_mix.sh) | [mims_block.sh](cli/script/pretrain/mims_block.sh) |
| Baseline | [baseline_mix.sh](cli/script/pretrain/baseline_mix.sh) | [baseline_block.sh](cli/script/pretrain/baseline_block.sh) |

```bash
# Run MiMS with Mix masking
./cli/script/pretrain/mims_mix.sh

# Adjust the sampling strength
./cli/script/pretrain/mims_mix.sh model.mims_lambda=2
```

Each run saves CSV logs, a Lightning checkpoint and an exported encoder under `outputs/pretrain/<model>/<mask_mode>/<run_name>/`.

### Training presets

Use `size=small` for a quick test or pass `size=large` to any script for the 128M model and training schedule used in the paper. Both presets use the same dataset by default.

| Preset | Layers | Hidden size | Batch size | Optimizer steps |
| :--- | ---: | ---: | ---: | ---: |
| [size=small](cli/conf/pretrain/size/small.yaml) | 2 | 64 | 2 | 2 |
| [size=large](cli/conf/pretrain/size/large.yaml) | 10 | 1,024 | 128 | 100,000 |

## <a name="evaluation"></a><img src="assets/icons/evaluation.svg" width="27" height="27" align="absmiddle" alt=""> Evaluation

Both benchmarks use a context of **8,192 observations**, patch size
32 and nine quantiles from 0.1 to 0.9 in steps of 0.1. The median is the point
forecast. For aggregate MASE and CRPS, divide each task score by its seasonal
naive score and take the geometric mean over tasks.

| Benchmark | Short / medium / long | Input handling |
| --- | --- | --- |
| [GIFT-Eval](https://github.com/SalesforceAIResearch/gift-eval) | 55 / 21 / 21 | Keep the dataset layout with `to_univariate=False`. The encoder processes each variable independently. |
| [TIME](https://github.com/zqiao11/TIME) | 50 / 24 / 24 | Use univariate mode. |

## <a name="citation"></a><img src="assets/icons/citation.svg" width="27" height="27" align="absmiddle" alt=""> Citation

If you use MiMS in your research, please cite our paper.

```bibtex
@inproceedings{chen2027mims,
  title     = {Before the Target Is Made: Reducing Mask-Induced Target-Coordinate Mismatch in Time-Series Pretraining},
  author    = {Chen, Taihua and Zhan, Tailin and Li, Wenhao and Zhang, Yixin and Zhu, Xuanbing and Ma, Xiang},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## <a name="acknowledgements-and-license"></a><img src="assets/icons/license.svg" width="27" height="27" align="absmiddle" alt=""> Acknowledgements and license

We thank Salesforce AI Research and the contributors to
[Uni2TS](https://github.com/SalesforceAIResearch/uni2ts) for making their code
available. MiMS builds on Uni2TS data transformations, model components, and
training utilities.

Our contributions include [MiMS mask scoring and sampling](src/uni2ts/transform/task.py),
[BulkCal](src/uni2ts/model/TSFM/compact.py) for adaptive tail compression of
normalized targets, the TSFM pretraining pipeline, and sliding-window quantile
forecasting.

Copyright © 2026 MiMS Contributors for original code and modifications.
The code is distributed under the [Apache License 2.0](LICENSE.txt).
Upstream copyright notices apply to the corresponding portions of the code.
See [data credits](data/README.md) for the source datasets.
