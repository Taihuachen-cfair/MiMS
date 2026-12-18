# Copyright (c) 2026 MiMS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Forecast a synthetic daily series with a local MiMS checkpoint."""

import argparse
import os
from pathlib import Path

import numpy as np
import torch

from uni2ts.model.TSFM.encoder import TSFMForecast, TSFMModule


def main() -> None:
    checkpoint = Path("checkpoints/MiMS-Mix-128M")
    if not checkpoint.exists():
        checkpoint = Path("../MiMS-Mix-128M")

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path(os.getenv("MIMS_CHECKPOINT", str(checkpoint))),
        help="Directory containing config.json and model.safetensors",
    )
    parser.add_argument("--device", default="cpu", help="Torch device, e.g. cpu or cuda")
    args = parser.parse_args()
    for filename in ("config.json", "model.safetensors"):
        if not (args.checkpoint / filename).is_file():
            parser.error(f"Missing {args.checkpoint / filename}. Set --checkpoint.")

    module = TSFMModule.from_pretrained(str(args.checkpoint), strict=True)
    history = np.arange(512, dtype=np.float32)
    series = 10 + np.sin(2 * np.pi * history / 7) + 0.01 * history
    model = TSFMForecast(
        module=module,
        context_length=len(series),
        prediction_length=32,
        feat_dynamic_real_dim=0,
        past_feat_dynamic_real_dim=0,
    ).to(args.device).eval()

    # predict takes a list of series and returns [batch, quantile, time, variate].
    with torch.inference_mode():
        forecast = model.predict([series])
    median = list(module.quantile_levels).index(0.5)
    print("Forecast shape", forecast.shape)
    print("First seven median forecasts", forecast[0, median, :7, 0])


if __name__ == "__main__":
    main()
