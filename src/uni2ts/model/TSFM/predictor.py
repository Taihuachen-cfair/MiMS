# Copyright (c) 2026 MiMS Contributors
# SPDX-License-Identifier: Apache-2.0

from typing import List, Optional

import numpy as np
import torch
from gluonts.itertools import batcher
from gluonts.model import QuantileForecast


class TSFMQuantilePredictor:
    """
    Quantile predictor for TSFM models.

    Generates quantile-based forecasts for time series data using a TSFM model.
    """

    DEFAULT_QUANTILE_LEVELS: tuple[float, ...] = (
        0.1,
        0.2,
        0.3,
        0.4,
        0.5,
        0.6,
        0.7,
        0.8,
        0.9,
    )

    def __init__(
        self,
        model,  # TSFMForecastBase
        batch_size: int = 2048,
        quantile_levels: Optional[tuple[float, ...]] = None,
        device: str = "auto",
    ):
        self.batch_size = batch_size
        self.quantile_levels = quantile_levels or self.DEFAULT_QUANTILE_LEVELS
        self.device = self._get_device(device)
        self.model = model.to(self.device)

    def predict(self, test_data_input) -> List[QuantileForecast]:
        """
        Generate forecasts for test data.

        Args:
            test_data_input: List of dictionaries containing time series data.
                Each dict should have 'target' and 'start' fields.

        Returns:
            List of QuantileForecast objects.
        """
        forecast_quantiles = []

        for batch in batcher(test_data_input, batch_size=self.batch_size):
            past_target = [entry["target"] for entry in batch]
            forecasts = self.model.predict(past_target)
            forecast_quantiles.append(forecasts)

        forecast_quantiles = np.concatenate(forecast_quantiles)

        quantile_forecasts = []
        for item, ts in zip(forecast_quantiles, test_data_input):
            forecast_start_date = ts["start"] + len(ts["target"])
            # For multivariate data, item shape is (num_quantiles, future_time, tgt).
            # For univariate (tgt=1), squeeze the last dimension for backward compatibility.
            if item.shape[-1] == 1:
                item = item.squeeze(-1)  # (num_quantiles, future_time)
            quantile_forecasts.append(
                QuantileForecast(
                    item_id=ts.get("item_id", None),
                    forecast_arrays=item,
                    start_date=forecast_start_date,
                    forecast_keys=list(map(str, self.quantile_levels)),
                )
            )
        return quantile_forecasts

    @staticmethod
    def _get_device(device: str) -> torch.device:
        """Determine the device to use for computation."""
        if device == "auto":
            if torch.cuda.is_available():
                return torch.device("cuda")
            return torch.device("cpu")
        return torch.device(device)
