# Copyright (c) 2026 MiMS Contributors
# SPDX-License-Identifier: Apache-2.0

from abc import abstractmethod
from types import SimpleNamespace
import warnings
from typing import Any, Optional

import numpy as np
import torch
import torch.nn as nn
from jaxtyping import Bool, Float

from uni2ts.common.torch_util import configure_tf32
from uni2ts.transform import CausalMeanImputation

from .._base import BaseForecast
from .predictor import TSFMQuantilePredictor


class TSFMForecastBase(BaseForecast):
    """
    Base class for TSFM forecast models.

    Provides shared input preprocessing, predictor creation, and hyperparameter
    management used by the TSFM forecast variants.

    Note:
        TSFM currently does not consume dynamic real-valued features. The
        ``feat_dynamic_real_dim`` and ``past_feat_dynamic_real_dim`` arguments
        are kept only to satisfy the ``BaseForecast`` / gluonts interface and
        default to 0.
    """

    # Type annotation for Lightning's hyperparameter namespace.
    # ``hparams`` is set by ``save_hyperparameters()`` at runtime.
    hparams: SimpleNamespace

    def __init__(
        self,
        prediction_length: int,
        context_length: int,
        target_dim: int = 1,
        feat_dynamic_real_dim: int = 0,  # Kept for BaseForecast compatibility.
        past_feat_dynamic_real_dim: int = 0,  # Kept for BaseForecast compatibility.
        module_kwargs: Optional[dict[str, Any]] = None,
        module: Optional[nn.Module] = None,
        max_mask_ratio: float = 0.5,
    ):
        assert (module is not None) or (
            module_kwargs is not None
        ), "if module is not provided, module_kwargs is required"
        if not 0 < max_mask_ratio <= 1:
            raise ValueError("max_mask_ratio must be in the interval (0, 1].")

        super().__init__(
            prediction_length=prediction_length,
            target_dim=target_dim,
            feat_dynamic_real_dim=feat_dynamic_real_dim,
            past_feat_dynamic_real_dim=past_feat_dynamic_real_dim,
            context_length=context_length,
        )

        self.save_hyperparameters(ignore=["module"])

        # Create or use provided module.
        if module is None:
            if module_kwargs is None:
                raise ValueError("module_kwargs is required to create TSFMModule")
            kwargs = dict(module_kwargs)
            kwargs.setdefault("attn_dropout_p", 0)
            kwargs.setdefault("dropout_p", 0)
            self.module = self._create_module(kwargs)
        else:
            self.module = module

        # Cache quantile count from the module.
        self._num_quantiles = self.module.num_quantiles

        # Reusable imputation transform matching the TSFM pretraining pipeline.
        self._impute = CausalMeanImputation(value=0.0)

    def create_predictor(self, batch_size: int, device: str = "auto"):
        """Create a quantile predictor for inference."""
        configure_tf32(True)
        return TSFMQuantilePredictor(
            model=self,
            batch_size=batch_size,
            device=device,
        )

    def predict(
        self,
        past_target: list[Float[np.ndarray, "past_time tgt"]],
    ) -> Float[np.ndarray, "batch num_quantiles future_time tgt"]:
        """
        Generate predictions for input time series.

        Args:
            past_target: List of historical target values.

        Returns:
            Predictions with shape [batch, num_quantiles, future_time, tgt].
        """
        configure_tf32(True)
        data_entry = self._build_data_entry(past_target)
        data_entry = self._process_data_entry(data_entry)

        with torch.no_grad():
            predictions = self(**data_entry).detach().cpu().numpy()

        return predictions

    def _build_data_entry(self, past_target: list) -> dict:
        """Build the initial data entry dictionary."""
        return {
            "past_target": past_target,
            "past_observed_target": [~np.isnan(x) for x in past_target],
        }

    def _process_data_entry(self, data_entry: dict) -> dict:
        """Process data entry: impute missing values and convert to tensors."""
        # Process all list-valued entries.
        for key, value in data_entry.items():
            if value is not None:
                data_entry[key] = [self._process_sample(sample) for sample in value]

        # Add padding mask for the context window.
        data_entry["past_is_pad"] = np.zeros(
            (len(data_entry["past_target"]), self.hparams.context_length),
            dtype=bool,
        )

        # Pad or slice context data to match context_length.
        data_entry = self._normalize_context_length(data_entry)

        # Convert to tensors.
        return self._convert_to_tensors(data_entry)

    def _process_sample(self, sample: Any) -> np.ndarray:
        """Normalize an external target sample to internal (time, dim)."""
        arr = np.asarray(sample)
        expected_dim = self.hparams.target_dim

        if arr.ndim == 1:
            arr = arr[:, np.newaxis]
        elif arr.ndim == 2:
            # GluonTS-style evaluation entries use (dim, time) for
            # multivariate targets, while TSFM forward expects (time, dim).
            # Use the configured target_dim instead of shape-size heuristics so
            # short or high-dimensional series are not silently transposed wrong.
            if arr.shape[0] == expected_dim:
                arr = arr.T
            elif arr.shape[-1] == expected_dim:
                pass
            else:
                raise ValueError(
                    "Unable to infer target layout for sample with shape "
                    f"{arr.shape}; expected one axis to match target_dim="
                    f"{expected_dim}. External multivariate targets should use "
                    "(dim, time), and internal TSFM tensors use (time, dim)."
                )
        else:
            raise ValueError(
                f"Expected target sample to be 1D or 2D, got shape {arr.shape}."
            )

        if np.issubdtype(arr.dtype, np.number) and np.isnan(arr).any():
            arr = self._impute_time_major(arr)
        return arr

    def _impute_time_major(self, arr: np.ndarray) -> np.ndarray:
        """Apply causal-mean imputation to internal (time, dim) arrays."""
        return self._impute(arr.T.copy()).T

    def _normalize_context_length(self, data_entry: dict) -> dict:
        """Normalize all context data to match context_length."""
        for key in data_entry:
            if data_entry[key] is not None and isinstance(data_entry[key], list):
                for idx in range(len(data_entry[key])):
                    arr = data_entry[key][idx]
                    if arr.shape[0] > self.hparams.context_length:
                        if key == "past_target":
                            warnings.warn(
                                "TSFMForecast received a past_target longer than "
                                f"context_length ({arr.shape[0]} > "
                                f"{self.hparams.context_length}); keeping the most "
                                "recent context_length values.",
                                stacklevel=2,
                            )
                        data_entry[key][idx] = arr[-self.hparams.context_length :, :]
                    else:
                        pad_length = self.hparams.context_length - arr.shape[0]
                        fill_value = arr.flat[0] if arr.size > 0 else 0
                        pad_block = np.full(
                            (pad_length, arr.shape[1]),
                            fill_value,
                            dtype=arr.dtype,
                        )
                        data_entry[key][idx] = np.concatenate(
                            [pad_block, arr], axis=0
                        )
                        if key == "past_target":
                            data_entry["past_is_pad"][idx, :pad_length] = True
        return data_entry

    def _convert_to_tensors(self, data_entry: dict) -> dict:
        """Convert numpy arrays to PyTorch tensors."""
        for k in ["past_target"]:
            if data_entry[k] is not None:
                data_entry[k] = torch.tensor(
                    np.array(data_entry[k]),
                    device=self.device,
                    dtype=torch.float32,
                )

        for k in [
            "past_observed_target",
            "past_is_pad",
        ]:
            if data_entry[k] is not None:
                data_entry[k] = torch.tensor(
                    np.array(data_entry[k]),
                    device=self.device,
                    dtype=torch.bool,
                )
        return data_entry

    @abstractmethod
    def _create_module(self, module_kwargs: dict[str, Any]) -> nn.Module:
        """Create the TSFM module from kwargs. Implemented by subclasses."""
        ...

    @abstractmethod
    def forward(
        self,
        past_target: Float[torch.Tensor, "batch past_time tgt"],
        past_observed_target: Bool[torch.Tensor, "batch past_time tgt"],
        past_is_pad: Bool[torch.Tensor, "batch past_time"],
    ) -> Float[torch.Tensor, "batch num_quantiles future_time tgt"]:
        """
        Forward pass for prediction.

        Args:
            past_target: [batch, past_time, tgt] - historical values.
            past_observed_target: [batch, past_time, tgt] - observation mask.
            past_is_pad: [batch, past_time] - padding indicator.

        Returns:
            [batch, num_quantiles, future_time, tgt] - predictions.
        """
        ...
