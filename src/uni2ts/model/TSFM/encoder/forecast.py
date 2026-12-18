# Copyright (c) 2026 MiMS Contributors (modifications and additions)
# Modified by the MiMS contributors for multivariate and sliding-window quantile forecasting.
# The following copyright covers portions adapted from Uni2TS.
#  Copyright (c) 2024, Salesforce, Inc.
#  SPDX-License-Identifier: Apache-2.0
#
#  Licensed under the Apache License, Version 2.0 (the "License");
#  you may not use this file except in compliance with the License.
#  You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
#  Unless required by applicable law or agreed to in writing, software
#  distributed under the License is distributed on an "AS IS" BASIS,
#  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#  See the License for the specific language governing permissions and
#  limitations under the License.

import math
import warnings
from typing import Any, Optional

import torch
from einops import rearrange
from jaxtyping import Bool, Float

from ..base import TSFMForecastBase
from .convert import convert_single_variable, format_predictions_single
from .module import TSFMModule


class TSFMForecast(TSFMForecastBase):
    """
    TSFM encoder forecast model for time series forecasting.

    Supports both univariate and multivariate forecasting by processing
    each variable independently in the batch dimension to avoid context
    length explosion.
    """

    def __init__(
        self,
        prediction_length: int,
        feat_dynamic_real_dim: int,
        past_feat_dynamic_real_dim: int,
        context_length: int,
        target_dim: int = 1,
        module_kwargs: Optional[dict[str, Any]] = None,
        module: Optional[TSFMModule] = None,
        max_mask_ratio: float = 0.5,
        chunk_size: int = 2048,
    ):
        """
        :param prediction_length: number of future time steps to forecast
        :param feat_dynamic_real_dim: kept for BaseForecast compatibility
        :param past_feat_dynamic_real_dim: kept for BaseForecast compatibility
        :param context_length: number of historical time steps used as context
        :param target_dim: number of target variables in each sample
        :param module_kwargs: keyword arguments used to create a TSFMModule
        :param module: optional pre-built TSFMModule
        :param max_mask_ratio: maximum prediction-token ratio per encoder window
        :param chunk_size: maximum flattened inference batch size for
            multivariate targets. The external predictor batch counts real
            samples as B, while multivariate inference folds variables into the
            batch dimension as B * target_dim. Lower this value to reduce peak
            memory usage.
        """
        super().__init__(
            prediction_length=prediction_length,
            context_length=context_length,
            target_dim=target_dim,
            feat_dynamic_real_dim=feat_dynamic_real_dim,
            past_feat_dynamic_real_dim=past_feat_dynamic_real_dim,
            module_kwargs=module_kwargs,
            module=module,
            max_mask_ratio=max_mask_ratio,
        )
        if chunk_size <= 0:
            raise ValueError("chunk_size must be a positive integer.")
        self.chunk_size = chunk_size

    def _create_module(self, module_kwargs: dict[str, Any]) -> TSFMModule:
        """Create the encoder-specific TSFM module."""
        return TSFMModule(**module_kwargs)

    def forward(
        self,
        past_target: Float[torch.Tensor, "batch past_time tgt"],
        past_observed_target: Bool[torch.Tensor, "batch past_time tgt"],
        past_is_pad: Bool[torch.Tensor, "batch past_time"],
    ) -> Float[torch.Tensor, "batch num_quantiles future_time tgt"]:
        """
        Forward pass supporting multivariate forecasting.

        Processes each variable independently by folding the target dimension
        into the batch dimension, avoiding serial Python loops and context
        length explosion when target_dim is large.

        Args:
            past_target: [batch, past_time, tgt] - historical values.
            past_observed_target: [batch, past_time, tgt] - observation mask.
            past_is_pad: [batch, past_time] - padding indicator.

        Returns:
            [batch, num_quantiles, future_time, tgt] - predictions.
        """
        target_dim = past_target.shape[-1]

        if target_dim == 1:
            return self._forward_single(
                past_target,
                past_observed_target,
                past_is_pad,
            )

        return self._forward_multivariate(
            past_target=past_target,
            past_observed_target=past_observed_target,
            past_is_pad=past_is_pad,
        )

    def _forward_multivariate(
        self,
        past_target: Float[torch.Tensor, "batch past_time tgt"],
        past_observed_target: Bool[torch.Tensor, "batch past_time tgt"],
        past_is_pad: Bool[torch.Tensor, "batch past_time"],
    ) -> Float[torch.Tensor, "batch num_quantiles future_time tgt"]:
        """
        Forward pass for multivariate prediction.

        Folds variables into the batch dimension so each variable is still
        forecast independently, but the module calls can run in parallel.

        Args:
            past_target: [batch, past_time, tgt] - historical values.
            past_observed_target: [batch, past_time, tgt] - observation mask.
            past_is_pad: [batch, past_time] - padding indicator.

        Returns:
            [batch, num_quantiles, future_time, tgt] - predictions.
        """
        batch_size, past_time, target_dim = past_target.shape

        target_flat = past_target.permute(0, 2, 1).reshape(
            batch_size * target_dim,
            past_time,
            1,
        )
        observed_flat = past_observed_target.permute(0, 2, 1).reshape(
            batch_size * target_dim,
            past_time,
            1,
        )
        pad_flat = past_is_pad.repeat_interleave(target_dim, dim=0)

        flat_batch_size = batch_size * target_dim
        if flat_batch_size <= self.chunk_size:
            predictions_flat = self._forward_single(
                target_flat,
                observed_flat,
                pad_flat,
            )
        else:
            predictions = []
            for start in range(0, flat_batch_size, self.chunk_size):
                end = min(start + self.chunk_size, flat_batch_size)
                predictions.append(
                    self._forward_single(
                        target_flat[start:end],
                        observed_flat[start:end],
                        pad_flat[start:end],
                        warn=start == 0,
                    )
                )
            predictions_flat = torch.cat(predictions, dim=0)

        num_quantiles = predictions_flat.shape[1]
        future_time = predictions_flat.shape[2]
        return (
            predictions_flat.reshape(
                batch_size,
                target_dim,
                num_quantiles,
                future_time,
                1,
            )
            .permute(0, 2, 3, 1, 4)
            .squeeze(-1)
        )

    def _forward_single(
        self,
        past_target: Float[torch.Tensor, "batch past_time 1"],
        past_observed_target: Bool[torch.Tensor, "batch past_time 1"],
        past_is_pad: Bool[torch.Tensor, "batch past_time"],
        warn: bool = True,
    ) -> Float[torch.Tensor, "batch num_quantiles future_time 1"]:
        """
        Forward pass for single variable prediction.

        Args:
            past_target: [batch, past_time, 1] - single variable history.
            past_observed_target: [batch, past_time, 1] - observation mask.
            past_is_pad: [batch, past_time] - padding indicator.

        Returns:
            [batch, num_quantiles, future_time, 1] - predictions.
        """
        patch_size = self.module.patch_size
        max_seq_len = getattr(self.module, "max_seq_len", None)
        prediction_length = self.hparams.prediction_length

        if max_seq_len is None:
            return self._forward_single_window(
                past_target=past_target,
                past_observed_target=past_observed_target,
                past_is_pad=past_is_pad,
                prediction_length=prediction_length,
            )

        if max_seq_len <= 1:
            raise ValueError("module.max_seq_len must be greater than 1 for forecast.")

        context_tokens = self._num_tokens(past_target.shape[-2], patch_size)
        prediction_tokens = self._num_tokens(prediction_length, patch_size)
        max_prediction_tokens = self._max_prediction_tokens_for_context(
            context_tokens=context_tokens,
            max_seq_len=max_seq_len,
        )
        needs_windowing = (
            context_tokens + prediction_tokens > max_seq_len
            or prediction_tokens > max_prediction_tokens
        )

        if not needs_windowing:
            return self._forward_single_window(
                past_target=past_target,
                past_observed_target=past_observed_target,
                past_is_pad=past_is_pad,
                prediction_length=prediction_length,
            )

        if warn:
            warnings.warn(
                "TSFMForecast forecast window exceeds the inference limits "
                f"(context_tokens={context_tokens}, "
                f"prediction_tokens={prediction_tokens}, "
                f"max_seq_len={max_seq_len}, "
                f"max_mask_ratio={self.hparams.max_mask_ratio}). "
                "The oldest context tokens will be truncated per window and "
                "the remaining horizon will be generated autoregressively.",
                stacklevel=2,
            )

        current_target = past_target
        current_observed_target = past_observed_target
        current_past_is_pad = past_is_pad
        remaining_length = prediction_length
        predictions = []
        warned_ratio_relaxation = False

        while remaining_length > 0:
            current_context_tokens = self._num_tokens(
                current_target.shape[-2], patch_size
            )
            max_prediction_tokens = self._max_prediction_tokens_for_context(
                context_tokens=current_context_tokens,
                max_seq_len=max_seq_len,
            )
            remaining_tokens = self._num_tokens(remaining_length, patch_size)
            chunk_prediction_tokens = min(remaining_tokens, max_prediction_tokens)
            keep_context_tokens = min(
                current_context_tokens,
                max_seq_len - chunk_prediction_tokens,
            )
            if keep_context_tokens <= 0:
                raise ValueError(
                    "Unable to keep any context token while satisfying "
                    "module.max_seq_len. Increase max_seq_len or reduce "
                    "max_mask_ratio/prediction_length."
                )

            chunk_prediction_length = min(
                remaining_length,
                chunk_prediction_tokens * patch_size,
            )
            keep_context_length = min(
                current_target.shape[-2],
                keep_context_tokens * patch_size,
            )
            window_target = current_target[:, -keep_context_length:, :]
            window_observed_target = current_observed_target[
                :, -keep_context_length:, :
            ]
            window_past_is_pad = current_past_is_pad[:, -keep_context_length:]

            window_context_tokens = self._num_tokens(
                window_target.shape[-2], patch_size
            )
            window_prediction_tokens = self._num_tokens(
                chunk_prediction_length, patch_size
            )
            if window_context_tokens + window_prediction_tokens > max_seq_len:
                raise ValueError(
                    "Forecast window planning exceeded module.max_seq_len "
                    f"({window_context_tokens} context tokens + "
                    f"{window_prediction_tokens} prediction tokens > "
                    f"{max_seq_len})."
                )
            if (
                warn
                and not warned_ratio_relaxation
                and self._prediction_ratio(
                    window_context_tokens,
                    window_prediction_tokens,
                )
                > self.hparams.max_mask_ratio
            ):
                warnings.warn(
                    "TSFMForecast cannot satisfy max_mask_ratio for a forecast "
                    "window with the available context; using one prediction "
                    "patch to keep autoregressive generation moving.",
                    stacklevel=2,
                )
                warned_ratio_relaxation = True

            chunk_predictions = self._forward_single_window(
                past_target=window_target,
                past_observed_target=window_observed_target,
                past_is_pad=window_past_is_pad,
                prediction_length=chunk_prediction_length,
            )
            predictions.append(chunk_predictions)

            median_idx = self._num_quantiles // 2
            predicted_values = chunk_predictions[:, median_idx, :, :]
            new_observed_target = torch.ones(
                predicted_values.shape,
                dtype=torch.bool,
                device=predicted_values.device,
            )
            new_past_is_pad = torch.zeros(
                predicted_values.shape[:-1],
                dtype=torch.bool,
                device=predicted_values.device,
            )
            current_target = torch.cat([window_target, predicted_values], dim=1)
            current_observed_target = torch.cat(
                [window_observed_target, new_observed_target],
                dim=1,
            )
            current_past_is_pad = torch.cat(
                [window_past_is_pad, new_past_is_pad],
                dim=1,
            )
            remaining_length -= chunk_prediction_length

        return torch.cat(predictions, dim=2)

    def _forward_single_window(
        self,
        past_target: Float[torch.Tensor, "batch past_time 1"],
        past_observed_target: Bool[torch.Tensor, "batch past_time 1"],
        past_is_pad: Bool[torch.Tensor, "batch past_time"],
        prediction_length: int,
    ) -> Float[torch.Tensor, "batch num_quantiles future_time 1"]:
        """Run one encoder masked-prediction window."""
        patch_size = self.module.patch_size
        context_length = past_target.shape[-2]

        # Convert input to model format.
        (
            target,
            observed_mask,
            sample_id,
            time_id,
            variate_id,
            prediction_mask,
        ) = convert_single_variable(
            patch_size=patch_size,
            context_length=context_length,
            prediction_length=prediction_length,
            past_target=past_target,
            past_observed_target=past_observed_target,
            past_is_pad=past_is_pad,
        )

        # Get predictions from module.
        preds = self.module(
            target,
            observed_mask,
            sample_id,
            time_id,
            variate_id,
            prediction_mask,
            training_mode=False,
        )

        # Rearrange predictions.
        preds = rearrange(
            preds,
            "batch seq_len (num_quantiles patch) -> batch seq_len num_quantiles patch",
            num_quantiles=self._num_quantiles,
        )

        return format_predictions_single(
            num_quantiles=self._num_quantiles,
            patch_size=patch_size,
            context_length=context_length,
            prediction_length=prediction_length,
            preds=preds,
        )

    @staticmethod
    def _num_tokens(length: int, patch_size: int) -> int:
        return math.ceil(length / patch_size)

    def _max_prediction_tokens_for_context(
        self,
        context_tokens: int,
        max_seq_len: int,
    ) -> int:
        context_capacity = max(1, min(context_tokens, max_seq_len - 1))
        max_mask_ratio = self.hparams.max_mask_ratio
        if max_mask_ratio >= 1:
            return max(1, max_seq_len - 1)

        by_context = math.floor(
            max_mask_ratio * context_capacity / (1.0 - max_mask_ratio)
        )
        by_window = math.floor(max_mask_ratio * max_seq_len)
        return max(1, min(by_context, by_window, max_seq_len - 1))

    @staticmethod
    def _prediction_ratio(context_tokens: int, prediction_tokens: int) -> float:
        total_tokens = context_tokens + prediction_tokens
        if total_tokens == 0:
            return 0.0
        return prediction_tokens / total_tokens
