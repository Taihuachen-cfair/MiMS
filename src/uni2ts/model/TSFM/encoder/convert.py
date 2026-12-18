# Copyright (c) 2026 MiMS Contributors (modifications and additions)
# Modified by the MiMS contributors for single-variable conversion and quantile formatting.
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

"""
Data conversion utilities for TSFM model input processing.

This module contains functions for converting time series data into
the format required by the TSFM model, including padding, patching,
and index generation.
"""

import math

import torch
from einops import rearrange, reduce, repeat
from jaxtyping import Bool, Float, Int

from ..convert_utils import _patched_seq_pad


def convert_single_variable(
    patch_size: int,
    context_length: int,
    prediction_length: int,
    past_target: Float[torch.Tensor, "batch past_time 1"],
    past_observed_target: Bool[torch.Tensor, "batch past_time 1"],
    past_is_pad: Bool[torch.Tensor, "batch past_time"],
) -> tuple[
    Float[torch.Tensor, "batch combine_seq patch"],  # target
    Bool[torch.Tensor, "batch combine_seq patch"],  # observed_mask
    Int[torch.Tensor, "batch combine_seq"],  # sample_id
    Int[torch.Tensor, "batch combine_seq"],  # time_id
    Int[torch.Tensor, "batch combine_seq"],  # variate_id
    Bool[torch.Tensor, "batch combine_seq"],  # prediction_mask
]:
    """
    Convert a single target variable to model format.

    The encoder inference path is target-only. Future target tokens are zero
    placeholders with prediction_mask=True.

    Args:
        patch_size: Size of patches.
        context_length: Length of context window.
        prediction_length: Length of prediction horizon.
        past_target: [batch, past_time, 1] - single variable history
        past_observed_target: [batch, past_time, 1] - observation mask
        past_is_pad: [batch, past_time] - padding indicator

    Returns:
        Tensors ready for model input with sequence length = context_tokens + prediction_tokens
    """
    batch_shape = past_target.shape[:-2]
    device = past_target.device

    target = []
    observed_mask = []
    sample_id = []
    time_id = []
    variate_id = []
    prediction_mask = []

    past_seq_id, future_seq_id = _generate_time_id(
        patch_size, prediction_length, past_observed_target
    )

    context_tokens = math.ceil(context_length / patch_size)
    prediction_tokens = math.ceil(prediction_length / patch_size)

    future_target = torch.zeros(
        batch_shape
        + (
            prediction_length,
            1,
        ),
        dtype=past_target.dtype,
        device=device,
    )

    # past_target shape: [batch, past_time, 1] -> [batch, past_tokens, patch]
    target.extend(
        [
            rearrange(
                _patched_seq_pad(patch_size, past_target, -2, left=True),
                "... (seq patch) dim -> ... seq (dim patch)",
                patch=patch_size,
            ),
            rearrange(
                _patched_seq_pad(patch_size, future_target, -2, left=False),
                "... (seq patch) dim -> ... seq (dim patch)",
                patch=patch_size,
            ),
        ]
    )

    # Future observed_mask marks valid horizon positions, not real observations.
    # Patch padding is False and is removed after formatting predictions.
    future_observed_target = torch.ones(
        batch_shape
        + (
            prediction_length,
            1,
        ),
        dtype=torch.bool,
        device=device,
    )
    observed_mask.extend(
        [
            rearrange(
                _patched_seq_pad(patch_size, past_observed_target, -2, left=True),
                "... (seq patch) dim -> ... seq (dim patch)",
                patch=patch_size,
            ),
            rearrange(
                _patched_seq_pad(patch_size, future_observed_target, -2, left=False),
                "... (seq patch) dim -> ... seq (dim patch)",
                patch=patch_size,
            ),
        ]
    )

    future_is_pad = torch.zeros(
        batch_shape + (prediction_length,),
        dtype=torch.long,
        device=device,
    )

    # Sample ID: same for all tokens of this variable
    sample_id.extend(
        [
            reduce(
                (
                    _patched_seq_pad(patch_size, past_is_pad, -1, left=True, value=1)
                    == 0
                ).int(),
                "... (seq patch) -> ... seq",
                "max",
                patch=patch_size,
            ),
            reduce(
                (
                    _patched_seq_pad(patch_size, future_is_pad, -1, left=False, value=1)
                    == 0
                ).int(),
                "... (seq patch) -> ... seq",
                "max",
                patch=patch_size,
            ),
        ]
    )

    # Time ID: same sequence IDs for single variable
    time_id.extend([past_seq_id, future_seq_id])

    # Variate ID: all 0 for single variable
    variate_id.extend(
        [
            torch.zeros(
                batch_shape + (context_tokens,),
                dtype=torch.long,
                device=device,
            ),
            torch.zeros(
                batch_shape + (prediction_tokens,),
                dtype=torch.long,
                device=device,
            ),
        ]
    )

    # Prediction mask
    prediction_mask.extend(
        [
            torch.zeros(
                batch_shape + (context_tokens,),
                dtype=torch.bool,
                device=device,
            ),
            torch.ones(
                batch_shape + (prediction_tokens,),
                dtype=torch.bool,
                device=device,
            ),
        ]
    )

    target = torch.cat(target, dim=-2)
    observed_mask = torch.cat(observed_mask, dim=-2)
    sample_id = torch.cat(sample_id, dim=-1)
    time_id = torch.cat(time_id, dim=-1)
    variate_id = torch.cat(variate_id, dim=-1)
    prediction_mask = torch.cat(prediction_mask, dim=-1)
    return (
        target,
        observed_mask,
        sample_id,
        time_id,
        variate_id,
        prediction_mask,
    )


def format_predictions_single(
    num_quantiles: int,
    patch_size: int,
    context_length: int,
    prediction_length: int,
    preds: Float[torch.Tensor, "batch combine_seq num_quantiles patch"],
) -> Float[torch.Tensor, "batch num_quantiles future_time 1"]:
    """
    Format predictions for single variable.

    Args:
        num_quantiles: Number of quantile levels.
        patch_size: Size of patches.
        context_length: Length of context window.
        prediction_length: Length of prediction horizon.
        preds: [batch, combine_seq, num_quantiles, patch]

    Returns:
        [batch, num_quantiles, future_time, 1]
    """
    # For single variable, combine_seq = context_tokens + prediction_tokens
    context_tokens = math.ceil(context_length / patch_size)
    prediction_tokens = math.ceil(prediction_length / patch_size)

    # Extract prediction part: [batch, prediction_tokens, num_quantiles, patch]
    start = context_tokens
    end = start + prediction_tokens
    preds = preds[:, start:end, :num_quantiles, :patch_size]

    # Rearrange to [batch, num_quantiles, prediction_tokens * patch, 1]
    preds = rearrange(
        preds,
        "batch seq num_quantiles patch -> batch num_quantiles (seq patch) 1",
    )

    # Truncate to prediction_length
    preds = preds[..., :prediction_length, :]
    return preds


def _generate_time_id(
    patch_size: int,
    prediction_length: int,
    past_observed_target: Bool[torch.Tensor, "batch past_seq tgt"],
) -> tuple[
    Int[torch.Tensor, "batch past_token"], Int[torch.Tensor, "batch future_token"]
]:
    """
    Generate time IDs for past and future sequences.

    Args:
        patch_size: Size of patches.
        prediction_length: Length of prediction horizon.
        past_observed_target: Observed mask for past targets.

    Returns:
        Tuple of (past_seq_id, future_seq_id).
    """
    past_seq_id = reduce(
        _patched_seq_pad(patch_size, past_observed_target, -2, left=True),
        "... (seq patch) dim -> ... seq",
        "max",
        patch=patch_size,
    )
    past_seq_id = torch.clamp(
        past_seq_id.cummax(dim=-1).values.cumsum(dim=-1) - 1, min=0
    )
    batch_shape = " ".join(map(str, past_observed_target.shape[:-2]))
    future_seq_id = (
        repeat(
            torch.arange(
                math.ceil(prediction_length / patch_size),
                device=past_observed_target.device,
            ),
            f"prediction -> {batch_shape} prediction",
        )
        + past_seq_id.max(dim=-1, keepdim=True).values
        + 1
    )
    return past_seq_id, future_seq_id
