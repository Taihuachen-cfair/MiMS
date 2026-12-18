# Copyright (c) 2026 MiMS Contributors (modifications and additions)
# Modified by the MiMS contributors for BulkCal transforms and quantile outputs.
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

from functools import partial

import torch
import torch.nn.functional as F
from huggingface_hub import PyTorchModelHubMixin
from jaxtyping import Bool, Float, Int
from torch import nn

from uni2ts.common.torch_util import mask_fill, packed_attention_mask_by_variate
from uni2ts.module.norm import RMSNorm
from uni2ts.module.packed_scaler import PackedNOPScaler, PackedStdScaler
from uni2ts.module.position import (
    QueryKeyProjection,
    RotaryProjection,
)
from uni2ts.module.transformer import TransformerEncoder
from uni2ts.module.ts_embed import ResidualBlock
from uni2ts.model.TSFM.compact import TSFMPostTransformMixin


class TSFMModule(
    nn.Module,
    PyTorchModelHubMixin,
    TSFMPostTransformMixin,
):
    def __init__(
        self,
        d_model: int,
        num_layers: int,
        patch_size: int,
        max_seq_len: int,
        attn_dropout_p: float,
        dropout_p: float,
        scaling: bool = True,
        gradient_checkpointing: bool = False,
        quantile_levels: tuple[float, ...] = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9),
        transform_mode: str = "bulkcal",
        bulkcal_threshold_k: float = 4.0,
        bulkcal_alpha: float = 0.5,
    ):
        """
        :param d_model: model hidden dimensions
        :param num_layers: number of transformer layers
        :param patch_size: patch size of input
        :param max_seq_len: maximum sequence length for inputs
        :param attn_dropout_p: dropout probability for attention layers
        :param dropout_p: dropout probability for all other layers
        :param scaling: whether to apply scaling (standardization)
        :param gradient_checkpointing: whether to recompute encoder layers during backward
        :param quantile_levels: Quantile levels for quantile-based operations (values in (0,1)).
        :param transform_mode: transformation after RevIN normalization.
            "bulkcal" (default): symmetric post-transform with
            power-law tail. "asinh": inverse hyperbolic sine transform
            (arcsinh), as in Chronos-2.
        :param bulkcal_threshold_k: multiplier for unseen_length threshold.
        :param bulkcal_alpha: power-law tail parameter in (0, 1].
        """
        super().__init__()
        if transform_mode not in {"bulkcal", "asinh"}:
            raise AssertionError(
                f"transform_mode={transform_mode!r} is no longer supported. "
                "Use 'bulkcal' or 'asinh'."
            )
        if not 0 < bulkcal_alpha <= 1:
            raise ValueError("bulkcal_alpha must be in the interval (0, 1].")
        self.d_model = d_model
        self.num_layers = num_layers
        self.patch_size = patch_size
        self.max_seq_len = max_seq_len
        self.scaling = scaling
        self.quantile_levels = quantile_levels
        self.num_quantiles = len(quantile_levels)
        self.transform_mode = transform_mode
        self.bulkcal_threshold_k = bulkcal_threshold_k
        self.bulkcal_alpha = bulkcal_alpha

        self.mask_encoding = nn.Embedding(num_embeddings=1, embedding_dim=d_model)
        self.scaler = PackedStdScaler() if scaling else PackedNOPScaler()
        self.in_proj = ResidualBlock(
            input_dims=patch_size,
            hidden_dims=d_model,
            output_dims=d_model,
        )
        self.encoder = TransformerEncoder(
            d_model,
            num_layers,
            num_heads=None,
            pre_norm=True,
            attn_dropout_p=attn_dropout_p,
            dropout_p=dropout_p,
            norm_layer=RMSNorm,
            activation=F.silu,
            use_glu=True,
            use_qk_norm=True,
            time_qk_proj_layer=partial(
                QueryKeyProjection,
                proj_layer=RotaryProjection,
                kwargs=dict(max_len=max_seq_len),
                partial_factor=(0.0, 0.5),
            ),
            shared_var_attn_bias=False,
            shared_time_qk_proj=True,
            d_ff=None,
            gradient_checkpointing=gradient_checkpointing,
        )
        self.out_proj = ResidualBlock(
            input_dims=d_model,
            hidden_dims=d_model,
            output_dims=self.num_quantiles * patch_size,
        )

    def forward(
        self,
        target: Float[torch.Tensor, "*batch seq_len max_patch"],
        observed_mask: Bool[torch.Tensor, "*batch seq_len max_patch"],
        sample_id: Int[torch.Tensor, "*batch seq_len"],
        time_id: Int[torch.Tensor, "*batch seq_len"],
        variate_id: Int[torch.Tensor, "*batch seq_len"],
        prediction_mask: Bool[torch.Tensor, "*batch seq_len"],
        training_mode: bool = True,
    ):
        """
        :param target: input data
        :param observed_mask: binary mask for missing values, 1 if observed, 0 otherwise
        :param sample_id: indices indicating the sample index (for packing)
        :param time_id: indices indicating the time index
        :param variate_id: indices indicating the variate index
        :param prediction_mask: binary mask for prediction horizon, 1 if part of the horizon, 0 otherwise
        :param training_mode: training status
        :return: quantile prediction
        """
        # RevIN normalization
        loc, scale = self.scaler(
            target,
            observed_mask * ~prediction_mask.unsqueeze(-1),
            sample_id,
            variate_id,
        )
        scaled_target = (target - loc) / scale

        if self.transform_mode == "bulkcal":
            bulkcal_threshold = self.compute_bulkcal_threshold(
                observed_mask=observed_mask,
                prediction_mask=prediction_mask,
                sample_id=sample_id,
                variate_id=variate_id,
                dtype=scaled_target.dtype,
            )
            scaled_target = self.bulkcal_transform(
                scaled_target,
                threshold=bulkcal_threshold,
                alpha=self.bulkcal_alpha,
            )
        else:
            # asinh mode
            bulkcal_threshold = None
            scaled_target = self.asinh_transform(scaled_target)

        # Masked values are labels, not model inputs. Zero them before the
        # projection so extreme hidden values cannot overflow before the mask
        # embedding replaces their representations.
        projection_input = scaled_target.masked_fill(
            prediction_mask.unsqueeze(-1),
            0.0,
        )
        reprs = self.in_proj(projection_input)
        # Replace time points indicated by prediction_mask with a unified learnable embedding
        masked_reprs = mask_fill(reprs, prediction_mask, self.mask_encoding.weight)

        attn_mask = packed_attention_mask_by_variate(sample_id, variate_id)

        reprs = self.encoder(
            masked_reprs,
            attn_mask,
            time_id=time_id,
            var_id=variate_id,
        )
        preds = self.out_proj(reprs)
        if training_mode:
            return preds, scaled_target
        else:
            # Inverse transform before return
            preds = preds.unflatten(-1, (self.num_quantiles, self.patch_size))
            if self.transform_mode == "bulkcal":
                assert bulkcal_threshold is not None
                preds = self.inverse_bulkcal_transform(
                    preds,
                    threshold=bulkcal_threshold.unsqueeze(-2),
                    alpha=self.bulkcal_alpha,
                )
            else:
                preds = self.inverse_asinh_transform(preds)
            preds = preds * scale.unsqueeze(-2) + loc.unsqueeze(-2)
            return preds.flatten(-2)
