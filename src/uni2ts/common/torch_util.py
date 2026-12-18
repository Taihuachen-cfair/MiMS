# Copyright (c) 2026 MiMS Contributors (modifications and additions)
# Modified by the MiMS contributors for per-variate attention masks and TF32 configuration.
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

import torch
from jaxtyping import Bool, Float, Int


def configure_tf32(enabled: bool = True) -> None:
    torch.set_float32_matmul_precision("high" if enabled else "highest")


def packed_attention_mask_by_variate(
    sample_id: Int[torch.Tensor, "*batch seq_len"],
    variate_id: Int[torch.Tensor, "*batch seq_len"],
) -> Bool[torch.Tensor, "*batch seq_len seq_len"]:
    """
    Compute attention mask that permits attention only within the same sample and same variate.
    Independent of variate values—uses only IDs to group positions.
    """
    sample_id = sample_id.unsqueeze(-1)
    variate_id = variate_id.unsqueeze(-1)

    sample_mask = sample_id.eq(sample_id.mT)      # same sample
    variate_mask = variate_id.eq(variate_id.mT)   # same variate

    attention_mask = sample_mask & variate_mask   # both must hold

    return attention_mask


def mask_fill(
    tensor: Float[torch.Tensor, "*batch dim"],
    mask: Bool[torch.Tensor, "*batch"],
    value: Float[torch.Tensor, "dim"],
) -> Float[torch.Tensor, "*batch dim"]:
    mask = mask.unsqueeze(-1)
    return tensor * ~mask + value * mask


def safe_div(
    numer: torch.Tensor,
    denom: torch.Tensor,
) -> torch.Tensor:
    return numer / torch.where(
        denom == 0,
        1.0,
        denom,
    )
