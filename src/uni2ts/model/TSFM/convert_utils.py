# Modified by the MiMS contributors.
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
Shared low-level conversion utilities for TSFM models.
"""

from typing import Optional

import torch

__all__ = ["_patched_seq_pad"]


def _patched_seq_pad(
    patch_size: int,
    x: torch.Tensor,
    dim: int,
    left: bool = True,
    value: Optional[float] = None,
) -> torch.Tensor:
    """
    Pad a sequence so that its length is evenly divisible by patch_size.

    Args:
        patch_size: Size of patches.
        x: Input tensor.
        dim: Dimension to pad. Can be positive or negative.
        left: If True, pad on the left; otherwise pad on the right.
        value: Value to use for padding. If None, ``torch.nn.functional.pad``
            will use the default padding value (0).

    Returns:
        Padded tensor.
    """
    if dim >= 0:
        dim = -x.ndim + dim
    pad_length = -x.size(dim) % patch_size
    if left:
        pad = (pad_length, 0)
    else:
        pad = (0, pad_length)
    pad = (0, 0) * (abs(dim) - 1) + pad
    return torch.nn.functional.pad(x, pad, value=value)
