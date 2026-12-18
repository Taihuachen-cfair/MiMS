# Copyright (c) 2026 MiMS Contributors
# SPDX-License-Identifier: Apache-2.0

import torch
from jaxtyping import Bool, Float, Int


class TSFMPostTransformMixin:
    bulkcal_threshold_k: float

    def bulkcal_threshold_from_unseen_length(
        self,
        unseen_length: torch.Tensor,
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        """Convert a non-negative unseen length to a BulkCal threshold."""
        unseen_length = unseen_length.to(dtype=dtype).clamp_min(0)
        return self.bulkcal_threshold_k * torch.sqrt(
            2.0 * torch.log1p(unseen_length)
        )

    def compute_bulkcal_threshold(
        self,
        observed_mask: Bool[torch.Tensor, "*batch seq_len max_patch"],
        prediction_mask: Bool[torch.Tensor, "*batch seq_len"],
        sample_id: Int[torch.Tensor, "*batch seq_len"],
        variate_id: Int[torch.Tensor, "*batch seq_len"],
        dtype: torch.dtype = torch.float32,
    ) -> Float[torch.Tensor, "*batch seq_len 1"]:
        unseen_point_mask = observed_mask & prediction_mask.unsqueeze(-1)
        unseen_points_per_token = unseen_point_mask.to(dtype=dtype).sum(dim=-1)

        same_variate = torch.logical_and(
            torch.eq(sample_id.unsqueeze(-1), sample_id.unsqueeze(-2)),
            torch.eq(variate_id.unsqueeze(-1), variate_id.unsqueeze(-2)),
        )
        unseen_length = (
            same_variate.to(dtype=dtype) * unseen_points_per_token.unsqueeze(-2)
        ).sum(dim=-1)

        threshold = self.bulkcal_threshold_from_unseen_length(
            unseen_length.unsqueeze(-1),
            dtype=dtype,
        )
        return threshold.masked_fill((sample_id == 0).unsqueeze(-1), 0.0)

    @staticmethod
    def bulkcal_transform(
        x: torch.Tensor,
        threshold: float | torch.Tensor = 10.0,
        alpha: float = 0.5,
    ) -> torch.Tensor:
        """
        BulkCal transform: linear within threshold and power-law compression
        outside threshold.

        Formula:
            f(x) = sign(x) * g(|x|)
            g(a) = { a                                                  if a <= T
                   { T + T/alpha * ((a/T)^alpha - 1)                  if a > T
        """
        if not 0 < alpha <= 1:
            raise ValueError("alpha must be in the interval (0, 1].")

        threshold = torch.as_tensor(
            threshold,
            dtype=x.dtype,
            device=x.device,
        ).clamp_min(0)
        active = threshold > 0
        safe_threshold = torch.where(
            active,
            threshold,
            torch.ones_like(threshold),
        )

        abs_x = x.abs()
        ratio = (abs_x / safe_threshold).clamp_min(1.0)
        bulkcal_abs = safe_threshold + (safe_threshold / alpha) * (
            ratio.pow(alpha) - 1.0
        )
        # Return the input directly to preserve the unit gradient at zero.
        return torch.where(
            active & (abs_x > safe_threshold),
            torch.sign(x) * bulkcal_abs,
            x,
        )

    @staticmethod
    def inverse_bulkcal_transform(
        y: torch.Tensor,
        threshold: float | torch.Tensor = 10.0,
        alpha: float = 0.5,
    ) -> torch.Tensor:
        """
        Inverse of the BulkCal transform.

        Formula:
            f^-1(y) = sign(y) * h(|y|)
            h(a) = { a                                             if a <= T
                   { T * (1 + alpha * (a - T) / T)^(1/alpha)      if a > T
        """
        if not 0 < alpha <= 1:
            raise ValueError("alpha must be in the interval (0, 1].")

        threshold = torch.as_tensor(
            threshold,
            dtype=y.dtype,
            device=y.device,
        ).clamp_min(0)
        active = threshold > 0
        safe_threshold = torch.where(
            active,
            threshold,
            torch.ones_like(threshold),
        )

        abs_y = y.abs()
        ratio = 1.0 + (
            alpha * (abs_y - safe_threshold).clamp_min(0) / safe_threshold
        )
        inverse_abs = safe_threshold * ratio.pow(1.0 / alpha)
        # Return the input directly to preserve the unit gradient at zero.
        return torch.where(
            active & (abs_y > safe_threshold),
            torch.sign(y) * inverse_abs,
            y,
        )

    @staticmethod
    def asinh_transform(x: torch.Tensor) -> torch.Tensor:
        """
        Inverse hyperbolic sine transform (asinh), analogous to Chronos-2.

        Args:
            x: Input tensor.

        Returns:
            Transformed tensor: f(x) = arcsinh(x)
        """
        return torch.arcsinh(x)

    @staticmethod
    def inverse_asinh_transform(y: torch.Tensor) -> torch.Tensor:
        """
        Inverse of the asinh transform.

        Args:
            y: Transformed tensor.

        Returns:
            Original tensor: f⁻¹(y) = sinh(y)
        """
        return torch.sinh(y)
