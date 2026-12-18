# Copyright (c) 2026 MiMS Contributors
# SPDX-License-Identifier: Apache-2.0

"""
Abstract base class for forecast models (internal use only).

This module defines the BaseForecast abstract class that enforces a consistent
interface across all forecast models in the uni2ts package.
"""

from abc import ABC, abstractmethod
from typing import Any

import lightning as L
import numpy as np
import torch
from jaxtyping import Float


class BaseForecast(ABC, L.LightningModule):
    """
    Abstract base class for time series forecasting models.

    All forecast models in uni2ts should inherit from this class to ensure
    a consistent interface and parameter set.

    Required Parameters
    -----------
    prediction_length : int
        Number of time steps to forecast into the future.
    target_dim : int
        Dimension of the target time series (number of variables).
    feat_dynamic_real_dim : int
        Dimension of dynamic real-valued features (future features).
    past_feat_dynamic_real_dim : int
        Dimension of past dynamic real-valued features (past features).
    context_length : int
        Length of the historical context window.

    Notes
    -----
    Subclasses must implement:
    - `create_predictor`: Creates a predictor for inference
    - `forward`: Defines the forward pass
    """

    def __init__(
        self,
        prediction_length: int,
        target_dim: int,
        feat_dynamic_real_dim: int,
        past_feat_dynamic_real_dim: int,
        context_length: int,
        **kwargs: Any,
    ):
        """
        Initialize the base forecast model.

        Parameters
        ----------
        prediction_length : int
            Number of time steps to forecast into the future.
        target_dim : int
            Dimension of the target time series (number of variables).
        feat_dynamic_real_dim : int
            Dimension of dynamic real-valued features (future features).
        past_feat_dynamic_real_dim : int
            Dimension of past dynamic real-valued features (past features).
        context_length : int
            Length of the historical context window.
        **kwargs : Any
            Additional keyword arguments passed to the parent class.
        """
        super().__init__(**kwargs)

        # Validate parameters
        self._validate_params(
            prediction_length=prediction_length,
            target_dim=target_dim,
            feat_dynamic_real_dim=feat_dynamic_real_dim,
            past_feat_dynamic_real_dim=past_feat_dynamic_real_dim,
            context_length=context_length,
        )

    def _validate_params(
        self,
        prediction_length: int,
        target_dim: int,
        feat_dynamic_real_dim: int,
        past_feat_dynamic_real_dim: int,
        context_length: int,
    ) -> None:
        """
        Validate initialization parameters.

        Parameters
        ----------
        prediction_length : int
            Must be a positive integer.
        target_dim : int
            Must be a positive integer.
        feat_dynamic_real_dim : int
            Must be a non-negative integer.
        past_feat_dynamic_real_dim : int
            Must be a non-negative integer.
        context_length : int
            Must be a positive integer.

        Raises
        ------
        ValueError
            If any parameter is invalid.
        """
        if not isinstance(prediction_length, int) or prediction_length <= 0:
            raise ValueError(
                f"prediction_length must be a positive integer, "
                f"got {prediction_length}"
            )
        if not isinstance(target_dim, int) or target_dim <= 0:
            raise ValueError(
                f"target_dim must be a positive integer, got {target_dim}"
            )
        if not isinstance(feat_dynamic_real_dim, int) or feat_dynamic_real_dim < 0:
            raise ValueError(
                f"feat_dynamic_real_dim must be a non-negative integer, "
                f"got {feat_dynamic_real_dim}"
            )
        if not isinstance(past_feat_dynamic_real_dim, int) or past_feat_dynamic_real_dim < 0:
            raise ValueError(
                f"past_feat_dynamic_real_dim must be a non-negative integer, "
                f"got {past_feat_dynamic_real_dim}"
            )
        if not isinstance(context_length, int) or context_length <= 0:
            raise ValueError(
                f"context_length must be a positive integer, "
                f"got {context_length}"
            )

    @abstractmethod
    def create_predictor(self, batch_size: int, device: str = "auto"):
        """
        Create a predictor for inference.

        Parameters
        ----------
        batch_size : int
            Batch size for inference.
        device : str, optional
            Device to run inference on (e.g., 'cpu', 'cuda', 'auto').
            Default is 'auto'.

        Returns
        -------
        object
            A predictor object with a `predict` method.
        """
        pass

    @abstractmethod
    def forward(
        self,
        *args,
        **kwargs,
    ) -> Float[torch.Tensor, "... num_quantiles future_time tgt"]:
        """
        Forward pass for prediction.

        Returns
        -------
        torch.Tensor
            Predictions with shape [batch, num_quantiles, future_time, tgt].
        """
        pass

    def predict(
        self,
        *args,
        **kwargs,
    ) -> Float[np.ndarray, "batch num_quantiles future_time tgt"]:
        """
        Generate predictions for input time series.

        This is a convenience method that calls `forward` and converts
        the output to a numpy array. Subclasses can override this method
        to provide custom prediction logic.

        Returns
        -------
        numpy.ndarray
            Predictions with shape [batch, num_quantiles, future_time, tgt].
        """
        with torch.no_grad():
            predictions = self(*args, **kwargs).detach().cpu().numpy()
        return predictions
