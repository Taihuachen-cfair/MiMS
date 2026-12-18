# Copyright (c) 2026 MiMS Contributors (modifications and additions)
# Modified by the MiMS contributors for MiMS mask scoring and sampling.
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

from dataclasses import dataclass
from functools import partial
from typing import Any

import numpy as np
from jaxtyping import Bool, Float

from ._base import Transformation
from ._mixin import CheckArrNDimMixin, CollectFuncMixin, MapFuncMixin


@dataclass
class MaskedReconstruction(MapFuncMixin, CheckArrNDimMixin, Transformation):
    min_mask_ratio: float
    max_mask_ratio: float
    target_field: str = "target"
    truncate_fields: tuple[str, ...] = tuple()
    optional_truncate_fields: tuple[str, ...] = tuple()
    prediction_mask_field: str = "prediction_mask"
    expected_ndim: int = 3
    mode: str = "continuous"
    max_block_size: int = 4

    def __post_init__(self) -> None:
        if not 0 <= self.min_mask_ratio <= self.max_mask_ratio <= 1:
            raise ValueError("Expected 0 <= min_mask_ratio <= max_mask_ratio <= 1.")
        if self.mode not in {"continuous", "random", "mix", "block"}:
            raise ValueError("mode must be 'continuous', 'random', 'mix', or 'block'.")
        if type(self.max_block_size) is not int or self.max_block_size < 1:
            raise ValueError("max_block_size must be a positive integer.")

    def __call__(self, data_entry: dict[str, Any]) -> dict[str, Any]:
        target = data_entry[self.target_field]
        prediction_mask = self._generate_prediction_mask(target)
        self.map_func(
            partial(self._truncate, mask=prediction_mask),
            data_entry,
            self.truncate_fields,
            optional_fields=self.optional_truncate_fields,
        )
        data_entry[self.prediction_mask_field] = prediction_mask
        return data_entry

    def _generate_prediction_mask(
        self,
        target: Float[np.ndarray, "var time *feat"],
    ) -> Bool[np.ndarray, "var time"]:
        self.check_ndim("target", target, self.expected_ndim)
        var, time = target.shape[:2]
        prediction_mask = np.zeros((var, time), dtype=bool)
        if time == 0:
            return prediction_mask

        if self.mode == "block":
            if time <= 1:
                prediction_mask[:, :] = True
                return prediction_mask
            mask_budget, block_size = self._sample_block_parameters(time)
            block_mask = self._sample_block_mask(
                time=time,
                budget=mask_budget,
                block_size=block_size,
            )
            prediction_mask[:, :] = block_mask
            return prediction_mask

        mask_ratio = np.random.uniform(self.min_mask_ratio, self.max_mask_ratio)
        mask_length = max(1, round(time * mask_ratio))

        mode_to_use = self.mode
        if self.mode == "mix":
            mode_to_use = np.random.choice(["continuous", "random"])

        if mode_to_use == "continuous":
            start = np.random.randint(0, time - mask_length + 1)
            prediction_mask[:, start:start + mask_length] = True
        elif mode_to_use == "random":
            mask_indices = np.random.choice(time, mask_length, replace=False)
            prediction_mask[:, mask_indices] = True

        return prediction_mask

    def _sample_block_parameters(self, time: int) -> tuple[int, int]:
        mask_ratio = float(
            np.random.uniform(self.min_mask_ratio, self.max_mask_ratio)
        )
        budget = int(round(time * mask_ratio))
        budget = min(max(budget, 1), time - 1)
        effective_max_block_size = min(
            self.max_block_size,
            budget,
            time - budget,
        )
        block_size = int(np.random.randint(1, effective_max_block_size + 1))
        return budget, block_size

    @staticmethod
    def _sample_block_mask(
        time: int,
        budget: int,
        block_size: int,
    ) -> Bool[np.ndarray, "time"]:
        block_count = time // block_size
        masked_block_count = max(1, budget // block_size)
        masked_block_count = min(masked_block_count, block_count)
        selected_blocks = np.random.choice(
            block_count,
            size=masked_block_count,
            replace=False,
        )
        mask = np.zeros(time, dtype=bool)
        for block_idx in selected_blocks:
            start = int(block_idx) * block_size
            mask[start:start + block_size] = True
        return mask

    def _truncate(
        self,
        data_entry: dict[str, Any],
        field: str,
        mask: np.ndarray,
    ) -> np.ndarray | list[np.ndarray] | dict[str, np.ndarray]:
        arr: np.ndarray | list[np.ndarray] | dict[str, np.ndarray] = data_entry[field]
        if isinstance(arr, list):
            return [self._truncate_arr(a, mask) for a in arr]
        if isinstance(arr, dict):
            for k, v in arr.items():
                if k in self.truncate_fields or k in self.optional_truncate_fields:
                    arr[k] = self._truncate_arr(v, mask)
            return arr
        return self._truncate_arr(arr, mask)

    @staticmethod
    def _truncate_arr(
        arr: Float[np.ndarray, "var time *feat"], mask: Bool[np.ndarray, "var time"]
    ) -> Float[np.ndarray, "var time-mask_len *feat"]:
        return arr[:, ~mask[0]]


@dataclass
class MiMSMaskedReconstruction(MaskedReconstruction):
    """Score masks against full-series statistics only during mask selection.

    :param mims_lambda: inverse temperature for MiMS weighted sampling
    :param mims_eps: lower bound for standard deviations
    :param mims_w_sigma: weight of scale-mismatch risk in scoring
    :param mims_w_mean: weight of mean-shift risk in scoring
    :param mims_mean_shift_mid: normalized mean shift with Hill risk equal to 0.5
    :param mims_mean_shift_power: Hill exponent controlling mean-risk steepness
    """

    mims_lambda: float = 4.0
    mims_eps: float = 1e-8
    mims_w_sigma: float = 0.6
    mims_w_mean: float = 0.4
    mims_mean_shift_mid: float = 1.0
    mims_mean_shift_power: float = 2.0

    def __post_init__(self) -> None:
        super().__post_init__()
        for name in ("mims_lambda", "mims_w_sigma", "mims_w_mean"):
            value = getattr(self, name)
            if not np.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and non-negative.")
        if self.mims_w_sigma == self.mims_w_mean == 0:
            raise ValueError("At least one MiMS risk weight must be positive.")
        for name in ("mims_eps", "mims_mean_shift_mid", "mims_mean_shift_power"):
            value = getattr(self, name)
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive.")

    def _generate_prediction_mask(
        self,
        target: Float[np.ndarray, "var time *feat"],
    ) -> Bool[np.ndarray, "var time"]:
        self.check_ndim("target", target, self.expected_ndim)
        time = target.shape[1]

        if self.mode == "block":
            return self._generate_mims_block_mask(target)

        mask_ratio = np.random.uniform(self.min_mask_ratio, self.max_mask_ratio)
        mask_length = max(1, round(time * mask_ratio))

        mode_to_use = self.mode
        if self.mode == "mix":
            mode_to_use = np.random.choice(["continuous", "random"])

        return self._generate_mims_mask(
            target=target,
            mask_length=mask_length,
            mode=mode_to_use,
        )

    def _generate_mims_mask(
        self,
        target: Float[np.ndarray, "var time *feat"],
        mask_length: int,
        mode: str,
    ) -> Bool[np.ndarray, "var time"]:
        var, time = target.shape[:2]
        prediction_mask = np.zeros((var, time), dtype=bool)

        if mode == "continuous":
            candidate_count = time - mask_length + 1
            if candidate_count <= 0:
                prediction_mask[:, :] = True
                return prediction_mask

            risks = self._compute_window_risk(
                target=target,
                mask_length=mask_length,
            )
            selected = self._weighted_sample_to_budget(risks, k=1)
            if selected.size == 0:
                return prediction_mask
            start = int(selected[0])
            prediction_mask[:, start:start + mask_length] = True
            return prediction_mask

        risks = self._compute_patch_risk(target)
        selected = self._weighted_sample_to_budget(risks, k=mask_length)
        prediction_mask[:, selected] = True
        return prediction_mask

    def _generate_mims_block_mask(
        self,
        target: Float[np.ndarray, "var time *feat"],
    ) -> Bool[np.ndarray, "var time"]:
        var, time = target.shape[:2]
        prediction_mask = np.zeros((var, time), dtype=bool)

        if time <= 1:
            prediction_mask[:, :] = True
            return prediction_mask

        mask_budget, block_size = self._sample_block_parameters(time)
        block_count = time // block_size
        masked_block_count = max(1, mask_budget // block_size)
        masked_block_count = min(masked_block_count, block_count)

        risks = self._compute_block_risk(
            target=target,
            block_size=block_size,
        )
        selected = self._weighted_sample_to_budget(risks, k=masked_block_count)

        for block_idx in selected:
            start = int(block_idx) * block_size
            prediction_mask[:, start:start + block_size] = True
        return prediction_mask

    def _compute_patch_risk(
        self,
        target: Float[np.ndarray, "var time *feat"],
    ) -> Float[np.ndarray, "candidate"]:
        count_t, sum_t, sumsq_t = self._time_finite_moments(target)

        full_count = float(np.sum(count_t, dtype=np.float64))
        full_sum = float(np.sum(sum_t, dtype=np.float64))
        full_sumsq = float(np.sum(sumsq_t, dtype=np.float64))
        full_mean, full_sigma = self._moments_to_mean_sigma_scalar(
            full_count,
            full_sum,
            full_sumsq,
        )

        visible_count = full_count - count_t
        visible_sum = full_sum - sum_t
        visible_sumsq = full_sumsq - sumsq_t
        visible_mean, visible_sigma = self._moments_to_mean_sigma_array(
            visible_count,
            visible_sum,
            visible_sumsq,
        )
        return self._score_visible_context(
            full_mean=full_mean,
            full_sigma=full_sigma,
            visible_mean=visible_mean,
            visible_sigma=visible_sigma,
        )

    def _compute_block_risk(
        self,
        target: Float[np.ndarray, "var time *feat"],
        block_size: int,
    ) -> Float[np.ndarray, "candidate"]:
        count_t, sum_t, sumsq_t = self._time_finite_moments(target)
        block_count = target.shape[1] // block_size

        full_count = float(np.sum(count_t, dtype=np.float64))
        full_sum = float(np.sum(sum_t, dtype=np.float64))
        full_sumsq = float(np.sum(sumsq_t, dtype=np.float64))
        full_mean, full_sigma = self._moments_to_mean_sigma_scalar(
            full_count,
            full_sum,
            full_sumsq,
        )

        complete_time = block_count * block_size
        block_shape = (block_count, block_size)
        block_counts = count_t[:complete_time].reshape(block_shape).sum(axis=1)
        block_sums = sum_t[:complete_time].reshape(block_shape).sum(axis=1)
        block_sumsq = sumsq_t[:complete_time].reshape(block_shape).sum(axis=1)

        visible_count = full_count - block_counts
        visible_sum = full_sum - block_sums
        visible_sumsq = full_sumsq - block_sumsq
        visible_mean, visible_sigma = self._moments_to_mean_sigma_array(
            visible_count,
            visible_sum,
            visible_sumsq,
        )
        return self._score_visible_context(
            full_mean=full_mean,
            full_sigma=full_sigma,
            visible_mean=visible_mean,
            visible_sigma=visible_sigma,
        )

    def _compute_window_risk(
        self,
        target: Float[np.ndarray, "var time *feat"],
        mask_length: int,
    ) -> Float[np.ndarray, "candidate"]:
        count_t, sum_t, sumsq_t = self._time_finite_moments(target)

        full_count = float(np.sum(count_t, dtype=np.float64))
        full_sum = float(np.sum(sum_t, dtype=np.float64))
        full_sumsq = float(np.sum(sumsq_t, dtype=np.float64))
        full_mean, full_sigma = self._moments_to_mean_sigma_scalar(
            full_count,
            full_sum,
            full_sumsq,
        )

        window_count = self._window_sum(count_t, mask_length)
        window_sum = self._window_sum(sum_t, mask_length)
        window_sumsq = self._window_sum(sumsq_t, mask_length)
        visible_count = full_count - window_count
        visible_sum = full_sum - window_sum
        visible_sumsq = full_sumsq - window_sumsq
        visible_mean, visible_sigma = self._moments_to_mean_sigma_array(
            visible_count,
            visible_sum,
            visible_sumsq,
        )
        return self._score_visible_context(
            full_mean=full_mean,
            full_sigma=full_sigma,
            visible_mean=visible_mean,
            visible_sigma=visible_sigma,
        )

    def _score_visible_context(
        self,
        full_mean: float,
        full_sigma: float,
        visible_mean: Float[np.ndarray, "candidate"],
        visible_sigma: Float[np.ndarray, "candidate"],
    ) -> Float[np.ndarray, "candidate"]:
        full_sigma_safe = max(full_sigma, self.mims_eps)
        visible_sigma_safe = np.maximum(visible_sigma, self.mims_eps)
        scale_log_mismatch = np.abs(
            np.log(visible_sigma_safe) - np.log(full_sigma_safe)
        )
        sigma_mismatch_risk = -np.expm1(-scale_log_mismatch)

        mean_shift = np.abs(visible_mean - full_mean) / full_sigma_safe
        mean_shift = np.where(np.isfinite(mean_shift), mean_shift, np.inf)
        scaled_mean_shift = mean_shift / self.mims_mean_shift_mid
        mean_shift_risk = np.empty_like(scaled_mean_shift, dtype=np.float64)
        below_mid = scaled_mean_shift <= 1.0
        below_power = np.power(
            scaled_mean_shift[below_mid],
            self.mims_mean_shift_power,
        )
        mean_shift_risk[below_mid] = below_power / (1.0 + below_power)
        inverse_power = np.power(
            1.0 / scaled_mean_shift[~below_mid],
            self.mims_mean_shift_power,
        )
        mean_shift_risk[~below_mid] = 1.0 / (1.0 + inverse_power)

        risks = (
            self.mims_w_sigma * sigma_mismatch_risk
            + self.mims_w_mean * mean_shift_risk
        )
        return np.nan_to_num(risks, nan=1.0, posinf=1.0, neginf=0.0)

    @staticmethod
    def _time_finite_moments(
        target: Float[np.ndarray, "var time *feat"],
    ) -> tuple[
        Float[np.ndarray, "time"],
        Float[np.ndarray, "time"],
        Float[np.ndarray, "time"],
    ]:
        target64 = np.asarray(target, dtype=np.float64)
        finite = np.isfinite(target64)
        # Center before squaring to retain small variations on a large offset.
        center = target64.mean(where=finite) if finite.any() else 0.0
        values = np.subtract(target64, center, out=np.zeros_like(target64), where=finite)
        reduce_axes = tuple(axis for axis in range(values.ndim) if axis != 1)
        count_t = finite.sum(axis=reduce_axes, dtype=np.float64)
        sum_t = values.sum(axis=reduce_axes, dtype=np.float64)
        sumsq_t = np.square(values).sum(axis=reduce_axes, dtype=np.float64)
        return count_t, sum_t, sumsq_t

    @staticmethod
    def _moments_to_mean_sigma_scalar(
        count: float,
        total: float,
        total_sq: float,
    ) -> tuple[float, float]:
        if count <= 0:
            return 0.0, 0.0

        mean = total / count
        second_moment = total_sq / count
        variance = max(second_moment - mean * mean, 0.0)
        return mean, float(np.sqrt(variance))

    @staticmethod
    def _moments_to_mean_sigma_array(
        count: Float[np.ndarray, "candidate"],
        total: Float[np.ndarray, "candidate"],
        total_sq: Float[np.ndarray, "candidate"],
    ) -> tuple[
        Float[np.ndarray, "candidate"],
        Float[np.ndarray, "candidate"],
    ]:
        mean = np.divide(
            total,
            count,
            out=np.zeros_like(total, dtype=np.float64),
            where=count > 0,
        )
        second_moment = np.divide(
            total_sq,
            count,
            out=np.zeros_like(total_sq, dtype=np.float64),
            where=count > 0,
        )
        variance = np.maximum(second_moment - mean * mean, 0.0)
        return mean, np.sqrt(variance)

    @staticmethod
    def _window_sum(
        values: Float[np.ndarray, "time"],
        window: int,
    ) -> Float[np.ndarray, "candidate"]:
        prefix = np.empty(values.shape[0] + 1, dtype=np.float64)
        prefix[0] = 0.0
        np.cumsum(values, dtype=np.float64, out=prefix[1:])
        return prefix[window:] - prefix[:-window]

    def _weighted_sample_to_budget(
        self,
        risks: Float[np.ndarray, "candidate"],
        k: int,
    ) -> np.ndarray:
        candidate_count = risks.shape[0]
        if candidate_count == 0 or k <= 0:
            return np.asarray([], dtype=np.int64)

        safe_risks = np.nan_to_num(
            np.asarray(risks, dtype=np.float64), nan=1.0, posinf=1.0, neginf=0.0
        )
        remaining = np.arange(candidate_count)
        k = min(k, candidate_count)
        draws = []
        while k:
            # Recenter after exhausting representable weights. A large lambda
            # can otherwise turn the rest of the draw into uniform sampling.
            scores = safe_risks[remaining]
            with np.errstate(under="ignore", over="ignore"):
                weights = np.exp(-self.mims_lambda * (scores - scores.min()))
                probs = weights / weights.sum()
            count = min(k, np.count_nonzero(probs))
            draws.append(
                np.random.choice(remaining, size=count, replace=False, p=probs)
            )
            k -= count
            if k:
                remaining = remaining[probs == 0]
        return np.concatenate(draws)


@dataclass
class ExtendMask(CheckArrNDimMixin, CollectFuncMixin, Transformation):
    fields: tuple[str, ...]
    mask_field: str
    optional_fields: tuple[str, ...] = tuple()
    expected_ndim: int = 2

    def __call__(self, data_entry: dict[str, Any]) -> dict[str, Any]:
        target_mask: np.ndarray = data_entry[self.mask_field]
        aux_target_mask: list[np.ndarray] = self.collect_func_list(
            self._generate_target_mask,
            data_entry,
            self.fields,
            optional_fields=self.optional_fields,
        )
        data_entry[self.mask_field] = [target_mask] + aux_target_mask
        return data_entry

    def _generate_target_mask(
        self, data_entry: dict[str, Any], field: str
    ) -> np.ndarray:
        arr: np.ndarray = data_entry[field]
        self.check_ndim(field, arr, self.expected_ndim)
        var, time = arr.shape[:2]
        field_target_mask = np.zeros((var, time), dtype=bool)
        return field_target_mask
