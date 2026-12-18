# Copyright (c) 2026 MiMS Contributors
# SPDX-License-Identifier: Apache-2.0

from typing import Any, Optional

from uni2ts.loss.packed import PackedQuantileMAELoss
from uni2ts.transform import MiMSMaskedReconstruction

from .module import TSFMModule
from .pretrain import TSFMPretrain


class TSFMMiMSPretrain(TSFMPretrain):
    """Use MiMS to select reconstruction masks in the encoder training pipeline."""

    def __init__(
        self,
        min_patches: int,
        min_mask_ratio: float,
        max_mask_ratio: float,
        max_dim: int,
        num_training_steps: int,
        num_warmup_steps: int,
        module_kwargs: Optional[dict[str, Any]] = None,
        module: Optional[TSFMModule] = None,
        beta1: float = 0.9,
        beta2: float = 0.98,
        loss_func: Optional[PackedQuantileMAELoss] = None,
        lr: float = 1e-3,
        weight_decay: float = 1e-2,
        log_on_step: bool = False,
        mask_mode: str = "mix",
        max_block_size: int = 4,
        mims_lambda: float = 4.0,
        mims_eps: float = 1e-8,
        mims_w_sigma: float = 0.6,
        mims_w_mean: float = 0.4,
        mims_mean_shift_mid: float = 1.0,
        mims_mean_shift_power: float = 2.0,
        random_sign_flip_probability: float = 0.0,
    ) -> None:
        if loss_func is None:
            loss_func = PackedQuantileMAELoss()
        super().__init__(
            min_patches=min_patches,
            min_mask_ratio=min_mask_ratio,
            max_mask_ratio=max_mask_ratio,
            max_dim=max_dim,
            num_training_steps=num_training_steps,
            num_warmup_steps=num_warmup_steps,
            module_kwargs=module_kwargs,
            module=module,
            beta1=beta1,
            beta2=beta2,
            loss_func=loss_func,
            lr=lr,
            weight_decay=weight_decay,
            log_on_step=log_on_step,
            mask_mode=mask_mode,
            max_block_size=max_block_size,
            random_sign_flip_probability=random_sign_flip_probability,
        )
        self.save_hyperparameters(
            "mask_mode",
            "max_block_size",
            "mims_lambda",
            "mims_eps",
            "mims_w_sigma",
            "mims_w_mean",
            "mims_mean_shift_mid",
            "mims_mean_shift_power",
            "random_sign_flip_probability",
        )

    def _make_mask(self, **kwargs: Any) -> MiMSMaskedReconstruction:
        return MiMSMaskedReconstruction(
            **kwargs,
            mims_lambda=self.hparams.mims_lambda,
            mims_eps=self.hparams.mims_eps,
            mims_w_sigma=self.hparams.mims_w_sigma,
            mims_w_mean=self.hparams.mims_w_mean,
            mims_mean_shift_mid=self.hparams.mims_mean_shift_mid,
            mims_mean_shift_power=self.hparams.mims_mean_shift_power,
        )
