# Copyright (c) 2026 MiMS Contributors (modifications and additions)
# Modified by the MiMS contributors for checkpoint resolution and training configuration.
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

from pathlib import Path
from typing import Callable, Optional, cast

import hydra
import lightning as L
import torch
from hydra.core.hydra_config import HydraConfig
from hydra.utils import instantiate
from omegaconf import DictConfig
from torch.utils.data import Dataset, DistributedSampler

from uni2ts.common import hydra_util
from uni2ts.common.torch_util import configure_tf32
from uni2ts.data.loader import DataLoader

hydra_util.initialize()


def resolve_ckpt_path(ckpt_path: Optional[str]) -> Optional[str]:
    if ckpt_path == "last":
        return str(
            Path(HydraConfig.get().runtime.output_dir) / "checkpoints" / "last.ckpt"
        )
    return ckpt_path


def configure_cuda_precision(tf32: bool, precision: int | str) -> None:
    precision_name = str(precision)
    if tf32 and precision_name not in {"32", "32-true"}:
        raise ValueError(
            "TF32 can only be enabled with FP32 trainer precision, "
            f"but got precision={precision!r}."
        )

    configure_tf32(tf32)

    if (
        precision_name == "bf16-mixed"
        and torch.cuda.is_available()
        and not torch.cuda.is_bf16_supported()
    ):
        raise RuntimeError("The selected CUDA device does not support BF16.")


class DataModule(L.LightningDataModule):
    def __init__(
        self,
        cfg: DictConfig,
        train_dataset: Dataset,
    ):
        super().__init__()
        self.cfg: DictConfig = cfg
        self.train_dataset: Dataset = train_dataset

    # Set by Lightning when trainer.fit() is called
    trainer: Optional[L.Trainer] = None

    @property
    def _trainer(self) -> L.Trainer:
        """Type-narrowed trainer reference."""
        return cast(L.Trainer, self.trainer)

    @staticmethod
    def get_dataloader(
        dataset: Dataset,
        dataloader_func: Callable[..., DataLoader],
        shuffle: bool,
        world_size: int,
        batch_size: int,
        num_batches_per_epoch: Optional[int] = None,
    ) -> DataLoader:
        sampler = (
            DistributedSampler(
                dataset,
                num_replicas=None,
                rank=None,
                shuffle=shuffle,
                seed=0,
                drop_last=False,
            )
            if world_size > 1
            else None
        )
        return dataloader_func(
            dataset=dataset,
            shuffle=shuffle if sampler is None else None,
            sampler=sampler,
            batch_size=batch_size,
            num_batches_per_epoch=num_batches_per_epoch,
        )

    def train_dataloader(self) -> DataLoader:
        model = self._trainer.lightning_module
        loader_factory = instantiate(
            self.cfg.train_dataloader,
            _partial_=True,
            _convert_="all",
            collate_fn={
                "seq_fields": model.seq_fields,
                "pad_func_map": model.pad_func_map,
            },
        )
        return self.get_dataloader(
            self.train_dataset,
            loader_factory,
            self.cfg.train_dataloader.shuffle,
            self._trainer.world_size,
            self.train_batch_size,
            num_batches_per_epoch=self.train_num_batches_per_epoch,
        )

    @property
    def train_batch_size(self) -> int:
        batch_size = self.cfg.train_dataloader.batch_size
        divisor = self._trainer.world_size * self._trainer.accumulate_grad_batches
        if batch_size <= 0 or batch_size % divisor:
            raise ValueError(
                f"Global batch size must be positive and divisible by {divisor} "
                "(world size times gradient accumulation)."
            )
        return batch_size // divisor

    @property
    def train_num_batches_per_epoch(self) -> int:
        return (
            self.cfg.train_dataloader.num_batches_per_epoch
            * self._trainer.accumulate_grad_batches
        )


@hydra.main(version_base="1.3", config_path="conf/pretrain", config_name="default")
def main(cfg: DictConfig):
    configure_cuda_precision(bool(cfg.tf32), cfg.trainer.precision)

    L.seed_everything(cfg.seed, workers=True)
    model: L.LightningModule = instantiate(cfg.model, _convert_="all")

    if cfg.compile:
        model.module.compile(mode=cfg.compile)
    trainer: L.Trainer = instantiate(cfg.trainer)
    train_dataset: Dataset = instantiate(cfg.data).load_dataset(
        model.train_transform_map
    )

    ckpt_path = resolve_ckpt_path(cfg.ckpt_path)

    trainer.fit(
        model,
        datamodule=DataModule(cfg, train_dataset),
        ckpt_path=ckpt_path,
    )


if __name__ == "__main__":
    main()
