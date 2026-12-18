# Copyright (c) 2026 MiMS Contributors
# SPDX-License-Identifier: Apache-2.0

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from datasets import Dataset as HFDataset
from datasets import load_from_disk
from torch.utils.data import Dataset

from uni2ts.data.dataset import TimeSeriesDataset
from uni2ts.data.indexer import HuggingFaceDatasetIndexer
from uni2ts.transform import Identity, Transformation

from ._base import DatasetBuilder


@dataclass
class MiniPretrainDatasetBuilder(DatasetBuilder):
    """Load the repository-local representative pre-training dataset."""

    storage_path: Path = Path("data/pretrain_sample")
    dataset_name: str = "mini_pretrain"
    weight: float = 2.0

    def __post_init__(self) -> None:
        self.storage_path = Path(self.storage_path)
        if self.weight <= 0:
            raise ValueError("weight must be positive.")

    def load_dataset(
        self,
        transform_map: dict[str | type, Callable[..., Transformation]],
    ) -> Dataset:
        loaded = load_from_disk(str(self.storage_path))
        if not isinstance(loaded, HFDataset):
            raise TypeError(
                f"{self.storage_path} must contain a datasets.Dataset, "
                f"got {type(loaded).__name__}."
            )
        try:
            transform_factory: Any = transform_map[self.dataset_name]
        except KeyError:
            transform_factory = transform_map.get("default")
        transform = (
            transform_factory(dataset=self.dataset_name)
            if transform_factory is not None
            else Identity()
        )
        return TimeSeriesDataset(
            HuggingFaceDatasetIndexer(loaded),
            transform,
            dataset_weight=self.weight,
        )
