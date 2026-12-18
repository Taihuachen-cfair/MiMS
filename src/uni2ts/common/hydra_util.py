# Copyright (c) 2026 MiMS Contributors (modifications and additions)
# Modified by the MiMS contributors for pretraining configuration resolvers.
# The following copyright covers portions adapted from Uni2TS.
#  Copyright (c) 2024, Salesforce, Inc.
#  SPDX-License-Identifier: Apache-2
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

import operator

from hydra.core.hydra_config import HydraConfig
from omegaconf import OmegaConf


def _output_dir() -> str:
    hydra = HydraConfig.get()
    # Config previews run before Hydra assigns a runtime directory.
    return OmegaConf.select(hydra, "runtime.output_dir") or hydra.run.dir


def initialize() -> None:
    """Register the resolvers used by the pretraining configuration."""
    if not OmegaConf.has_resolver("mul"):
        OmegaConf.register_new_resolver("mul", operator.mul)
    if not OmegaConf.has_resolver("mims_output_dir"):
        OmegaConf.register_new_resolver("mims_output_dir", _output_dir)
