#!/usr/bin/env bash
# Copyright (c) 2026 MiMS Contributors
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
exec python -m cli.train model=baseline model.mask_mode=block data=mini_pretrain "$@"
