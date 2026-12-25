# Copyright 2026 The Pgx Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Usage: PYTHONPATH=. python examples/distill/train.py [key=value ...]"""
import pgx
from omegaconf import OmegaConf

from examples.distill.distill import Config, train_distill

if __name__ == "__main__":
    config = Config(**OmegaConf.to_container(OmegaConf.from_cli()))
    print(config)
    train_distill(pgx.make(config.env_id), config)
