# Copyright (c) 2025 Amphion.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""
Launch codec training. There is no default config -- pass one explicitly, or use
run_train.sh, which maps an arm name onto its config (see arms.sh):

    DATA_DIR=<kaldi dir> D2VAQC_PATH=<teacher dir> bash run_train.sh train

or directly:

    accelerate launch train.py --config-name=inhc_train

Configs in hybridcodec/conf/:
    inhc_train.yaml      train IN-HC from scratch (the released checkpoint's configuration)
    inhc_finetune.yaml   fine-tune the released checkpoint on new data
"""
from omegaconf import DictConfig, OmegaConf
from typing import Optional
import hydra


def train(cfg):
    if hasattr(cfg.trainer, "trainer"):
        trainer = hydra.utils.instantiate(cfg.trainer.trainer)
    else:
        trainer = hydra.utils.instantiate(cfg.trainer)
    trainer._build_dataloader(hydra.utils.instantiate(cfg.data.dataloader))
    trainer.train_loop()


@hydra.main(version_base="1.3", config_path="./hybridcodec/conf", config_name=None)
def main(cfg: DictConfig) -> Optional[float]:
    # config_name=None means --config-name is mandatory; without it hydra hands
    # us an empty config, so fail with the usage text rather than an AttributeError.
    if not cfg:
        raise SystemExit(__doc__)
    train(cfg)


if __name__ == "__main__":
    main(None)
