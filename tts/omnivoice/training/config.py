#!/usr/bin/env python3
# Copyright    2026  Xiaomi Corp.        (authors:  Han Zhu)
#
# See ../../LICENSE for clarification regarding multiple authors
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

"""Training configuration dataclass.

Defines ``TrainingConfig``, a dataclass that holds all hyperparameters and paths
for training. Loaded from a JSON config file via ``TrainingConfig.from_json()``
in ``omnivoice.cli.train``.
"""

import json
from dataclasses import asdict, dataclass, field
from typing import List, Optional, Tuple


@dataclass
class TrainingConfig:
    # Key Paths
    output_dir: Optional[str] = None
    data_config: Optional[str] = None

    # Model Specific
    llm_name_or_path: str = "Qwen/Qwen3-0.6B"
    # Per-codebook vocab size, each entry being valid vocab size + 1 for the
    # mask token, which always occupies the LAST slot of its codebook (so the
    # mask id of codebook c is audio_codebook_sizes[c] - 1). Codebooks need not
    # be the same width: the default is 1 semantic codebook (16384 valid) plus
    # 11 acoustic codebooks (1024 valid each).
    audio_codebook_sizes: List[int] = field(
        default_factory=lambda: [16385] + [1025] * 11
    )
    num_audio_codebook: int = 12

    # Model Training Specific
    audio_codebook_weights: List[float | int] = field(
        default_factory=lambda: [10, 8, 8, 6, 6, 4, 4, 3, 3, 2, 2, 2]
    )
    drop_cond_ratio: float = 0.1
    prompt_ratio_range: Tuple[float, float] = field(default_factory=lambda: (0.0, 0.3))
    mask_ratio_range: Tuple[float, float] = field(default_factory=lambda: (0.0, 1.0))
    language_ratio: float = 0.8
    use_pinyin_ratio: float = 0.3
    instruct_ratio: float = 1.0
    only_instruct_ratio: float = 0.5

    # Init settings
    resume_from_checkpoint: Optional[str] = None
    init_from_checkpoint: Optional[str] = None

    # Audio codec of the training tokens, for models trained on IN-HC tokens: a
    # Hugging Face id or local directory of the IN-HC codec. Every saved
    # checkpoint gets a hybridcodec.json naming it, which is how
    # OmniVoice.from_pretrained knows to decode with IN-HC instead of the Higgs
    # Audio v2 tokenizer. Inherited from init_from_checkpoint's hybridcodec.json
    # when left unset. Leave null for Higgs-token training.
    hybridcodec: Optional[str] = None

    # LoRA (PEFT) Settings
    use_lora: bool = False
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_bias: str = "none"
    lora_target_modules: List[str] = field(
        default_factory=lambda: [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ]
    )
    # Non-LLM modules trained in full rather than via low-rank adapters,
    # since they are OmniVoice-specific audio I/O layers, not general LLM
    # knowledge, and are small relative to the LLM backbone.
    lora_modules_to_save: List[str] = field(
        default_factory=lambda: ["audio_embeddings", "audio_heads"]
    )

    # Training Hyperparams
    learning_rate: float = 1e-4
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    steps: int = 300000
    seed: int = 42
    lr_scheduler_type: str = "cosine"
    warmup_type: str = "ratio"
    warmup_ratio: float = 0.03
    warmup_steps: int = 2000

    # Data
    batch_tokens: int = 8192
    gradient_accumulation_steps: int = 1
    num_workers: int = 8

    # System
    mixed_precision: str = "bf16"
    allow_tf32: bool = True
    use_deepspeed: bool = False
    deepspeed_config: Optional[str] = None
    attn_implementation: str = "flex_attention"

    # Length-grouped batching (only used when attn_implementation != "flex_attention")
    max_sample_tokens: int = 2000
    min_sample_tokens: int = 50
    max_batch_size: int = 64

    # Logging
    # Experiment trackers passed to accelerate's `log_with`. Any of
    # "tensorboard", "wandb", or both; None/[] disables tracking.
    report_to: List[str] = field(default_factory=lambda: ["tensorboard"])
    # Only used when "wandb" is in report_to.
    wandb_project: str = "omnivoice"
    wandb_run_name: Optional[str] = None
    wandb_entity: Optional[str] = None
    logging_steps: int = 100
    eval_steps: int = 1000
    save_steps: int = 10000
    keep_last_n_checkpoints: int = -1

    @classmethod
    def from_json(cls, json_path: str):
        with open(json_path, "r") as f:
            cfg_dict = json.load(f)
        valid_keys = cls.__annotations__.keys()
        filtered_dict = {k: v for k, v in cfg_dict.items() if k in valid_keys}
        instance = cls(**filtered_dict)
        return instance

    def save_to_json(self, json_path: str):
        data = asdict(self)
        with open(json_path, "w") as f:
            json.dump(data, f, indent=4)
