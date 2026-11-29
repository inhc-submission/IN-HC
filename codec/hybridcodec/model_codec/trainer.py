################################################################################
#
# Copyright (c) 2024 Amphion. All Rights Reserved
#
################################################################################
"""IN-HC codec trainer: generator (HybridCodec) + discriminator, with semantic
distillation onto an SSL teacher."""

import os

import torch
import torch.nn as nn
import torch.nn.functional as F
from audiotools import AudioSignal
from easydict import EasyDict as edict

from hybridcodec.utils.base_trainer import BaseTrainer

from .loss import GANLoss, MelSpectrogramLoss, MultibandMelSpectrogramLoss

SAMPLE_RATE = 24000


class Trainer(BaseTrainer):
    """Losses per step:
      discriminator  GAN loss (multi-period + multi-band STFT discriminators)
      generator      15 x multi-scale mel + 1 x adversarial + 2 x feature matching
                     + VQ commitment (0.25) and codebook (1.0) losses of both quantizers
                     + lambda_distill x MSE(semantic codebook output, teacher features)
                     + 15 x low-band mel on the steps that bypass the acoustic quantizer
    """

    def __init__(self, args=None, cfg=None, **kwargs):
        super().__init__(args, cfg)
        torch.backends.cudnn.benchmark = True

        # The DDP-prepared discriminator (set by _accelerator_prepare), so that
        # its gradients are all-reduced across GPUs.
        self.gan_loss = GANLoss(self.discriminator)
        self.spec_loss = MelSpectrogramLoss(
            pow=2,
            mag_weight=1,
            log_weight=1,
            n_mels=[40, 80, 160, 320],
            window_lengths=[256, 512, 1024, 2048],
        )
        # low band (0-10% of the spectrum) only
        self.semantic_spec_loss = MultibandMelSpectrogramLoss(
            bands=[(0.0, 0.1)],
            band_weights=[1.0],
            loss_fn=nn.MSELoss(),
            pow=2,
            mag_weight=1,
            log_weight=1,
            n_mels=[80, 160, 320],
            window_lengths=[512, 1024, 2048],
        )

        self.teacher = self.cfg.semantic_teacher
        self.teacher.to(self.accelerator.device)
        self.model_module = getattr(self.model, "module", self.model)

    @torch.no_grad()
    @torch.autocast("cuda", dtype=torch.float16)
    def _teacher_features(self, input_features, attention_mask):
        """(B, T, ?) -> (B, T', C): teacher hidden state, fp16 autocast, not normalised."""
        return self.teacher.encode(input_features, attention_mask)

    def _extract_semantic_code(self, input_features, attention_mask):
        """(B, T, ?) -> (B, C, T') teacher features at the codec frame rate."""
        feat = self._teacher_features(input_features, attention_mask).transpose(1, 2)
        f = self.model_module.semantic_downsample_factor
        return F.avg_pool1d(feat, f, f)

    def _build_model(self):
        return edict(
            {
                "generator": self.cfg.model,
                "discriminator": self.cfg.discriminator_model,
            }
        )

    def _build_optimizer(self):
        return edict(
            {
                "optimizer_g": self.cfg.train.optimizer(
                    params=self.model.generator.parameters()
                ),
                "optimizer_d": self.cfg.train.optimizer(
                    params=self.model.discriminator.parameters()
                ),
            }
        )

    def _accelerator_prepare(self):
        (
            self.model,
            self.discriminator,
            self.optimizer,
            self.optimizer_d,
        ) = self.accelerator.prepare(
            self.model.generator,
            self.model.discriminator,
            self.optimizer.optimizer_g,
            self.optimizer.optimizer_d,
        )

    def _build_scheduler(self):
        return None  # BaseTrainer.get_lr sets the learning rate every step

    def _train_step(self, batch):
        """batch (see segment_dataset.collate_fn):
          speech          (B, T) waveform at 24 kHz
          input_features  (B, T16, ...) teacher input
          attention_mask  (B, T16) teacher attention mask
        """
        for k, v in batch.items():
            if isinstance(v, torch.Tensor):
                batch[k] = v.to(self.accelerator.device)
        x_wav = batch["speech"].float()[:, None, :]

        out, semantic = self.model(
            x_wav, bypass_quantize_rate=0.125, possibly_no_quantizer=False
        )
        generator_out = out.x

        # ---------- discriminator ----------
        disc_loss = self.gan_loss.discriminator_loss(generator_out, x_wav)
        self.optimizer_d.zero_grad()
        self.accelerator.backward(disc_loss)
        # Unscale before clipping (a no-op in fp32, the default); only this
        # optimizer, so the generator's grads are left alone.
        self.accelerator.unscale_gradients(optimizer=self.optimizer_d)
        torch.nn.utils.clip_grad_norm_(self.discriminator.parameters(), 1.0)
        self.optimizer_d.step()
        self.optimizer_d.zero_grad()

        # ---------- generator ----------
        # The generator loss runs the discriminator again; its gradients on the
        # discriminator are discarded, so they are not all-reduced. no_sync must
        # wrap the discriminator forward.
        with self.accelerator.no_sync(self.discriminator):
            adv_g_loss, feat_loss = self.gan_loss.generator_loss(generator_out, x_wav)
        spec_loss = self.spec_loss(
            AudioSignal(x_wav, SAMPLE_RATE), AudioSignal(generator_out, SAMPLE_RATE)
        )
        commitment_loss = out.penalty
        codebook_loss = out["vq/codebook_loss"]
        total_loss = (
            0.25 * commitment_loss
            + 1.0 * adv_g_loss
            + 2.0 * feat_loss
            + 15.0 * spec_loss
            + 1.0 * codebook_loss
        )
        total_loss += (
            self.cfg.lambda_semantic_commitment_loss * semantic["penalty"]
            + self.cfg.lambda_semantic_codebook_loss * semantic["vq/codebook_loss"]
        )
        metrics = {
            "semantic/semantic_commitment_loss": semantic["penalty"],
            "semantic/semantic_codebook_loss": semantic["vq/codebook_loss"],
        }
        if semantic["bypassed_quantize"]:
            metrics["semantic/spec_loss"] = spec_loss
            if self.cfg.add_semantic_spec_loss:
                semantic_spec_loss = 15.0 * self.semantic_spec_loss(
                    AudioSignal(x_wav, SAMPLE_RATE), AudioSignal(generator_out, SAMPLE_RATE)
                )
                total_loss += semantic_spec_loss
                metrics["semantic/semantic_spec_loss"] = semantic_spec_loss

        feat = self._extract_semantic_code(batch["input_features"], batch["attention_mask"])
        first_layer_quantized = semantic["first_layer_quantized"]
        distill_loss = F.mse_loss(feat, first_layer_quantized[..., : feat.shape[-1]])
        total_loss += distill_loss * self.cfg.lambda_distill_loss

        self.optimizer.zero_grad()
        self.accelerator.backward(total_loss)
        self.accelerator.unscale_gradients(optimizer=self.optimizer)
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        self.optimizer.step()

        metrics.update(
            {
                "commitment_loss": commitment_loss,
                "spec_loss": spec_loss,
                "feat_loss": feat_loss,
                "adv_g_loss": adv_g_loss,
                "total_loss": total_loss,
                "Train/Batch Size": x_wav.shape[0],
                "disc_loss": disc_loss.item(),
                "distill_loss": distill_loss,
            }
        )
        return None, metrics

    def _load_model(
        self,
        checkpoint_dir: str = None,
        checkpoint_path: str = None,
        resume_type: str = "",
    ):
        r"""Load model from checkpoint. If checkpoint_path is None, it will
        load the latest checkpoint in checkpoint_dir. If checkpoint_path is not
        None, it will load the checkpoint specified by checkpoint_path. **Only use this
        method after** ``accelerator.prepare()``.
        """
        if checkpoint_path is None:
            try:
                all_ckpts = os.listdir(checkpoint_dir)
                all_ckpts = filter(lambda x: x.startswith("epoch"), all_ckpts)
                ls = list(all_ckpts)
                ls.sort(
                    key=lambda x: int(x.split("_")[1].split("-")[-1]), reverse=True
                )
                ls = [os.path.join(checkpoint_dir, i) for i in ls]
                checkpoint_path = ls[0]
                self.logger.info("Resume from {}".format(checkpoint_path))
            except Exception as e:
                print(
                    "Failed to load checkpoint from {}, starting FROM SCRATCH...".format(
                        checkpoint_dir
                    )
                )
                return None

        if resume_type in ["resume", ""]:
            # Load everything: model weights, optimizer, scheduler and random
            # states. A load failure raises rather than continuing from scratch.
            # The optimizer/scheduler state pickles omegaconf nodes from cfg, and
            # torch >= 2.6 defaults `weights_only=True`, which rejects them. The
            # allowlist has to be populated BEFORE load_state: accelerate's loader
            # snapshots the current safe globals, adds its own, loads, then restores
            # the snapshot -- so entries added here are live for the whole load.
            import collections
            import typing

            import omegaconf
            from omegaconf.base import ContainerMetadata, Metadata
            from omegaconf.nodes import AnyNode, ValueNode

            torch.serialization.add_safe_globals(
                [
                    omegaconf.listconfig.ListConfig,
                    omegaconf.dictconfig.DictConfig,
                    ContainerMetadata,
                    Metadata,
                    AnyNode,
                    ValueNode,
                    typing.Any,
                    collections.defaultdict,
                    dict,
                    list,
                    int,
                    str,
                ]
            )
            self.accelerator.load_state(input_dir=checkpoint_path)

            # set epoch and step
            from pathlib import Path
            self.epoch = int(Path(checkpoint_path).name.split("_")[0].split("-")[-1])
            if hasattr(self.args, "reset_steps") and self.args.reset_steps:
                self.step = 0
            else:
                self.step = (
                    int(Path(checkpoint_path).name.split("_")[1].split("-")[-1]) + 1
                )
        elif resume_type == "finetune":
            # Initialise from released or trained weights and start a new run
            # (step 0, fresh optimizer and LR warm-up). `checkpoint_path` is a
            # directory holding the generator as model.safetensors -- the
            # released checkpoint (checkpoints/IN-HC or the Hugging Face repo)
            # or a training checkpoint. A training checkpoint also holds the
            # discriminator as model_1.safetensors (accelerate's naming); the
            # released checkpoint does not, so the discriminator then starts
            # from random weights.
            import safetensors.torch

            gen = os.path.join(checkpoint_path, "model.safetensors")
            if not os.path.isfile(gen):
                raise FileNotFoundError(f"no generator weights at {gen}")
            safetensors.torch.load_model(
                self.accelerator.unwrap_model(self.model), gen, strict=True
            )
            disc = os.path.join(checkpoint_path, "model_1.safetensors")
            if os.path.isfile(disc):
                safetensors.torch.load_model(
                    self.accelerator.unwrap_model(self.discriminator), disc, strict=True
                )
                self.logger.info(f"Fine-tuning from {gen} (+ discriminator {disc})")
            else:
                self.logger.info(
                    f"Fine-tuning from {gen}; no model_1.safetensors there, so the "
                    "discriminator starts from random weights"
                )
            self.step = 0
            self.epoch = 0
        else:
            raise ValueError("Resume_type must be `resume` or `finetune`.")

        return checkpoint_path

    def _test_step(self, batch):
        raise NotImplementedError

    @torch.inference_mode()
    def _valid_epoch(self):
        r"""Testing epoch. Should return average loss of a batch (sample) over
        one epoch. See ``train_loop`` for usage.
        """
        epoch_sum_loss = 0.0
        return epoch_sum_loss

    def _inference(self):
        pass

    def test_loop(self):
        return
