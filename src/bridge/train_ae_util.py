"""Autoencoder training loop — adapted from LDM.

Uses dual optimizers (Generator/AE + Discriminator), EMA, and LPIPS+GAN losses.
"""
import json
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torchvision.utils import save_image

from src.utils import logger
from src.modules.ema import LitEma
from src.modules.losses.perceptual_loss import LPIPSWithDiscriminator


class AETrainLoop:
    def __init__(
        self,
        *,
        model,          # AutoencoderKL
        loss_config,    # LPIPSWithDiscriminator config dict
        train_data,
        batch_size,
        lr,
        log_interval,
        test_interval,
        save_interval,
        resume_checkpoint,
        workdir,
        total_steps=100000,
        disc_start=5000,
        grad_accum=1,
    ):
        self.model = model
        self.data = train_data
        self.batch_size = batch_size
        self.lr = lr
        self.log_interval = log_interval
        self.test_interval = test_interval
        self.save_interval = save_interval
        self.resume_checkpoint = resume_checkpoint
        self.workdir = Path(workdir)
        self.total_steps = total_steps
        self.disc_start = disc_start
        self.grad_accum = grad_accum

        # Setup directories
        self.ckpt_dir = self.workdir / 'ckpt'
        self.log_dir = self.workdir / 'log'
        self.sample_dir = self.workdir / 'samples'
        self.fig_dir = self.workdir / 'plt_fig'
        for d in [self.ckpt_dir, self.log_dir, self.sample_dir, self.fig_dir]:
            d.mkdir(parents=True, exist_ok=True)

        logger.configure(dir=str(self.log_dir))

        # Loss module
        self.loss = LPIPSWithDiscriminator(**loss_config)

        # Optimizers
        opt_ae_params = (list(self.model.encoder.parameters()) +
                         list(self.model.decoder.parameters()) +
                         list(self.model.quant_conv.parameters()) +
                         list(self.model.post_quant_conv.parameters()))
        self.opt_ae = torch.optim.Adam(opt_ae_params, lr=lr, betas=(0.5, 0.9))

        self.opt_disc = torch.optim.Adam(
            self.loss.discriminator.parameters(), lr=lr, betas=(0.5, 0.9)
        )

        # EMA
        self.use_ema = True
        if self.use_ema:
            self.model_ema = LitEma(self.model, decay=0.9999)

        self.step = 0
        self._prepare_test_batch()

    def _prepare_test_batch(self):
        """Pick a few fixed images for visualization."""
        try:
            batch = []
            for i, x in enumerate(self.data):
                if i >= 4:
                    break
                batch.append(x[i:i+1] if len(x.shape) == 4 else x)
            self.test_batch = torch.cat(batch[:4], dim=0)
        except Exception:
            self.test_batch = None

    def run_loop(self):
        device = next(self.model.parameters()).device
        self.loss = self.loss.to(device)

        # Run a test reconstruction before training starts
        logger.log("Initial reconstruction test (pretrained AE)...")
        self._run_test()
        logger.log("Starting training...")

        opt_idx = 0  # Alternate between AE (0) and Disc (1)
        accum_counter = 0  # Gradient accumulation counter
        last_gen_log = {}
        last_disc_log = {}

        while self.step < self.total_steps:
            for x in self.data:
                if self.step >= self.total_steps:
                    break

                x = x.to(device)
                x_rec, posterior = self.model(x)

                if opt_idx == 0:
                    loss, log_dict = self.loss(
                        x, x_rec, posterior, optimizer_idx=0,
                        global_step=self.step, last_layer=self.model.get_last_layer(),
                        split="train"
                    )
                    last_gen_log = log_dict
                    (loss / self.grad_accum).backward()
                    accum_counter += 1

                    if accum_counter >= self.grad_accum:
                        self.opt_ae.step()
                        self.opt_ae.zero_grad()
                        if self.use_ema:
                            self.model_ema(self.model)
                else:
                    disc_loss, log_dict = self.loss(
                        x, x_rec, posterior, optimizer_idx=1,
                        global_step=self.step, split="train"
                    )
                    last_disc_log = log_dict
                    (disc_loss / self.grad_accum).backward()
                    accum_counter += 1

                    if accum_counter >= self.grad_accum:
                        self.opt_disc.step()
                        self.opt_disc.zero_grad()

                # Reset accumulation counter per optimizer switch
                if accum_counter >= self.grad_accum:
                    accum_counter = 0

                opt_idx = (opt_idx + 1) % 2
                self.step += 1

                # Periodic logging and actions (per optimizer step = after grad_accum iterations)
                if self.step % self.log_interval == 0:
                    merged = {**last_gen_log, **last_disc_log}
                    for k, v in merged.items():
                        if isinstance(v, torch.Tensor):
                            logger.logkv(k, v.item() if v.numel() == 1 else v.mean().item())
                    logger.logkv("step", self.step)
                    logs = logger.dumpkvs()
                    self._write_metrics(merged)

                if self.step % self.test_interval == 0:
                    self._run_test()

                if self.step % self.save_interval == 0:
                    self.save()

    @torch.no_grad()
    def _run_test(self):
        if self.test_batch is None:
            return

        device = next(self.model.parameters()).device
        x = self.test_batch.to(device)

        x_rec, _ = self.model(x)
        comparison = torch.cat([x.cpu(), x_rec.cpu()], dim=0)
        save_image(
            comparison,
            self.sample_dir / f"recon_step_{self.step:06d}.png",
            nrow=x.shape[0], padding=4,
            normalize=True, value_range=(-1, 1),
        )
        logger.log(f"  Saved reconstruction sample at step {self.step}")

    def _to_json_safe(self, v):
        if isinstance(v, (np.floating, np.integer)):
            return v.item()
        if isinstance(v, torch.Tensor):
            return v.item() if v.numel() == 1 else v.tolist()
        return v

    def _write_metrics(self, log_dict):
        path = self.log_dir / 'train_metrics.jsonl'
        entry = {k.split('/')[-1]: self._to_json_safe(v) for k, v in log_dict.items()}
        entry['step'] = self.step
        with open(path, 'a') as f:
            f.write(json.dumps(entry) + '\n')

    def save(self):
        logger.log(f"Saving checkpoint at step {self.step}...")
        state = {
            'step': self.step,
            'model_state_dict': self.model.state_dict(),
            'opt_ae_state_dict': self.opt_ae.state_dict(),
            'opt_disc_state_dict': self.opt_disc.state_dict(),
        }
        torch.save(state, self.ckpt_dir / 'last.ckpt')

        # Save plain state_dict for bridge training
        torch.save(self.model.state_dict(),
                   self.ckpt_dir / 'autoencoder_kl_doc.pt')
        logger.log(f"AE checkpoint saved at step {self.step}")
