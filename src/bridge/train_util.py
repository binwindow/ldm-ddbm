import copy
import functools
import json
import os
import glob as glob_module
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel.distributed import DistributedDataParallel as DDP
from torch.optim import RAdam
from torchvision.utils import save_image

from src.utils import logger
from src.utils.fp16_util import MixedPrecisionTrainer
from src.bridge.nn import update_ema
from src.bridge.resample import LossAwareSampler, UniformSampler
from src.bridge.karras_diffusion import karras_sample, get_sigmas_karras
from src.utils.fp16_util import (
    get_param_groups_and_shapes,
    make_master_params,
    master_params_to_model_params,
)


INITIAL_LOG_LOSS_SCALE = 20.0


def _psnr(img1, img2):
    """Compute PSNR between two images in [-1,1]."""
    mse = F.mse_loss(img1, img2)
    if mse == 0:
        return float('inf')
    return 20 * torch.log10(2.0 / torch.sqrt(mse)).item()


def _ssim(img1, img2):
    """Simplified SSIM for validation monitoring."""
    img1 = img1.detach().cpu().numpy()
    img2 = img2.detach().cpu().numpy()
    C1 = (0.01 * 2) ** 2
    C2 = (0.03 * 2) ** 2
    mu1 = img1.mean(axis=(2, 3), keepdims=True)
    mu2 = img2.mean(axis=(2, 3), keepdims=True)
    sigma1_sq = ((img1 - mu1) ** 2).mean(axis=(2, 3))
    sigma2_sq = ((img2 - mu2) ** 2).mean(axis=(2, 3))
    sigma12 = ((img1 - mu1) * (img2 - mu2)).mean(axis=(2, 3))
    ssim_map = ((2 * mu1 * mu2 + C1) * (2 * sigma12 + C2)) / \
               ((mu1 ** 2 + mu2 ** 2 + C1) * (sigma1_sq + sigma2_sq + C2))
    return ssim_map.mean()


class TrainLoop:
    def __init__(
        self,
        *,
        model,
        diffusion_model,  # LatentBridgeDiffusion instance
        train_data,
        test_data,
        batch_size,
        microbatch,
        lr,
        ema_rate,
        log_interval,
        test_interval,
        save_interval,
        resume_checkpoint,
        workdir,
        use_fp16=False,
        fp16_scale_growth=1e-3,
        schedule_sampler=None,
        weight_decay=0.0,
        lr_anneal_steps=0,
        total_training_steps=10000000,
    ):
        self.model = model
        self.diffusion = diffusion_model  # LatentBridgeDiffusion
        self.data = train_data
        self.test_data = test_data
        self.image_size = model.image_size
        self.batch_size = batch_size
        self.microbatch = microbatch if microbatch > 0 else batch_size
        self.lr = lr
        self.ema_rate = (
            [ema_rate]
            if isinstance(ema_rate, float)
            else [float(x) for x in ema_rate.split(",")]
        )
        self.log_interval = log_interval
        self.workdir = Path(workdir)
        self.test_interval = test_interval
        self.save_interval = save_interval
        self.resume_checkpoint = resume_checkpoint
        self.use_fp16 = use_fp16
        self.fp16_scale_growth = fp16_scale_growth
        self.schedule_sampler = schedule_sampler or UniformSampler(diffusion_model.denoiser)
        self.weight_decay = weight_decay
        self.lr_anneal_steps = lr_anneal_steps
        self.total_training_steps = total_training_steps

        # Setup experiment directories
        self.ckpt_dir = self.workdir / 'ckpt'
        self.log_dir = self.workdir / 'log'
        self.sample_dir = self.workdir / 'samples'
        self.fig_dir = self.workdir / 'plt_fig'
        self.test_dir = self.workdir / 'test'
        for d in [self.ckpt_dir, self.log_dir, self.sample_dir, self.fig_dir, self.test_dir]:
            d.mkdir(parents=True, exist_ok=True)

        # Setup logger
        logger.configure(dir=str(self.log_dir))

        self.step = 0
        self.resume_step = 0
        self.global_batch = self.batch_size

        self.sync_cuda = torch.cuda.is_available()

        # Checkpoint tracking
        self.topk_ckpts = []  # List of (psnr, path) for top-k
        self.topk_max = 3

        self._load_and_sync_parameters()
        self.mp_trainer = MixedPrecisionTrainer(
            model=self.model,
            use_fp16=self.use_fp16,
            fp16_scale_growth=fp16_scale_growth,
        )

        # Collect trainable params from both UNet and (optionally) AE decoder
        opt_params = [{'params': self.mp_trainer.master_params}]
        if diffusion_model is not None:
            decoder_params = [p for p in diffusion_model.ae.decoder.parameters() if p.requires_grad]
            if decoder_params:
                opt_params.append({'params': decoder_params})
                decoder_n = sum(p.numel() for p in decoder_params)
                logger.log(f"Finetuning decoder: {decoder_n:,} params")
        self.opt = RAdam(opt_params, lr=self.lr, weight_decay=self.weight_decay)
        if self.resume_step:
            self._load_optimizer_state()
            self.ema_params = [
                self._load_ema_parameters(rate) for rate in self.ema_rate
            ]
        else:
            self.ema_params = [
                copy.deepcopy(self.mp_trainer.master_params)
                for _ in range(len(self.ema_rate))
            ]

        if torch.cuda.is_available() and dist.is_initialized():
            self.use_ddp = True
            self.ddp_model = DDP(
                self.model,
                device_ids=[self._get_device()],
                output_device=self._get_device(),
                broadcast_buffers=False,
                bucket_cap_mb=128,
                find_unused_parameters=False,
            )
        else:
            self.use_ddp = False
            self.ddp_model = self.model

        self.step = self.resume_step

        # Fixed validation batch
        self.val_batch = None
        self._prepare_val_batch()

    def _get_device(self):
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    def _load_and_sync_parameters(self):
        if self.resume_checkpoint and os.path.exists(self.resume_checkpoint):
            logger.log(f"loading model from checkpoint: {self.resume_checkpoint}...")
            sd = torch.load(self.resume_checkpoint, map_location='cpu', weights_only=False)
            # Check if it's a full checkpoint dict or just state_dict
            if isinstance(sd, dict) and 'model_state_dict' in sd:
                step = sd.get('step', 0)
                self.resume_step = step
                self.model.load_state_dict(sd['model_state_dict'])
                # Restore topk tracking
                if 'topk_list' in sd:
                    self._topk_list = sd['topk_list']
                logger.log(f'Resume step: {self.resume_step}')
            else:
                self.model.load_state_dict(sd)
                # Try to infer step from filename
                self.resume_step = self._parse_step_from_filename(self.resume_checkpoint)
        else:
            self.resume_step = 0

    def _load_ema_parameters(self, rate):
        ema_params = copy.deepcopy(self.mp_trainer.master_params)
        if self.resume_checkpoint and os.path.exists(self.resume_checkpoint):
            ema_path = self._get_ema_path(self.resume_checkpoint, rate)
            if ema_path and os.path.exists(ema_path):
                logger.log(f"loading EMA from checkpoint: {ema_path}...")
                state_dict = torch.load(ema_path, map_location='cpu', weights_only=False)
                ema_params = self.mp_trainer.state_dict_to_master_params(state_dict)
        return ema_params

    def _load_optimizer_state(self):
        if self.resume_checkpoint and os.path.exists(self.resume_checkpoint):
            opt_path = self._get_opt_path(self.resume_checkpoint)
            if opt_path and os.path.exists(opt_path):
                logger.log(f"loading optimizer state from checkpoint: {opt_path}")
                state_dict = torch.load(opt_path, map_location='cpu', weights_only=False)
                self.opt.load_state_dict(state_dict)

    def _parse_step_from_filename(self, filename):
        name = os.path.basename(filename)
        # Expect format: model_000050.pt or last.ckpt
        if name == 'last.ckpt':
            # Read from associated info
            return 0
        try:
            step_str = name.split('_')[-1].split('.')[0]
            return int(step_str)
        except (ValueError, IndexError):
            return 0

    def _get_ema_path(self, model_path, rate):
        base = os.path.dirname(model_path)
        step = self._parse_step_from_filename(model_path)
        return os.path.join(base, f"ema_{rate}_{step:06d}.pt") if step else None

    def _get_opt_path(self, model_path):
        base = os.path.dirname(model_path)
        step = self._parse_step_from_filename(model_path)
        return os.path.join(base, f"opt_{step:06d}.pt") if step else None

    def _prepare_val_batch(self):
        """Fetch a fixed validation batch."""
        if self.test_data is not None:
            try:
                batch = next(iter(self.test_data))
                self.val_batch = {
                    k: v.to(self._get_device()) if isinstance(v, torch.Tensor) else v
                    for k, v in batch.items()
                }
                logger.log(f"Validation batch prepared with {self.val_batch['x_0'].shape[0]} samples")
            except StopIteration:
                self.val_batch = None

    def run_loop(self):
        while self.step < self.total_training_steps:
            for batch in self.data:
                if self.step >= self.total_training_steps:
                    break

                took_step = self.run_step(batch)

                if took_step and self.step % self.log_interval == 0:
                    logs = logger.dumpkvs()
                    self._write_train_metrics(logs)

                if took_step and self.step % self.test_interval == 0:
                    self._run_validation()

                if took_step and self.step % self.save_interval == 0:
                    self.save()

    def run_step(self, batch):
        self.forward_backward(batch)
        took_step = self.mp_trainer.optimize(self.opt)
        if took_step:
            self.step += 1
            self._update_ema()
        self._anneal_lr()
        self.log_step()
        return took_step

    def forward_backward(self, batch):
        self.mp_trainer.zero_grad()
        batch = {k: v.to(self._get_device()) if isinstance(v, torch.Tensor) else v
                 for k, v in batch.items()}

        sigmas = self.schedule_sampler.sample(batch['x_0'].shape[0], self._get_device())

        if isinstance(sigmas, tuple):
            sigmas, weights = sigmas
        else:
            weights = torch.ones_like(sigmas)

        # Encode to latent and compute bridge loss
        with torch.no_grad():
            z_0 = self.diffusion.encode(batch['x_0'])
            z_T = self.diffusion.encode(batch['x_T'])

        model_kwargs = {'xT': z_T}
        compute_losses = functools.partial(
            self.diffusion.denoiser.training_bridge_losses,
            self.ddp_model,
            z_0,
            sigmas,
            model_kwargs=model_kwargs,
        )
        losses = compute_losses()

        loss = (losses["loss"] * weights).mean()
        self.mp_trainer.backward(loss)

        for k, v in losses.items():
            logger.logkv_mean(k, v.detach().mean().item())

    def _update_ema(self):
        for rate, params in zip(self.ema_rate, self.ema_params):
            update_ema(params, self.mp_trainer.master_params, rate=rate)

    def _anneal_lr(self):
        if not self.lr_anneal_steps:
            return
        frac_done = self.step / self.lr_anneal_steps
        lr = self.lr * (1 - frac_done)
        for param_group in self.opt.param_groups:
            param_group["lr"] = lr

    def log_step(self):
        logger.logkv("step", self.step)
        logger.logkv("samples", (self.step + 1) * self.global_batch)

    @torch.no_grad()
    def _run_validation(self):
        if self.val_batch is None:
            return

        logger.log(f"Running validation at step {self.step}...")

        self.model.eval()

        x_T = self.val_batch['x_T']
        x_0_gt = self.val_batch['x_0']

        # Encode degraded
        z_T = self.diffusion.encode(x_T)

        # Sample
        device = self._get_device()
        sigmas = get_sigmas_karras(
            40, self.diffusion.denoiser.sigma_min,
            self.diffusion.denoiser.sigma_max,
            self.diffusion.denoiser.rho, device
        )

        def denoiser_fn(x_t, sigma, x_T=None):
            _, denoised = self.diffusion.denoiser.denoise(
                self.ddp_model, x_t, sigma, xT=z_T
            )
            return denoised.clamp(-1, 1)

        z_0, _, _ = karras_sample(
            diffusion=self.diffusion.denoiser,
            model=self.ddp_model,
            x_T=z_T,
            x_0=None,
            steps=40,
            clip_denoised=True,
            device=device,
            sigma_min=self.diffusion.denoiser.sigma_min,
            sigma_max=self.diffusion.denoiser.sigma_max,
            rho=self.diffusion.denoiser.rho,
            sampler="heun",
            model_kwargs={'xT': z_T},
        )

        x_0_pred = self.diffusion.decode(z_0).clamp(-1, 1)

        # Compute PSNR and SSIM
        psnr_vals = []
        ssim_vals = []
        for i in range(x_0_pred.shape[0]):
            psnr_vals.append(_psnr(x_0_pred[i:i+1], x_0_gt[i:i+1]))
            ssim_vals.append(_ssim(x_0_pred[i:i+1], x_0_gt[i:i+1]))

        mean_psnr = np.mean(psnr_vals)
        mean_ssim = np.mean(ssim_vals)

        logger.logkv("val/psnr", mean_psnr)
        logger.logkv("val/ssim", mean_ssim)
        logger.log(f"  PSNR: {mean_psnr:.2f}, SSIM: {mean_ssim:.4f}")

        # Save grid: degrade | pred | gt (each row = 1 sample)
        n_vis = min(4, x_0_pred.shape[0])
        comparison = torch.cat([
            x_T[:n_vis].cpu(), x_0_pred[:n_vis].cpu(), x_0_gt[:n_vis].cpu()
        ], dim=0)
        save_image(comparison,
                   self.sample_dir / f"val_step_{self.step:06d}.png",
                   nrow=n_vis, padding=4,
                   normalize=True, value_range=(-1, 1))

        # Write validation metrics
        self._write_val_metrics({'step': self.step, 'psnr': float(mean_psnr), 'ssim': float(mean_ssim)})

        # Save top-k checkpoint
        self._save_topk(mean_psnr)

        self.model.train()

    @staticmethod
    def _to_json_safe(v):
        """Convert numpy/torch types to Python native for JSON serialization."""
        if isinstance(v, (np.floating, np.integer)):
            return v.item()
        if torch.is_tensor(v):
            return v.item() if v.numel() == 1 else v.tolist()
        return v

    def _write_train_metrics(self, logs):
        path = self.log_dir / 'train_metrics.jsonl'
        entry = {k: self._to_json_safe(v) for k, v in logs.items()}
        entry['step'] = self.step
        with open(path, 'a') as f:
            f.write(json.dumps(entry) + '\n')

    def _write_val_metrics(self, metrics):
        path = self.log_dir / 'val_metrics.jsonl'
        with open(path, 'a') as f:
            f.write(json.dumps({k: self._to_json_safe(v) for k, v in metrics.items()}) + '\n')

    def _save_topk(self, psnr):
        # Track topk entries: (psnr, step, filename)
        if not hasattr(self, '_topk_list'):
            self._topk_list = []

        self._topk_list.append((psnr, self.step, None))
        self._topk_list.sort(key=lambda x: x[0], reverse=True)

        # Remove files for entries that dropped out of topk
        for _, _, fn in self._topk_list[self.topk_max:]:
            if fn:
                os.remove(self.ckpt_dir / fn)
        self._topk_list = self._topk_list[:self.topk_max]

        # Save/re-rank: only the new entry (filename=None) gets saved
        w = self.mp_trainer.master_params_to_state_dict(self.mp_trainer.master_params)
        for i, (p, s, fn) in enumerate(self._topk_list):
            new_name = f"rank{i+1}_psnr_{p:.2f}_step_{s:06d}.pt"
            new_path = self.ckpt_dir / new_name
            if fn is None:
                torch.save(w, new_path)
                self._topk_list[i] = (p, s, new_name)
            elif fn != new_name:
                os.rename(self.ckpt_dir / fn, new_path)
                self._topk_list[i] = (p, s, new_name)

        # Update info
        ckpt_info = {'step': self.step, 'topk': [
            {'rank': i + 1, 'psnr': p, 'step': s}
            for i, (p, s, _) in enumerate(self._topk_list)
        ]}
        with open(self.ckpt_dir / 'checkpoint_info.json', 'w') as f:
            json.dump(ckpt_info, f, indent=2)

    def save(self):
        """Save checkpoint: model, EMA, optimizer in step subdirectory."""
        logger.log(f"saving checkpoint at step {self.step}...")

        step_dir = self.ckpt_dir / f"step_{self.step:06d}"
        step_dir.mkdir(parents=True, exist_ok=True)

        # Full checkpoint (model + optimizer + EMA)
        topk_list = getattr(self, '_topk_list', [])
        state = {
            'step': self.step,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.opt.state_dict(),
            'ema_params': self.ema_params,
            'topk_list': topk_list,
        }
        torch.save(state, step_dir / 'full.ckpt')

        # Also save as last.ckpt (for resume)
        torch.save(state, self.ckpt_dir / 'last.ckpt')

        logger.log(f"Checkpoint saved at step {self.step}")


def log_loss_dict(diffusion, ts, losses):
    for key, values in losses.items():
        logger.logkv_mean(key, values.mean().item())
        for sub_t, sub_loss in zip(ts.cpu().numpy(), values.detach().cpu().numpy()):
            quartile = int(4 * sub_t / diffusion.num_timesteps)
            logger.logkv_mean(f"{key}_q{quartile}", sub_loss)
