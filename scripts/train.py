"""Train Latent Bridge Diffusion model."""
import argparse
import json
import os
import sys
from pathlib import Path

import torch

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.bridge.script_util import (
    model_and_diffusion_defaults,
    create_model_and_diffusion,
    args_to_dict,
    add_dict_to_argparser,
)
from src.bridge.resample import RealUniformSampler
from src.bridge.train_util import TrainLoop
from src.data.paired_dataset import create_dataloader
from src.models.diffusion import LatentBridgeDiffusion, create_kl_f8_ae, create_kl_f4_ae, create_kl_f16_ae, create_kl_f32_ae
from src.utils import logger


def main(args):
    # Setup experiment directory
    output_dir = Path(args.output_dir)
    exp_dir = output_dir / args.exp_name
    log_dir = exp_dir / 'log'
    ckpt_dir = exp_dir / 'ckpt'
    for d in [log_dir, ckpt_dir, exp_dir / 'samples', exp_dir / 'plt_fig', exp_dir / 'test']:
        d.mkdir(parents=True, exist_ok=True)

    # Setup logger
    logger.configure(dir=str(log_dir))

    # Save full config
    config = vars(args)
    with open(log_dir / 'config.json', 'w') as f:
        json.dump(config, f, indent=2, default=str)

    logger.log("=" * 60)
    logger.log("Latent Bridge Diffusion Training")
    logger.log("=" * 60)
    logger.log(f"Experiment: {args.exp_name}")

    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.log(f"Device: {device}")

    # Create UNet model
    logger.log("Creating UNet model...")
    model, denoiser_config = create_model_and_diffusion(
        **args_to_dict(args, model_and_diffusion_defaults().keys())
    )
    model.to(device)

    # Log model parameters
    n_params = sum(p.numel() for p in model.parameters())
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.log(f"UNet parameters: {n_params:,} (trainable: {n_trainable:,})")
    param_info = {'total_params': n_params, 'trainable_params': n_trainable}
    with open(log_dir / 'parameter.json', 'w') as f:
        json.dump(param_info, f, indent=2)

    # Create LatentBridgeDiffusion (contains frozen autoencoder)
    logger.log(f"Loading AutoencoderKL from: {args.ae_ckpt}")
    ae_fn = {'kl-f8': create_kl_f8_ae, 'kl-f4': create_kl_f4_ae, 'kl-f16': create_kl_f16_ae, 'kl-f32': create_kl_f32_ae}[args.ae_type]
    ae_config = ae_fn(ckpt_path=args.ae_ckpt, finetune_decoder=args.finetune_decoder)
    denoiser_config = {
        'sigma_data': args.sigma_data,
        'sigma_max': args.sigma_max,
        'sigma_min': args.sigma_min,
        'beta_d': args.beta_d,
        'beta_min': args.beta_min,
        'cov_xy': args.cov_xy,
        'rho': 7.0,
        'image_size': args.image_size,
        'weight_schedule': args.weight_schedule,
        'pred_mode': args.pred_mode,
        'loss_norm': 'l2',
    }
    diffusion_model = LatentBridgeDiffusion(
        ae_config=ae_config,
        denoiser_config=denoiser_config,
    )
    diffusion_model.to(device)

    # Verify autoencoder reconstruction
    logger.log("Verifying autoencoder reconstruction...")
    test_ae(diffusion_model, device)

    # Create data loaders
    logger.log(f"Loading data from: {args.data_dir}")
    # Dataset image size (256 for kl-f8 autoencoder) — separate from latent image_size
    input_size = 256
    train_loader = create_dataloader(
        root=args.data_dir,
        split='train',
        image_size=input_size,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        shuffle=True,
    )
    val_loader = create_dataloader(
        root=args.data_dir,
        split='val',
        image_size=input_size,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        shuffle=False,
        drop_last=False,
    )

    # Schedule sampler
    schedule_sampler = RealUniformSampler(diffusion_model.denoiser)

    # Handle resume
    resume_checkpoint = ""
    if args.resume:
        last_ckpt = ckpt_dir / 'last.ckpt'
        if last_ckpt.exists():
            resume_checkpoint = str(last_ckpt)
            logger.log(f"Resuming from checkpoint: {resume_checkpoint}")

    # Training loop
    logger.log("Starting training...")
    TrainLoop(
        model=model,
        diffusion_model=diffusion_model,
        train_data=train_loader,
        test_data=val_loader,
        batch_size=args.batch_size,
        microbatch=args.microbatch,
        lr=args.lr,
        ema_rate=args.ema_rate,
        log_interval=args.log_interval,
        test_interval=args.test_interval,
        save_interval=args.save_interval,
        resume_checkpoint=resume_checkpoint,
        workdir=str(exp_dir),
        use_fp16=args.use_fp16,
        fp16_scale_growth=args.fp16_scale_growth,
        schedule_sampler=schedule_sampler,
        weight_decay=args.weight_decay,
        lr_anneal_steps=args.lr_anneal_steps,
        total_training_steps=args.total_steps,
    ).run_loop()


@torch.no_grad()
def test_ae(diffusion_model, device):
    """Test autoencoder reconstruction quality."""
    x = torch.randn(2, 3, 256, 256).to(device)
    z = diffusion_model.encode(x)
    x_rec = diffusion_model.decode(z)
    mse = torch.nn.functional.mse_loss(x_rec, x)
    logger.log(f"  AE reconstruction MSE (random input): {mse.item():.6f} (should be small)")
    logger.log(f"  Latent shape: {z.shape}")


def create_argparser():
    defaults = dict(
        # Experiment
        exp_name="debug_test",
        output_dir="./outputs",
        data_dir="./source/dataset",
        ae_ckpt="./source/pretrained/kl-f8/autoencoder_kl.pt",
        finetune_decoder=False,
        ae_type="kl-f8",

        # Training
        batch_size=16,
        microbatch=-1,
        lr=1e-4,
        weight_decay=0.0,
        lr_anneal_steps=0,
        ema_rate="0.9999",
        total_steps=50000,
        log_interval=10,
        test_interval=5000,
        save_interval=5000,
        use_fp16=False,
        fp16_scale_growth=1e-3,
        num_workers=4,
        resume=False,
    )
    defaults.update(model_and_diffusion_defaults())
    parser = argparse.ArgumentParser()
    add_dict_to_argparser(parser, defaults)
    return parser


if __name__ == "__main__":
    args = create_argparser().parse_args()
    main(args)
