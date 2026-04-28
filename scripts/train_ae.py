"""Train AutoencoderKL with LPIPS + GAN losses."""
import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.models.autoencoder import AutoencoderKL
from src.data.ae_dataset import create_ae_dataloader
from src.bridge.train_ae_util import AETrainLoop
from src.utils import logger


def main(args):
    output_dir = Path(args.output_dir)
    exp_dir = output_dir / args.exp_name
    log_dir = exp_dir / 'log'
    ckpt_dir = exp_dir / 'ckpt'
    for d in [log_dir, ckpt_dir, exp_dir / 'samples', exp_dir / 'plt_fig']:
        d.mkdir(parents=True, exist_ok=True)

    logger.configure(dir=str(log_dir))

    # Save config
    config = vars(args)
    with open(log_dir / 'config.json', 'w') as f:
        json.dump(config, f, indent=2, default=str)

    logger.log("=" * 60)
    logger.log("AutoencoderKL Training with LPIPS + GAN")
    logger.log("=" * 60)
    logger.log(f"Experiment: {args.exp_name}")

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.log(f"Device: {device}")

    # Create AutoencoderKL
    logger.log("Creating AutoencoderKL...")
    ddconfig = {
        "double_z": True, "z_channels": 4, "resolution": 256,
        "in_channels": 3, "out_ch": 3, "ch": 128,
        "ch_mult": [1, 2, 4, 4], "num_res_blocks": 2,
        "attn_resolutions": [], "dropout": 0.0,
    }
    model = AutoencoderKL(
        ddconfig=ddconfig,
        lossconfig={"target": "torch.nn.Identity"},
        embed_dim=4,
        ckpt_path=args.ckpt_path,
    )
    model.to(device)
    model.train()

    n_params = sum(p.numel() for p in model.parameters())
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.log(f"AE parameters: {n_params:,} (trainable: {n_train:,})")
    with open(log_dir / 'parameter.json', 'w') as f:
        json.dump({'total_params': n_params, 'trainable_params': n_train}, f, indent=2)

    # Data loader
    logger.log(f"Loading data from: {args.data_dir}")
    train_loader = create_ae_dataloader(
        root=args.data_dir, split='train', image_size=256,
        batch_size=args.batch_size, num_workers=args.num_workers,
        shuffle=True,
    )

    # Loss config
    loss_config = {
        'disc_start': args.disc_start,
        'kl_weight': args.kl_weight,
        'pixelloss_weight': 1.0,
        'disc_num_layers': 3,
        'disc_in_channels': 3,
        'disc_factor': 1.0,
        'disc_weight': args.disc_weight,
        'perceptual_weight': args.perceptual_weight,
        'disc_loss': 'hinge',
    }

    # Resume
    resume_ckpt = ""
    if args.resume:
        last_ckpt = ckpt_dir / 'last.ckpt'
        if last_ckpt.exists():
            resume_ckpt = str(last_ckpt)
            logger.log(f"Resuming from: {resume_ckpt}")

    logger.log("Starting AE training...")
    AETrainLoop(
        model=model,
        loss_config=loss_config,
        train_data=train_loader,
        batch_size=args.batch_size,
        lr=args.lr,
        log_interval=args.log_interval,
        test_interval=args.test_interval,
        save_interval=args.save_interval,
        resume_checkpoint=resume_ckpt,
        workdir=str(exp_dir),
        total_steps=args.total_steps,
        disc_start=args.disc_start,
        grad_accum=args.grad_accum,
    ).run_loop()


def create_argparser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp_name", type=str, default="ae_test")
    parser.add_argument("--output_dir", type=str, default="./outputs")
    parser.add_argument("--data_dir", type=str, default="./source/dataset")
    parser.add_argument("--ckpt_path", type=str,
                        default="./source/pretrained/kl-f8/autoencoder_kl.pt")

    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=4.5e-6)
    parser.add_argument("--total_steps", type=int, default=100000)
    parser.add_argument("--log_interval", type=int, default=50)
    parser.add_argument("--test_interval", type=int, default=5000)
    parser.add_argument("--save_interval", type=int, default=5000)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--resume", type=lambda x: x.lower() == 'true', default=False)

    parser.add_argument("--disc_start", type=int, default=5000)
    parser.add_argument("--grad_accum", type=int, default=1)
    parser.add_argument("--kl_weight", type=float, default=1e-6)
    parser.add_argument("--disc_weight", type=float, default=0.5)
    parser.add_argument("--perceptual_weight", type=float, default=1.0)
    return parser


if __name__ == "__main__":
    args = create_argparser().parse_args()
    main(args)
