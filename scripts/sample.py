"""Sample from a trained Latent Bridge Diffusion model."""
import argparse
import sys
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms
from torchvision.utils import save_image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.bridge.script_util import create_model_and_diffusion
from src.models.diffusion import LatentBridgeDiffusion, create_kl_f8_ae


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp_name", type=str, required=True, help="Experiment name")
    parser.add_argument("--output_dir", type=str, default="./outputs")
    parser.add_argument("--ckpt", type=str, default=None,
                        help="Checkpoint path (default: outputs/<exp_name>/ckpt/last.ckpt)")
    parser.add_argument("--input", type=str, default=None,
                        help="Single input image path")
    parser.add_argument("--input_dir", type=str, default=None,
                        help="Input directory with degrade images")
    parser.add_argument("--output", type=str, default=None,
                        help="Output path (for single image)")
    parser.add_argument("--steps", type=int, default=40, help="Sampling steps")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')

    # Determine checkpoint path
    if args.ckpt:
        ckpt_path = args.ckpt
    else:
        ckpt_path = Path(args.output_dir) / args.exp_name / 'ckpt' / 'last.ckpt'

    if not Path(ckpt_path).exists():
        print(f"Checkpoint not found: {ckpt_path}")
        return

    # Load config
    config_path = Path(args.output_dir) / args.exp_name / 'log' / 'config.json'
    if config_path.exists():
        import json
        with open(config_path) as f:
            config = json.load(f)
    else:
        config = {}

    print(f"Loading model from {ckpt_path}...")

    # Create UNet model
    model, _ = create_model_and_diffusion(
        image_size=config.get('image_size', 32),
        in_channels=config.get('in_channels', 4),
        class_cond=config.get('class_cond', False),
        learn_sigma=config.get('learn_sigma', False),
        num_channels=config.get('num_channels', 128),
        num_res_blocks=config.get('num_res_blocks', 2),
        channel_mult=config.get('channel_mult', ''),
        num_heads=config.get('num_heads', 4),
        num_head_channels=config.get('num_head_channels', -1),
        num_heads_upsample=config.get('num_heads_upsample', -1),
        attention_resolutions=config.get('attention_resolutions', '32,16,8'),
        dropout=config.get('dropout', 0.0),
        use_checkpoint=config.get('use_checkpoint', False),
        use_scale_shift_norm=config.get('use_scale_shift_norm', True),
        resblock_updown=config.get('resblock_updown', False),
        use_fp16=config.get('use_fp16', False),
        use_new_attention_order=config.get('use_new_attention_order', False),
        attention_type=config.get('attention_type', 'flash'),
        condition_mode=config.get('condition_mode', 'concat'),
        pred_mode=config.get('pred_mode', 'vp'),
        weight_schedule=config.get('weight_schedule', 'karras'),
        sigma_data=config.get('sigma_data', 0.5),
        sigma_min=config.get('sigma_min', 0.0001),
        sigma_max=config.get('sigma_max', 1.0),
        beta_d=config.get('beta_d', 2),
        beta_min=config.get('beta_min', 0.1),
        cov_xy=config.get('cov_xy', 0.0),
    )
    model.to(device)

    # Load checkpoint
    sd = torch.load(ckpt_path, map_location='cpu')
    if isinstance(sd, dict) and 'model_state_dict' in sd:
        model.load_state_dict(sd['model_state_dict'])
    else:
        model.load_state_dict(sd)
    print("Model loaded.")

    # Create LatentBridgeDiffusion
    ae_config = create_kl_f8_ae(ckpt_path=config.get('ae_ckpt', './source/pretrained/kl-f8/model.ckpt'))
    denoiser_config = {
        'sigma_data': config.get('sigma_data', 0.5),
        'sigma_max': config.get('sigma_max', 1.0),
        'sigma_min': config.get('sigma_min', 0.0001),
        'beta_d': config.get('beta_d', 2),
        'beta_min': config.get('beta_min', 0.1),
        'cov_xy': config.get('cov_xy', 0.0),
        'rho': 7.0,
        'image_size': config.get('image_size', 32),
        'weight_schedule': config.get('weight_schedule', 'karras'),
        'pred_mode': config.get('pred_mode', 'vp'),
        'loss_norm': 'l2',
    }
    diffusion = LatentBridgeDiffusion(ae_config=ae_config, denoiser_config=denoiser_config)
    diffusion.to(device)
    diffusion.eval()

    # Image transform
    transform = transforms.Compose([
        transforms.Resize(256, interpolation=transforms.InterpolationMode.BICUBIC, antialias=True),
        transforms.CenterCrop(256),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])

    if args.input:
        # Single image
        img = Image.open(args.input).convert('RGB')
        x_T = transform(img).unsqueeze(0).to(device)
        x_0 = diffusion.sample(model, x_T, steps=args.steps, device=device)

        output_path = args.output or f"restored_{Path(args.input).name}"
        save_image(torch.cat([x_T.cpu(), x_0.cpu()], dim=0), output_path,
                   nrow=1, normalize=True, value_range=(-1, 1))
        print(f"Saved to {output_path}")

    elif args.input_dir:
        # Directory of images
        input_dir = Path(args.input_dir)
        output_dir = Path(args.output) if args.output else input_dir.parent / 'restored'
        output_dir.mkdir(parents=True, exist_ok=True)

        image_paths = list(input_dir.glob("*.jpg")) + list(input_dir.glob("*.png"))
        print(f"Found {len(image_paths)} images")

        for img_path in image_paths:
            img = Image.open(img_path).convert('RGB')
            x_T = transform(img).unsqueeze(0).to(device)
            x_0 = diffusion.sample(model, x_T, steps=args.steps, device=device)
            save_image(x_0, output_dir / img_path.name, normalize=True, value_range=(-1, 1))

        print(f"Restored images saved to {output_dir}")
    else:
        print("Please specify --input or --input_dir")


if __name__ == "__main__":
    main()
