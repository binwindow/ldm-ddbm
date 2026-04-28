import torch
import torch.nn as nn
from src.models.autoencoder import AutoencoderKL
from src.bridge.karras_diffusion import KarrasDenoiser, karras_sample, get_sigmas_karras


class LatentBridgeDiffusion(nn.Module):
    """Latent Bridge Diffusion model.

    Combines AutoencoderKL (image ↔ latent) with KarrasDenoiser (bridge diffusion in latent space).
    """

    def __init__(self, ae_config, denoiser_config):
        super().__init__()
        # AutoencoderKL (pretrained, frozen)
        self.ae = AutoencoderKL(
            ddconfig=ae_config['ddconfig'],
            lossconfig=ae_config['lossconfig'],
            embed_dim=ae_config['embed_dim'],
            ckpt_path=ae_config.get('ckpt_path', None),
        )

        # Scale factor (kl-f8 standard value)
        self.scale_factor = ae_config.get('scale_factor', 1.0)

        # Freeze autoencoder (optionally finetune decoder)
        finetune_decoder = ae_config.get('finetune_decoder', False)
        for param in self.ae.parameters():
            param.requires_grad = False
        if finetune_decoder:
            for param in self.ae.decoder.parameters():
                param.requires_grad = True

        # Karras denoiser (bridge diffusion)
        self.denoiser = KarrasDenoiser(
            sigma_data=denoiser_config.get('sigma_data', 0.5),
            sigma_max=denoiser_config.get('sigma_max', 1.0),
            sigma_min=denoiser_config.get('sigma_min', 0.0001),
            beta_d=denoiser_config.get('beta_d', 2),
            beta_min=denoiser_config.get('beta_min', 0.1),
            cov_xy=denoiser_config.get('cov_xy', 0.0),
            rho=denoiser_config.get('rho', 7.0),
            image_size=denoiser_config.get('image_size', 32),
            weight_schedule=denoiser_config.get('weight_schedule', 'karras'),
            pred_mode=denoiser_config.get('pred_mode', 'vp'),
            loss_norm=denoiser_config.get('loss_norm', 'l2'),
        )

    def encode(self, x):
        """Encode image to latent: x ∈ [-1,1] → z."""
        posterior = self.ae.encode(x)
        z = posterior.sample()
        return self.scale_factor * z

    def decode(self, z):
        """Decode latent to image: z → x ∈ [-1,1]."""
        z = 1. / self.scale_factor * z
        return self.ae.decode(z)

    def forward(self, batch, model, sigmas, model_kwargs=None):
        """Training step: encode → bridge loss."""
        x_0 = batch['x_0']   # clear image
        x_T = batch['x_T']   # degraded image

        # Encode to latent space
        with torch.no_grad():
            z_0 = self.encode(x_0)
            z_T = self.encode(x_T)

        if model_kwargs is None:
            model_kwargs = {}
        model_kwargs['xT'] = z_T

        # Bridge diffusion loss in latent space
        terms = self.denoiser.training_bridge_losses(
            model=model,
            x_start=z_0,
            sigmas=sigmas,
            model_kwargs=model_kwargs,
        )
        return terms

    @torch.no_grad()
    def sample(self, model, x_T_img, steps=40, device='cuda'):
        """Sample from degraded image to restored image.

        Args:
            model: UNet model
            x_T_img: degraded image tensor [B, 3, H, W] in [-1, 1]
            steps: number of sampling steps
            device: device
        Returns:
            restored images [B, 3, H, W] in [-1, 1]
        """
        # Encode degraded image to latent
        z_T = self.encode(x_T_img.to(device))

        # Sample in latent space (reverse bridge)
        sigmas = get_sigmas_karras(steps, self.denoiser.sigma_min,
                                    self.denoiser.sigma_max, self.denoiser.rho, device=device)

        def denoiser_fn(x_t, sigma, x_T=None):
            _, denoised = self.denoiser.denoise(model, x_t, sigma, xT=z_T)
            return denoised.clamp(-1, 1)

        z_0, path, nfe = karras_sample(
            diffusion=self.denoiser,
            model=model,
            x_T=z_T,
            x_0=None,
            steps=steps,
            clip_denoised=True,
            device=device,
            sigma_min=self.denoiser.sigma_min,
            sigma_max=self.denoiser.sigma_max,
            rho=self.denoiser.rho,
            sampler="heun",
            model_kwargs={'xT': z_T},
        )

        # Decode to image space
        x_0 = self.decode(z_0)
        return x_0.clamp(-1, 1)


def create_kl_f8_ae(ckpt_path=None, finetune_decoder=False):
    """Create AutoencoderKL with kl-f8 configuration."""
    ddconfig = {
        "double_z": True,
        "z_channels": 4,
        "resolution": 256,
        "in_channels": 3,
        "out_ch": 3,
        "ch": 128,
        "ch_mult": [1, 2, 4, 4],
        "num_res_blocks": 2,
        "attn_resolutions": [],
        "dropout": 0.0,
    }
    ae_config = {
        'ddconfig': ddconfig,
        'lossconfig': {"target": "torch.nn.Identity"},
        'embed_dim': 4,
        'scale_factor': 0.18215,
    }
    if ckpt_path:
        ae_config['ckpt_path'] = ckpt_path
    if finetune_decoder:
        ae_config['finetune_decoder'] = True
    return ae_config


def create_kl_f4_ae(ckpt_path=None, finetune_decoder=False):
    """Create AutoencoderKL with kl-f4 configuration (64x64 latent)."""
    ddconfig = {
        "double_z": True,
        "z_channels": 3,
        "resolution": 256,
        "in_channels": 3,
        "out_ch": 3,
        "ch": 128,
        "ch_mult": [1, 2, 4],
        "num_res_blocks": 2,
        "attn_resolutions": [],
        "dropout": 0.0,
    }
    ae_config = {
        'ddconfig': ddconfig,
        'lossconfig': {"target": "torch.nn.Identity"},
        'embed_dim': 3,
        'scale_factor': 0.18215,
    }
    if ckpt_path:
        ae_config['ckpt_path'] = ckpt_path
    if finetune_decoder:
        ae_config['finetune_decoder'] = True
    return ae_config


def create_kl_f16_ae(ckpt_path=None, finetune_decoder=False):
    """Create AutoencoderKL with kl-f16 configuration (16x16 latent, f=16)."""
    ddconfig = {
        "double_z": True,
        "z_channels": 16,
        "resolution": 256,
        "in_channels": 3,
        "out_ch": 3,
        "ch": 128,
        "ch_mult": [1, 1, 2, 2, 4],
        "num_res_blocks": 2,
        "attn_resolutions": [16],
        "dropout": 0.0,
    }
    ae_config = {
        'ddconfig': ddconfig,
        'lossconfig': {"target": "torch.nn.Identity"},
        'embed_dim': 16,
        'scale_factor': 0.18215,
    }
    if ckpt_path:
        ae_config['ckpt_path'] = ckpt_path
    if finetune_decoder:
        ae_config['finetune_decoder'] = True
    return ae_config


def create_kl_f32_ae(ckpt_path=None, finetune_decoder=False):
    """Create AutoencoderKL with kl-f32 configuration (8x8 latent, f=32)."""
    ddconfig = {
        "double_z": True,
        "z_channels": 64,
        "resolution": 256,
        "in_channels": 3,
        "out_ch": 3,
        "ch": 128,
        "ch_mult": [1, 1, 2, 2, 4, 4],
        "num_res_blocks": 2,
        "attn_resolutions": [16, 8],
        "dropout": 0.0,
    }
    ae_config = {
        'ddconfig': ddconfig,
        'lossconfig': {"target": "torch.nn.Identity"},
        'embed_dim': 64,
        'scale_factor': 0.18215,
    }
    if ckpt_path:
        ae_config['ckpt_path'] = ckpt_path
    if finetune_decoder:
        ae_config['finetune_decoder'] = True
    return ae_config
