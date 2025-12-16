from typing import Tuple
import torch
import os

from model.base import BaseModel
from utils.dataset import masks_like
from utils.wan_wrapper import WanDiffusionWrapper, WanTextEncoder, WanVAEWrapper, Wan2_2_VAEWrapper
from utils.loss import get_denoising_loss

class Wan22Control(BaseModel):
    def __init__(self, args, device):
        """
        Initialize the GAN module.
        This class is self-contained and compute generator and fake score losses
        in the forward pass.
        """
        super().__init__(args, device)
        self.num_frame_per_block = getattr(args, "num_frame_per_block", 1)
        self.same_step_across_blocks = getattr(args, "same_step_across_blocks", True)
        self.num_training_frames = getattr(args, "num_training_frames", 21)
        if self.num_frame_per_block > 1:
            self.generator.model.num_frame_per_block = self.num_frame_per_block

        self.generator.model.requires_grad_(False)
        # 1. Load pretrained control and fast generator
        if getattr(args, "pretrained_controlnet_path", None):
            if args.pretrained_controlnet_path.endswith("controlnet.pt"):
                controlnet_state_dict = torch.load(args.pretrained_controlnet_path, map_location="cpu")["controlnet"]
            else:
                controlnet_state_dict = torch.load(args.pretrained_controlnet_path, map_location="cpu")["generator_control"]
            m, u = self.generator.load_state_dict(controlnet_state_dict, strict=False)
            assert len(u) == 0, f"Unexpected keys in generator controlnet state_dict: {u}"
            print(f"Loaded controlnet from {args.pretrained_controlnet_path}, missing keys: {len(m)}, unexpected keys: {len(u)}")

        self.independent_first_frame = getattr(args, "independent_first_frame", False)
        if self.independent_first_frame:
            self.generator.model.independent_first_frame = True
        if args.gradient_checkpointing:
            self.generator.enable_gradient_checkpointing()

        # Step 2: Initialize all dmd hyperparameters
        self.num_train_timestep = args.num_train_timestep
        self.min_step = int(0.02 * self.num_train_timestep)
        self.max_step = int(0.98 * self.num_train_timestep)
        self.timestep_shift = getattr(args, "timestep_shift", 1.0)
        self.min_score_timestep = getattr(args, "min_score_timestep", 0)

        if getattr(self.scheduler, "alphas_cumprod", None) is not None:
            self.scheduler.alphas_cumprod = self.scheduler.alphas_cumprod.to(device)
        else:
            self.scheduler.alphas_cumprod = None

        self.denoising_loss_func = get_denoising_loss(args.denoising_loss_type)()

        if device == 0:
            num_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
            print(f"Trainable parameters: {num_params/1e9:.3f}B")

    def _initialize_models(self, args, device):
        self.generator_name = getattr(args, "generator_name", "Wan2.1-T2V-14B")
        self.generator = WanDiffusionWrapper(
            **getattr(args, "model_kwargs", {}), 
            model_name=self.generator_name, 
            has_control=getattr(args, "has_control", False), 
            control_resnet= getattr(args, "control_resnet", False),
            is_causal=self.is_causal,
        )
        self.generator.model.requires_grad_(False)
        self.generator.controlnet.requires_grad_(True)

        if getattr(args, "init_from_transformer", False):
            m,u = self.generator.controlnet.load_state_dict(self.generator.model.state_dict(), strict=False)

        self.text_encoder = WanTextEncoder(model_name=self.generator_name)
        self.text_encoder.requires_grad_(False)

        if "2.2" in self.generator_name:
            self.vae = Wan2_2_VAEWrapper()
        else:
            self.vae = WanVAEWrapper(model_name=self.generator_name)
        self.vae.requires_grad_(False)
        self.scheduler = self.generator.get_scheduler()
        self.scheduler.timesteps = self.scheduler.timesteps.to(device)

    def diffusion_loss(
        self,
        image_or_video_shape,
        conditional_dict: dict,
        clean_latent: torch.Tensor,
        trajectory: torch.Tensor,
        wan22_image_latent: torch.Tensor,
    ) -> Tuple[torch.Tensor, dict]:
        # Step 1: Get timestep and add noise to generated/real latents
        min_timestep = self.min_score_timestep
        max_timestep = self.num_train_timestep
        timestep = self._get_timestep(
            min_timestep,
            max_timestep,
            image_or_video_shape[0],
            image_or_video_shape[1],
            self.num_frame_per_block,
            uniform_timestep=True
        )

        if self.timestep_shift > 1:
            timestep = self.timestep_shift * \
                (timestep / 1000) / (1 + (self.timestep_shift - 1) * (timestep / 1000)) * 1000

        timestep = timestep.clamp(self.min_step, self.max_step)

        noise = torch.randn_like(clean_latent)
        noisy_input = self.scheduler.add_noise(
            clean_latent.flatten(0, 1),
            noise.flatten(0, 1),
            timestep.flatten(0, 1)
        ).unflatten(0, image_or_video_shape[:2])

        if "2.2" in self.generator.model_name:
            mask1, mask2 = masks_like(noisy_input, zero=True)
            mask2 = torch.stack(mask2, dim=0) # torch.Size([1, 31, 48, 44, 80])
            noisy_input = (1. - mask2) * wan22_image_latent + mask2 * noisy_input
            noisy_input = noisy_input.to(self.device, dtype=self.dtype)

            wan22_input_timestep = torch.tensor([timestep[0][0].item()], device=self.device, dtype=self.dtype)
            temp_ts = (mask2[:, :, 0, ::2, ::2] * wan22_input_timestep)
            temp_ts = temp_ts.reshape(temp_ts.shape[0], -1)
            temp_ts = torch.cat([temp_ts, temp_ts.new_ones(self.generator.seq_len - temp_ts.size(1)) * wan22_input_timestep], dim=1)
            wan22_input_timestep = temp_ts.to(self.device, dtype=torch.long)
        else:
            mask1, mask2 = None, None
            wan22_input_timestep = None

        flow_pred, pred_image_or_video = self.generator(
            noisy_image_or_video=noisy_input,
            conditional_dict=conditional_dict,
            timestep=timestep,
            wan22_input_timestep=wan22_input_timestep,
            mask2=mask2,
            wan22_image_latent=wan22_image_latent,
            trajectory=trajectory,
        )

        # Step 3: Compute the denoising loss
        denoising_loss = self.denoising_loss_func(
            x=clean_latent.flatten(0, 1),
            x_pred=pred_image_or_video.flatten(0, 1),
            noise=noise.flatten(0, 1),
            noise_pred=None,
            alphas_cumprod=self.scheduler.alphas_cumprod,
            timestep=timestep.flatten(0, 1),
            flow_pred=flow_pred,
            mask=mask2.transpose(1,2).flatten(0, 1),
        )
        
        return denoising_loss