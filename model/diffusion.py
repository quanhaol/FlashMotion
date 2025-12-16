from typing import Tuple
import torch
import os

from model.base import SelfForcingModel
from utils.wan_wrapper import WanDiffusionWrapper, WanTextEncoder, WanVAEWrapper, Wan2_2_VAEWrapper
from utils.dataset import masks_like

class CausalDiffusion(SelfForcingModel):
    def __init__(self, args, device):
        """
        Initialize the Diffusion loss module.
        """
        super().__init__(args, device)
        self.num_frame_per_block = getattr(args, "num_frame_per_block", 1)
        if self.num_frame_per_block > 1:
            self.generator.model.num_frame_per_block = self.num_frame_per_block
        self.independent_first_frame = getattr(args, "independent_first_frame", False)
        if self.independent_first_frame:
            self.generator.model.independent_first_frame = True

        if args.gradient_checkpointing:
            self.generator.enable_gradient_checkpointing()

        # Step 2: Initialize all hyperparameters
        self.num_train_timestep = args.num_train_timestep
        self.min_step = int(0.02 * self.num_train_timestep)
        self.max_step = int(0.98 * self.num_train_timestep)
        self.guidance_scale = args.guidance_scale
        self.timestep_shift = getattr(args, "timestep_shift", 1.0)
        self.teacher_forcing = getattr(args, "teacher_forcing", False)
        # Noise augmentation in teacher forcing, we add small noise to clean context latents
        self.noise_augmentation_max_timestep = getattr(args, "noise_augmentation_max_timestep", 0)

    def _initialize_models(self, args, device):
        self.generator_name = getattr(args, "generator_name", "Wan2.1-T2V-14B")
        self.generator = WanDiffusionWrapper(
            **getattr(args, "model_kwargs", {}),
            model_name=self.generator_name,
            is_causal=True,
        )
        if os.path.exists(args.pretrained_fast_model):
            state_dict = torch.load(args.pretrained_fast_model, map_location="cpu")
            fast_model_state_dict = {}
            for key, value in state_dict.items():
                # 移除FSDP相关的包装前缀
                new_key = key.replace("_fsdp_wrapped_module.", "")
                new_key = new_key.replace("_checkpoint_wrapped_module.", "")
                new_key = new_key.replace("_orig_mod.", "")
                fast_model_state_dict[new_key] = value
            m, u = self.generator.load_state_dict(fast_model_state_dict, strict=False)
            assert len(u) == 0, f"Unexpected keys in state_dict: {u}"
        self.generator.model.requires_grad_(True)

        self.text_encoder = WanTextEncoder(model_name=self.generator_name)
        self.text_encoder.requires_grad_(False)

        if "2.2" in self.generator_name:
            self.vae = Wan2_2_VAEWrapper()
        else:
            self.vae = WanVAEWrapper(model_name=self.generator_name)
        self.vae.requires_grad_(False)
        self.scheduler = self.generator.get_scheduler()
        self.scheduler.timesteps = self.scheduler.timesteps.to(device)

    def generator_loss(
        self,
        image_or_video_shape,
        conditional_dict: dict,
        unconditional_dict: dict,
        clean_latent: torch.Tensor,
        initial_latent: torch.Tensor = None
    ) -> Tuple[torch.Tensor, dict]:
        """
        Generate image/videos from noise and compute the DMD loss.
        The noisy input to the generator is backward simulated.
        This removes the need of any datasets during distillation.
        See Sec 4.5 of the DMD2 paper (https://arxiv.org/abs/2405.14867) for details.
        Input:
            - image_or_video_shape: a list containing the shape of the image or video [B, F, C, H, W].
            - conditional_dict: a dictionary containing the conditional information (e.g. text embeddings, image embeddings).
            - unconditional_dict: a dictionary containing the unconditional information (e.g. null/negative text embeddings, null/negative image embeddings).
            - clean_latent: a tensor containing the clean latents [B, F, C, H, W]. Need to be passed when no backward simulation is used.
        Output:
            - loss: a scalar tensor representing the generator loss.
            - generator_log_dict: a dictionary containing the intermediate tensors for logging.
        """
        noise = torch.randn_like(clean_latent)
        batch_size, num_frame = image_or_video_shape[:2]
        index = self._get_timestep(
            0,
            len(self.denoising_step_list),
            image_or_video_shape[0],
            image_or_video_shape[1],
            self.num_frame_per_block,
            uniform_timestep=False
        ).to(self.denoising_step_list.device)
        timestep = self.denoising_step_list[index].to(self.device)
        noisy_latents = self.scheduler.add_noise(
            clean_latent.flatten(0, 1),
            noise.flatten(0, 1),
            timestep.flatten(0, 1)
        ).unflatten(0, (batch_size, num_frame))

        # Step 3: Noise augmentation, also add small noise to clean context latents
        if self.noise_augmentation_max_timestep > 0:
            index_clean_aug = self._get_timestep(
                0,
                self.noise_augmentation_max_timestep,
                image_or_video_shape[0],
                image_or_video_shape[1],
                self.num_frame_per_block,
                uniform_timestep=False
            )
            timestep_clean_aug = self.scheduler.timesteps[index_clean_aug].to(dtype=self.dtype, device=self.device)
            clean_latent_aug = self.scheduler.add_noise(
                clean_latent.flatten(0, 1),
                noise.flatten(0, 1),
                timestep_clean_aug.flatten(0, 1)
            ).unflatten(0, (batch_size, num_frame))
        else:
            clean_latent_aug = clean_latent
            timestep_clean_aug = None

        # if "2.2" in self.generator.model_name:
        #     mask1, mask2 = masks_like(noisy_latents, zero=True)
        #     mask2 = torch.stack(mask2, dim=0)
        #     noisy_latents = (1. - mask2) * initial_latent + mask2 * noisy_latents
        #     noisy_latents = noisy_latents.to(self.device, dtype=self.dtype)

        #     wan22_input_timestep = timestep
        #     wan22_input_timestep[:, 0] = 0  # First frame is always clean
        # else:
        #     mask1, mask2 = None, None
        #     wan22_input_timestep = None
        # Compute loss
        # flow_pred, pred_x0 = self.generator(
        #     noisy_image_or_video=noisy_latents,
        #     conditional_dict=conditional_dict,
        #     timestep=timestep,
        #     clean_x=clean_latent_aug if self.teacher_forcing else None,
        #     aug_t=timestep_clean_aug if self.teacher_forcing else None,
        #     wan22_input_timestep=wan22_input_timestep,
        #     mask2=mask2,
        #     wan22_image_latent=initial_latent,
        # )
        flow_pred, pred_x0 = self.generator(
            noisy_image_or_video=noisy_latents,
            conditional_dict=conditional_dict,
            timestep=timestep,
            clean_x=clean_latent_aug if self.teacher_forcing else None,
            aug_t=timestep_clean_aug if self.teacher_forcing else None,
        )
        # Step 3: Compute the denoising loss for the fake critic
        if self.args.denoising_loss_type == "flow":
            pred_fake_noise = None
        elif self.args.denoising_loss_type == "noise":
            flow_pred = None
            pred_fake_noise = self.scheduler.convert_x0_to_noise(
                x0=pred_x0.flatten(0, 1),
                xt=noisy_latents.flatten(0, 1),
                timestep=timestep.flatten(0, 1)
            ).unflatten(0, image_or_video_shape[:2])
        else:
            flow_pred = None
            pred_fake_noise = None

        denoising_loss = self.denoising_loss_func(
            x=clean_latent.flatten(0, 1),
            x_pred=pred_x0.flatten(0, 1),
            noise=noise.flatten(0, 1),
            noise_pred=pred_fake_noise,
            alphas_cumprod=None,
            timestep=timestep.flatten(0, 1),
            flow_pred=flow_pred,
        )
        return denoising_loss, None