import copy
from pipeline import SelfForcingTrainingPipeline
import torch.nn.functional as F
from typing import Tuple
import torch
import os

from model.base import SelfForcingModel
from utils.dataset import masks_like
from utils.wan_wrapper import WanDiffusionWrapper, WanTextEncoder, WanVAEWrapper, WanCLIPEncoder, Wan2_2_VAEWrapper

class FlashMotion(SelfForcingModel):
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
        self.concat_time_embeddings = getattr(args, "concat_time_embeddings", False)
        self.num_class = args.num_class
        self.relativistic_discriminator = getattr(args, "relativistic_discriminator", False)

        if self.num_frame_per_block > 1:
            self.generator.model.num_frame_per_block = self.num_frame_per_block

        self.generator.model.requires_grad_(False)
        self.fake_score.adding_cls_branch(
            atten_dim=3072, 
            num_class=args.num_class, 
            time_embed_dim=3072 if self.concat_time_embeddings else 0
        )
        self.fake_score.model.requires_grad_(False)
        # 1. Load pretrained control and fast generator
        if getattr(args, "pretrained_controlnet_path", None):
            if args.pretrained_controlnet_path.endswith("controlnet.pt"):
                controlnet_state_dict = torch.load(args.pretrained_controlnet_path, map_location="cpu")["controlnet"]
                if self.generator.control_resnet:
                    m, u = self.generator.controlnet.load_state_dict(controlnet_state_dict, strict=False)
                    assert len(u) == 0, f"Unexpected keys in critic controlnet state_dict: {u}"
                    if hasattr(self.fake_score, "controlnet"):
                        m, u = self.fake_score.controlnet.load_state_dict(controlnet_state_dict, strict=False)
                        assert len(u) == 0, f"Unexpected keys in critic controlnet state_dict: {u}"
                else:
                    m, u = self.generator.load_state_dict(controlnet_state_dict, strict=False)
                    assert len(u) == 0, f"Unexpected keys in generator controlnet state_dict: {u}"
                    if hasattr(self.fake_score, "controlnet"):
                        m, u = self.fake_score.load_state_dict(controlnet_state_dict, strict=False)
                        assert len(u) == 0, f"Unexpected keys in critic controlnet state_dict: {u}"
            else:
                controlnet_state_dict = torch.load(args.pretrained_controlnet_path, map_location="cpu")["generator_control"]
                m, u = self.generator.load_state_dict(controlnet_state_dict, strict=False)
                assert len(u) == 0, f"Unexpected keys in generator controlnet state_dict: {u}"
                if hasattr(self.fake_score, "controlnet"):
                    m, u = self.fake_score.controlnet.load_state_dict(controlnet_state_dict, strict=False)
                    assert len(u) == 0, f"Unexpected keys in critic controlnet state_dict: {u}"
        assert os.path.exists(args.pretrained_fast_model), (f"Pretrained fast model path {args.pretrained_fast_model} does not exist.")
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

        self.independent_first_frame = getattr(args, "independent_first_frame", False)
        if self.independent_first_frame:
            self.generator.model.independent_first_frame = True
        if args.gradient_checkpointing:
            self.generator.enable_gradient_checkpointing()
            self.fake_score.enable_gradient_checkpointing()

        # this will be init later with fsdp-wrapped modules
        self.inference_pipeline: SelfForcingTrainingPipeline = None

        # Step 2: Initialize all dmd hyperparameters
        self.num_train_timestep = args.num_train_timestep
        self.min_step = int(0.02 * self.num_train_timestep)
        self.max_step = int(0.98 * self.num_train_timestep)
        if hasattr(args, "real_guidance_scale"):
            self.real_guidance_scale = args.real_guidance_scale
            self.fake_guidance_scale = args.fake_guidance_scale
        else:
            self.real_guidance_scale = args.guidance_scale
            self.fake_guidance_scale = 0.0
        self.timestep_shift = getattr(args, "timestep_shift", 1.0)
        self.critic_timestep_shift = getattr(args, "critic_timestep_shift", self.timestep_shift)
        self.ts_schedule = getattr(args, "ts_schedule", True)
        self.ts_schedule_max = getattr(args, "ts_schedule_max", False)
        self.min_score_timestep = getattr(args, "min_score_timestep", 0)

        self.gan_g_weight = getattr(args, "gan_g_weight", 1e-2)
        self.gan_d_weight = getattr(args, "gan_d_weight", 1e-2)
        self.r1_weight = getattr(args, "r1_weight", 0.0)
        self.r2_weight = getattr(args, "r2_weight", 0.0)
        self.r1_sigma = getattr(args, "r1_sigma", 0.01)
        self.r2_sigma = getattr(args, "r2_sigma", 0.01)

        if getattr(self.scheduler, "alphas_cumprod", None) is not None:
            self.scheduler.alphas_cumprod = self.scheduler.alphas_cumprod.to(device)
        else:
            self.scheduler.alphas_cumprod = None

        self._denoising_step_tensor = torch.as_tensor(
            self.denoising_step_list, 
            device=self.device, 
            dtype=torch.long
        )

        if device == 0:
            num_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
            print(f"Trainable parameters: {num_params/1e9:.3f}B")

    def _initialize_models(self, args, device):
        self.fake_model_name = getattr(args, "fake_name", "Wan2.1-T2V-14B")
        self.generator_name = getattr(args, "generator_name", "Wan2.1-T2V-14B")

        self.generator = WanDiffusionWrapper(
            **getattr(args, "model_kwargs", {}),
            model_name=self.generator_name,
            is_causal=self.is_causal,
            has_control=getattr(args, "has_control", False),
        )
        self.generator.model.requires_grad_(True)

        self.fake_score = WanDiffusionWrapper(
            **getattr(args, "model_kwargs", {}),
            model_name=self.fake_model_name,
            is_causal=False,
            has_control=getattr(args, "critic_has_control", False),
        )
        self.fake_score.model.requires_grad_(True)

        self.text_encoder = WanTextEncoder(model_name=self.generator_name)
        self.text_encoder.requires_grad_(False)

        if "2.2" in self.generator_name:
            self.vae = Wan2_2_VAEWrapper()
        else:
            self.vae = WanVAEWrapper(model_name=self.generator_name)
        self.vae.requires_grad_(False)

        if self.i2v and "2.1" in self.generator_name:
            self.image_encoder = WanCLIPEncoder(model_name=self.generator_name)
            self.image_encoder.requires_grad_(False)

        self.scheduler = self.generator.get_scheduler()
        self.scheduler.timesteps = self.scheduler.timesteps.to(device)

    def _run_cls_pred_branch(
            self,
            noisy_image_or_video: torch.Tensor,
            conditional_dict: dict,
            timestep: torch.Tensor,
            wan22_input_timestep: torch.Tensor = None,
            mask2: torch.Tensor = None,
            wan22_image_latent: torch.Tensor = None,
            trajectory: torch.Tensor = None
        ) -> torch.Tensor:
        """
            Run the classifier prediction branch on the generated image or video.
            Input:
                - image_or_video: a tensor with shape [B, F, C, H, W].
            Output:
                - cls_pred: a tensor with shape [B, 1, 1, 1, 1] representing the feature map for classification.
        """
        _, _, noisy_logit = self.fake_score(
            noisy_image_or_video=noisy_image_or_video,
            conditional_dict=conditional_dict,
            timestep=timestep,
            classify_mode=True,
            concat_time_embeddings=self.concat_time_embeddings,
            wan22_input_timestep=wan22_input_timestep,
            mask2=mask2,
            wan22_image_latent=wan22_image_latent,
            trajectory=trajectory,
        )

        return noisy_logit

    def _run_generator(
        self,
        image_or_video_shape,
        conditional_dict: dict,
        clean_latent: torch.tensor,
        trajectory: torch.tensor,
        wan22_image_latent: torch.tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Optionally simulate the generator's input from noise using backward simulation
        and then run the generator for one-step.
        Input:
            - image_or_video_shape: a list containing the shape of the image or video [B, F, C, H, W].
            - conditional_dict: a dictionary containing the conditional information (e.g. text embeddings, image embeddings).
            - unconditional_dict: a dictionary containing the unconditional information (e.g. null/negative text embeddings, null/negative image embeddings).
            - clean_latent: a tensor containing the clean latents [B, F, C, H, W]. Need to be passed when no backward simulation is used.
        Output:
            - pred_image: a tensor with shape [B, F, C, H, W].
        """
        # Step 1: Randomly sample a denoising step
        timestep_idx = torch.randint(
            0,
            len(self.denoising_step_list),
            [image_or_video_shape[0], 1],
            device=self.device,
            dtype=torch.long,
        ).repeat(1, image_or_video_shape[1])

        # denoising_step_tensor = torch.tensor(self.denoising_step_list, device=self.device, dtype=torch.long)
        timestep = self._denoising_step_tensor[timestep_idx]

        # Step 2: add noise to clean_latent
        noise = torch.randn(
            image_or_video_shape, device=self.device, dtype=self.dtype
        )
        noisy_input = self.scheduler.add_noise(
            clean_latent.flatten(0, 1),
            noise.flatten(0, 1),
            timestep.flatten(0, 1),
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
            use_slow_model=False,
        )
        # Compute Diffusion Loss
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
        return pred_image_or_video, denoising_loss

    def generator_loss(
        self,
        image_or_video_shape,
        conditional_dict: dict,
        unconditional_dict: dict,
        clean_latent: torch.Tensor,
        initial_latent: torch.Tensor = None,
        trajectory: torch.Tensor = None,
        wan22_image_latent: torch.Tensor = None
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
        # Step 1: Unroll generator to obtain fake videos
        pred_image, denoising_loss = self._run_generator(
            image_or_video_shape=image_or_video_shape,
            conditional_dict=conditional_dict,
            clean_latent=clean_latent,
            trajectory=trajectory,
            wan22_image_latent=wan22_image_latent
        )

        # Step 2: Get timestep and add noise to generated/real latents
        min_timestep = self.min_score_timestep
        max_timestep = self.num_train_timestep
        critic_timestep = self._get_timestep(
            min_timestep,
            max_timestep,
            image_or_video_shape[0],
            image_or_video_shape[1],
            self.num_frame_per_block,
            uniform_timestep=True
        )

        if self.critic_timestep_shift > 1:
            critic_timestep = self.critic_timestep_shift * \
                (critic_timestep / 1000) / (1 + (self.critic_timestep_shift - 1) * (critic_timestep / 1000)) * 1000

        critic_timestep = critic_timestep.clamp(self.min_step, self.max_step)

        critic_noise = torch.randn_like(pred_image)
        noisy_fake_latent = self.scheduler.add_noise(
            pred_image.flatten(0, 1),
            critic_noise.flatten(0, 1),
            critic_timestep.flatten(0, 1)
        ).unflatten(0, image_or_video_shape[:2])

        # Step 4: Compute the real GAN discriminator loss
        real_image_or_video = clean_latent.clone()
        critic_noise = torch.randn_like(real_image_or_video)
        noisy_real_latent = self.scheduler.add_noise(
            real_image_or_video.flatten(0, 1),
            critic_noise.flatten(0, 1),
            critic_timestep.flatten(0, 1)
        ).unflatten(0, image_or_video_shape[:2])

        if "2.2" in self.generator.model_name:
            mask1, mask2 = masks_like(noisy_real_latent, zero=True)
            mask2 = torch.stack(mask2, dim=0) # torch.Size([1, 31, 48, 44, 80])
            noisy_real_latent = (1. - mask2) * wan22_image_latent + mask2 * noisy_real_latent
            noisy_real_latent = noisy_real_latent.to(self.device, dtype=self.dtype)
            noisy_fake_latent = (1. - mask2) * wan22_image_latent + mask2 * noisy_fake_latent
            noisy_fake_latent = noisy_fake_latent.to(self.device, dtype=self.dtype)

            wan22_input_timestep = torch.tensor([critic_timestep[0][0].item()], device=self.device, dtype=self.dtype)
            temp_ts = (mask2[:, :, 0, ::2, ::2] * wan22_input_timestep)
            temp_ts = temp_ts.reshape(temp_ts.shape[0], -1)
            temp_ts = torch.cat([temp_ts, temp_ts.new_ones(self.generator.seq_len - temp_ts.size(1)) * wan22_input_timestep], dim=1)
            wan22_input_timestep = temp_ts.to(self.device, dtype=torch.long)
        else:
            mask1, mask2 = None, None
            wan22_input_timestep = None

        _, _, noisy_fake_logit = self.fake_score(
            noisy_image_or_video=noisy_fake_latent,
            conditional_dict=conditional_dict,
            timestep=critic_timestep,
            classify_mode=True,
            concat_time_embeddings=self.concat_time_embeddings,
            wan22_input_timestep=wan22_input_timestep,
            mask2=mask2,
            wan22_image_latent=wan22_image_latent,
            trajectory=trajectory,
        )

        if not self.relativistic_discriminator:
            gan_G_loss = F.softplus(-noisy_fake_logit.float()).mean() * self.gan_g_weight
        else:
            _, _, noisy_real_logit = self.fake_score(
                noisy_image_or_video=noisy_real_latent,
                conditional_dict=conditional_dict,
                timestep=critic_timestep,
                classify_mode=True,
                concat_time_embeddings=self.concat_time_embeddings,
                wan22_input_timestep=wan22_input_timestep,
                mask2=mask2,
                wan22_image_latent=wan22_image_latent,
                trajectory=trajectory,
            )
            relative_fake_logit = noisy_fake_logit - noisy_real_logit
            gan_G_loss = F.softplus(-relative_fake_logit.float()).mean() * self.gan_g_weight

        return gan_G_loss, denoising_loss

    def critic_loss(
        self,
        image_or_video_shape,
        conditional_dict: dict,
        unconditional_dict: dict,
        clean_latent: torch.Tensor,
        real_image_or_video: torch.Tensor,
        initial_latent: torch.Tensor = None,
        trajectory: torch.Tensor = None,
        wan22_image_latent: torch.Tensor = None
    ) -> Tuple[torch.Tensor, dict]:
        """
        Generate image/videos from noise and train the critic with generated samples.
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
            - critic_log_dict: a dictionary containing the intermediate tensors for logging.
        """

        # Step 1: Run generator on backward simulated noisy input
        with torch.no_grad():
            generated_image, denoising_loss = self._run_generator(
                image_or_video_shape=image_or_video_shape,
                conditional_dict=conditional_dict,
                clean_latent=clean_latent,
                trajectory=trajectory,
                wan22_image_latent=wan22_image_latent
            )

        # Step 2: Get timestep and add noise to generated/real latents
        min_timestep = self.min_score_timestep
        max_timestep = self.num_train_timestep
        critic_timestep = self._get_timestep(
            min_timestep,
            max_timestep,
            image_or_video_shape[0],
            image_or_video_shape[1],
            self.num_frame_per_block,
            uniform_timestep=True
        )

        if self.critic_timestep_shift > 1:
            critic_timestep = self.critic_timestep_shift * \
                (critic_timestep / 1000) / (1 + (self.critic_timestep_shift - 1) * (critic_timestep / 1000)) * 1000

        critic_timestep = critic_timestep.clamp(self.min_step, self.max_step)

        critic_noise = torch.randn_like(generated_image)
        noisy_fake_latent = self.scheduler.add_noise(
            generated_image.flatten(0, 1),
            critic_noise.flatten(0, 1),
            critic_timestep.flatten(0, 1)
        ).unflatten(0, image_or_video_shape[:2])

        # Step 4: Compute the real GAN discriminator loss
        noisy_real_latent = self.scheduler.add_noise(
            real_image_or_video.flatten(0, 1),
            critic_noise.flatten(0, 1),
            critic_timestep.flatten(0, 1)
        ).unflatten(0, image_or_video_shape[:2])
        
        if "2.2" in self.generator.model_name:
            mask1, mask2 = masks_like(noisy_real_latent, zero=True)
            mask2 = torch.stack(mask2, dim=0) # torch.Size([1, 31, 48, 44, 80])
            noisy_real_latent = (1. - mask2) * wan22_image_latent + mask2 * noisy_real_latent
            noisy_real_latent = noisy_real_latent.to(self.device, dtype=self.dtype)
            noisy_fake_latent = (1. - mask2) * wan22_image_latent + mask2 * noisy_fake_latent
            noisy_fake_latent = noisy_fake_latent.to(self.device, dtype=self.dtype)

            wan22_input_timestep = torch.tensor([critic_timestep[0][0].item()], device=self.device, dtype=self.dtype)
            temp_ts = (mask2[:, :, 0, ::2, ::2] * wan22_input_timestep)
            temp_ts = temp_ts.reshape(temp_ts.shape[0], -1)
            temp_ts = torch.cat([temp_ts, temp_ts.new_ones(self.generator.seq_len - temp_ts.size(1)) * wan22_input_timestep], dim=1)
            wan22_input_timestep = temp_ts.to(self.device, dtype=torch.long)
        else:
            mask1, mask2 = None, None
            wan22_input_timestep = None

        _, _, noisy_real_logit = self.fake_score(
            noisy_image_or_video=noisy_real_latent,
            conditional_dict=conditional_dict,
            timestep=critic_timestep,
            classify_mode=True,
            concat_time_embeddings=self.concat_time_embeddings,
            wan22_input_timestep=wan22_input_timestep,
            mask2=mask2,
            wan22_image_latent=wan22_image_latent,
            trajectory=trajectory,
        )
        _, _, noisy_fake_logit = self.fake_score(
            noisy_image_or_video=noisy_fake_latent,
            conditional_dict=conditional_dict,
            timestep=critic_timestep,
            classify_mode=True,
            concat_time_embeddings=self.concat_time_embeddings,
            wan22_input_timestep=wan22_input_timestep,
            mask2=mask2,
            wan22_image_latent=wan22_image_latent,
            trajectory=trajectory,
        )

        if not self.relativistic_discriminator:
            gan_D_loss = F.softplus(-noisy_real_logit.float()).mean() + F.softplus(noisy_fake_logit.float()).mean()
        else:
            relative_real_logit = noisy_real_logit - noisy_fake_logit
            gan_D_loss = F.softplus(-relative_real_logit.float()).mean()
        gan_D_loss = gan_D_loss * self.gan_d_weight

        # R1 regularization
        if self.r1_weight > 0.:
            noisy_real_latent_perturbed = noisy_real_latent.clone()
            epison_real = self.r1_sigma * torch.randn_like(noisy_real_latent_perturbed)
            noisy_real_latent_perturbed = noisy_real_latent_perturbed + epison_real
            noisy_real_logit_perturbed = self._run_cls_pred_branch(
                noisy_image_or_video=noisy_real_latent_perturbed,
                conditional_dict=conditional_dict,
                timestep=critic_timestep,
                wan22_input_timestep=wan22_input_timestep,
                mask2=mask2,
                wan22_image_latent=wan22_image_latent,
                trajectory=trajectory,
            )

            r1_grad = (noisy_real_logit_perturbed - noisy_real_logit) / self.r1_sigma
            r1_loss = self.r1_weight * torch.mean((r1_grad)**2)
        else:
            r1_loss = torch.zeros_like(gan_D_loss)

        # R2 regularization
        if self.r2_weight > 0.:
            noisy_fake_latent_perturbed = noisy_fake_latent.clone()
            epison_generated = self.r2_sigma * torch.randn_like(noisy_fake_latent_perturbed)
            noisy_fake_latent_perturbed = noisy_fake_latent_perturbed + epison_generated
            noisy_fake_logit_perturbed = self._run_cls_pred_branch(
                noisy_image_or_video=noisy_fake_latent_perturbed,
                conditional_dict=conditional_dict,
                timestep=critic_timestep,
                wan22_input_timestep=wan22_input_timestep,
                mask2=mask2,
                wan22_image_latent=wan22_image_latent,
                trajectory=trajectory,
            )

            r2_grad = (noisy_fake_logit_perturbed - noisy_fake_logit) / self.r2_sigma
            r2_loss = self.r2_weight * torch.mean((r2_grad)**2)
        else:
            r2_loss = torch.zeros_like(gan_D_loss)

        critic_log_dict = {
            "critic_timestep": critic_timestep.detach(),
            'noisy_real_logit': noisy_real_logit.detach(),
            'noisy_fake_logit': noisy_fake_logit.detach(),
        }

        return (gan_D_loss, r1_loss, r2_loss), critic_log_dict
    
    def fast_diffusion_loss(
        self,
        image_or_video_shape,
        conditional_dict: dict,
        clean_latent: torch.Tensor,
        trajectory: torch.Tensor,
        wan22_image_latent: torch.Tensor,
    ) -> Tuple[torch.Tensor, dict]:
        # Step 1: Randomly sample a denoising step
        timestep_idx = torch.randint(
            0,
            len(self.denoising_step_list),
            [image_or_video_shape[0], 1],
            device=self.device,
            dtype=torch.long,
        ).repeat(1, image_or_video_shape[1])

        # denoising_step_tensor = torch.tensor(self.denoising_step_list, device=self.device, dtype=torch.long)
        timestep = self._denoising_step_tensor[timestep_idx]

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
            use_slow_model=False,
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
    
    def slow_diffusion_loss(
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
            use_slow_model=True,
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