from utils.wan_wrapper import WanDiffusionWrapper, WanTextEncoder, Wan2_2_VAEWrapper, TAEW2_2DiffusersWrapper
from typing import List
import torch
from tqdm import tqdm
from utils.dataset import masks_like
import time

def scalings_for_boundary_conditions(timestep, sigma_data=0.5, timestep_scaling=10.0):
    c_skip = sigma_data**2 / ((timestep / 0.1) ** 2 + sigma_data**2)
    c_out = (timestep / 0.1) / ((timestep / 0.1) ** 2 + sigma_data**2) ** 0.5
    return c_skip, c_out

def append_dims(x, target_dims):
    """Appends dimensions to the end of a tensor until it has target_dims dimensions."""
    dims_to_append = target_dims - x.ndim
    if dims_to_append < 0:
        raise ValueError(f"input has {x.ndim} dims but target_dims is {target_dims}, which is less")
    return x[(...,) + (None,) * dims_to_append]

class Wan22InferencePipeline(torch.nn.Module):
    def __init__(self, args, has_control):
        super().__init__()
        self.timestep_shift = getattr(args, "timestep_shift", 1.0)
        # Step 1: Initialize all models
        self.generator_model_name = getattr(args, "generator_name", args.model_name)
        self.generator = WanDiffusionWrapper(
            model_name=self.generator_model_name, 
            has_control=has_control, 
            control_resnet= getattr(args, "control_resnet", False),
            is_causal=False,
        )
        self.text_encoder = WanTextEncoder(model_name=self.generator_model_name)
        self.vae = Wan2_2_VAEWrapper()
        # Step 2: Initialize all bidirectional wan hyperparmeters
        self.denoising_step_list = torch.tensor(args.denoising_step_list, dtype=torch.long)
        self.scheduler = self.generator.get_scheduler()
        if args.warp_denoising_step:
            timesteps = torch.cat((self.scheduler.timesteps.cpu(), torch.tensor([0], dtype=torch.float32)))
            self.denoising_step_list = timesteps[1000 - self.denoising_step_list]
        # Print total parameters
        total_params = sum(p.numel() for p in self.generator.parameters())
        print(f"Total parameters in generator: {total_params / 1e9} billion")

    def inference(self, noise: torch.Tensor, text_prompts: List[str], wan22_image_latent : torch.Tensor = None, trajectory : torch.Tensor = None,) -> torch.Tensor:
        """
        Perform inference on the given noise and text prompts.
        Inputs:
            noise (torch.Tensor): The input noise tensor of shape
                (batch_size, num_frames, num_channels, height, width).
            text_prompts (List[str]): The list of text prompts.
        Outputs:
            video (torch.Tensor): The generated video tensor of shape
                (batch_size, num_frames, num_channels, height, width). It is normalized to be in the range [0, 1].
        """
        conditional_dict = self.text_encoder(
            text_prompts=text_prompts
        )

        # initial point
        noisy_image_or_video = noise


        if wan22_image_latent is not None:
            mask1, mask2 = masks_like(noisy_image_or_video, zero=True)
            mask2 = torch.stack(mask2, dim=0)
            noisy_image_or_video = (1. - mask2) * wan22_image_latent + mask2 * noisy_image_or_video
            noisy_image_or_video = noisy_image_or_video.to(noise.device, dtype=noise.dtype)
        else:
            mask1, mask2 = masks_like(noisy_image_or_video, zero=False)
            mask2 = torch.stack(mask2, dim=0)

        progress_bar = tqdm(
            enumerate(self.denoising_step_list), 
            total=len(self.denoising_step_list),
            desc="Denoising Steps",
            unit="step"
        )
        
        # 记录去噪开始时间
        denoise_start_time = time.time()
        
        for index, current_timestep in progress_bar:

            wan22_input_timestep = torch.tensor([current_timestep.item()], device=noise.device, dtype=noise.dtype)
            temp_ts = (mask2[:, :, 0, ::2, ::2] * wan22_input_timestep) # torch.Size([1])
            temp_ts = temp_ts.reshape(temp_ts.shape[0], -1) # torch.Size([1, 15004])
            temp_ts = torch.cat([temp_ts, temp_ts.new_ones(temp_ts.shape[0], self.generator.seq_len - temp_ts.size(1)) * wan22_input_timestep.unsqueeze(-1)], dim=1)
            wan22_input_timestep = temp_ts.to(noise.device, dtype=torch.long)

            _, pred_image_or_video = self.generator(
                noisy_image_or_video=noisy_image_or_video,
                conditional_dict=conditional_dict,
                timestep=torch.ones(noise.shape[:2], dtype=torch.long, device=noise.device) * current_timestep,
                wan22_input_timestep=wan22_input_timestep,
                mask2=mask2,
                wan22_image_latent=wan22_image_latent,
                trajectory=trajectory,
            )

            if index < len(self.denoising_step_list) - 1:
                next_timestep = self.denoising_step_list[index + 1] * torch.ones(
                    noise.shape[:2], dtype=torch.long, device=noise.device)

                noisy_image_or_video = self.scheduler.add_noise(
                    pred_image_or_video.flatten(0, 1),
                    torch.randn_like(pred_image_or_video.flatten(0, 1)),
                    next_timestep.flatten(0, 1)
                ).unflatten(0, noise.shape[:2])
                if wan22_image_latent is not None:
                    # Apply the mask to the noisy image or video
                    noisy_image_or_video = (1. - mask2) * wan22_image_latent + mask2 * noisy_image_or_video
                    noisy_image_or_video = noisy_image_or_video.to(noise.device, dtype=noise.dtype)
        video = self.vae.decode_to_pixel(pred_image_or_video)
        video = (video * 0.5 + 0.5).clamp(0, 1)
        return video

    def inference_slow(
        self, 
        noise: torch.Tensor, 
        text_prompts: List[str], 
        trajectory: torch.Tensor, 
        wan22_image_latent : torch.Tensor,
        guide_scale : float = 6.0
    ) -> torch.Tensor:
        """
        Perform inference on the given noise and text prompts.
        Inputs:
            noise (torch.Tensor): The input noise tensor of shape
                (batch_size, num_frames, num_channels, height, width).
            text_prompts (List[str]): The list of text prompts.
        Outputs:
            video (torch.Tensor): The generated video tensor of shape
                (batch_size, num_frames, num_channels, height, width). It is normalized to be in the range [0, 1].
        """
        self.scheduler.set_timesteps(num_inference_steps=50)
        conditional_dict = self.text_encoder(text_prompts=text_prompts)
        unconditional_dict = self.text_encoder(
            text_prompts=[
                "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走"
            ]
            * len(text_prompts)
        )

        # initial point
        noisy_image_or_video = noise


        if wan22_image_latent is not None:
            mask1, mask2 = masks_like(noisy_image_or_video, zero=True)
            mask2 = torch.stack(mask2, dim=0)
            noisy_image_or_video = (1. - mask2) * wan22_image_latent + mask2 * noisy_image_or_video
            noisy_image_or_video = noisy_image_or_video.to(noise.device, dtype=noise.dtype)
        else:
            mask1, mask2 = masks_like(noisy_image_or_video, zero=False)
            mask2 = torch.stack(mask2, dim=0)
        for index, current_timestep in enumerate(tqdm(self.scheduler.timesteps)):

            wan22_input_timestep = torch.tensor([current_timestep.item()], device=noise.device, dtype=noise.dtype)
            temp_ts = (mask2[:, :, 0, ::2, ::2] * wan22_input_timestep)
            temp_ts = temp_ts.reshape(temp_ts.shape[0], -1)
            temp_ts = torch.cat([temp_ts, temp_ts.new_ones(temp_ts.shape[0], self.generator.seq_len - temp_ts.size(1)) * wan22_input_timestep.unsqueeze(-1)], dim=1)
            wan22_input_timestep = temp_ts.to(noise.device, dtype=torch.long)

            flow_pred_cond, _ = self.generator(
                noisy_image_or_video=noisy_image_or_video,
                conditional_dict=conditional_dict,
                timestep=torch.ones(noise.shape[:2], dtype=torch.long, device=noise.device) * current_timestep,
                wan22_input_timestep=wan22_input_timestep,
                mask2=mask2,
                wan22_image_latent=wan22_image_latent,
                trajectory=trajectory,
            )
            flow_pred_uncond, _ = self.generator(
                noisy_image_or_video=noisy_image_or_video,
                conditional_dict=unconditional_dict,
                timestep=torch.ones(noise.shape[:2], dtype=torch.long, device=noise.device) * current_timestep,
                wan22_input_timestep=wan22_input_timestep,
                mask2=mask2,
                wan22_image_latent=wan22_image_latent,
                trajectory=trajectory,
            )
            flow_pred = flow_pred_uncond + guide_scale * (
                flow_pred_cond - flow_pred_uncond
            )
            pred_x0 = self.scheduler.step(
                flow_pred,
                torch.ones(noise.shape[:2], dtype=torch.long, device=noise.device) * current_timestep,
                noisy_image_or_video,
            )
            pred_x0 = (1. - mask2) * wan22_image_latent + mask2 * pred_x0
            noisy_image_or_video = pred_x0.to(device=noise.device, dtype=noise.dtype)

        video = self.vae.decode_to_pixel(noisy_image_or_video)

        video = (video * 0.5 + 0.5).clamp(0, 1)
        return video
