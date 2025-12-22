from pipeline import Wan22InferencePipeline
from diffusers.utils import export_to_video
from omegaconf import OmegaConf
import argparse
import torch
import os
import torchvision.transforms.functional as TF
from PIL import Image
from pathlib import Path
import decord
from torchvision.transforms.functional import resize
import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("--config_path", type=str)
parser.add_argument("--checkpoint_folder", type=str, default=None)
parser.add_argument("--output_path", type=str)
parser.add_argument("--prompt", type=str, default="")
parser.add_argument("--image", type=str, default=None)
parser.add_argument("--seed", type=int, default=43)
parser.add_argument("--h", type=int, default=704)
parser.add_argument("--w", type=int, default=1280)
parser.add_argument("--num_frames", type=int, default=121)
parser.add_argument("--trajectory", type=str, default=None)
parser.add_argument("--controlnet_checkpoint", type=str, default=None)
parser.add_argument("--fewstep", action="store_true", help="Use few-step inference.")
parser.add_argument("--num_clips", type=int, default=1)
parser.add_argument("--validation_csv", type=str, default=None, help="Path to validation CSV file.")
parser.add_argument("--first_frame_dir", type=str, default=None, help="Directory containing the first frame images for each video.")

args = parser.parse_args()
assert args.num_frames % 4 == 1, "num_frames must be 1 more than a multiple of 4"

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.set_grad_enabled(False)

config = OmegaConf.load(args.config_path)

device = "cuda"
dtype = torch.bfloat16

pipe = Wan22InferencePipeline(config, has_control=(args.trajectory is not None or args.validation_csv is not None))
if args.checkpoint_folder is not None:
    state_dict = torch.load(os.path.join(args.checkpoint_folder, "model.pt"), map_location="cpu")
    new_state_dict = {}
    for key, value in state_dict.items():
        new_key = key.replace("_fsdp_wrapped_module.", "")
        new_key = new_key.replace("_checkpoint_wrapped_module.", "")
        new_key = new_key.replace("_orig_mod.", "")
        new_state_dict[new_key] = value
    m, u = pipe.generator.load_state_dict(new_state_dict, strict=False)
    assert len(u) == 0, f"Unexpected keys in state_dict: {u}"

if args.controlnet_checkpoint is not None:
    assert hasattr(pipe.generator, "controlnet"), "ControlNet is not available in the generator."
    controlnet_state_dict = torch.load(args.controlnet_checkpoint, map_location="cpu")["generator_control"]
    new_state_dict = {}
    for key, value in controlnet_state_dict.items():
        new_key = key.replace("controlnet.", "")
        new_key = new_key.replace("_fsdp_wrapped_module.", "")
        new_state_dict[new_key] = value
    m, u = pipe.generator.controlnet.load_state_dict(new_state_dict, strict=False)

pipe = pipe.to(device=device, dtype=dtype)

os.makedirs(os.path.dirname(args.output_path), exist_ok=True)

if args.image is not None:
    img = Image.open(args.image).convert("RGB")
    img = img.resize((args.w, args.h), Image.LANCZOS)
    img = TF.to_tensor(img).sub_(0.5).div_(0.5).to(device).unsqueeze(1).to(dtype=dtype)
    wan22_image_latent = pipe.vae.encode_to_latent(img.unsqueeze(0))
else:
    wan22_image_latent = None

if args.trajectory is not None:
    path = args.trajectory
    NUM_FRAMES = args.num_frames
    frame_indices = list(range(NUM_FRAMES))
    path = Path(path)
    video_reader = decord.VideoReader(uri=path.as_posix())
    frames = torch.tensor(
        video_reader.get_batch(frame_indices).asnumpy()
    ).float()  # [T, H, W, C]
    frames = frames.permute(0, 3, 1, 2).contiguous()  # [T, C, H, W]
    trajectory = torch.stack([resize(frame, (args.h, args.w)) for frame in frames], dim=0)
    trajectory = trajectory.permute(1, 0, 2, 3) / 255.0
    trajectory = trajectory * 2 - 1
    trajectory = trajectory.unsqueeze(0).to(device=device, dtype=dtype)
    trajectory = pipe.vae.encode_to_latent(trajectory).to(device=device, dtype=dtype)
else:
    trajectory = None

all_clips = []
current_image_latent = wan22_image_latent

noise = torch.randn(
    1,
    (args.num_frames - 1) // 4 + 1,
    48,
    args.h // 16,
    args.w // 16,
    generator=torch.Generator(device=device).manual_seed(args.seed),
    dtype=dtype,
    device=device,
)

for clip_idx in range(args.num_clips):
    print(f"Generating clip {clip_idx + 1}/{args.num_clips}...")
    if args.fewstep:
        video_clip = pipe.inference(
            noise=noise,
            text_prompts=[args.prompt],
            wan22_image_latent=current_image_latent,
            trajectory=trajectory,
        )[0]  # [T, C, H, W]
    else:
        video_clip = pipe.inference_slow(
            noise=noise,
            text_prompts=[args.prompt],
            wan22_image_latent=current_image_latent,
            trajectory=trajectory,
        )[0]  # [T, C, H, W]
    all_clips.append(video_clip)
    
    if clip_idx < args.num_clips - 1:
        last_frame = video_clip[-1]

        if last_frame.max() > 1.0:
            last_frame = last_frame / 255.0
        if last_frame.min() < 0:
            last_frame = (last_frame + 1.0) / 2.0
        
        pil_image = TF.to_pil_image(last_frame.cpu())
        img = TF.to_tensor(pil_image).sub_(0.5).div_(0.5).to(device).unsqueeze(1).to(dtype=dtype)
        
        current_image_latent = pipe.vae.encode_to_latent(img.unsqueeze(0))

video_clips_concat = []
for i, clip in enumerate(all_clips):
    if i == 0:
        video_clips_concat.append(clip)
    else:
        video_clips_concat.append(clip[1:])

video = torch.cat(video_clips_concat, dim=0)  # [Total_T, C, H, W]
video = video.permute(0, 2, 3, 1).float().cpu().numpy()

export_to_video(video, args.output_path, fps=24)
