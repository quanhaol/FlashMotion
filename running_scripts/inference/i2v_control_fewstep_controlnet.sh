CONFIG=configs/inference/wan22_controlnet.yaml
SEED=42
H=1280
W=704
CUDA_VISIBLE_DEVICES=0 python inference.py --config_path $CONFIG \
    --checkpoint_folder /datadrive4/FlashMotion/FastGenerator \
    --controlnet_checkpoint /datadrive4/FlashMotion/FastAdapter/ControlNet/model.pt  \
    --seed $SEED \
    --h $H --w $W \
    --prompt "A cat chasing a butterfly."\
    --image assets/images/cat_butterfly.png \
    --trajectory assets/trajectory/cat_butterfly.mp4 \
    --output_path results/ControlNet/cat_butterfly.mp4 \
    --fewstep \
    --num_clips 1 \