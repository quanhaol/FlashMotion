CONFIG=configs/inference/wan22_controlnet.yaml
CUDA_VISIBLE_DEVICES=0 python inference.py --config_path $CONFIG \
    --checkpoint_folder wan_models/Wan2.2-TI2V-5B-Turbo \
    --controlnet_checkpoint $FASTADAPTER_CHECKPOINT  \
    --seed $SEED \
    --h 704 --w 1280 \
    --prompt $PROMPT \
    --image $IMAGE \
    --trajectory $TRAJECTORY \
    --output_path $OUTPATH \
    --fewstep \
    --num_clips 1 \