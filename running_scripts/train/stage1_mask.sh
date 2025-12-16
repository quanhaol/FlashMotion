torchrun --nnodes=1 --nproc_per_node=4 --master_port=29500 \
    train.py \
    --config_path configs/train/stage1_mask.yaml \
    --logdir LOG_PATH \
    --data_path DATA_PATH \
    --no_visualize \
    --disable-wandb