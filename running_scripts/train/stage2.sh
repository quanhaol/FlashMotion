# Local
torchrun --nnodes=1 --nproc_per_node=4 \
    train.py \
    --config_path configs/train/stage2.yaml \
    --logdir LOG_PATH \
    --data_path DATA_PATH \
    --no_visualize \
    --disable-wandb