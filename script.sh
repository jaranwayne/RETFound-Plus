#!/usr/bin/env bash
# Fine-tune RETFound Plus on a time-to-event task.
# Replace DATA_PATH and PRETRAINED with your own paths.
DATA_PATH=./data_path
PRETRAINED=./retfound_plus.pth
TASK=htn_incidence

python -m torch.distributed.run --nproc_per_node=1 --master_port=48798 main_finetune.py \
    --batch_size 16 \
    --world_size 1 \
    --epochs 50 \
    --blr 2e-4 --layer_decay 0.65 \
    --weight_decay 0.05 --drop_path 0.2 \
    --data_path ${DATA_PATH} \
    --input_size 224 \
    --eval_times 5 10 \
    --task ${TASK} \
    --finetune ${PRETRAINED}
