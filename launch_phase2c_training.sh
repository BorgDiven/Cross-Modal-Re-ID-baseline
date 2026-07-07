#!/bin/bash
cd /root/data/Cross-Modal-Re-ID-baseline-phase2b-v1p1

mkdir -p log_phase2c_full
mkdir -p save_model_phase2c_full

source /root/miniconda3/etc/profile.d/conda.sh
conda activate reid

nohup python train.py \
  --dataset sysu \
  --lr 0.1 \
  --optim sgd \
  --arch resnet50 \
  --model_path save_model_phase2c_full/ \
  --log_path log_phase2c_full/ \
  --vis_log_path log_phase2c_full/vis_log/ \
  --workers 4 \
  --img_w 144 \
  --img_h 288 \
  --batch-size 8 \
  --test-batch 64 \
  --method agw \
  --margin 0.3 \
  --num_pos 4 \
  --trial 1 \
  --seed 0 \
  --gpu 0 \
  --mode all \
  --data_path /root/data/sysu/phase2c_unpack/sysu_filtered \
  --max_epoch 80 \
  --eval_step 2 \
  --save_epoch 20 \
  --run_name phase2c_v1p1_full \
  > phase2c_full.nohup.log 2>&1 &

echo $! > phase2c_full.pid
echo "[Phase2C Training] PID: $(cat phase2c_full.pid)"
echo "[Phase2C Training] Log: /root/data/Cross-Modal-Re-ID-baseline-phase2b-v1p1/phase2c_full.nohup.log"
