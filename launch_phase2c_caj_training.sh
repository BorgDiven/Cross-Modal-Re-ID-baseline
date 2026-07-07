#!/bin/bash
cd /root/data/Cross-Modal-Re-ID-baseline-phase2b-v1p1/ICCV21_CAJ_phase2c

mkdir -p /root/data/Cross-Modal-Re-ID-baseline-phase2b-v1p1/log_phase2c_caj_full
mkdir -p /root/data/Cross-Modal-Re-ID-baseline-phase2b-v1p1/save_model_phase2c_caj_full

source /root/miniconda3/etc/profile.d/conda.sh
conda activate reid

# CAJ default args from main.sh: --method adp --augc 1 --rande 0.5 --alpha 1 --square 1 --gamma 1
nohup python train_ext.py \
  --dataset sysu \
  --lr 0.1 \
  --optim sgd \
  --arch resnet50 \
  --model_path /root/data/Cross-Modal-Re-ID-baseline-phase2b-v1p1/save_model_phase2c_caj_full/ \
  --log_path /root/data/Cross-Modal-Re-ID-baseline-phase2b-v1p1/log_phase2c_caj_full/ \
  --vis_log_path /root/data/Cross-Modal-Re-ID-baseline-phase2b-v1p1/log_phase2c_caj_full/vis_log/ \
  --workers 4 \
  --img_w 144 \
  --img_h 288 \
  --batch-size 8 \
  --test-batch 64 \
  --method adp \
  --augc 1 \
  --rande 0.5 \
  --alpha 1 \
  --square 1 \
  --gamma 1 \
  --margin 0.3 \
  --num_pos 4 \
  --trial 1 \
  --seed 0 \
  --gpu 0 \
  --mode all \
  --save_epoch 20 \
  > /root/data/Cross-Modal-Re-ID-baseline-phase2b-v1p1/phase2c_caj_full.nohup.log 2>&1 &

echo $! > /root/data/Cross-Modal-Re-ID-baseline-phase2b-v1p1/phase2c_caj_full.pid
echo "[Phase2C-CAJ] PID: $(cat /root/data/Cross-Modal-Re-ID-baseline-phase2b-v1p1/phase2c_caj_full.pid)"
echo "[Phase2C-CAJ] Log: /root/data/Cross-Modal-Re-ID-baseline-phase2b-v1p1/phase2c_caj_full.nohup.log"
echo "[Phase2C-CAJ] Ckpt: /root/data/Cross-Modal-Re-ID-baseline-phase2b-v1p1/save_model_phase2c_caj_full/"
