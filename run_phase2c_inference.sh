#!/bin/bash
cd /root/data/Cross-Modal-Re-ID-baseline-phase2b-v1p1
source /root/miniconda3/etc/profile.d/conda.sh
conda activate reid

# Override data_path in test.py via sed (just for this run)
# Use the phase2c_unpack as test data (contains same SYSU test set)

python test.py \
  --dataset sysu \
  --method agw \
  --gpu 0 \
  --mode all \
  --resume sysu_agw_p4_n8_lr_0.1_seed_0_phase2c_v1p1_full_best.t \
  --model_path save_model_phase2c_full/ \
  2>&1 | tee phase2c_inference.log
