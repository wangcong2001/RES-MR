#!/bin/bash
DATA_DIR="DATA_DIR_VIB"
OUTPUT_DIR="OUTPUT_DIR_VIB"
mkdir -p $OUTPUT_DIR

python VIB_train.py \
  --data_dir "$DATA_DIR" \
  --output_dir "$OUTPUT_DIR" \
  --latent_dim 128 \
  --shared_dim 512 \
  --dropout 0.1 \
  --lambda_orth 0.15 \
  --beta_kl 0.0003  \
  --temperature 0.1 \
  --pos_weight 3.0 \
  --batch_size 256 \
  --lr 1e-4 \
  --epochs 100 \
  --num_workers 4 \
  --freeze_proj_epochs 3 \
  --use_hard_risk_neg \
  --risk_knn_topk 100 \
  --risk_hard_pool 300 \
  --risk_hard_ratio 0.5 \
  --lambda_var_risk 0.2 \
  --var_gamma 0.5

