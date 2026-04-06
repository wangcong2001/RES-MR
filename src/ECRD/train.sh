MODEL_PATH="MODEL_PATH"
TRAIN_FILE="TRAIN_FILE"
VAL_FILE="VAL_FILE"
RUN_ID=""

export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export PYTORCH_ALLOC_CONF=expandable_segments:True
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

torchrun --nproc_per_node=8 --master_port=29501 train_sft.py \
  --model_name_or_path "$MODEL_PATH" \
  --train_file "$TRAIN_FILE" \
  --val_file "$VAL_FILE" \
  --deepspeed deepspeed \
  --output_dir "output_dir" \
  --project_name "project_name" \
  --experiment_name "experiment_name" \
  --swanlab_run_id "$RUN_ID" \
  --num_train_epochs 3 \
  --per_device_train_batch_size 1 \
  --per_device_eval_batch_size 1 \
  --gradient_accumulation_steps 16 \
  --learning_rate 2e-4 \
  --max_seq_length 8192 \
  --use_lora True \
  --load_in_4bit False \
  --gradient_checkpointing True \
  --attn_implementation "flash_attention_2" \
  --logging_steps 5 \
  --save_strategy "steps" \
  --save_steps 20 \
  --eval_strategy "steps" \
  --eval_steps 20 \
  --load_best_model_at_end True \
  --r 8 \
  --lora_alpha 16 \
  --lora_dropout 0.05 \