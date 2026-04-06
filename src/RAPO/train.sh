set -euo pipefail
MODEL_PATH="MODEL_PATH"
LORA_PATH="LORA_PATH"
SFT_MODEL_PATH="SFT_MODEL_PATH"


TRAIN_FILE="TRAIN_FILE"
VAL_FILE="VAL_FILE"
OUTPUT_DIR="OUTPUT_DIR"
PHASE1_MODEL="PHASE1_MODEL"
DEEPSPEED_FILE="DEEPSPEED_FILE"

MAX_SEQ_LENGTH=$((8192))
PER_DEVICE_TRAIN_BATCH=2
PER_DEVICE_EVAL_BATCH=1
GRADIENT_ACCUMULATION_STEPS=8

PROJECT="PROJECT"
EXP_NAME="EXP_NAME"
RUN_ID=""
RESUME_PATH=""

export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export PYTORCH_ALLOC_CONF=expandable_segments:True
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

EXTRA_ARGS=()
if [[ -n "$RUN_ID" ]]; then
    EXTRA_ARGS+=(--swanlab_run_id "$RUN_ID")
fi
if [[ -n "$RESUME_PATH" ]]; then
    EXTRA_ARGS+=(--resume_from_checkpoint "$RESUME_PATH")
fi

NUM_GENERATIONS=4

CMD_ARGS=(
    
    --model_name_or_path "$SFT_MODEL_PATH"
    --train_file "$TRAIN_FILE"
    --val_file "$VAL_FILE"
    --output_dir "$OUTPUT_DIR"
    --drug_risk_cache "drug_risk_cache.pt"
    --num_train_epochs 3
    --per_device_train_batch_size $PER_DEVICE_TRAIN_BATCH
    --gradient_accumulation_steps $GRADIENT_ACCUMULATION_STEPS
    --learning_rate 1e-6
    --logging_steps 5
    --save_strategy "steps"
    --save_steps 50
    --save_total_limit 3
    --use_lora True
    --gradient_checkpointing True
    --bf16 True
    --num_generations $NUM_GENERATIONS
    --max_seq_length $MAX_SEQ_LENGTH
    --swanlab_project "$PROJECT"
    --swanlab_exp_name "$EXP_NAME"
    --report_to "none" 
    --max_completion_length 4096
    --max_prompt_length 4096
    --ds3_gather_for_generation True
    --generation_batch_size 16
    --beta 0.01
    --log_completions True
    --deepspeed "$DEEPSPEED_FILE"
)
if [[ -n "$RUN_ID" ]]; then
    CMD_ARGS+=(--swanlab_run_id "$RUN_ID")
fi
if [[ -n "$RESUME_PATH" ]]; then
    CMD_ARGS+=(--resume_from_checkpoint "$RESUME_PATH")
fi


accelerate launch \
    --num_processes 8 \
    --main_process_port 29500 \
    --num_machines 1 \
    --mixed_precision bf16 \
    --dynamo_backend no \
    run_train.py "${CMD_ARGS[@]}"

