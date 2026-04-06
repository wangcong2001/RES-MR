
MODEL_PATH="MODEL_PATH"
LORA_PATH="LORA_PATH"
TEST_FILE="TEST_FILE"
OUTPUT_PATH="OUTPUT_FILE"

echo "LORA_PATH: $LORA_PATH"
echo "TEST_FILE: $TEST_FILE"
echo "OUTPUT_PATH: $OUTPUT_PATH"

export CUDA_VISIBLE_DEVICES=0
python infer_vllm.py \
  --base_model "$MODEL_PATH" \
  --adapter_path "$LORA_PATH" \
  --data_path "$TEST_FILE" \
  --output_path "$OUTPUT_PATH" \
  --max_model_len 8192 \
  --gpu_memory_utilization 0.90 \
  --tensor_parallel_size 1 \
  --max_new_tokens 4096 \