import json
import os
import torch
from dataclasses import dataclass, field
from typing import Optional

from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, HfArgumentParser
from trl import GRPOConfig, ModelConfig, GRPOTrainer
from peft import PeftModel
from swanlab.integration.transformers import SwanLabCallback

from reward_engine import RewardEngine, DrugRiskLookup, RewardConfig, parse_plan


@dataclass
class ScriptArguments:
    train_file: str = field(metadata={"help": "Path to training data "})
    val_file: str = field(metadata={"help": "Path to validation data (jsonl)"})
    drug_risk_cache: str = field(metadata={"help": "Path to offline drug->risk cache (.pt)"})
    max_seq_length: int = field(default=8192, metadata={"help": "Total context length"})
    lora_folder: Optional[str] = field(default=None, metadata={"help": "Path to the pre-trained LoRA adapter folder"})
    use_lora: bool = field(default=True, metadata={"help": "Whether to use LoRA adapter"})
    swanlab_project: str = field(default="Aloe-Medical")
    swanlab_exp_name: str = field(default="PA-RB-SPO")
    swanlab_run_id: Optional[str] = field(default=None)
    ddi_vocab_path: Optional[str] = field(default=None, metadata={"help": "Path to med vocab for DDI filtering"})
    ddi_map_path: Optional[str] = field(default=None, metadata={"help": "Path to med_name2idx.json"})
    ddi_matrix_path: Optional[str] = field(default=None, metadata={"help": "Path to ddi matrix pkl"})
    med_vocab_path: Optional[str] = field(default=None, metadata={"help": "Path to med vocab for hallucination check"})


def main():
    parser = HfArgumentParser((ScriptArguments, GRPOConfig, ModelConfig))
    script_args, training_args, model_args = parser.parse_args_into_dataclasses()

    swanlab_callback = SwanLabCallback(
        project=script_args.swanlab_project,
        experiment_name=script_args.swanlab_exp_name,
        cloud_run_id=script_args.swanlab_run_id if script_args.swanlab_run_id else None,
        config={
            "method": "RAPO",
            "train_file": script_args.train_file,
            "max_seq_len": script_args.max_seq_length,
        },
    )

    tokenizer = AutoTokenizer.from_pretrained(model_args.model_name_or_path, use_fast=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_args.model_name_or_path,
        torch_dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",
    )
    if len(tokenizer) > model.config.vocab_size:
        model.resize_token_embeddings(len(tokenizer))

    if script_args.use_lora:
        from peft import LoraConfig, get_peft_model, TaskType
        peft_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=8,
            lora_alpha=16,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            lora_dropout=0.05,
            bias="none",
        )
        model = get_peft_model(model, peft_config)

    device = next(model.parameters()).device
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    reward_device = torch.device(f"cuda:{local_rank}")

    risk_lookup = DrugRiskLookup(
        cache_path=script_args.drug_risk_cache,
        device=reward_device,
        risk_dim=128,
        pin_memory=False,
    )

    reward_cfg = RewardConfig(
        lambda_acc=1.0,
        lambda_eff=0.1,
        lambda_ddi=7.0,
        lambda_risk=0.1,
        lambda_fmt=5.0,
        lambda_hal=2.0,
        reward_scale=1.0,
        default_boundary=0.4,
        tau0=0.1,
        tau1=0.6,
        warmup_steps=2000,
        topk_risky_frac=0.1,
        ddi_vocab=script_args.ddi_vocab_path,
        ddi_map=script_args.ddi_map_path,
        ddi_matrix=script_args.ddi_matrix_path,
        med_vocab_path=script_args.med_vocab_path,
    )
    reward_engine = RewardEngine(
        risk_lookup=risk_lookup,
        config=reward_cfg,
        default_boundary=reward_cfg.default_boundary,
    )
    reward_func = reward_engine.as_trl_reward_func()

    dataset = load_dataset("json", data_files={"train": script_args.train_file, "eval": script_args.val_file})

    def preprocess(examples):
        system_instruction = (
            "You are an expert clinical reasoning assistant. Your task is to recommend a medication prescription "
            "based on the patient's history, current clinical details, and retrieved medical knowledge.\n\n"
            "You MUST generate a step-by-step reasoning trace following this strict XML format:\n"
            "1. <reasoning>: Wrap the entire reasoning process inside this tag.\n"
            "2. Within <reasoning>, create ONE <step> for EACH diagnosis listed in the [Current Admission] section.\n"
            "   - <think>: Analyze the specific diagnosis using patient context (HPI, PMH, History) and retrieved knowledge.\n"
            "   - <action>: Output the prescription changes for this step using <ADD>, <DROP>, or <KEEP> tags.\n"
            "3. <answer>: After all steps, output the final list of recommended drugs inside this tag.\n\n"
            "Do not output any text outside the XML tags. Ensure the reasoning is clinically sound and the final list is accurate."
        )
        system_prompts = examples.get("instruction", [])
        inputs = examples.get("input", examples.get("prompt", []))
        outputs = examples.get("output", examples.get("completion", []))
        targets = examples.get("target", examples.get("target", []))

        subject_ids = examples.get("subject_id", examples.get("id", ["unknown"] * len(inputs)))
        cond_vecs = examples.get("cond_vec", [None] * len(inputs))
        boundaries = examples.get("risk_boundary", [None] * len(inputs))

        fixed_cond_vecs = []
        for v in cond_vecs:
            if isinstance(v, str):
                try:
                    fixed_cond_vecs.append(json.loads(v))
                except Exception:
                    fixed_cond_vecs.append(None)
            else:
                fixed_cond_vecs.append(v)

        prompts = []
        gold_final = []
        gold_steps = []
        tgt_drugs = []

        for inp, out, syp, tgt in zip(inputs, outputs, system_prompts, targets):
            prompts.append(
                [
                    {"role": "system", "content": syp},
                    {"role": "user", "content": inp},
                ]
            )
            ok, steps, final_list = parse_plan(out)
            gold_final.append(final_list if ok else [])
            tgt_drugs.append(eval(tgt) if isinstance(tgt, str) else tgt)
            gold_steps.append(
                json.dumps(
                    [{"diag": s["diag"], "ADD": s["ADD"], "DROP": s["DROP"], "KEEP": s["KEEP"]} for s in steps],
                    ensure_ascii=False,
                )
            )

        return {
            "prompt": prompts,
            "gold_final_drugs": gold_final,
            "tgt_drugs": tgt_drugs,
            "gold_steps": gold_steps,
            "subject_id": [str(x) for x in subject_ids],
            "cond_vec": fixed_cond_vecs,
            "boundary_bp": boundaries,
        }

    dataset = dataset.map(preprocess, batched=True, desc="Preprocessing")

    training_args.remove_unused_columns = False
    training_args.use_vllm = False
    if getattr(training_args, "max_prompt_length", None) is None:
        training_args.max_prompt_length = script_args.max_seq_length // 2
    if getattr(training_args, "max_completion_length", None) is None:
        training_args.max_completion_length = script_args.max_seq_length - training_args.max_prompt_length

    if getattr(training_args, "gradient_checkpointing", False):
        try:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        except TypeError:
            model.gradient_checkpointing_enable()
        model.config.use_cache = False
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
    model.config.use_cache = False
    training_args.importance_sampling_level = 'sequence'
    trainer = GRPOTrainer(
        model=model,
        args=training_args,
        reward_funcs=reward_func,
        train_dataset=dataset["train"],
        eval_dataset=dataset["eval"],
        processing_class=tokenizer,
        callbacks=[swanlab_callback],
    )

    trainer.train(resume_from_checkpoint=training_args.resume_from_checkpoint)
    trainer.save_model(training_args.output_dir)


if __name__ == "__main__":
    main()