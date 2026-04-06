import os
import sys
import torch
import numpy as np
from dataclasses import dataclass, field
from typing import Optional, List, Dict
from inspect import signature

from datasets import load_dataset
from transformers import (
    HfArgumentParser,
    TrainingArguments,
    set_seed,
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    Trainer,
    default_data_collator,
)

import swanlab
from swanlab.integration.huggingface import SwanLabCallback


HAS_UNSLOTH = False

@dataclass
class ModelArguments:
    model_name_or_path: str = field(metadata={"help": ""})
    max_seq_length: int = field(default=8192, metadata={"help": ""})
    load_in_4bit: bool = field(default=True, metadata={"help": ""})
    torch_dtype: str = field(default="bfloat16", metadata={"help": ""})
    attn_implementation: str = field(default="flash_attention_2", metadata={"help": ""})
    use_unsloth: bool = field(default=True, metadata={"help": ""})


@dataclass
class DataArguments:
    train_file: str = field(metadata={"help": ""})
    val_file: Optional[str] = field(default=None, metadata={"help": ""})


@dataclass
class LoraArguments:
    use_lora: bool = field(default=True, metadata={"help": ""})
    r: int = field(default=16, metadata={"help": ""})
    lora_alpha: int = field(default=32, metadata={"help": ""})
    lora_dropout: float = field(default=0.05, metadata={"help": ""})
    target_modules: List[str] = field(
        default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        metadata={"help": ""},
    )


@dataclass
class SwanLabArguments:
    project_name: str = field(default="Medical-LLM-Finetune", metadata={"help": ""})
    experiment_name: str = field(default="llama3-sft", metadata={"help": ""})
    swanlab_run_id: Optional[str] = field(default=None, metadata={"help": ""})


class CompletionOnlyCollator:
    def __init__(self, tokenizer, response_template: str, max_seq_length: int):
        self.tokenizer = tokenizer
        self.response_template = response_template
        self.response_template_ids = tokenizer.encode(response_template, add_special_tokens=False)
        self.max_seq_length = max_seq_length

    def __call__(self, batch: List[str]) -> Dict[str, torch.Tensor]:
        enc = self.tokenizer(
            batch,
            truncation=True,
            max_length=self.max_seq_length,
            padding=True,
            return_tensors="pt",
            add_special_tokens=True,
        )
        input_ids = enc["input_ids"]
        labels = input_ids.clone()

        for i, ids in enumerate(input_ids.tolist()):
            start = self._find_sublist(ids, self.response_template_ids)
            if start == -1:
                continue
            labels[i, :start] = -100 
        enc["labels"] = labels
        return enc

    @staticmethod
    def _find_sublist(full: List[int], sub: List[int]) -> int:
        if len(sub) == 0 or len(full) < len(sub):
            return -1
        for i in range(len(full) - len(sub) + 1):
            if full[i : i + len(sub)] == sub:
                return i
        return -1


def preprocess_logits_for_metrics(logits, labels):
    if isinstance(logits, tuple):
        logits = logits[0]
    return logits.argmax(dim=-1)


def compute_metrics(eval_preds):
    preds, labels = eval_preds
    if isinstance(preds, tuple):
        preds = preds[0]
    preds = np.asarray(preds)
    labels = np.asarray(labels)
    mask = labels != -100
    active_preds = preds[mask]
    active_labels = labels[mask]
    if active_labels.size == 0:
        return {"accuracy": 0.0}
    accuracy = float((active_preds == active_labels).mean())
    return {"accuracy": accuracy}


def main():
    parser = HfArgumentParser(
        (ModelArguments, DataArguments, LoraArguments, SwanLabArguments, TrainingArguments)
    )
    if len(sys.argv) == 2 and sys.argv[1].endswith(".json"):
        (model_args, data_args, lora_args, swanlab_args, training_args) = parser.parse_json_file(
            json_file=os.path.abspath(sys.argv[1])
        )
    else:
        (model_args, data_args, lora_args, swanlab_args, training_args) = parser.parse_args_into_dataclasses()

    local_rank = int(os.environ.get("LOCAL_RANK", -1))
    training_args.report_to = "none"
    set_seed(training_args.seed)

    if model_args.torch_dtype == "bfloat16" and torch.cuda.is_bf16_supported():
        torch_dtype = torch.bfloat16
        if local_rank in [-1, 0]:
            pass
        torch_dtype = torch.float16
        if local_rank in [-1, 0]:
            pass

    if local_rank in [-1, 0]:
        swan_cfg = {
            "model": model_args.model_name_or_path,
            "lora": lora_args.use_lora,
            "load_in_4bit": model_args.load_in_4bit,
            "max_seq_length": model_args.max_seq_length,
            "batch_size": training_args.per_device_train_batch_size,
            "learning_rate": training_args.learning_rate,
        }
        if swanlab_args.swanlab_run_id:
            swanlab.init(
                project=swanlab_args.project_name,
                experiment_name=swanlab_args.experiment_name,
                experiment_id=swanlab_args.swanlab_run_id,
                config=swan_cfg,
            )
            swanlab_callback = SwanLabCallback()
        else:
            swanlab_callback = SwanLabCallback(
                project=swanlab_args.project_name,
                experiment_name=swanlab_args.experiment_name,
                config=swan_cfg,
            )
    else:
        swanlab_callback = SwanLabCallback()

    tokenizer = AutoTokenizer.from_pretrained(model_args.model_name_or_path, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    tokenizer.model_max_length = model_args.max_seq_length

    if local_rank in [-1, 0]:
        pass
    model = None
    if model_args.use_unsloth and HAS_UNSLOTH:
        if local_rank in [-1, 0]:
            pass
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=model_args.model_name_or_path,
            max_seq_length=model_args.max_seq_length,
            load_in_4bit=model_args.load_in_4bit,
            attn_implementation=model_args.attn_implementation,
            torch_dtype=torch_dtype,
        )
        if lora_args.use_lora:
            model = FastLanguageModel.get_peft_model(
                model,
                r=lora_args.r,
                lora_alpha=lora_args.lora_alpha,
                lora_dropout=lora_args.lora_dropout,
                target_modules=lora_args.target_modules,
                use_rslora=False,
                bias="none",
                task_type="CAUSAL_LM",
            )
    else:
        if local_rank in [-1, 0]:
            pass
        device_map = None
        if model_args.load_in_4bit:
            device_map = {"": local_rank} if local_rank != -1 else "auto"
        quantization_config = None
        if model_args.load_in_4bit:
            quantization_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch_dtype,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4",
            )
        model = AutoModelForCausalLM.from_pretrained(
            model_args.model_name_or_path,
            torch_dtype=torch_dtype,
            device_map=device_map,
            quantization_config=quantization_config,
            trust_remote_code=True,
            attn_implementation=model_args.attn_implementation,
        )
        if lora_args.use_lora:
            from peft import LoraConfig, get_peft_model, TaskType, prepare_model_for_kbit_training
            if model_args.load_in_4bit:
                model = prepare_model_for_kbit_training(model)
            peft_config = LoraConfig(
                task_type=TaskType.CAUSAL_LM,
                r=lora_args.r,
                lora_alpha=lora_args.lora_alpha,
                target_modules=lora_args.target_modules,
                lora_dropout=lora_args.lora_dropout,
                bias="none",
            )
            model = get_peft_model(model, peft_config)
            if local_rank in [-1, 0]:
                model.print_trainable_parameters()
        else:
            if local_rank in [-1, 0]:
                pass
            model.config.use_cache = False

    if training_args.gradient_checkpointing:
        model.gradient_checkpointing_enable()
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()

    def formatting_prompts_func(examples):
        convos = []
        for inst, inp, out in zip(examples["instruction"], examples["input"], examples["output"]):
            messages = [
                {"role": "system", "content": inst},
                {"role": "user", "content": inp},
                {"role": "assistant", "content": out},
            ]
            text = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=False,
            )
            if len(tokenizer.tokenize(text)) > model_args.max_seq_length:
                continue
            convos.append(text)
        return convos

    data_files = {"train": data_args.train_file}
    if data_args.val_file:
        data_files["test"] = data_args.val_file
    dataset = load_dataset("json", data_files=data_files)

    response_template = "<|start_header_id|>assistant<|end_header_id|>\n\n"
    data_collator = CompletionOnlyCollator(
        tokenizer=tokenizer,
        response_template=response_template,
        max_seq_length=model_args.max_seq_length,
    )

    def map_formatting(example):
        msgs = [
            {"role": "system", "content": example["instruction"]+"\nPlease recommend drugs that are as comprehensive as possible.\n"}, 
            {"role": "user", "content": example["input"]},
            {"role": "assistant", "content": example["output"]},
        ]
        example["text"] = tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=False
        )
        return example

    dataset = dataset.map(map_formatting, remove_columns=[c for c in dataset["train"].column_names if c != "text"])
    train_dataset = dataset["train"]
    eval_dataset = dataset.get("test")
    training_args.remove_unused_columns = False

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=lambda features: data_collator([f["text"] for f in features]),
        tokenizer=tokenizer,
        callbacks=[swanlab_callback],
        compute_metrics=compute_metrics,
        preprocess_logits_for_metrics=preprocess_logits_for_metrics,
    )

    if local_rank in [-1, 0]:
        pass

    resume_checkpoint = training_args.resume_from_checkpoint
    if isinstance(resume_checkpoint, str) and resume_checkpoint.lower() == "true":
        resume_checkpoint = True
        if local_rank in [-1, 0]:
            pass

    trainer.train(resume_from_checkpoint=resume_checkpoint)

    if local_rank in [-1, 0]:
        trainer.save_model(training_args.output_dir)
        tokenizer.save_pretrained(training_args.output_dir)
        swanlab.finish()


if __name__ == "__main__":
    main()