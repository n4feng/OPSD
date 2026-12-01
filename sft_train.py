import os
from functools import partial

import torch
from datasets import load_dataset
from transformers import AutoTokenizer

from trl import (
    SFTTrainer,
    SFTConfig,
    ModelConfig,
    TrlParser,
    get_kbit_device_map,
    get_peft_config,
    get_quantization_config,
)


from regularization import RegularizationConfig, RegularizerFactory, make_regularizer_factory, token_logps
from tracking import run_training


def make_format_fn(tokenizer, mark_response=False):
    """
    Returns a formatting function that applies the chat template,
    matching the eval prompt format exactly.
    """

    def format_example(example):
        messages = [
            {
                "role": "user",
                "content": f"{example['problem']}\n\nPlease reason step by step, and put your final answer within \\boxed{{}}.",
            },
            {
                "role": "assistant",
                "content": example["solution"],
            },
        ]
        text = tokenizer.apply_chat_template(messages, tokenize=False)
        if mark_response:
            prompt = tokenizer.apply_chat_template(messages[:1], tokenize=False, add_generation_prompt=True)
            prefix = os.path.commonprefix((prompt, text))
            return {"prompt": prefix, "completion": text[len(prefix):]}
        return {"text": text}

    return format_example


def collate_with_response_mask(examples, *, collate):
    batch = collate(examples)
    # Keep TRL's aligned completion mask for the penalty, then restore the
    # full-sequence labels used by this script's primary SFT objective.
    batch["response_mask"] = batch["labels"][:, 1:] != -100
    batch["labels"] = batch["input_ids"].masked_fill(batch["attention_mask"] == 0, -100)
    return batch


class RegularizedSFTTrainer(SFTTrainer):
    def __init__(self, *args, regularizer_factory: RegularizerFactory | None = None, **kwargs):
        super().__init__(*args, **kwargs)
        if regularizer_factory is not None and (self.args.packing or self.padding_free):
            raise ValueError("SFT regularization requires one padded row per solution. Disable packing and padding_free.")
        self.regularizer = regularizer_factory(self) if regularizer_factory is not None else None
        if self.regularizer is not None:
            self.data_collator.completion_only_loss = True
            self.data_collator = partial(collate_with_response_mask, collate=self.data_collator)

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        if self.regularizer is None:
            return super().compute_loss(
                model, inputs, return_outputs=return_outputs, num_items_in_batch=num_items_in_batch
            )
        response_mask = inputs.pop("response_mask")
        loss, outputs = super().compute_loss(model, inputs, return_outputs=True, num_items_in_batch=num_items_in_batch)
        if model.training:
            ids = inputs["input_ids"]
            student = None
            if getattr(outputs, "logits", None) is not None:
                student = token_logps(outputs.logits[:, -ids.size(1) : -1], ids[:, 1:])
            # Trainer divides ordinary microbatch losses after compute_loss, but
            # token-normalized and custom SFT losses arrive already scaled.
            scaled = self.compute_loss_func is not None or (
                self.model_accepts_loss_kwargs and num_items_in_batch is not None
            )
            loss = self.regularizer.add_loss(
                loss, model, ids, inputs["attention_mask"], response_mask,
                torch.ones(ids.size(0), dtype=torch.bool, device=ids.device),  # supervised reference solutions
                student_logps=student, scale=1 / self.current_gradient_accumulation_steps if scaled else 1.0,
            )
        return (loss, outputs) if return_outputs else loss


if __name__ == "__main__":
    parser = TrlParser((RegularizationConfig, SFTConfig, ModelConfig))
    parser.set_defaults(report_to="none")
    script_args, training_args, model_args = parser.parse_args_and_config()
    training_args.report_to = []
    regularizer_factory = make_regularizer_factory(script_args)

    ################
    # Run Name
    ################
    # Extract model name from path (e.g., "Qwen3-1.7B" from "/home/siyanzhao/models/Qwen3-1.7B")
    model_name = model_args.model_name_or_path.split("/")[-1]

    # Format learning rate (e.g., 2e-5 -> "2e-5" or 0.00002 -> "2e-5")
    lr_str = f"{training_args.learning_rate:.0e}".replace("e-0", "e-")

    # Get number of processes from environment (set by accelerate launch)
    num_processes = int(os.environ.get("WORLD_SIZE", 1))

    # Calculate effective batch size
    effective_batch_size = (
        training_args.per_device_train_batch_size * training_args.gradient_accumulation_steps * num_processes
    )

    # Create concise run name
    run_name = (
        f"SFT_{model_name}_" f"lr{lr_str}_" f"bs{effective_batch_size}_" f"ep{training_args.num_train_epochs}"
    )

    ################
    # Model & Tokenizer
    ################
    model_kwargs = dict(
        revision=model_args.model_revision,
        trust_remote_code=model_args.trust_remote_code,
        attn_implementation=model_args.attn_implementation or "flash_attention_2",
        torch_dtype=torch.bfloat16,
        use_cache=False if training_args.gradient_checkpointing else True,
    )

    quantization_config = get_quantization_config(model_args)
    if quantization_config is not None:
        # Passing None would not be treated the same as omitting the argument, so we include it only when valid.
        model_kwargs["device_map"] = get_kbit_device_map()
        model_kwargs["quantization_config"] = quantization_config

    training_args.model_init_kwargs = model_kwargs

    tokenizer = AutoTokenizer.from_pretrained(
        model_args.model_name_or_path,
        revision=model_args.model_revision,
        trust_remote_code=model_args.trust_remote_code,
        padding_side="right",  # Use right padding for SFT
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    ################
    # Dataset
    ################

    dataset = load_dataset("siyanzhao/Openthoughts_math_30k_opsd")
    train_dataset = dataset["train"]
    train_dataset = train_dataset.map(
        make_format_fn(tokenizer, mark_response=regularizer_factory is not None),
        remove_columns=train_dataset.column_names,
    )

    # Take 1% of train for evaluation if no eval split exists
    split_dataset = train_dataset.train_test_split(test_size=0.01, seed=42)
    train_dataset = split_dataset["train"]
    eval_dataset = split_dataset["test"]

    ################
    # Training
    ################
    trainer = RegularizedSFTTrainer(
        model=model_args.model_name_or_path,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=tokenizer,
        peft_config=get_peft_config(model_args),
        regularizer_factory=regularizer_factory,
    )

    run_training(trainer, name=run_name, kind="sft", script_args=script_args, model_args=model_args)
