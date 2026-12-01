import os
from functools import partial

import torch
from datasets import load_dataset
from transformers import AutoTokenizer

from trl import (
    GRPOTrainer,
    GRPOConfig,
    ModelConfig,
    TrlParser,
    get_kbit_device_map,
    get_peft_config,
    get_quantization_config,
)
from dataclasses import dataclass, field

from regularization import (
    RegularizationConfig,
    RegularizerFactory,
    _score_response,
    make_regularizer_factory,
    token_logps,
)
from rewards import extract_boxed_answer, reward_correctness
from tracking import run_training, track_trajectory_perplexity


@dataclass
class CustomScriptArguments(RegularizationConfig):
    """Extended script arguments with GRPO-specific options."""

    run_config: str = field(
        default=None,
        metadata={
            "help": "Run name for this experiment. Will be used for both the output directory "
            "(appended to output_dir) and the SQLite run name. If not specified, will generate "
            "automatic name based on hyperparameters."
        },
    )


class RegularizedGRPOTrainer(GRPOTrainer):
    def __init__(self, *args, regularizer_factory: RegularizerFactory | None = None, **kwargs):
        super().__init__(*args, **kwargs)
        self.regularizer = regularizer_factory(self) if regularizer_factory is not None else None

    def _calculate_rewards(self, inputs, prompts, completions, completion_ids_list):
        rewards = super()._calculate_rewards(inputs, prompts, completions, completion_ids_list)
        if self.model.training and self.regularizer is not None:
            # TRL gathers rewards across ranks before computing group-relative advantages.
            start = self.accelerator.process_index * len(prompts)
            self._local_correctness = rewards[start : start + len(prompts), 0]
        return rewards

    def _generate_and_score_completions(self, inputs):
        batch = super()._generate_and_score_completions(inputs)
        if self.model.training and self.regularizer is not None:
            # Keep labels aligned when TRL shuffles, splits, and reuses this rollout batch.
            batch["correctness"] = self._local_correctness
            del self._local_correctness
        return batch

    def _get_per_token_logps_and_entropies(self, model, input_ids, attention_mask, logits_to_keep, *args, **kwargs):
        captured = getattr(self, "_loss_logps", None)
        if captured is None:
            return super()._get_per_token_logps_and_entropies(
                model, input_ids, attention_mask, logits_to_keep, *args, **kwargs
            )

        # Use unit-temperature scores from TRL's training forward, including chunked batches.
        def capture_logits(module, args, model_inputs, output):
            targets = model_inputs["input_ids"][:, -logits_to_keep:]
            with torch.set_grad_enabled(torch.is_grad_enabled() and self.regularizer is not None):
                captured.append(token_logps(output.logits[:, -(logits_to_keep + 1) : -1], targets))

        with model.register_forward_hook(capture_logits, with_kwargs=True):
            return super()._get_per_token_logps_and_entropies(
                model, input_ids, attention_mask, logits_to_keep, *args, **kwargs
            )

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        track_perplexity = getattr(self, "_trajectory_perplexity_totals", None) is not None
        if not model.training or (self.regularizer is None and not track_perplexity):
            return super().compute_loss(model, inputs, return_outputs, num_items_in_batch)
        self._loss_logps = captured = []
        try:
            loss = super().compute_loss(model, inputs, return_outputs, num_items_in_batch)
        finally:
            del self._loss_logps
        input_ids = torch.cat((inputs["prompt_ids"], inputs["completion_ids"]), dim=1)
        completion_mask = inputs["completion_mask"]
        attention_mask = torch.cat((inputs["prompt_mask"], completion_mask), dim=1)
        if "tool_mask" in inputs:
            completion_mask = completion_mask * inputs["tool_mask"]
        if not captured:  # Fused Liger loss does not expose per-token logits.
            with torch.set_grad_enabled(torch.is_grad_enabled() and self.regularizer is not None):
                captured.append(_score_response(model, input_ids, attention_mask, inputs["prompt_ids"].size(1)))
        student_logps = captured[0] if len(captured) == 1 else torch.cat(captured, dim=0)
        track_trajectory_perplexity(self, student_logps, completion_mask)
        if self.regularizer is None:
            return loss
        return self.regularizer.add_loss(
            loss, model, input_ids, attention_mask, completion_mask, inputs["correctness"],
            student_logps=student_logps,
            scale=1.0 / self.current_gradient_accumulation_steps,
        )


def completion_rows(trainer, _step):
    # TRL collects these across ranks before invoking Trainer.on_log.
    logs = trainer._logs
    rows = []
    seen = set()
    for index, (prompt, completion, advantage) in enumerate(zip(logs["prompt"], logs["completion"], logs["advantages"])):
        if trainer.log_unique_prompts and prompt in seen:
            continue
        seen.add(prompt)
        rows.append({
            "prompt": prompt,
            "completion": completion,
            "advantage": advantage,
            "rewards": {name: values[index] for name, values in logs["rewards"].items()},
        })
    return rows


def make_format_prompt(tokenizer):
    """
    Returns a formatting function that applies the tokenizer's chat template.
    """

    def format_prompt(example):
        messages = [
            {
                "role": "user",
                "content": f"Problem: {example['Question']}\nPlease reason step by step, and put your final answer within \\boxed{{}}.",
            }
        ]
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        return {"prompt": prompt, "Answer": example["Answer"]}

    return format_prompt


if __name__ == "__main__":
    parser = TrlParser((CustomScriptArguments, GRPOConfig, ModelConfig))
    parser.set_defaults(report_to="none")
    script_args, training_args, model_args = parser.parse_args_and_config()
    training_args.report_to = []

    ################
    # Run Name & Output Directory
    ################
    # Format learning rate (e.g., 2e-5 -> "2e-5")
    lr_str = f"{training_args.learning_rate:.0e}".replace("e-0", "e-")

    # Get number of processes from environment (set by accelerate launch)
    num_processes = int(os.environ.get("WORLD_SIZE", 1))

    # Calculate effective batch size
    effective_batch_size = (
        training_args.per_device_train_batch_size * training_args.gradient_accumulation_steps * num_processes
    )

    # Use custom run_config if provided, otherwise generate automatic name
    if script_args.run_config:
        run_name = f"{script_args.run_config}_lr{lr_str}_bs{effective_batch_size}"
        # Append run_config to output_dir if it doesn't already end with it
        if not training_args.output_dir.endswith(script_args.run_config):
            from pathlib import Path

            training_args.output_dir = str(Path(training_args.output_dir) / script_args.run_config)
    else:
        # Extract model name from path
        model_name = model_args.model_name_or_path.split("/")[-1]

        # Create concise run name
        run_name = (
            f"GRPO_{model_name}_"
            f"lr{lr_str}_"
            f"bs{effective_batch_size}_"
            f"gen{training_args.num_generations}_"
            f"temp{training_args.temperature}"
        )

    # Print configuration info
    print(f"\n{'='*80}")
    print(f"RUN CONFIGURATION")
    print(f"{'='*80}")
    print(f"Run Name: {run_name}")
    print(f"Output Directory: {training_args.output_dir}")
    print(f"Num Generations: {training_args.num_generations}")
    print(f"Temperature: {training_args.temperature}")
    print(f"Max Prompt Length: {training_args.max_prompt_length}")
    print(f"Max Completion Length: {training_args.max_completion_length}")
    print(f"{'='*80}\n")

    ################
    # Model & Tokenizer
    ################
    # Determine dtype
    if hasattr(model_args, "torch_dtype") and model_args.torch_dtype is not None:
        if isinstance(model_args.torch_dtype, str):
            dtype_map = {
                "bfloat16": torch.bfloat16,
                "bf16": torch.bfloat16,
                "float16": torch.float16,
                "fp16": torch.float16,
                "float32": torch.float32,
                "fp32": torch.float32,
            }
            model_dtype = dtype_map.get(model_args.torch_dtype.lower(), torch.bfloat16)
        else:
            model_dtype = model_args.torch_dtype
    elif hasattr(model_args, "dtype") and model_args.dtype is not None:
        model_dtype = model_args.dtype
    else:
        model_dtype = torch.bfloat16

    print(f"\n{'='*80}")
    print(f"Loading model with dtype: {model_dtype}")
    print(f"Using attention implementation: {model_args.attn_implementation or 'flash_attention_2'}")
    print(f"{'='*80}\n")

    model_kwargs = dict(
        revision=model_args.model_revision,
        trust_remote_code=model_args.trust_remote_code,
        attn_implementation=model_args.attn_implementation or "flash_attention_2",
        torch_dtype=model_dtype,
        use_cache=False if training_args.gradient_checkpointing else True,
    )

    quantization_config = get_quantization_config(model_args)
    if quantization_config is not None:
        model_kwargs["device_map"] = get_kbit_device_map()
        model_kwargs["quantization_config"] = quantization_config

    training_args.model_init_kwargs = model_kwargs

    tokenizer = AutoTokenizer.from_pretrained(
        model_args.model_name_or_path,
        revision=model_args.model_revision,
        trust_remote_code=model_args.trust_remote_code,
        padding_side="left",
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    ################
    # Dataset
    ################
    # Load the math dataset with ground truth solutions
    dataset = load_dataset("siyanzhao/Openthoughts_math_30k_opsd")
    train_dataset = dataset["train"]

    # Apply the format_prompt function to create the expected structure
    format_prompt = make_format_prompt(tokenizer)
    train_dataset = train_dataset.map(format_prompt, remove_columns=train_dataset.column_names)
    split_dataset = train_dataset.train_test_split(test_size=0.007, seed=42)
    train_dataset = split_dataset["train"]
    eval_dataset = split_dataset["test"]

    ################
    # Training
    ################
    trainer = RegularizedGRPOTrainer(
        model=model_args.model_name_or_path,
        reward_funcs=reward_correctness,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=tokenizer,
        peft_config=get_peft_config(model_args),
        regularizer_factory=make_regularizer_factory(script_args),
    )

    # Auto-resume from latest checkpoint if one exists
    resume_from_checkpoint = None
    if os.path.isdir(training_args.output_dir):
        checkpoints = sorted(
            [d for d in os.listdir(training_args.output_dir) if d.startswith("checkpoint-")],
            key=lambda x: int(x.split("-")[-1]),
        )
        if checkpoints:
            resume_from_checkpoint = os.path.join(training_args.output_dir, checkpoints[-1])
            print(f"Resuming from checkpoint: {resume_from_checkpoint}")

    run_training(
        trainer,
        name=run_name,
        kind="grpo",
        script_args=script_args,
        model_args=model_args,
        checkpoint=resume_from_checkpoint,
        completion_rows=partial(completion_rows, trainer) if training_args.log_completions else None,
    )
