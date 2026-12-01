"""Optional response-level losses shared by the three training entry points."""

from dataclasses import dataclass, field
from functools import partial
from math import isfinite
from typing import TYPE_CHECKING, Callable

import torch
from accelerate.utils import is_peft_model
from torch import Tensor
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from trl import ScriptArguments


if TYPE_CHECKING:
    from transformers import Trainer


@dataclass
class RegularizationConfig(ScriptArguments):
    regularizer_weight: float = field(default=0.0, metadata={"help": "Weight of the pointwise logistic loss."})

    def __post_init__(self):
        if not isfinite(self.regularizer_weight) or self.regularizer_weight < 0:
            raise ValueError("regularizer_weight must be finite and nonnegative")


# A term takes current/reference token log-probabilities [B, T], a response
# mask [B, T], and binary correctness labels [B]. It returns one scalar loss.
Regularizer = Callable[[Tensor, Tensor, Tensor, Tensor], Tensor]


def pointwise_logistic(student: Tensor, reference: Tensor, mask: Tensor, correctness: Tensor) -> Tensor:
    lengths = mask.sum(dim=1)
    delta = (student - reference.detach()).masked_fill(~mask.bool(), 0).sum(dim=1) / lengths.clamp_min(1)
    sign = 2 * correctness.float() - 1
    losses = F.softplus(-sign * delta)
    return losses.masked_fill(lengths == 0, 0).sum() / (lengths > 0).sum().clamp_min(1)


def token_logps(logits: Tensor, token_ids: Tensor) -> Tensor:
    """Score at unit temperature without retaining a full FP32 vocabulary tensor."""

    def observed(scores, ids):
        scores = scores.float()
        return scores.gather(-1, ids.unsqueeze(-1)).squeeze(-1) - scores.logsumexp(dim=-1)

    chunks = []
    for scores, ids in zip(logits.split(128, dim=1), token_ids.split(128, dim=1)):
        if torch.is_grad_enabled() and scores.requires_grad:
            chunks.append(checkpoint(observed, scores, ids, use_reentrant=False, preserve_rng_state=False))
        else:
            chunks.append(observed(scores, ids))
    return torch.cat(chunks, dim=1)


def _score_response(model, input_ids, attention_mask, start):
    logits = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).logits
    targets = input_ids[:, start:]
    return token_logps(logits[:, -(targets.size(1) + 1) : -1], targets)


@dataclass
class LossHook:
    weight: float
    term: Regularizer
    accelerator: object
    reference_model: torch.nn.Module | None

    def add_loss(
        self, base_loss, model, input_ids, attention_mask, response_mask, correctness, *, student_logps=None, scale=1.0
    ):
        """Add the weighted term at the trainer's gradient accumulation scale."""
        start = input_ids.size(1) - response_mask.size(1)
        if student_logps is None:
            student_logps = _score_response(model, input_ids, attention_mask, start)

        with torch.no_grad():
            if self.reference_model is None:
                base = self.accelerator.unwrap_model(model)
                was_training = base.training
                with base.disable_adapter():
                    try:
                        base.eval()
                        reference_logps = _score_response(model, input_ids, attention_mask, start)
                    finally:
                        base.train(was_training)
            else:
                reference_logps = _score_response(self.reference_model, input_ids, attention_mask, start)
        penalty = self.term(student_logps, reference_logps, response_mask, correctness)
        if penalty.ndim != 0:
            raise ValueError("A regularizer must return a scalar loss")
        return base_loss + scale * self.weight * penalty


RegularizerFactory = Callable[["Trainer"], LossHook]


def make_regularizer_factory(config: RegularizationConfig) -> RegularizerFactory | None:
    """Bind the CLI configuration, deferring reference setup until the trainer exists."""
    if config.regularizer_weight == 0:
        return None
    return partial(build_regularizer, config=config)


def build_regularizer(trainer, config: RegularizationConfig, term: Regularizer = pointwise_logistic):
    """Inject a different response loss by supplying a callable with the Regularizer signature."""
    if config.regularizer_weight == 0:
        return None

    from trl.models import prepare_deepspeed, prepare_fsdp
    from trl.trainer.utils import create_model_from_path, get_config_model_id

    reference = getattr(trainer, "ref_model", None)
    if getattr(trainer.args, "sync_ref_model", False):
        reference = None  # The GRPO KL reference can move during training.
    if reference is None and not is_peft_model(trainer.model):
        kwargs = dict(trainer.args.model_init_kwargs or {})
        if trainer.is_deepspeed_enabled:
            kwargs["device_map"] = None
        reference = create_model_from_path(get_config_model_id(trainer.model.config), **kwargs)
        reference.requires_grad_(False).eval()
        if trainer.is_deepspeed_enabled:
            reference = prepare_deepspeed(reference, trainer.accelerator)
        elif trainer.is_fsdp_enabled:
            reference = prepare_fsdp(reference, trainer.accelerator)
        else:
            reference = trainer.accelerator.prepare_model(reference, evaluation_mode=True)
    return LossHook(config.regularizer_weight, term, trainer.accelerator, reference)
