import math
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from trl import GRPOTrainer

from grpo_train import RegularizedGRPOTrainer
from regularization import RegularizationConfig, build_regularizer


class RegularizationTest(unittest.TestCase):
    def test_hook_changes_mocked_grpo_loss(self):
        base_loss = torch.tensor(2.0)
        # The observed completion token has probability 3/4 under the student and 1/2 under the reference.
        student_logits = torch.tensor([[[math.log(3), 0.0], [0, 0]]])
        model = Mock(training=True, return_value=SimpleNamespace(logits=student_logits))
        reference = Mock(return_value=SimpleNamespace(logits=torch.zeros(1, 2, 2)))
        trainer = object.__new__(RegularizedGRPOTrainer)
        trainer.args = SimpleNamespace(sync_ref_model=False)
        trainer.model = model
        trainer.ref_model = reference
        trainer.accelerator = Mock()
        trainer.current_gradient_accumulation_steps = 1
        trainer.regularizer = build_regularizer(trainer, RegularizationConfig(regularizer_weight=0.1))
        inputs = {
            "prompt_ids": torch.tensor([[1]]),
            "completion_ids": torch.tensor([[0]]),
            "prompt_mask": torch.ones(1, 1),
            "completion_mask": torch.ones(1, 1),
            "correctness": torch.tensor([True]),
        }
        with patch.object(GRPOTrainer, "compute_loss", return_value=base_loss):
            loss = trainer.compute_loss(model, inputs)
        self.assertAlmostEqual(loss.item(), 2.0 + 0.1 * math.log(5 / 3), places=6)
