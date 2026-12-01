import math
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from trl import GRPOTrainer

from grpo_train import RegularizedGRPOTrainer
from regularization import RegularizationConfig, make_regularizer_factory


class RegularizationTest(unittest.TestCase):
    def test_optional_hook_changes_mocked_grpo_loss(self):
        base_loss = torch.tensor(2.0)
        # The observed completion token has probability 3/4 under the student and 1/2 under the reference.
        student_logits = torch.tensor([[[math.log(3), 0.0], [0, 0]]])
        model = Mock(training=True, return_value=SimpleNamespace(logits=student_logits))
        reference = Mock(return_value=SimpleNamespace(logits=torch.zeros(1, 2, 2)))

        def initialize(trainer):
            trainer.args = SimpleNamespace(sync_ref_model=False)
            trainer.model = model
            trainer.ref_model = reference
            trainer.accelerator = Mock()
            trainer.current_gradient_accumulation_steps = 1

        self.assertIsNone(make_regularizer_factory(RegularizationConfig()))
        with patch.object(GRPOTrainer, "__init__", initialize):
            unregularized = RegularizedGRPOTrainer()
            regularized = RegularizedGRPOTrainer(
                regularizer_factory=make_regularizer_factory(RegularizationConfig(regularizer_weight=0.1))
            )
        inputs = {
            "prompt_ids": torch.tensor([[1]]),
            "completion_ids": torch.tensor([[0]]),
            "prompt_mask": torch.ones(1, 1),
            "completion_mask": torch.ones(1, 1),
            "correctness": torch.tensor([True]),
        }
        with patch.object(GRPOTrainer, "compute_loss", return_value=base_loss):
            self.assertIs(unregularized.compute_loss(model, inputs), base_loss)
            model.assert_not_called()
            reference.assert_not_called()
            loss = regularized.compute_loss(model, inputs)
        self.assertAlmostEqual(loss.item(), 2.0 + 0.1 * math.log(5 / 3), places=6)
