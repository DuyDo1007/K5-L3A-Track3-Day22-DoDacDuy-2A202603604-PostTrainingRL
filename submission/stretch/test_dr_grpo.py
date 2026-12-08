"""Tests with hand-calculated examples for Bonus S4 (Dr. GRPO)."""

import pytest

from submission.stretch.dr_grpo import dr_grpo_aggregate_loss, dr_grpo_advantages


def test_dr_grpo_advantages_hand_calculation():
    # Group [1.0, 0.0, 0.0, 1.0]: mean = 0.5, no division by std -> [+0.5, -0.5, -0.5, +0.5]
    adv, zero_std = dr_grpo_advantages([1.0, 0.0, 0.0, 1.0], G=4)
    assert adv == pytest.approx([0.5, -0.5, -0.5, 0.5])
    assert zero_std == 0.0


def test_dr_grpo_aggregate_loss_hand_calculation():
    # 2 completions, max_completion_length = 4 -> denominator = 2 * 4 = 8
    # Masked sum = (-1.0) + (1.0 + 1.0 + 1.0) = 2.0 -> 2.0 / 8 = 0.25
    tokens = [[-1.0], [1.0, 1.0, 1.0, 5.0]]
    mask = [[1], [1, 1, 1, 0]]
    assert dr_grpo_aggregate_loss(tokens, mask, max_completion_length=4) == pytest.approx(0.25)
