"""Bonus S4: Dr. GRPO objective variant (unnormalized group advantage + fixed-length loss)."""

from __future__ import annotations

import math

from rlvr.objectives import group_advantages


def dr_grpo_advantages(rewards: list[float], G: int) -> tuple[list[float], float]:
    """Dr. GRPO removes std division (scale='none') to avoid difficulty bias."""
    return group_advantages(rewards, G, scale="none")


def dr_grpo_aggregate_loss(
    per_token: list[list[float]],
    mask: list[list[int]],
    max_completion_length: int,
) -> float:
    """Dr. GRPO divides total masked token loss by (num_completions * max_completion_length).

    Removes the response-length bias of GRPO while keeping a constant denominator.
    """
    if isinstance(max_completion_length, bool) or not isinstance(max_completion_length, int) or max_completion_length < 1:
        raise ValueError("max_completion_length must be a positive int")
    if len(per_token) != len(mask):
        raise ValueError("per_token and mask must have equal length")
    if not per_token:
        return 0.0

    total = 0.0
    for row_loss, row_mask in zip(per_token, mask):
        if len(row_loss) != len(row_mask):
            raise ValueError("Row length mismatch")
        for val, m in zip(row_loss, row_mask):
            if not math.isfinite(val) or m not in (0, 1):
                raise ValueError("Invalid token loss or mask")
            if m == 1:
                total += float(val)

    return float(total / (len(per_token) * max_completion_length))
