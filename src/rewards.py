from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from src.sandbox import execute_sql_with_timeout, results_match


FORMAT_REWARD = 0.5
EXECUTION_REWARD = 0.5
CORRECTNESS_REWARD = 2.0

COMPLETION_PATTERN = re.compile(
    r"""
    \A\s*
    <think>\s*(?P<thinking>.+?)\s*</think>
    \s*
    ```sql\s*(?P<sql>.+?)\s*```
    \s*\Z
    """,
    flags=re.IGNORECASE | re.DOTALL | re.VERBOSE,
)


@dataclass(frozen=True)
class RewardBreakdown:
    format_reward: float = 0.0
    execution_reward: float = 0.0
    correctness_reward: float = 0.0

    @property
    def total(self) -> float:
        return (
            self.format_reward
            + self.execution_reward
            + self.correctness_reward
        )


def extract_sql(completion: str) -> str | None:
    """Extract SQL when the entire completion follows the required format."""
    match = COMPLETION_PATTERN.fullmatch(completion)

    if match is None:
        return None

    return match.group("sql").strip()


def format_reward_func(
    completions: list[str],
    **_: object,
) -> list[float]:
    """Return the format reward expected by a GRPO-style batch."""
    return [
        FORMAT_REWARD if extract_sql(completion) is not None else 0.0
        for completion in completions
    ]


def score_completion(
    completion: str,
    ground_truth_sql: str,
    database_path: str | Path,
    timeout: float = 2.0,
) -> RewardBreakdown:
    """Score one model completion using executable SQL results."""
    candidate_sql = extract_sql(completion)

    if candidate_sql is None:
        return RewardBreakdown()

    candidate_result = execute_sql_with_timeout(
        database_path,
        candidate_sql,
        timeout=timeout,
    )

    if candidate_result.status != "success":
        return RewardBreakdown(format_reward=FORMAT_REWARD)

    expected_result = execute_sql_with_timeout(
        database_path,
        ground_truth_sql,
        timeout=timeout,
    )

    if expected_result.status != "success":
        raise ValueError(
            f"Ground-truth SQL failed: {expected_result.error}"
        )

    correctness_reward = (
        CORRECTNESS_REWARD
        if results_match(candidate_result, expected_result)
        else 0.0
    )

    return RewardBreakdown(
        format_reward=FORMAT_REWARD,
        execution_reward=EXECUTION_REWARD,
        correctness_reward=correctness_reward,
    )