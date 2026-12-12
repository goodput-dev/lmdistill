"""Promotion gate for a distilled student, ported from the archived lmdistill-py.

The student is promoted only when enough samples were judged, enough of them
passed, the mean score is high enough and (if prices are known) it is cheaper.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class EvalSummary:
    samples: int
    pass_rate: float
    mean_score: float
    student_cost_per_request: float | None = None
    teacher_cost_per_request: float | None = None


@dataclass(frozen=True)
class PromotionCriteria:
    min_samples: int = 50
    min_pass_rate: float = 0.90
    min_mean_score: float = 0.80
    min_cost_reduction: float = 0.0

    def check(self, s: EvalSummary) -> tuple[bool, str]:
        if s.samples < self.min_samples:
            return False, f"need {self.min_samples}+ samples (have {s.samples})"
        if s.pass_rate < self.min_pass_rate:
            return False, f"pass rate {s.pass_rate:.1%} < {self.min_pass_rate:.1%}"
        if s.mean_score < self.min_mean_score:
            return False, f"mean score {s.mean_score:.2f} < {self.min_mean_score:.2f}"
        if (
            self.min_cost_reduction > 0
            and s.student_cost_per_request is not None
            and s.teacher_cost_per_request
        ):
            reduction = 1 - s.student_cost_per_request / s.teacher_cost_per_request
            if reduction < self.min_cost_reduction:
                return False, f"cost reduction {reduction:.1%} < {self.min_cost_reduction:.1%}"
        return True, "all criteria met"
