from __future__ import annotations

import math

import pytest

from lmdistill.recipes import opd_math


def test_reverse_kl_is_student_minus_teacher() -> None:
    assert opd_math.reverse_kl([-0.5, -2.0], [-1.0, -0.5]) == pytest.approx([0.5, -1.5])
    with pytest.raises(ValueError, match="teacher logprob missing"):
        opd_math.reverse_kl([-1.0], [None])
    with pytest.raises(ValueError, match=r"differ|student has"):
        opd_math.reverse_kl([-1.0, -1.0], [-1.0])


def test_advantages_without_discount_are_negative_scaled_kl() -> None:
    assert opd_math.kl_advantages([0.5, -1.5], coef=2.0) == pytest.approx([-1.0, 3.0])


def test_discounted_future_sum_by_hand() -> None:
    # out_2 = 3; out_1 = 2 + 0.5*3 = 3.5; out_0 = 1 + 0.5*3.5 = 2.75
    assert opd_math.discounted_future_sum([1.0, 2.0, 3.0], 0.5) == pytest.approx([2.75, 3.5, 3.0])
    assert opd_math.kl_advantages([1.0, 2.0, 3.0], coef=1.0, discount=0.5) == pytest.approx(
        [-2.75, -3.5, -3.0]
    )


def test_opd_arrays_align_with_targets() -> None:
    prompt = [10, 11, 12]
    completion = [20, 21]
    student = [-0.1, -0.2]
    teacher = [-0.3, -0.05]
    arrays, kl = opd_math.opd_arrays(prompt, completion, student, teacher, coef=1.0)
    assert arrays.input_tokens == [10, 11, 12, 20]
    assert arrays.target_tokens == [11, 12, 20, 21]
    # prompt targets (11, 12) carry nothing; completion targets carry student logprobs and -KL
    assert arrays.logprobs == pytest.approx([0.0, 0.0, -0.1, -0.2])
    assert kl == pytest.approx([0.2, -0.15])
    assert arrays.advantages == pytest.approx([0.0, 0.0, -0.2, 0.15])
    inputs = arrays.loss_fn_inputs()
    assert set(inputs) == {"target_tokens", "logprobs", "advantages"}
    assert all(len(v) == len(arrays.input_tokens) for v in inputs.values())


def test_sft_arrays_weight_only_completion() -> None:
    arrays = opd_math.sft_arrays([1, 2, 3], [4, 5])
    assert arrays.input_tokens == [1, 2, 3, 4]
    assert arrays.target_tokens == [2, 3, 4, 5]
    assert arrays.weights == [0.0, 0.0, 1.0, 1.0]
    truncated = opd_math.sft_arrays([1, 2, 3], [4, 5], max_length=4)
    assert truncated.target_tokens == [2, 3, 4] and truncated.weights == [0.0, 0.0, 1.0]


def test_losses_by_hand() -> None:
    assert opd_math.cross_entropy_loss([-1.0, -2.0, -3.0], [0.0, 1.0, 1.0]) == pytest.approx(5.0)
    assert opd_math.mean_nll([-1.0, -2.0, -3.0], [0.0, 1.0, 1.0]) == pytest.approx(2.5)
    # on-policy the ratio is 1, so the loss is -sum(A)
    assert opd_math.importance_sampling_loss(
        [-1.0, -2.0], [-1.0, -2.0], [0.5, -0.25]
    ) == pytest.approx(-0.25)
    expected = -(math.exp(0.5) * 1.0)
    assert opd_math.importance_sampling_loss([-0.5], [-1.0], [1.0]) == pytest.approx(expected)


def test_matching_teacher_gives_zero_advantage() -> None:
    arrays, kl = opd_math.opd_arrays([1, 2], [3, 4], [-0.7, -1.1], [-0.7, -1.1])
    assert kl == pytest.approx([0.0, 0.0])
    assert arrays.advantages == pytest.approx([0.0, 0.0, 0.0])
