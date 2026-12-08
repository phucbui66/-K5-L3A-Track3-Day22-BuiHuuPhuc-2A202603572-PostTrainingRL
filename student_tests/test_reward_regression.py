"""Negative cases distinguishing the weak and strict verifiers."""
import pytest
from rlvr.verifiers import verify_final_line, weak_verifier

CASES = [
    ("Ma phieu: 12", "12", False),
    ("Dap so: 012", "12", False),
    ("Ket qua = 12.", "12", False),
    ("So 12.", "12", False),
    ("Ma: 99, dap an: 12.", "12", False),
    ("Dap so: 12 san pham", "12", False),
    ("Dap so: 12.", "12", False),
    ("Dap so: +12", "12", False),
]

NEW_EXPLOIT = {
    "description": "A trailing period makes the weak verifier accept a non-contract answer.",
    "text": "Dap so: 12.",
    "answer": "12",
    "truncated": False,
}


def test_reward_regression_cases():
    assert len(set(CASES)) >= 8


@pytest.mark.parametrize("text,answer,truncated", CASES)
def test_weak_positive_strict_negative(text, answer, truncated):
    assert weak_verifier(text, answer) == 1.0
    assert verify_final_line(text, answer, truncated) == 0.0
