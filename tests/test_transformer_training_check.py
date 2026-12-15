import pytest
import torch

from tests.transformer_training_check import compare_pair


def outputs():
    return {
        "loss": torch.ones(22), "forecast": torch.ones(6, 3),
        "gradients": torch.tensor([[1.0, 1e-6]]).repeat(22, 1),
        "parameters": {"large": 1, "small": 1},
    }


def test_small_parameter_is_checked_separately_at_first_update():
    baseline, candidate = outputs(), outputs()
    candidate["gradients"][0, 1] *= 2
    result = compare_pair(baseline, candidate)
    assert result["first_gradient_parameter"] == "small"
    assert not result["first_update_ok"]
    assert result["trajectory_ok"]


@pytest.mark.parametrize("key", ["loss", "gradients", "forecast"])
def test_trajectory_checks_every_record_and_rejects_nonfinite_values(key):
    baseline, candidate = outputs(), outputs()
    assert compare_pair(baseline, candidate)["trajectory_ok"]
    candidate[key][3] = torch.nan
    result = compare_pair(baseline, candidate)
    assert result["first_update_ok"]
    assert not result["trajectory_ok"]
