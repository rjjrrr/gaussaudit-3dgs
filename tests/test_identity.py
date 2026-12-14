import pytest

from gaussaudit.identity import action_identity, normalize_indices


def test_action_identity_ignores_ranking_order():
    assert action_identity("clone", [3, 1, 2]) == action_identity("clone", [1, 2, 3])


def test_action_identity_distinguishes_operation():
    assert action_identity("clone", [1]) != action_identity("split", [1])


def test_duplicate_indices_rejected():
    with pytest.raises(ValueError, match="unique"):
        normalize_indices([1, 1])


def test_boolean_is_not_an_index():
    with pytest.raises(ValueError, match="integer"):
        normalize_indices([True])


def test_out_of_range_index_rejected():
    with pytest.raises(ValueError, match="outside"):
        normalize_indices([3], gaussian_count=3)

