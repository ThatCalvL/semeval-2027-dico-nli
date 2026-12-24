import numpy as np
import pytest

from dico.blend import average

ONE = {1: {"a": np.array([0.7, 0.1, 0.1, 0.1]), "b": np.array([0.1, 0.2, 0.3, 0.4])}}
TWO = {1: {"b": np.array([0.3, 0.2, 0.3, 0.2]), "a": np.array([0.1, 0.7, 0.1, 0.1])}}


def test_averaging_a_model_with_itself_changes_nothing():
    result = average([ONE, ONE])
    assert result[1].keys() == ONE[1].keys()
    assert all(np.allclose(result[1][i], ONE[1][i]) for i in ONE[1])


def test_rows_are_matched_by_id_not_by_position():
    result = average([ONE, TWO])
    assert np.allclose(result[1]["a"], [0.4, 0.4, 0.1, 0.1])
    assert np.allclose(result[1]["b"], [0.2, 0.2, 0.3, 0.3])


def test_models_with_different_rows_are_rejected():
    fewer = {1: {"a": ONE[1]["a"]}}
    with pytest.raises(ValueError, match="different instances"):
        average([ONE, fewer])
