import numpy as np
import pytest

from dico.blend import combine, decide
from dico.data import LABELS

ONE = {1: {"a": np.array([0.7, 0.1, 0.1, 0.1]), "b": np.array([0.1, 0.2, 0.3, 0.4])}}
TWO = {1: {"b": np.array([0.3, 0.2, 0.3, 0.2]), "a": np.array([0.1, 0.7, 0.1, 0.1])}}


def plain(probabilities):
    return probabilities.mean(0)


def answer(probabilities):
    """The label chosen for one pair, from one row of probabilities per model."""
    return LABELS[decide(np.array(probabilities)[:, None])[0].argmax()]


def test_combining_a_model_with_itself_changes_nothing():
    result = combine([ONE, ONE], plain)
    assert result[1].keys() == ONE[1].keys()
    assert all(np.allclose(result[1][i], ONE[1][i]) for i in ONE[1])


def test_rows_are_matched_by_id_not_by_position():
    result = combine([ONE, TWO], plain)
    assert np.allclose(result[1]["a"], [0.4, 0.4, 0.1, 0.1])
    assert np.allclose(result[1]["b"], [0.2, 0.2, 0.3, 0.3])


def test_models_with_different_rows_are_rejected():
    fewer = {1: {"a": ONE[1]["a"]}}
    with pytest.raises(ValueError, match="different instances"):
        combine([ONE, fewer], plain)


def test_decision_by_hand():
    # cube roots .8 .7 .4 .1, divided by their sum of 2, and the last one halved
    scores = np.array([0.4, 0.35, 0.2, 0.025])
    assert np.allclose(decide(np.array([[[0.512, 0.343, 0.064, 0.001]]])), scores / scores.sum())


def test_negative_wins_only_when_it_is_clear():
    assert answer([[0.40, 0.05, 0.05, 0.50]]) == "EQUIVALENCE"
    assert answer([[0.02, 0.01, 0.01, 0.96]]) == "NEGATIVE_OTHER"


def test_each_pair_is_decided_without_looking_at_the_others():
    probabilities = np.random.default_rng(0).dirichlet(np.ones(4), size=(3, 50)).astype(np.float32)
    together = decide(probabilities)
    assert all(np.array_equal(together[i], decide(probabilities[:, i : i + 1])[0]) for i in range(50))
