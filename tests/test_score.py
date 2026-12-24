import pytest

from dico.data import load_labeled
from dico.score import overall, score


def gold(track):
    return {r.pair.instance_id: r.label for r in load_labeled("dev", track)}


@pytest.mark.parametrize("track", [1, 2, 3, 4])
def test_gold_labels_score_perfectly(track):
    assert score("dev", track, gold(track)) == {"weighted_f1": 1.0, "soft_cons": 1.0, "hard_cons": 1.0}


def test_always_equivalence_is_consistent_but_mostly_wrong():
    result = score("dev", 1, {i: "EQUIVALENCE" for i in gold(1)})
    assert result["soft_cons"] == 1.0
    assert result["hard_cons"] == pytest.approx(87 / 277)


def test_missing_prediction_is_rejected():
    predictions = gold(1)
    predictions.popitem()
    with pytest.raises(Exception, match="missing predictions"):
        score("dev", 1, predictions)


def test_partial_scores_only_the_given_rows():
    first_fifty = {r.pair_id for r in load_labeled("dev", 1)[:50]}
    some = {r.pair.instance_id: r.label for r in load_labeled("dev", 1) if r.pair_id in first_fifty}
    assert score("dev", 1, some, partial=True)["weighted_f1"] == 1.0


def test_overall_is_the_plain_mean():
    a = {"weighted_f1": 0.6, "soft_cons": 0.9, "hard_cons": 0.3}
    b = {"weighted_f1": 0.8, "soft_cons": 0.8, "hard_cons": 0.8}
    assert overall({1: a, 4: b}) == pytest.approx(0.7)
