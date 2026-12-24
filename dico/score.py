"""The organisers' own scorer, called on predictions held in memory."""

import sys

from .data import DATA

sys.path.insert(0, str(DATA.parent))

from evaluation_functions.io import read_reference_file  # noqa: E402
from evaluation_functions.metrics import compute_evaluation  # noqa: E402
from evaluation_functions.schemas import PredictionRecord  # noqa: E402
from evaluation_functions.validation import validate_prediction_records, validate_reference_records  # noqa: E402

MEASURES = ("weighted_f1", "soft_cons", "hard_cons")


def score(split, track, predictions, partial=False):
    """Official scores for {instance_id: label}.

    Every instance of the track must be there, unless partial is set. Then only the
    instances present are scored, which is what one cross-validation fold needs.
    """
    reference = read_reference_file(DATA / split / f"dico_nli_{split}_track{track}_reference.csv")
    if partial:
        reference = [r for r in reference if r.instance_id in predictions]
    gold = validate_reference_records(reference)
    labels = validate_prediction_records([PredictionRecord(i, label) for i, label in predictions.items()], gold)
    report = compute_evaluation(gold, labels)
    return {m: getattr(report, m) for m in MEASURES}


def overall(by_track):
    """Plain mean of every score. Our own yardstick for choosing models, not an official one."""
    values = [scores[m] for scores in by_track.values() for m in MEASURES]
    return sum(values) / len(values)
