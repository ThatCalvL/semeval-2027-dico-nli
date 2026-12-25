"""Combine the probabilities of one or more models into one answer per pair.

    python -m dico.blend NAME [NAME ...]        score the saved cross-validation runs, combined
"""

import sys

import numpy as np

from .data import LABELS
from .train import evaluate, read_run, show

# On held-out pairs, fine-tuned models are 97% sure of their answer on average and right 79% of the time.
# Softening their probabilities keeps one overconfident model from outvoting the others.
TEMPERATURE = 3
# On a reversible pair, a wrong NEGATIVE_OTHER fails all three official scores. A missed NEGATIVE_OTHER
# only lowers weighted F1. So that label has to be twice as well supported as any other.
NEGATIVE_WEIGHT = 0.5


def decide(probabilities):
    """Scores shaped (pairs, labels) from probabilities shaped (models, pairs, labels). The highest one is the answer.

    Both constants are fixed, and each pair is decided on its own.
    """
    soft = np.clip(np.asarray(probabilities, dtype=np.float64), 1e-9, 1) ** (1 / TEMPERATURE)
    scores = (soft / soft.sum(-1, keepdims=True)).mean(0)
    scores[:, LABELS.index("NEGATIVE_OTHER")] *= NEGATIVE_WEIGHT
    return scores / scores.sum(-1, keepdims=True)


def combine(runs, how=decide):
    """One run from several shaped {track: {instance_id: probabilities}}, matching the rows by instance."""
    first = runs[0]
    if any(run[t].keys() != first[t].keys() for run in runs for t in first):
        raise ValueError("these runs predicted different instances; finish the same folds in each")
    return {t: dict(zip(first[t], how(np.array([[run[t][i] for i in first[t]] for run in runs])))) for t in first}


if __name__ == "__main__":
    runs = [read_run(name)[0] for name in sys.argv[1:]]
    print("plain average")
    show(evaluate(combine(runs, lambda probabilities: probabilities.mean(0))))
    print("decision step, as used for submissions")
    show(evaluate(combine(runs)))
