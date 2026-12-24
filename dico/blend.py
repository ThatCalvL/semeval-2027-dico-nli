"""Average the saved cross-validation predictions of several runs and score the result.

    python -m dico.blend NAME [NAME ...]
"""

import sys

import numpy as np

from .train import evaluate, read_run, show


def average(runs):
    """Mean probabilities per instance, over runs shaped {track: {instance_id: probabilities}}."""
    first = runs[0]
    if any(run[t].keys() != first[t].keys() for run in runs for t in first):
        raise ValueError("these runs predicted different instances; finish the same folds in each")
    return {t: {i: np.mean([run[t][i] for run in runs], axis=0) for i in first[t]} for t in first}


if __name__ == "__main__":
    show(evaluate(average([read_run(name)[0] for name in sys.argv[1:]])))
