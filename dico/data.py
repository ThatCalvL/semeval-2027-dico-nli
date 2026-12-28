"""Reading the official files and splitting them for cross-validation."""

import csv
import os
import random
from collections import defaultdict
from pathlib import Path
from typing import NamedTuple

LABELS = ("EQUIVALENCE", "FORWARD_ENTAILMENT", "BACKWARD_ENTAILMENT", "NEGATIVE_OTHER")
TRACKS = (1, 2, 3, 4)
DATA = Path(__file__).resolve().parents[1] / "external" / "dico-nli" / "final_data"
RUNS = Path(os.environ.get("DICO_RUNS", Path.home() / "dico-nli-runs"))


class Pair(NamedTuple):
    """One instance, with nothing in it that competition rule 1 forbids a model to use.

    The ID is only for writing the answer next to the right row.
    """

    instance_id: str
    lang1: str
    lang2: str
    text1: str
    text2: str


class Labeled(NamedTuple):
    pair: Pair
    label: str
    pair_id: str


def _read(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def _pair(row):
    return Pair(row["instance_id"], row["text1_lang"], row["text2_lang"], row["text1"], row["text2"])


def load_pairs(path):
    """Read only the columns a test file has. Any other column is ignored."""
    return [_pair(row) for row in _read(path)]


def read_labeled(path):
    """Labelled pairs from a file in the official format."""
    return [Labeled(_pair(row), row["label"], row["pair_id"]) for row in _read(path)]


def load_labeled(split, track):
    return read_labeled(DATA / split / f"dico_nli_{split}_track{track}_participant_labeled.csv")


def save_labeled(path, rows):
    """Write labelled pairs so that read_labeled gives them back."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        out = csv.writer(f)
        out.writerow(["instance_id", "pair_id", "text1_lang", "text2_lang", "text1", "text2", "label"])
        out.writerows([r.pair.instance_id, r.pair_id, *r.pair[1:], r.label] for r in rows)


def add_swapped_negatives(rows):
    """Add NEGATIVE_OTHER pairs in the opposite order.

    The data has both orders for every other label but only one for this label.
    """
    swapped = [
        r._replace(pair=Pair(r.pair.instance_id, r.pair.lang2, r.pair.lang1, r.pair.text2, r.pair.text1))
        for r in rows
        if r.label == "NEGATIVE_OTHER"
    ]
    return rows + swapped


def make_folds(rows, k=5, seed=0):
    """Map each pair_id to a fold.

    A source pair, its reversal and its translations share a pair_id, so they stay
    together. Different pair_ids with an identical phrase pair are kept together too.
    """
    parent = {}

    def root(x):
        while parent[x] != x:
            x = parent[x]
        return x

    kind = {}
    first_with = {}
    for r in rows:
        parent.setdefault(r.pair_id, r.pair_id)
        kind[r.pair_id] = "DIRECTIONAL" if "ENTAILMENT" in r.label else r.label
        phrases = frozenset(t.strip().lower() for t in (r.pair.text1, r.pair.text2))
        parent[root(r.pair_id)] = root(first_with.setdefault(phrases, r.pair_id))

    groups = defaultdict(list)
    for pair_id in sorted(parent):
        groups[root(pair_id)].append(pair_id)

    by_kind = defaultdict(list)
    for members in groups.values():
        by_kind[kind[members[0]]].append(members)

    folds = {}
    dealt = 0
    rng = random.Random(seed)
    for name in sorted(by_kind):
        rng.shuffle(by_kind[name])
        for members in by_kind[name]:
            for pair_id in members:
                folds[pair_id] = dealt % k
            dealt += 1
    return folds
