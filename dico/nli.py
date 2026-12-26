"""Teach a language model inference before it sees the task.

    python -m dico.nli configs/NAME.json [--minutes N]

For configs with "nli_first". The encoders used here were already trained on natural language inference (NLI), the
language models were not. The training sets of XNLI (English, Spanish) and XNLIeu (Basque) are translations of each
other, row by row, so a pair can take its two sentences from different languages.

With --minutes it pauses in time, and the same command then goes on exactly where it stopped.
"""

import argparse
import csv
import functools
import json
import random
from itertools import product
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from transformers import set_seed

from .data import LABELS, Pair
from .model import limit_gpu_memory, load, nli_folder, question, save_trained
from .train import optimise

RELATIONS = ("entailment", "neutral", "contradiction")
ROWS = 150_000
SETTINGS = {"lr": 1e-4, "batch_size": 32, "max_length": 160}


def read_aligned():
    """{language: [(premise, hypothesis)]} for the three training sets, and the relations they share."""
    text = {}
    for lang in ("en", "es"):
        path = hf_hub_download(
            "facebook/xnli",
            f"{lang}/train-00000-of-00001.parquet",
            repo_type="dataset",
            revision="b8dd5d7af51114dbda02c0e3f6133f332186418e",
        )
        table = pq.read_table(path).to_pydict()
        text[lang], relations = list(zip(table["premise"], table["hypothesis"])), table["label"]
    path = hf_hub_download(
        "HiTZ/xnli-eu", "xnli.train.eu.mt.tsv", repo_type="dataset", revision="03ecd258226287441042eed753879e101ed68909"
    )
    with open(path, encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE))[1:]
    if [int(r[2]) for r in rows] != relations:
        raise ValueError("the Basque rows do not line up with the English and Spanish ones")
    text["eu"] = [(r[0], r[1]) for r in rows]
    return text, relations


def mix_languages(text, relations, n, seed=0):
    """n random rows as (pair, relation), each sentence in a random language. Skips sentences over 40 words."""
    rng = random.Random(seed)
    mixes = list(product(text, repeat=2))
    rows = []
    for i in rng.sample(range(len(relations)), len(relations)):
        lang1, lang2 = rng.choice(mixes)
        premise, hypothesis = text[lang1][i][0].split(), text[lang2][i][1].split()
        if 0 < len(premise) <= 40 and 0 < len(hypothesis) <= 40:
            rows.append((Pair(str(i), lang1, lang2, " ".join(premise), " ".join(hypothesis)), RELATIONS[relations[i]]))
        if len(rows) == n:
            return rows
    raise ValueError(f"only {len(rows)} usable rows, {n} needed")


def as_task_pairs(rows, count_tokens, rng):
    """The rows as (pair, label) in this task's terms, half of them turned round.

    Keeps every entailment and half as many other pairs, so that three labels are equally common. The fourth,
    EQUIVALENCE, never occurs, because the source data does not mark it.
    """
    implied, other = [], []
    for pair, relation in rows:
        turned = rng.random() < 0.5
        if turned:
            pair = Pair(pair.instance_id, pair.lang2, pair.lang1, pair.text2, pair.text1)
        if count_tokens(pair) > SETTINGS["max_length"]:
            continue
        if relation == "entailment":  # the premise implies the hypothesis
            implied.append((pair, "BACKWARD_ENTAILMENT" if turned else "FORWARD_ENTAILMENT"))
        else:
            other.append((pair, "NEGATIVE_OTHER"))
    return implied + rng.sample(other, len(implied) // 2)


def group_by_length(lengths, size, rng):
    """Batches of row numbers of similar length, in random order. The longest comes first, to show a lack of memory at once."""
    order = list(range(len(lengths)))
    rng.shuffle(order)
    batches = []
    for start in range(0, len(order), 50 * size):
        chunk = sorted(order[start : start + 50 * size], key=lambda i: lengths[i])
        batches += [chunk[j : j + size] for j in range(0, len(chunk), size)]
    rng.shuffle(batches)
    longest = max(lengths)
    batches.sort(key=lambda batch: max(lengths[i] for i in batch) != longest)
    return batches


def train(config, minutes=None):
    """Train on the inference pairs once and save the model where load(config) looks for it. Pauses when the minutes run out."""
    set_seed(0)
    tokenizer, model = load({**config, "nli_first": False})
    settings = {**config, **SETTINGS}
    count_tokens = functools.cache(lambda pair: len(tokenizer(question(pair, config))["input_ids"]))
    rng = random.Random(0)
    pairs, labels = zip(*as_task_pairs(mix_languages(*read_aligned(), ROWS), count_tokens, rng))
    batches = group_by_length([count_tokens(pair) for pair in pairs], settings["batch_size"], rng)
    print(f"{len(pairs)} inference pairs in {len(batches)} steps", flush=True)
    folder = nli_folder(config)
    folder.parent.mkdir(parents=True, exist_ok=True)
    state = folder.with_name("nli-stage-unfinished.pt")
    if optimise(tokenizer, model, pairs, [LABELS.index(label) for label in labels], batches, settings, state=state, minutes=minutes):
        save_trained(folder, config, tokenizer, model)
        print(f"saved {folder}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("config", type=Path)
    parser.add_argument("--gpu-gb", type=float, help="use at most this much GPU memory (default: all that is free, less 2 GB)")
    parser.add_argument("--minutes", type=float, help="pause after this time; run the same command again to go on")
    args = parser.parse_args()
    limit_gpu_memory(args.gpu_gb)
    train(json.loads(args.config.read_text(encoding="utf-8")), args.minutes)
