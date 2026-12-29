"""Enlarge the training data with synthetic pairs that keep its shape.

    python -m dico.synthetic configs/NAME.json --cv --models RUN [RUN ...]                           one set for every fold
    python -m dico.synthetic configs/NAME.json --final --data {train,all} --models RUN [RUN ...]     one set for the final models

Every source pair gets at most one twin: a new pair with the same label and the same form. A language model learns from the
training data to write the second phrase of a pair, in English, Spanish and Basque at once, from the first phrase, the label
and the form. A twin stays only if it has that form, repeats no known pair, and the models of the runs named agree with its
label. The twins of a fold come from the other folds alone, so its held-out pairs stay unseen.

The result is a file in the official format. dico.train adds it to the training rows of a config with "synthetic": "NAME".
"""

import argparse
import gc
import json
import random
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path
from typing import NamedTuple

import torch
from transformers import set_seed

from . import writer
from .blend import decide
from .data import LABELS, RUNS, TRACKS, Labeled, Pair, load_labeled, make_folds, save_labeled
from .model import limit_gpu_memory, load_trained, predict_proba, save_trained

LANGS = ("en", "es", "eu")
TURNED = {"FORWARD_ENTAILMENT": "BACKWARD_ENTAILMENT", "BACKWARD_ENTAILMENT": "FORWARD_ENTAILMENT"}
RELATION = {
    "EQUIVALENCE": "both phrases mean the same",
    "FORWARD_ENTAILMENT": "the first implies the second, but not the other way round",
    "BACKWARD_ENTAILMENT": "the second implies the first, but not the other way round",
    "NEGATIVE_OTHER": "related, but neither implies the other",
}
PREPOSITIONS = frozenset(
    "in on at of by with from to for over under near through into onto after before behind against during around across along down up off "
    "out as between beside above below inside outside towards toward without within via amid among about next".split()
)

ROUNDS = 3  # of writing, each only for the pairs that still have no twin
STARTS = 3  # first phrases tried for a pair in each round
COPIES = 4  # answers written for each of them
JUDGED = 5  # at most so many fitting answers for a pair are shown to the judges in each round
READ_AT_ONCE, TOKENS_AT_ONCE = 9_000, 15_000  # tokens in a batch: of the requests alone, and with their answers


class Source(NamedTuple):
    """A source pair: its label, and each phrase in English, Spanish and Basque."""

    label: str
    first: tuple
    second: tuple


class Form(NamedTuple):
    """What a twin copies from its pair. Measured on the English version, and given for both phrases."""

    label: str
    words: tuple
    preposition: tuple  # does the phrase start with one?
    digit: tuple  # does it contain one?
    shared: int  # number of words that occur in both phrases


def source_pairs(rows):
    """{pair_id: Source}, from rows of all languages."""
    versions = defaultdict(dict)
    for r in rows:
        if r.pair.lang1 == r.pair.lang2:
            versions[r.pair_id, r.pair.instance_id.split("__")[-1]][r.pair.lang1] = r
    found = {}
    for pair_id, order in sorted(versions, key=lambda k: (k[0], k[1] != "original")):  # some pairs exist in the other order only
        if pair_id not in found:
            v = versions[pair_id, order]
            found[pair_id] = Source(v["en"].label, tuple(v[lang].pair.text1 for lang in LANGS), tuple(v[lang].pair.text2 for lang in LANGS))
    return found


def as_rows(pair_id, source):
    """All rows of a source pair, as in the official data: nine mixes of languages, in both orders unless the label is NEGATIVE_OTHER."""
    rows = []
    for (i, a), (j, b) in product(enumerate(LANGS), repeat=2):
        name = f"{pair_id}__{a}-{b}"
        rows.append(Labeled(Pair(f"{name}__original", a, b, source.first[i], source.second[j]), source.label, pair_id))
        if source.label != "NEGATIVE_OTHER":
            turned = TURNED.get(source.label, source.label)
            rows.append(Labeled(Pair(f"{name}__flipped", a, b, source.second[i], source.first[j]), turned, pair_id))
    return rows


def _words(text):
    return "".join(c if c.isalnum() else " " for c in text.lower()).split()


def _look(phrase):
    """Number of words, whether it starts with a preposition, and whether it contains a digit."""
    text = phrase[0]
    return len(text.split()), any(word in PREPOSITIONS for word in _words(text)[:1]), any(c.isdigit() for c in text)


def form(source):
    words, preposition, digit = zip(_look(source.first), _look(source.second))
    return Form(source.label, words, preposition, digit, len(set(_words(source.first[0])) & set(_words(source.second[0]))))


def fits(source, wanted):
    """Whether a pair has the wanted form. A second phrase of over three words may differ by one word, and over two shared words by one."""
    got = form(source)
    return (
        got._replace(words=got.words[:1], shared=0) == wanted._replace(words=wanted.words[:1], shared=0)
        and abs(got.words[1] - wanted.words[1]) <= (wanted.words[1] > 3)
        and abs(got.shared - wanted.shared) <= (wanted.shared > 2)
        and _words(source.first[0]) != _words(source.second[0])
        and all(source.second)
    )


def english(source):
    """The English version of a pair in either order, without case and punctuation, to recognise it again."""
    return frozenset(" ".join(_words(phrase[0])) for phrase in (source.first, source.second))


def request(config, first, wanted):
    return config["prompt"].format(
        first=" | ".join(first),
        relation=RELATION[wanted.label],
        words=wanted.words[1],
        shared=wanted.shared,
        preposition="yes" if wanted.preposition[1] else "no",
    )


def _answer(second):
    return " " + " | ".join(second)


def fit(config, sources, seed):
    """A tokenizer and a model that learned to write the second phrase of these pairs, taken in both orders."""
    tokenizer, model = writer.prepare(config, seed)
    both = [Source(*s) for x in sources.values() for s in (x, (TURNED.get(x.label, x.label), x.second, x.first))]
    writer.learn(tokenizer, model, [(request(config, s.first, form(s)), _answer(s.second)) for s in both], config, seed)
    return tokenizer, model


def batches(sizes, limits, copies):
    """Request numbers for each batch. Answers of the same length go together, because a batch runs until its longest answer ends."""
    out = [[]]
    for i in sorted(range(len(sizes)), key=lambda i: (limits[i], sizes[i])):
        new = out[-1] + [i]
        read = copies * len(new) * max(sizes[j] for j in new)
        if out[-1] and (read > READ_AT_ONCE or read + copies * len(new) * limits[i] > TOKENS_AT_ONCE):
            out.append([i])
        else:
            out[-1] = new
    return out


@torch.inference_mode()
def write(tokenizer, model, requests, limits, copies=COPIES):
    """Random answers to each request, as phrases in the three languages. limits are in tokens. Unfinished answers are dropped."""
    model.eval()
    answers = [[] for _ in requests]
    sizes = [len(ids) for ids in tokenizer(requests, add_special_tokens=False)["input_ids"]]
    for batch in batches(sizes, limits, copies):
        asked = tokenizer([requests[i] for i in batch], return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        written = model.generate(
            **asked,
            do_sample=True,
            temperature=1.0,
            top_p=0.95,
            max_new_tokens=limits[batch[-1]],
            num_return_sequences=copies,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
        )[:, asked["input_ids"].shape[1] :]
        ended = (written == tokenizer.eos_token_id).any(1).tolist()
        for n, text in enumerate(tokenizer.batch_decode(written, skip_special_tokens=True)):
            phrases = tuple(" ".join(phrase.split()) for phrase in text.strip().split("\n")[0].split("|"))
            if ended[n] and len(phrases) == len(LANGS):
                answers[batch[n // copies]].append(phrases)
    return answers


def _free_memory():
    gc.collect()
    torch.cuda.empty_cache()


def agreed(judges, pairs):
    """The label that the saved models give each pair together."""
    votes = []
    for folder in judges:
        config, tokenizer, model = load_trained(folder)
        votes.append(predict_proba(tokenizer, model, pairs, config, batch_size=32))
        del model
        _free_memory()
    return [LABELS[k] for k in decide(votes).argmax(1)]


def make(config, sources, known, judges, folder, seed=0):
    """{pair_id: its twin} for as many source pairs as possible, with every label as common as among the sources.

    known holds the pairs that must not come back, as english() writes them. The writing model is saved in folder.
    """
    rng = random.Random(seed)
    starts = defaultdict(list)
    for pair_id, source in sources.items():
        for phrase in (source.first, source.second):
            starts[_look(phrase)].append((pair_id, phrase))

    if (folder / "dico.json").exists():
        _, tokenizer, model = writer.load(folder)
    else:
        tokenizer, model = fit(config, sources, seed)
        save_trained(folder, config, tokenizer, model)
    set_seed(seed)
    limit = {}  # the longest real answer with so many English words, and a little more
    for source in sources.values():
        for phrase in (source.first, source.second):
            size = len(tokenizer(_answer(phrase), add_special_tokens=False)["input_ids"]) + 4
            limit[_look(phrase)[0]] = max(limit.get(_look(phrase)[0], 0), size)

    wanted, twins, known = {pair_id: form(source) for pair_id, source in sources.items()}, {}, set(known)
    for n in range(ROUNDS):
        if n:
            _, tokenizer, model = writer.load(folder)
        asked = []
        for pair_id, goal in wanted.items():
            options = starts[goal.words[0], goal.preposition[0], goal.digit[0]]
            asked += [(pair_id, phrase) for origin, phrase in rng.sample(options, min(STARTS, len(options))) if origin != pair_id]
        requests = [request(config, first, wanted[pair_id]) for pair_id, first in asked]
        answers = write(tokenizer, model, requests, [limit[wanted[pair_id].words[1]] for pair_id, _ in asked])
        del model
        _free_memory()

        fitting = defaultdict(list)
        for (pair_id, first), some in zip(asked, answers):
            for second in some:
                twin = Source(wanted[pair_id].label, first, second)
                if fits(twin, wanted[pair_id]) and english(twin) not in known:
                    known.add(english(twin))
                    fitting[pair_id].append(twin)
        for some in fitting.values():
            rng.shuffle(some)
        shown = [(pair_id, twin) for pair_id, some in fitting.items() for twin in some[:JUDGED]]
        labels = agreed(judges, [Pair(str(i), "en", "en", twin.first[0], twin.second[0]) for i, (_, twin) in enumerate(shown)])
        for (pair_id, twin), label in zip(shown, labels):
            if label == twin.label and pair_id in wanted:
                twins[pair_id] = twin
                del wanted[pair_id]
        print(f"  round {n + 1}: {len(twins)} of {len(sources)} pairs have a twin", flush=True)

    asked_for, made = (Counter(s.label for s in some.values()) for some in (sources, twins))
    level = min(made[label] / n for label, n in asked_for.items())
    kept = [p for label, n in sorted(asked_for.items()) for p in rng.sample([p for p, t in twins.items() if t.label == label], round(level * n))]
    return {pair_id: twins[pair_id] for pair_id in kept}


def shape(sources):
    """The numbers that describe the form of a set of source pairs."""
    sources = list(sources)
    mean = lambda values: sum(values) / max(len(values), 1)
    numbers = {f"words per phrase, {lang}": mean([len(p[i].split()) for s in sources for p in (s.first, s.second)]) for i, lang in enumerate(LANGS)}
    kinds = {"same": ("EQUIVALENCE",), "one implies the other": tuple(TURNED), "neither": ("NEGATIVE_OTHER",)}
    for kind, labels in kinds.items():
        some = [(_words(s.first[0]), _words(s.second[0]), form(s)) for s in sources if s.label in labels]
        numbers[f"{kind}: share"] = len(some) / len(sources)
        numbers[f"{kind}: difference in length"] = mean([abs(len(a) - len(b)) for a, b, _ in some])
        numbers[f"{kind}: share of common words"] = mean([len(set(a) & set(b)) / max(len(set(a) | set(b)), 1) for a, b, _ in some])
        numbers[f"{kind}: no word in common"] = mean([not f.shared for _, _, f in some])
        numbers[f"{kind}: both start with a preposition"] = mean([all(f.preposition) for _, _, f in some])
        numbers[f"{kind}: with a number"] = mean([any(f.digit) for _, _, f in some])
    return numbers


def _save(path, config, sources, known, judges, seed):
    print(f"{config['name']} {path.stem}: twins for {len(sources)} source pairs", flush=True)
    twins = make(config, sources, known, judges, path.with_name(f"{path.stem}-writer"), seed)
    unfinished = path.with_suffix(".tmp")
    save_labeled(unfinished, [r for pair_id, twin in twins.items() for r in as_rows(f"twin-of-{pair_id}", twin)])
    unfinished.replace(path)
    print(f"  {len(twins)} twins after balancing the labels. Their shape (real / synthetic):")
    for (name, real), new in zip(shape(sources.values()).items(), shape(twins.values()).values()):
        print(f"    {name:<48}{real:6.2f} / {new:.2f}")


def _known(*splits):
    """All labelled source pairs of these splits, and the English versions of every labelled pair there is."""
    rows = {split: [r for t in TRACKS for r in load_labeled(split, t)] for split in ("train", "dev")}
    sources = {pair_id: s for split in splits for pair_id, s in source_pairs(rows[split]).items()}
    return rows, sources, {english(s) for some in rows.values() for s in source_pairs(some).values()}


def _judges(names, part):
    """The saved models of these runs. Checked at once, because they are needed only after an hour of writing."""
    folders = [RUNS / name / part for name in names]
    missing = [str(folder) for folder in folders if not (folder / "dico.json").exists()]
    if missing:
        raise SystemExit(f"no saved model in {', '.join(missing)}")
    return folders


def cross_validate(config, folds, models):
    """Make the twins of every fold from the other folds, judged by the kept models of the same fold."""
    rows, sources, known = _known("train")
    fold_of = make_folds(rows["train"])
    for fold in folds:
        path = RUNS / config["name"] / f"fold{fold}.csv"
        if not path.exists():
            others = {pair_id: s for pair_id, s in sources.items() if fold_of[pair_id] != fold}
            _save(path, config, others, known, _judges(models, f"fold{fold}-model"), config["seed"] + fold)


def make_final(config, data, models):
    """Make the twins for final models from the training set, or from training plus development data."""
    _, sources, known = _known("train", "dev") if data == "all" else _known("train")
    path = RUNS / config["name"] / f"{data}.csv"
    if not path.exists():
        _save(path, config, sources, known, _judges(models, f"{data}-seed0"), config["seed"])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("config", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--cv", action="store_true")
    mode.add_argument("--final", action="store_true")
    parser.add_argument("--models", nargs="+", required=True, metavar="RUN", help="runs whose saved models judge the labels")
    parser.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--data", choices=("train", "all"))
    parser.add_argument("--gpu-gb", type=float, help="use at most this much GPU memory (default: all that is free, less 2 GB)")
    args = parser.parse_args()
    if args.final and args.data is None:
        parser.error("--final needs --data")

    limit_gpu_memory(args.gpu_gb)
    config = json.loads(args.config.read_text(encoding="utf-8"))
    if args.cv:
        cross_validate(config, args.folds, args.models)
    else:
        make_final(config, args.data, args.models)
    if torch.cuda.is_available():
        print(f"peak GPU memory {torch.cuda.max_memory_reserved() / 2**30:.1f} GB")


if __name__ == "__main__":
    main()
