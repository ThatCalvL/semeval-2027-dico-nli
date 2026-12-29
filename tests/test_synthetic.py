from collections import Counter

import pytest
import torch

from dico import synthetic, writer
from dico.data import load_labeled, make_folds, read_labeled
from dico.synthetic import Form, Source, fits, form

assert not torch.cuda.is_available(), "tests must run on the CPU"


def source(label, first, second):
    """A source pair whose Spanish and Basque versions are simply marked."""
    return Source(label, *((text, f"{text} (es)", f"{text} (eu)") for text in (first, second)))


def test_the_source_pairs_give_back_exactly_the_official_rows():
    rows = [r for t in (1, 2, 3, 4) for r in load_labeled("train", t)]
    sources = synthetic.source_pairs(rows)
    assert len(sources) == 1760
    assert sorted(r for name, s in sources.items() for r in synthetic.as_rows(name, s)) == sorted(rows)


def test_the_form_of_a_pair_is_read_from_its_english_version():
    pair = Source("NEGATIVE_OTHER", ("On 5 May 2013", "el 5", "5ean"), ("in June 2013 ,", "en junio", "ekainean"))
    assert form(pair) == Form("NEGATIVE_OTHER", words=(4, 4), preposition=(True, True), digit=(True, True), shared=1)


WANTED = form(source("FORWARD_ENTAILMENT", "a red bus", "a bus"))
LONG = form(source("FORWARD_ENTAILMENT", "the old man with a hat", "the man with a hat"))


@pytest.mark.parametrize(
    "wanted, pair, good",
    [
        (WANTED, source("FORWARD_ENTAILMENT", "a big dog", "a dog"), True),
        (WANTED, source("FORWARD_ENTAILMENT", "a big dog", "the dog"), False),
        (WANTED, source("BACKWARD_ENTAILMENT", "a big dog", "a dog"), False),
        (WANTED, source("FORWARD_ENTAILMENT", "a big dog", "an animal"), False),
        (WANTED, source("FORWARD_ENTAILMENT", "a big dog", "a big animal"), False),
        (WANTED, source("FORWARD_ENTAILMENT", "a big dog", "in dog"), False),
        (WANTED, source("FORWARD_ENTAILMENT", "a 5 dog", "a dog"), False),
        (WANTED, Source("FORWARD_ENTAILMENT", ("a big dog",) * 3, ("a dog", "", "txakur bat")), False),
        (LONG, source("FORWARD_ENTAILMENT", "a small girl on the street", "the girl on a big street"), True),
        (LONG, source("FORWARD_ENTAILMENT", "a small girl on the street", "the girl"), False),
        (LONG._replace(words=(6, 6)), source("FORWARD_ENTAILMENT", "a small girl on the street", "A small girl on the street"), False),
    ],
)
def test_a_twin_must_have_the_form_of_its_pair(wanted, pair, good):
    assert fits(pair, wanted) is good


def test_batches_hold_every_request_once_and_keep_to_the_limits():
    sizes, limits = [50, 60, 90, 40, 70, 80, 55, 65] * 20, [20, 70, 30, 20, 30, 70, 30, 20] * 20
    batches = synthetic.batches(sizes, limits, copies=4)
    assert sorted(i for batch in batches for i in batch) == list(range(160))
    for batch in batches:
        read = 4 * len(batch) * max(sizes[i] for i in batch)
        assert read <= synthetic.READ_AT_ONCE
        assert read + 4 * len(batch) * max(limits[i] for i in batch) <= synthetic.TOKENS_AT_ONCE
    assert len(batches) < 160 / 4
    assert [len(batch) for batch in synthetic.batches([10**6], [20], copies=4)] == [1], "a request that is too long still gets its turn"


CONFIG = {
    "name": "twins",
    "seed": 0,
    "prompt": "{first} / {relation} / {words} / {shared} / {preposition}:",
}


@pytest.fixture(scope="module")
def sources():
    nouns = ["car", "dog", "tree", "house", "cat", "bird", "boat", "shoe", "lake", "road"]
    found = {}
    for i, noun in enumerate(nouns):
        found[f"one-way-{i}"] = source("FORWARD_ENTAILMENT", f"a red {noun}", "a thing")
        found[f"same-{i}"] = source("EQUIVALENCE", f"the {noun}", "my thing")
        found[f"neither-{i}"] = source("NEGATIVE_OTHER", f"with {noun}", "on time")
    return found


def test_it_learns_to_write_the_second_phrase_in_three_languages(translator_config, sources):
    config = {**translator_config, **CONFIG, "lr": 5e-3, "epochs": 60, "batch_size": 2, "micro_batch": 1}
    few = {name: sources[name] for name in ("one-way-0", "same-1", "neither-2")}
    tokenizer, model = synthetic.fit(config, few, seed=0)
    requests = [synthetic.request(config, s.first, form(s)) for s in few.values()]
    answers = synthetic.write(tokenizer, model, requests, limits=[60, 60, 60], copies=8)
    for some, own in zip(answers, few.values()):
        assert [s.second in some for s in few.values()] == [s == own for s in few.values()], "each request gets its own answers"
    assert synthetic.write(tokenizer, model, requests, limits=[3, 3, 3], copies=8) == [[], [], []], "answers that were cut short must be dropped"


@pytest.fixture
def stand_ins(monkeypatch):
    """A writer with a fixed repertoire, and judges who recognise a bad pair by the word they are told to look for."""
    seen = {"learned": [], "judges": []}

    def fit(config, some, seed):
        seen["learned"].append(dict(some))
        return (lambda text, **_: {"input_ids": text.split()}), None

    def write(tokenizer, model, requests, limits, copies=4):
        nouns = ["horse", "wrong", "car", "phone", "apple"]
        say = lambda text: (text, f"{text} (es)", f"{text} (eu)")
        return [[say(f"{start} {noun}") for start in ("a", "my", "on") for noun in nouns] for _ in requests]

    def agreed(judges, pairs):
        seen["judges"].append(list(judges))
        read = {"a": "FORWARD_ENTAILMENT", "my": "EQUIVALENCE", "on": "NEGATIVE_OTHER"}
        return ["BACKWARD_ENTAILMENT" if "wrong" in p.text2 else read[p.text2.split()[0]] for p in pairs]

    monkeypatch.setattr(synthetic, "fit", fit)
    monkeypatch.setattr(synthetic, "write", write)
    monkeypatch.setattr(synthetic, "agreed", agreed)
    monkeypatch.setattr(writer, "load", lambda folder: (CONFIG, *fit(CONFIG, {}, 0)))
    monkeypatch.setattr(synthetic, "save_trained", lambda *args: None)
    return seen


def test_every_twin_copies_its_pair_and_repeats_no_known_one(sources, stand_ins, tmp_path):
    known = {synthetic.english(s) for s in sources.values()} | {synthetic.english(source("EQUIVALENCE", "the car", "my phone"))}
    twins = synthetic.make(CONFIG, sources, known, ["judge"], tmp_path)
    assert len(twins) > 10
    assert all(fits(twin, form(sources[name])) for name, twin in twins.items())
    assert all("wrong" not in twin.second[0] for twin in twins.values()), "the judges did not agree with these"
    pairs = [synthetic.english(twin) for twin in twins.values()]
    assert len(set(pairs)) == len(pairs) and not set(pairs) & known
    assert all(twin.first not in sources[name] for name, twin in twins.items()), "a twin starts from another pair"
    counts = Counter(twin.label for twin in twins.values())
    assert len(set(counts.values())) == 1, "the pairs have as many of each label, so the twins must too"


def save_judges(*folders):
    for folder in folders:
        folder.mkdir(parents=True)
        (folder / "dico.json").write_text("{}", encoding="utf-8")


def test_the_twins_of_a_fold_come_from_the_other_folds_alone(sources, stand_ins, tmp_path, monkeypatch):
    rows = [r for name, s in sources.items() for r in synthetic.as_rows(name, s)]
    track = lambda r: 4 if r.pair.lang1 != r.pair.lang2 else ("en", "es", "eu").index(r.pair.lang1) + 1
    monkeypatch.setattr(synthetic, "RUNS", tmp_path)
    monkeypatch.setattr(synthetic, "load_labeled", lambda split, t: [r for r in rows if track(r) == t and split == "train"])
    fold_of = make_folds(rows)

    save_judges(tmp_path / "small" / "fold3-model")
    with pytest.raises(SystemExit, match="large"):
        synthetic.cross_validate(CONFIG, [3], models=["small", "large"])
    assert not stand_ins["learned"], "a missing judge must be noticed before an hour of writing"

    save_judges(tmp_path / "large" / "fold3-model")
    synthetic.cross_validate(CONFIG, [3], models=["small", "large"])
    learned = stand_ins["learned"][0]
    assert learned == {name: s for name, s in sources.items() if fold_of[name] != 3}
    assert set(map(tuple, stand_ins["judges"])) == {(tmp_path / "small" / "fold3-model", tmp_path / "large" / "fold3-model")}

    made = read_labeled(tmp_path / "twins" / "fold3.csv")
    twins = synthetic.source_pairs(made)
    assert sorted(made) == sorted(r for name, twin in twins.items() for r in synthetic.as_rows(name, twin))
    assert {name.removeprefix("twin-of-") for name in twins} <= set(learned)
    held_out = {synthetic.english(s) for name, s in sources.items() if fold_of[name] == 3}
    assert held_out and not held_out & {synthetic.english(twin) for twin in twins.values()}

    synthetic.cross_validate(CONFIG, [3], models=["small", "large"])
    assert len([some for some in stand_ins["learned"] if some]) == 1, "a finished fold must not be repeated"


def test_final_twins_come_from_all_labelled_data(sources, stand_ins, tmp_path, monkeypatch):
    names = list(sources)
    split_of = {name: "dev" if i % 5 == 0 else "train" for i, name in enumerate(names)}
    rows = {s: [r for name in names if split_of[name] == s for r in synthetic.as_rows(name, sources[name])] for s in ("train", "dev")}
    monkeypatch.setattr(synthetic, "RUNS", tmp_path)
    monkeypatch.setattr(synthetic, "load_labeled", lambda split, t: rows[split] if t == 1 else [])

    save_judges(tmp_path / "judge" / "train-seed0", tmp_path / "judge" / "all-seed0")
    with pytest.raises(SystemExit, match="no-such-run"):
        synthetic.make_final(CONFIG, "train", models=["judge", "no-such-run"])
    assert not stand_ins["learned"]
    synthetic.make_final(CONFIG, "train", models=["judge"])
    synthetic.make_final(CONFIG, "all", models=["judge"])
    learned = [some for some in stand_ins["learned"] if some]
    assert [set(some) for some in learned] == [{n for n in names if split_of[n] == "train"}, set(names)]
    assert {tuple(j) for j in stand_ins["judges"]} == {(tmp_path / "judge" / "train-seed0",), (tmp_path / "judge" / "all-seed0",)}
    assert read_labeled(tmp_path / "twins" / "train.csv") and read_labeled(tmp_path / "twins" / "all.csv")


def test_the_shape_of_the_data_in_numbers(sources):
    numbers = synthetic.shape(sources.values())
    assert numbers["words per phrase, en"] == pytest.approx((3 + 2 + 2 + 2 + 2 + 2) / 6)
    assert numbers["one implies the other: share"] == numbers["same: share"] == numbers["neither: share"] == pytest.approx(1 / 3)
    assert numbers["neither: both start with a preposition"] == 1
    assert numbers["one implies the other: difference in length"] == 1
    assert numbers["same: no word in common"] == 1
    assert numbers["one implies the other: no word in common"] == 0
