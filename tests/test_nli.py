import random
from collections import Counter

import pytest
import torch

from dico import model, nli, train
from dico.data import LABELS, Pair
from dico.train import optimise

LANGS = ("en", "es", "eu")
RELATIONS = [i % 3 for i in range(900)]
TEXT = {l: [(f"premise {i} {l}", f"hypothesis {i} {l}") for i in range(900)] for l in LANGS}


def words(pair):
    return len(pair.text1.split()) + len(pair.text2.split())


def test_each_sentence_comes_from_the_stated_language_and_the_same_row():
    for pair, relation in nli.mix_languages(TEXT, RELATIONS, 900):
        _, row1, lang1 = pair.text1.split()
        _, row2, lang2 = pair.text2.split()
        assert (lang1, lang2) == (pair.lang1, pair.lang2)
        assert row1 == row2
        assert relation == nli.RELATIONS[RELATIONS[int(row1)]]


def test_every_language_mix_is_equally_likely():
    mixes = Counter((p.lang1, p.lang2) for p, _ in nli.mix_languages(TEXT, RELATIONS, 900))
    assert len(mixes) == 9
    assert min(mixes.values()) > 60  # 100 expected


def test_rows_are_drawn_once_and_the_draw_is_repeatable():
    first = nli.mix_languages(TEXT, RELATIONS, 500)
    assert first == nli.mix_languages(TEXT, RELATIONS, 500)
    assert len({p.text1.split()[1] for p, _ in first}) == 500


def test_empty_and_very_long_sentences_are_skipped():
    text = {l: [("", "a b"), ("word " * 41, "a b"), ("a b", "c d")] for l in LANGS}
    assert [(p.text1, p.text2) for p, _ in nli.mix_languages(text, [0, 0, 0], 1)] == [("a b", "c d")]


def test_too_few_usable_rows_is_an_error():
    with pytest.raises(ValueError, match="only 900"):
        nli.mix_languages(TEXT, RELATIONS, 901)


def test_inference_pairs_become_task_pairs_in_both_directions():
    rows = nli.mix_languages(TEXT, RELATIONS, 900)
    labelled = nli.as_task_pairs(rows, words, random.Random(0))
    relation_of = {p.text1.split()[1]: r for p, r in rows}
    seen = Counter()
    for pair, label in labelled:
        kind, row, lang = pair.text1.split()
        assert lang == pair.lang1
        seen[kind, label] += 1
        if relation_of[row] == "entailment":  # a premise implies its hypothesis
            assert label == ("FORWARD_ENTAILMENT" if kind == "premise" else "BACKWARD_ENTAILMENT")
        else:
            assert label == "NEGATIVE_OTHER"
    assert min(seen["premise", "FORWARD_ENTAILMENT"], seen["hypothesis", "BACKWARD_ENTAILMENT"]) > 110  # 150 expected
    assert sum(n for (_, label), n in seen.items() if label == "NEGATIVE_OTHER") == 150  # half of the 300 entailments


def test_long_pairs_are_left_out():
    rows = nli.mix_languages(TEXT, RELATIONS, 900)
    count = lambda pair: 999 if pair.text1.endswith("7 en") else words(pair)
    assert not any(p.text1.endswith("7 en") for p, _ in nli.as_task_pairs(rows, count, random.Random(0)))


def test_batches_hold_similar_lengths_and_start_with_the_longest():
    lengths = [random.Random(i).randint(5, 160) for i in range(1000)]
    batches = nli.group_by_length(lengths, 8, random.Random(0))
    assert sorted(i for b in batches for i in b) == list(range(1000))
    assert max(lengths[i] for i in batches[0]) == max(lengths)
    spread = [max(lengths[i] for i in b) - min(lengths[i] for i in b) for b in batches]
    assert sum(spread) / len(spread) < 10  # random batches would spread over 120


@pytest.fixture
def tiny(tmp_path, monkeypatch):
    """A config for a tiny language model, a small inference set, and an empty folder for runs."""
    monkeypatch.setattr(model, "RUNS", tmp_path)
    monkeypatch.setattr(nli, "read_aligned", lambda: (TEXT, RELATIONS))
    monkeypatch.setattr(nli, "ROWS", 90)
    return {
        "name": "tiny-nli",
        "model": "trl-internal-testing/tiny-Qwen3ForCausalLM",
        "kind": "llm",
        "nli_first": True,
        "lr": 1e-2,
        "epochs": 1,
        "batch_size": 8,
        "max_length": 64,
        "lora_r": 4,
        "prompt": "1 ({lang1}): {text1}\n2 ({lang2}): {text2}\nAnswer:",
    }


def test_fine_tuning_continues_from_the_inference_stage(tiny):
    nli.train(tiny)
    _, continued = model.load(tiny)
    _, _, saved = model.load_trained(model.nli_folder(tiny))
    _, fresh = model.load({**tiny, "nli_first": False})
    weights, stage, new = (dict(m.named_parameters()) for m in (continued, saved, fresh))
    trainable = [n for n, p in weights.items() if p.requires_grad]
    assert set(trainable) == {n for n, p in new.items() if p.requires_grad}
    assert all(torch.equal(weights[n], stage[n]) for n in trainable)
    assert any(not torch.equal(weights[n], new[n]) for n in trainable if "lora_B" in n)


def test_a_config_can_continue_from_the_inference_stage_of_another_run(tiny):
    nli.train(tiny)
    _, own = model.load(tiny)
    _, borrowed = model.load({**tiny, "name": "another", "nli_first": tiny["name"]})
    borrowed = dict(borrowed.named_parameters())
    assert all(torch.equal(p, borrowed[n]) for n, p in own.named_parameters() if p.requires_grad)
    with pytest.raises(SystemExit, match="python -m dico.nli configs/nobody.json"):
        model.load({**tiny, "nli_first": "nobody"})


def test_a_missing_inference_stage_is_a_clear_error(tiny):
    with pytest.raises(SystemExit, match="python -m dico.nli"):
        model.load(tiny)


def test_an_answer_that_never_occurs_is_not_trained_away(tiny):
    torch.manual_seed(0)
    tokenizer, lm = model.load({**tiny, "nli_first": False})
    head = next(p for n, p in lm.named_parameters() if "score" in n and p.requires_grad)
    before = head.detach().clone()
    pairs = [Pair(str(i), "en", "en", f"thing {i}", f"object {i}") for i in range(24)]
    optimise(tokenizer, lm, pairs, [1 + i % 3 for i in range(24)], [list(range(i, i + 8)) for i in (0, 8, 16)], tiny)
    moved = (head - before).abs().max(1).values
    assert LABELS[0] == "EQUIVALENCE"
    assert moved[0] < 0.05 * moved[1:].min()  # weight decay only


def trained_weights(config):
    _, _, lm = model.load_trained(model.nli_folder(config))
    return {name: p for name, p in lm.named_parameters() if "lora_" in name or "score" in name}


def test_a_paused_stage_goes_on_exactly_where_it_stopped(tiny, monkeypatch):
    monkeypatch.setitem(nli.SETTINGS, "batch_size", 8)
    nli.train(tiny)
    expected = trained_weights(tiny)

    monkeypatch.setattr(train, "SAVE_EVERY", 1)
    parts = {**tiny, "name": "in-parts"}
    runs = 0
    while not (model.nli_folder(parts) / "dico.json").exists():
        nli.train(parts, minutes=0)  # one step at a time
        runs += 1
    assert runs > 3
    assert all(torch.equal(p, expected[name]) for name, p in trained_weights(parts).items())
    assert not list(model.nli_folder(parts).parent.glob("*.pt")), "nothing unfinished may stay behind"


def test_a_paused_stage_is_not_continued_with_other_settings(tiny, monkeypatch):
    monkeypatch.setattr(train, "SAVE_EVERY", 1)
    nli.train(tiny, minutes=0)
    with pytest.raises(SystemExit, match="other settings"):
        nli.train({**tiny, "lora_r": 8, "batch_size": 16, "prompt": "{lang1} {lang2} {text1} / {text2}"}, minutes=0)
