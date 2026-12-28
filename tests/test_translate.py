import numpy as np
import pytest
import torch

from dico import train, translate, writer
from dico.data import Labeled, Pair
from dico.model import load_trained, predict_proba, save_trained

assert not torch.cuda.is_available(), "tests must run on the CPU"


def rows(number, label, *versions, orders=("original", "flipped")):
    """A source pair in several languages, as in the official files. versions are (language, phrase, phrase)."""
    pair_id = f"dico_{number}"
    turn = {"FORWARD_ENTAILMENT": "BACKWARD_ENTAILMENT", "BACKWARD_ENTAILMENT": "FORWARD_ENTAILMENT"}
    found = []
    for lang, a, b in versions:
        for order in orders:
            text = (a, b) if order == "original" else (b, a)
            shown = label if order == "original" else turn.get(label, label)
            found.append(Labeled(Pair(f"{pair_id}__{lang}-{lang}__{order}", lang, lang, *text), shown, pair_id))
    return found


CAR = rows(1, "EQUIVALENCE", ("en", "the car", "the automobile"), ("es", "el coche", "el automóvil"), ("eu", "autoa", "ibilgailua"))
DOG = rows(2, "FORWARD_ENTAILMENT", ("en", "a big dog", "a dog"), ("es", "un perro grande", "un perro"), ("eu", "txakur handi bat", "txakur bat"))
SUN = rows(3, "NEGATIVE_OTHER", ("en", "the sun", "a shoe"), ("es", "el sol", "un zapato"), ("eu", "eguzkia", "zapata bat"), orders=("original",))


def test_each_phrase_gets_its_own_english_even_when_both_orders_have_the_same_label():
    found = translate.phrases(CAR + DOG + SUN)
    assert found == {
        ("es", "el coche"): {"the car"},
        ("es", "el automóvil"): {"the automobile"},
        ("eu", "autoa"): {"the car"},
        ("eu", "ibilgailua"): {"the automobile"},
        ("es", "un perro grande"): {"a big dog"},
        ("es", "un perro"): {"a dog"},
        ("eu", "txakur handi bat"): {"a big dog"},
        ("eu", "txakur bat"): {"a dog"},
        ("es", "el sol"): {"the sun"},
        ("es", "un zapato"): {"a shoe"},
        ("eu", "eguzkia"): {"the sun"},
        ("eu", "zapata bat"): {"a shoe"},
    }


def test_mixed_pairs_add_nothing_to_learn_from():
    mixed = Labeled(Pair("dico_1__es-eu__original", "es", "eu", "el coche", "ibilgailua"), "EQUIVALENCE", "dico_1")
    assert translate.phrases(CAR + [mixed]) == translate.phrases(CAR)


def test_only_the_other_languages_are_replaced():
    table = {("es", "el coche"): "the car"}
    assert translate.in_english(Pair("7", "es", "en", "el coche", "el coche"), table) == Pair("7", "en", "en", "the car", "el coche")


KNOWN = translate.phrases(CAR + DOG + SUN)


@pytest.fixture(scope="module")
def fitted(translator_config):
    return translate.fit(translator_config, KNOWN, seed=0)


def test_it_learns_the_phrases_and_stops_writing_after_them(translator_config, fitted):
    assert translate.translate(*fitted, KNOWN, translator_config) == {k: next(iter(v)) for k, v in KNOWN.items()}


def test_a_translation_ignores_order_and_neighbours(translator_config, fitted):
    unknown = [("es", "una casa"), ("eu", "hiru gizon zahar"), ("es", "corre"), ("eu", "etxea")]
    together = translate.translate(*fitted, unknown, translator_config)
    assert len(set(together.values())) > 1, "the check below needs varied answers"
    assert translate.translate(*fitted, unknown[::-1], translator_config) == together
    assert all(translate.translate(*fitted, [k], translator_config) == {k: v} for k, v in together.items())


def test_a_runaway_translation_is_cut_short(translator_config):
    """Otherwise it would not fit into the models that read it, and the whole prediction would stop."""
    tokenizer, untrained = translate.fit({**translator_config, "epochs": 0}, KNOWN, seed=0)
    table = translate.translate(tokenizer, untrained, [("es", f"palabra {i}") for i in range(8)], translator_config)
    lengths = [len(tokenizer(text)["input_ids"]) for text in table.values()]
    assert 20 < max(lengths) <= 32 + 3  # reading a cut text back can take a few tokens more


def test_a_saved_translator_translates_the_same(translator_config, fitted, tmp_path):
    save_trained(tmp_path / "t", translator_config, *fitted)
    settings, tokenizer, model = writer.load(tmp_path / "t")
    assert settings == translator_config
    assert translate.translate(tokenizer, model, KNOWN, settings) == translate.translate(*fitted, KNOWN, translator_config)


@pytest.fixture
def small_task(tmp_path, monkeypatch):
    """Ten source pairs in all four tracks, and an empty folder for runs."""
    tracks = {1: [], 2: [], 3: [], 4: []}
    for i in range(10):
        text = {lang: (f"{lang} thing {i}", f"{lang} object {i}") for lang in ("en", "es", "eu")}
        for track, lang in enumerate(text, 1):
            tracks[track] += rows(i, "FORWARD_ENTAILMENT", (lang, *text[lang]))
        mixed = Pair(f"dico_{i}__es-en__original", "es", "en", text["es"][0], text["en"][1])
        tracks[4].append(Labeled(mixed, "FORWARD_ENTAILMENT", f"dico_{i}"))
    for module in (translate, train):
        monkeypatch.setattr(module, "RUNS", tmp_path)
        monkeypatch.setattr(module, "load_labeled", lambda split, track: tracks[track])
    monkeypatch.setattr(train, "evaluate", lambda by_track: {"overall": 0.0, "tracks": {}})
    return tracks


def test_no_phrase_is_translated_by_a_model_that_learned_it(translator_config, small_task, monkeypatch):
    learned, fit = [], translate.fit

    def watched(config, known, seed):
        learned.append(set(known))
        return fit(config, known, seed)

    monkeypatch.setattr(translate, "fit", watched)
    translate.cross_validate({**translator_config, "epochs": 1}, folds=[0, 1, 2, 3, 4])
    tables = [translate.read_table(translator_config["name"], fold) for fold in range(5)]
    everything = set(translate.phrases([r for track in small_task.values() for r in track]))
    assert len(everything) == 40
    for table, known in zip(tables, learned):
        assert set(table) and not set(table) & known
        assert set(table) | known == everything
    translate.cross_validate({**translator_config, "epochs": 1}, folds=[0, 1])
    assert len(learned) == 5, "finished folds must not be repeated"


def test_a_held_out_pair_is_answered_in_english_by_the_model_of_its_fold(translator_config, small_task):
    judge = {"name": "tiny", "model": "google/bert_uncased_L-2_H-128_A-2", "kind": "encoder", "lr": 1e-3, "epochs": 1, "batch_size": 8, "max_length": 96}
    train.cross_validate(judge, [3], keep=True)
    translate.cross_validate({**translator_config, "epochs": 1}, [3])
    translate.answer(judge, [3], translator_config["name"])

    written, _ = train.read_run("tiny")
    via_english, folds = train.read_run("tiny-via-en")
    assert folds == [3]
    assert {t: list(ids) for t, ids in via_english.items()} == {t: list(ids) for t, ids in written.items()}
    assert all((via_english[1][i] == written[1][i]).all() for i in written[1]), "English pairs stay as they are"
    table = translate.read_table(translator_config["name"], 3)
    _, tokenizer, model = load_trained(train.RUNS / "tiny" / "fold3-model")
    for track in (2, 3, 4):
        pairs = [translate.in_english(r.pair, table) for r in small_task[track] if r.pair.instance_id in written[track]]
        expected = predict_proba(tokenizer, model, pairs, judge)
        np.testing.assert_allclose([via_english[track][p.instance_id] for p in pairs], expected, atol=1e-6)
