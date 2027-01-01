import csv
import hashlib
import io
import json
import shutil
import zipfile
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from dico import predict as predict_module
from dico import translate, writer
from dico.blend import decide
from dico.data import LABELS, Pair, load_pairs
from dico.model import load, load_trained, predict_proba, save_trained
from dico.predict import TURNED, check_languages, check_phase, predict, turned, write_zip


def pairs(n, prefix="t"):
    return [Pair(f"{prefix}{i:03d}", "es", "eu", "niño, feliz", "ume pozik") for i in range(n)]


def probs(labels):
    return np.eye(4)[[LABELS.index(label) for label in labels]]


GOOD = {
    1: (pairs(3), probs(["EQUIVALENCE", "NEGATIVE_OTHER", "FORWARD_ENTAILMENT"])),
    4: (pairs(2, "m"), probs(["BACKWARD_ENTAILMENT", "EQUIVALENCE"])),
}


def test_zip_holds_only_the_official_files_at_the_root(tmp_path):
    out = tmp_path / "s.zip"
    write_zip(out, GOOD)
    with zipfile.ZipFile(out) as z:
        assert z.namelist() == ["track1_predictions.csv", "track4_predictions.csv"]
        raw = z.read("track1_predictions.csv")
    assert raw.startswith(b"instance_id,label")  # no byte-order mark
    assert list(csv.reader(io.StringIO(raw.decode("utf-8")))) == [
        ["instance_id", "label"],
        ["t000", "EQUIVALENCE"],
        ["t001", "NEGATIVE_OTHER"],
        ["t002", "FORWARD_ENTAILMENT"],
    ]


def test_description_is_added_when_given(tmp_path):
    note = tmp_path / "anything.txt"
    note.write_text("team", encoding="utf-8")
    write_zip(tmp_path / "s.zip", GOOD, description=note)
    with zipfile.ZipFile(tmp_path / "s.zip") as z:
        assert z.namelist()[-1] == "description.txt"
        assert z.read("description.txt") == b"team"


@pytest.mark.parametrize(
    "bad, message",
    [
        ({}, "no tracks"),
        ({1: ([], np.zeros((0, 4)))}, "track 1 is empty"),
        ({2: (pairs(2) + pairs(1), probs(["EQUIVALENCE"] * 3))}, "track 2 repeats"),
        ({3: (pairs(2), probs(["EQUIVALENCE"]))}, "track 3 has 2 instances but 1 predictions"),
        ({4: (pairs(1), np.full((1, 4), np.nan))}, "track 4 has invalid probabilities"),
    ],
)
def test_bad_input_stops_with_a_clear_error_and_writes_nothing(tmp_path, bad, message):
    out = tmp_path / "s.zip"
    with pytest.raises(ValueError, match=message):
        write_zip(out, bad)
    assert not out.exists()


def test_final_phase_needs_a_description_and_dev_phase_must_not_have_one(tmp_path):
    note = tmp_path / "description.txt"
    note.write_text("team", encoding="utf-8")
    check_phase("final", note)
    check_phase("dev", None)
    with pytest.raises(SystemExit, match="needs --description"):
        check_phase("final", None)
    with pytest.raises(SystemExit, match="must not"):
        check_phase("dev", note)
    note.write_text("  \n", encoding="utf-8")
    with pytest.raises(SystemExit, match="empty"):
        check_phase("final", note)


@pytest.mark.parametrize(
    "track, langs, good",
    [(1, "en en", True), (2, "es es", True), (3, "eu eu", True), (4, "en eu", True), (4, "eu es", True), (2, "eu eu", False), (1, "en es", False), (4, "es es", False), (4, "en fr", False)],
)
def test_a_file_must_have_the_languages_of_its_track(track, langs, good):
    some = [Pair("t1", *langs.split(), "a secret phrase", "another one")]
    if good:
        return check_languages(track, some)
    with pytest.raises(SystemExit, match=f"track {track}: 1 of 1 pairs") as stop:
        check_languages(track, some)
    assert "secret" not in str(stop.value), "nobody may see the phrases, not even in an error"


def test_manifest_identifies_the_zip_its_inputs_and_models(tmp_path):
    source = tmp_path / "in.csv"
    source.write_text("x", encoding="utf-8")
    out = tmp_path / "s.zip"
    write_zip(out, GOOD, manifest={"inputs": [source], "models": ["runs/a"]})
    record = json.loads((tmp_path / "s.zip.json").read_text(encoding="utf-8"))
    assert record["zip_sha256"] == hashlib.sha256(out.read_bytes()).hexdigest()
    assert record["inputs"] == {str(source): hashlib.sha256(b"x").hexdigest()}
    assert record["models"] == ["runs/a"]
    assert len(record["commit"].removesuffix("-dirty")) == 40
    assert record["labels"] == {"1": {"EQUIVALENCE": 1, "FORWARD_ENTAILMENT": 1, "NEGATIVE_OTHER": 1}, "4": {"BACKWARD_ENTAILMENT": 1, "EQUIVALENCE": 1}}


TINY = {"name": "tiny", "model": "google/bert_uncased_L-2_H-128_A-2", "kind": "encoder", "max_length": 96}
WORDS = "dog house river blue seven walking market under silver door".split()


@pytest.fixture(scope="module")
def two_models(tmp_path_factory):
    """Two saved models whose untrained answer layers differ."""
    folders = []
    for seed in (1, 2):
        torch.manual_seed(seed)
        folder = tmp_path_factory.mktemp("models") / f"seed{seed}"
        save_trained(folder, TINY, *load(TINY))
        folders.append(folder)
    return folders


@pytest.fixture
def test_file(tmp_path):
    """A file as in the final phase: opaque IDs, and no pair_id or label column."""
    lines = [f"{i:04d},en,es,the {a} by the {b},el {b}" for i, (a, b) in enumerate(zip(WORDS, WORDS[::-1]))]
    path = tmp_path / "test.csv"
    path.write_text("\n".join(["instance_id,text1_lang,text2_lang,text1,text2", *lines]) + "\n", encoding="utf-8")
    return path


def run_command(monkeypatch, out, source, models, note, *more):
    argv = ["predict", "--phase", "final", "--track", "4", str(source), "--models", *map(str, models), "--out", str(out), "--description", str(note), *more]
    monkeypatch.setattr("sys.argv", argv)
    predict_module.main()
    with zipfile.ZipFile(out) as z:
        rows = list(csv.reader(io.StringIO(z.read("track4_predictions.csv").decode("utf-8"))))
    return dict(rows[1:])


def test_command_answers_every_instance_the_same_in_any_order(tmp_path, monkeypatch, capsys, two_models, test_file):
    note = tmp_path / "description.txt"
    note.write_text("team", encoding="utf-8")
    answers = run_command(monkeypatch, tmp_path / "a.zip", test_file, two_models, note)
    assert set(answers) == {f"{i:04d}" for i in range(10)}
    assert len(set(answers.values())) > 1, "the check below needs a model that gives varied answers"

    header, *lines = test_file.read_text(encoding="utf-8").splitlines()
    some_reversed = tmp_path / "reversed.csv"
    some_reversed.write_text("\n".join([header, *lines[7:2:-1]]) + "\n", encoding="utf-8")
    fewer = run_command(monkeypatch, tmp_path / "b.zip", some_reversed, two_models, note)
    assert len(fewer) == 5 and all(answers[i] == label for i, label in fewer.items())

    printed = capsys.readouterr().out
    assert "10 instances" in printed and not any(word in printed for word in WORDS)

    with pytest.raises(SystemExit, match="no-such-model"):
        run_command(monkeypatch, tmp_path / "c.zip", test_file, [*two_models, tmp_path / "no-such-model"], note)
    assert not (tmp_path / "c.zip.parts").exists(), "a missing model must be noticed before the others answer"


def test_each_pair_is_answered_entirely_on_its_own(two_models, test_file):
    pairs = load_pairs(test_file)
    together = predict(two_models, {2: pairs})[2][1]
    alone = [predict(two_models, {2: [p]})[2][1][0] for p in pairs[:3]]
    assert np.array_equal(together[:3], alone)  # exactly, not approximately


def test_both_orders_give_a_pair_and_its_reversal_answers_that_fit_together(two_models, test_file, translator):
    """Each pair still uses its own two phrases alone."""
    pairs = load_pairs(test_file)
    way, back = (predict(two_models, {4: some}, translator=translator, both_orders=True)[4][1] for some in (pairs, [turned(p) for p in pairs]))
    assert np.allclose(way, back[:, TURNED])
    assert not np.allclose(way, predict(two_models, {4: pairs}, translator=translator)[4][1]), "the second order must count"
    alone = [predict(two_models, {4: [p]}, translator=translator, both_orders=True)[4][1][0] for p in pairs[:2]]
    assert np.array_equal(way[:2], alone)  # exactly, not approximately


def test_an_identical_question_is_put_to_each_model_only_once(two_models, test_file, monkeypatch):
    """In English, many pairs of the mixed track become the same one. The answer must not change by that, only the time."""
    asked = []

    def watching(tokenizer, model, some, config, batch_size):
        asked.extend(p[1:] for p in some)
        return predict_proba(tokenizer, model, some, config, batch_size=batch_size)

    monkeypatch.setattr("dico.model.predict_proba", watching)
    pairs = load_pairs(test_file)
    again = [p._replace(instance_id=f"again-{p.instance_id}") for p in pairs[:6]]
    answers = predict(two_models, {1: pairs[:3], 2: pairs + again})
    assert sorted(asked) == sorted(2 * [p[1:] for p in pairs])
    assert np.array_equal(answers[1][1], answers[2][1][:3])
    assert np.array_equal(answers[2][1][10:], answers[2][1][:6])


def test_several_models_are_combined_by_the_decision_step(two_models, test_file):
    pairs = load_pairs(test_file)
    raw = []
    for folder in two_models:
        config, tokenizer, model = load_trained(folder)
        raw.append(predict_proba(tokenizer, model, pairs, config, batch_size=1))
    assert not np.allclose(*raw)
    assert np.allclose(predict(two_models, {2: pairs})[2][1], decide(np.stack(raw)))


@pytest.fixture
def counted(monkeypatch):
    """Counts how often a model answers a track, and can be told to fail at a certain call."""
    calls = SimpleNamespace(done=0, fail_at=None)

    def counting(*args, **kwargs):
        if calls.done == calls.fail_at:
            raise RuntimeError("the card died")
        calls.done += 1
        return predict_proba(*args, **kwargs)

    monkeypatch.setattr("dico.model.predict_proba", counting)
    return calls


def test_an_interrupted_run_picks_up_where_it_stopped(tmp_path, two_models, test_file, counted):
    by_track = {1: load_pairs(test_file)[:4], 2: load_pairs(test_file)}
    expected = predict(two_models, by_track)
    counted.done, counted.fail_at = 0, 3
    with pytest.raises(RuntimeError, match="the card died"):
        predict(two_models, by_track, tmp_path / "parts")
    counted.done, counted.fail_at = 0, None
    resumed = predict(two_models, by_track, tmp_path / "parts")
    assert counted.done == 1  # three of the four answers were already saved
    assert all(np.array_equal(resumed[t][1], expected[t][1]) for t in by_track)


def test_saved_answers_are_not_used_for_changed_input_or_models(tmp_path, two_models, test_file, counted):
    pairs = load_pairs(test_file)
    first = predict(two_models[:1], {2: pairs}, tmp_path / "parts")[2][1]
    changed = [p._replace(text1="another phrase") for p in pairs]  # the same IDs
    assert not np.allclose(predict(two_models[:1], {2: changed}, tmp_path / "parts")[2][1], first)

    model = tmp_path / "copy" / two_models[0].parent.name / two_models[0].name
    shutil.copytree(two_models[0], model)
    predict([model], {2: pairs}, tmp_path / "parts2")
    shutil.rmtree(model)
    shutil.copytree(two_models[1], model)  # retrained under the same name
    counted.done = 0
    predict([model], {2: pairs}, tmp_path / "parts2")
    assert counted.done == 1


@pytest.fixture(scope="module")
def translator(translator_config, tmp_path_factory):
    folder = tmp_path_factory.mktemp("translators") / "seed0"
    known = {("es", f"el {word}"): {f"the {word}"} for word in WORDS}
    save_trained(folder, translator_config, *translate.fit({**translator_config, "epochs": 10}, known, seed=0))
    return folder


def test_answers_in_english_count_as_much_as_those_to_the_original(two_models, test_file, translator):
    pairs = load_pairs(test_file)
    config, tokenizer, model = writer.load(translator)
    table = translate.translate(tokenizer, model, {("es", p.text2) for p in pairs}, config)
    english = [translate.in_english(p, table) for p in pairs]
    assert len({p.text2 for p in english}) > 1, "the check below needs varied translations"
    raw = []
    for folder in two_models:
        config, tokenizer, model = load_trained(folder)
        raw += [predict_proba(tokenizer, model, version, config, batch_size=1) for version in (pairs, english)]
    assert np.allclose(predict(two_models, {2: pairs}, translator=translator)[2][1], decide(np.stack(raw)))


def test_english_pairs_are_not_translated(two_models, test_file, translator):
    pairs = [p._replace(lang2="en") for p in load_pairs(test_file)]
    assert np.array_equal(predict(two_models, {1: pairs}, translator=translator)[1][1], predict(two_models, {1: pairs})[1][1])


def test_each_pair_is_translated_and_answered_entirely_on_its_own(two_models, test_file, translator):
    pairs = load_pairs(test_file)
    together = predict(two_models, {2: pairs}, translator=translator)[2][1]
    alone = [predict(two_models, {2: [p]}, translator=translator)[2][1][0] for p in pairs[:3]]
    assert np.array_equal(together[:3], alone)  # exactly, not approximately


def test_translations_are_saved_but_never_shown(tmp_path, monkeypatch, capsys, two_models, test_file, translator):
    note = tmp_path / "description.txt"
    note.write_text("team", encoding="utf-8")
    calls, real = [], translate.translate
    monkeypatch.setattr(translate, "translate", lambda *args, **kwargs: calls.append(1) or real(*args, **kwargs))
    for _ in range(2):
        run_command(monkeypatch, tmp_path / "a.zip", test_file, two_models, note, "--translator", str(translator))
    assert len(calls) == 1, "the second run must use the saved translations"
    config, tokenizer, model = writer.load(translator)
    table = real(tokenizer, model, {("es", p.text2) for p in load_pairs(test_file)}, config)
    printed = capsys.readouterr().out
    assert "10 instances" in printed and not any(text and text in printed for text in [*WORDS, *table.values()])
    assert str(translator) in json.loads((tmp_path / "a.zip.json").read_text(encoding="utf-8"))["models"]
