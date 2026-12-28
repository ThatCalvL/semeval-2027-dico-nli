import json
from types import SimpleNamespace

import bitsandbytes as bnb
import numpy as np
import pytest
import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from dico import train
from dico.data import LABELS, Labeled, Pair, save_labeled
from dico.model import encode, limit_gpu_memory, load, load_trained, predict_proba, save_trained

assert not torch.cuda.is_available(), "tests must run on the CPU"

TINY = {
    "name": "tiny",
    "model": "google/bert_uncased_L-2_H-128_A-2",
    "kind": "encoder",
    "lr": 1e-3,
    "epochs": 40,
    "batch_size": 8,
    "max_length": 32,
}

TINY_LLM = {
    "name": "tiny-llm",
    "model": "trl-internal-testing/tiny-Qwen3ForCausalLM",
    "kind": "llm",
    "lr": 1e-2,
    "epochs": 2,
    "batch_size": 8,
    "max_length": 64,
    "lora_r": 4,
    "prompt": "1 ({lang1}): {text1}\n2 ({lang2}): {text2}\nAnswer:",
}

# Made-up phrases, four per label.
PHRASES = {
    "EQUIVALENCE": [("a big dog", "a large dog"), ("the car", "the automobile"), ("two kids", "two children"), ("begins", "starts")],
    "FORWARD_ENTAILMENT": [("a red bus", "a bus"), ("three old men", "men"), ("runs fast", "runs"), ("a cold lake", "water")],
    "BACKWARD_ENTAILMENT": [("a house", "a small house"), ("food", "a green apple"), ("moves", "moves slowly"), ("a tool", "a steel hammer")],
    "NEGATIVE_OTHER": [("a train", "a banana"), ("in Paris", "on Monday"), ("sleeping", "shouting"), ("the sun", "a shoe")],
}
ROWS = [
    Labeled(Pair(f"{label}-{i}", "en", "en", a, b), label, f"{label}-{i}")
    for label, phrases in PHRASES.items()
    for i, (a, b) in enumerate(phrases)
]
PAIRS = [r.pair for r in ROWS]


@pytest.fixture(scope="module")
def fitted():
    return train.fit(TINY, ROWS, seed=0)


def test_fit_learns_a_tiny_set(fitted):
    guesses = predict_proba(*fitted, PAIRS, TINY).argmax(1)
    assert [LABELS[g] for g in guesses] == [r.label for r in ROWS]


def test_probabilities_have_the_right_shape(fitted):
    probs = predict_proba(*fitted, PAIRS, TINY)
    assert probs.shape == (16, 4)
    assert np.allclose(probs.sum(1), 1.0, atol=1e-5)


def test_prediction_ignores_order_and_neighbours(fitted):
    full = predict_proba(*fitted, PAIRS, TINY)
    alone = predict_proba(*fitted, [PAIRS[5]], TINY)
    backwards = predict_proba(*fitted, PAIRS[::-1], TINY)[::-1]
    assert np.allclose(full[5], alone[0], atol=1e-4)
    assert np.allclose(full, backwards, atol=1e-4)


def test_ids_never_reach_the_model(fitted):
    renamed = [p._replace(instance_id="x") for p in PAIRS]
    assert np.array_equal(predict_proba(*fitted, PAIRS, TINY), predict_proba(*fitted, renamed, TINY))


def test_label_smoothing_makes_the_model_less_sure_of_itself(fitted):
    config = {**TINY, "label_smoothing": 0.3}
    smoothed = predict_proba(*train.fit(config, ROWS, seed=0), PAIRS, config)
    assert smoothed.max(1).mean() < predict_proba(*fitted, PAIRS, TINY).max(1).mean() - 0.1


def test_dropout_setting_reaches_every_dropout_layer():
    _, model = load({**TINY, "dropout": 0.25})
    rates = {m.p for m in model.modules() if isinstance(m, torch.nn.Dropout)}
    assert rates == {0.25}


def test_saved_model_predicts_the_same(fitted, tmp_path):
    save_trained(tmp_path / "m", TINY, *fitted)
    config, tokenizer, model = load_trained(tmp_path / "m")
    assert config == TINY
    assert model.config.id2label == dict(enumerate(LABELS))
    assert np.allclose(predict_proba(tokenizer, model, PAIRS, config), predict_proba(*fitted, PAIRS, TINY), atol=1e-6)


def test_too_long_input_is_an_error_not_a_silent_cut(fitted):
    long = PAIRS[0]._replace(text1="word " * 40)
    with pytest.raises(ValueError, match="max_length"):
        predict_proba(*fitted, [long], TINY)


@pytest.fixture(scope="module")
def fitted_llm():
    return train.fit(TINY_LLM, ROWS, seed=0)


def test_llm_prediction_ignores_order_and_neighbours(fitted_llm):
    full = predict_proba(*fitted_llm, PAIRS, TINY_LLM)
    alone = predict_proba(*fitted_llm, [PAIRS[5]], TINY_LLM)
    backwards = predict_proba(*fitted_llm, PAIRS[::-1], TINY_LLM)[::-1]
    assert full.shape == (16, 4)
    assert np.allclose(full[5], alone[0], atol=1e-4)
    assert np.allclose(full, backwards, atol=1e-4)


def test_llm_training_changes_only_the_adapter_and_the_answer_head(fitted_llm):
    _, model = fitted_llm
    trainable = {name for name, p in model.named_parameters() if p.requires_grad}
    assert trainable and all("lora_" in name or "score" in name for name in trainable)


def test_llm_saves_memory_and_still_trains_every_adapter_layer(fitted_llm):
    _, model = fitted_llm
    assert model.get_base_model().is_activation_checkpointing
    second_halves = [p for name, p in model.named_parameters() if "lora_B" in name]  # these start at zero
    assert second_halves and all(p.abs().sum() > 0 for p in second_halves)


def test_four_bit_llm_compresses_the_base_but_not_the_answer_head():
    _, model = load({**TINY_LLM, "four_bit": True})
    kinds = {name.split(".")[-1]: type(m).__name__ for name, m in model.get_base_model().named_modules()}
    compressed = [m for m in model.modules() if isinstance(m, bnb.nn.Linear4bit)]
    assert compressed
    assert not any(isinstance(m, bnb.nn.Linear4bit) for name, m in model.named_modules() if "score" in name), kinds


def test_saved_llm_predicts_the_same(fitted_llm, tmp_path):
    save_trained(tmp_path / "m", TINY_LLM, *fitted_llm)
    config, tokenizer, model = load_trained(tmp_path / "m")
    assert np.allclose(predict_proba(tokenizer, model, PAIRS, config), predict_proba(*fitted_llm, PAIRS, TINY_LLM), atol=1e-4)


def test_llm_prompt_names_the_languages(fitted_llm):
    tokenizer, _ = fitted_llm
    batch = encode(tokenizer, [Pair("x", "es", "eu", "un perro", "txakur bat")], TINY_LLM)
    assert tokenizer.decode(batch["input_ids"][0]) == "1 (Spanish): un perro\n2 (Basque): txakur bat\nAnswer:"


def test_frozen_embeddings_stay_as_downloaded():
    _, before = load(TINY)
    _, after = train.fit({**TINY, "epochs": 1, "freeze_embeddings": True}, ROWS, seed=0)
    assert torch.equal(before.get_input_embeddings().weight, after.get_input_embeddings().weight)
    assert not torch.equal(before.classifier.weight, after.classifier.weight)


def test_training_is_not_lost_if_predicting_crashes(tmp_path, monkeypatch):
    monkeypatch.setattr(train, "RUNS", tmp_path)
    trained = []

    def quick_fit(config, rows, seed):
        trained.append(seed)
        return load(config)

    def crash(*args):
        raise RuntimeError("GPU lost")

    monkeypatch.setattr(train, "fit", quick_fit)
    monkeypatch.setattr(train, "predict_proba", crash)
    with pytest.raises(RuntimeError, match="GPU lost"):
        train.cross_validate(TINY, folds=[0])

    monkeypatch.setattr(train, "predict_proba", lambda tok, model, pairs, config: np.full((len(pairs), 4), 0.25))
    train.cross_validate(TINY, folds=[0])
    assert trained == [0], "the second run must reuse the model saved by the first"
    assert (tmp_path / "tiny" / "fold0.npz").exists()
    assert not (tmp_path / "tiny" / "fold0-model").exists(), "the saved model is only needed until the answers are"


def test_cv_skips_finished_folds_and_scores_them(tmp_path, monkeypatch):
    monkeypatch.setattr(train, "RUNS", tmp_path)
    monkeypatch.setattr(train, "save_trained", lambda *args: None)
    fitted_on = []

    def fake_fit(config, rows, seed):
        fitted_on.append(len(rows))
        return None, None

    monkeypatch.setattr(train, "fit", fake_fit)
    monkeypatch.setattr(train, "predict_proba", lambda tok, model, pairs, config: np.tile([0.7, 0.1, 0.1, 0.1], (len(pairs), 1)))

    train.cross_validate(TINY, folds=[0])
    train.cross_validate(TINY, folds=[0])
    assert len(fitted_on) == 1

    result = json.loads((tmp_path / "tiny" / "cv.json").read_text())
    assert result["folds"] == [0]
    assert set(result["tracks"]) == {"1", "2", "3", "4"}
    assert result["tracks"]["1"]["soft_cons"] == 1.0  # always EQUIVALENCE is consistent


def test_cv_refuses_to_mix_two_versions_of_a_config(tmp_path, monkeypatch):
    monkeypatch.setattr(train, "RUNS", tmp_path)
    monkeypatch.setattr(train, "save_trained", lambda *args: None)
    monkeypatch.setattr(train, "fit", lambda config, rows, seed: (None, None))
    monkeypatch.setattr(train, "predict_proba", lambda tok, model, pairs, config: np.full((len(pairs), 4), 0.25))
    train.cross_validate(TINY, folds=[0])
    with pytest.raises(SystemExit, match="different settings"):
        train.cross_validate({**TINY, "lr": 5e-4}, folds=[1])


def test_held_out_rows_are_never_trained_on(tmp_path, monkeypatch):
    monkeypatch.setattr(train, "RUNS", tmp_path)
    monkeypatch.setattr(train, "save_trained", lambda *args: None)
    seen = {}

    def fake_fit(config, rows, seed):
        seen["trained"] = {r.pair_id for r in rows}
        return None, None

    def fake_predict(tok, model, pairs, config):
        seen.setdefault("held_out", set()).update(p.instance_id.split("__")[0] for p in pairs)
        return np.full((len(pairs), 4), 0.25)

    monkeypatch.setattr(train, "fit", fake_fit)
    monkeypatch.setattr(train, "predict_proba", fake_predict)
    train.cross_validate(TINY, folds=[2])
    assert seen["held_out"] and not seen["held_out"] & seen["trained"]
    assert len(seen["held_out"]) + len(seen["trained"]) == 1760


def test_memory_limit_spares_what_other_programs_use(monkeypatch):
    gb = 2**30
    limits = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: SimpleNamespace(total_memory=16 * gb))
    monkeypatch.setattr(torch.cuda, "device_memory_used", lambda: 3 * gb)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (15 * gb, 16 * gb))  # too optimistic on Windows
    monkeypatch.setattr(torch.cuda, "set_per_process_memory_fraction", limits.append)
    limit_gpu_memory()
    limit_gpu_memory(6)
    assert limits == [11 / 16, 6 / 16]


def test_training_in_parts_uses_smaller_batches_but_learns_the_same(monkeypatch):
    sizes = []

    def counting(tokenizer, pairs, config, pad_to=None):
        sizes.append(len(pairs))
        return encode(tokenizer, pairs, config, pad_to)

    config = {**TINY, "epochs": 3, "dropout": 0.0}
    whole = predict_proba(*train.fit(config, ROWS, seed=0), PAIRS, config)
    monkeypatch.setattr(train, "encode", counting)
    parts = predict_proba(*train.fit({**config, "micro_batch": 3}, ROWS, seed=0), PAIRS, config)
    assert max(sizes) == 3
    np.testing.assert_allclose(parts, whole, atol=1e-3)


@pytest.mark.parametrize("shared", [True, False])
@pytest.mark.parametrize("shard_size", ["1GB", "100KB"])
def test_an_untrained_llm_answers_like_the_language_model_itself(tmp_path, shared, shard_size):
    """Some models read and answer with the same word vectors, others have a separate set for answering."""
    settings = AutoConfig.from_pretrained(TINY_LLM["model"], tie_word_embeddings=shared)
    torch.manual_seed(0)
    lm = AutoModelForCausalLM.from_config(settings, dtype=torch.float32).eval()
    lm.save_pretrained(tmp_path, max_shard_size=shard_size)
    AutoTokenizer.from_pretrained(TINY_LLM["model"]).save_pretrained(tmp_path)

    config = {**TINY_LLM, "model": str(tmp_path)}
    tokenizer, model = load(config)
    batch = encode(tokenizer, PAIRS[:4], config)
    letters = [tokenizer.encode(f" {c}", add_special_tokens=False)[0] for c in "ABCD"]
    last = batch["attention_mask"].sum(1) - 1
    with torch.inference_mode():
        expected = lm(**batch).logits[torch.arange(4), last][:, letters]
        assert torch.allclose(model.eval()(**batch).logits, expected, atol=1e-4)


def test_the_model_of_a_fold_can_be_kept(tmp_path, monkeypatch):
    monkeypatch.setattr(train, "RUNS", tmp_path)
    monkeypatch.setattr(train, "load_labeled", lambda split, track: ROWS)
    monkeypatch.setattr(train, "evaluate", lambda by_track: {"overall": 0.0, "tracks": {}})
    config = {**TINY, "epochs": 1}
    train.cross_validate(config, [0, 1], keep=True)
    for fold in (0, 1):
        with np.load(tmp_path / "tiny" / f"fold{fold}.npz") as saved:
            pairs = [p for p in PAIRS if p.instance_id in saved["ids1"]]
            again = predict_proba(*load_trained(tmp_path / "tiny" / f"fold{fold}-model")[1:], pairs, config)
            assert len(pairs) == len(saved["ids1"]) > 0
            np.testing.assert_allclose(again, saved["probs1"], atol=1e-6)
    train.cross_validate(config, [2])
    assert not (tmp_path / "tiny" / "fold2-model").exists()


def test_a_model_without_a_padding_token_answers_padded_and_unpadded_input_alike(tmp_path):
    """Llama models come without one."""
    tokenizer = AutoTokenizer.from_pretrained(TINY_LLM["model"])
    tokenizer.pad_token = None
    tokenizer.save_pretrained(tmp_path)
    AutoModelForCausalLM.from_pretrained(TINY_LLM["model"], dtype=torch.float32).save_pretrained(tmp_path)

    config = {**TINY_LLM, "model": str(tmp_path)}
    tokenizer, model = load(config)
    model.eval()
    with torch.inference_mode():
        padded = model(**encode(tokenizer, PAIRS[:4], config, pad_to=64)).logits
        unpadded = torch.cat([model(**encode(tokenizer, [p], config)).logits for p in PAIRS[:4]])
    assert torch.allclose(padded, unpadded, atol=1e-4)
    assert not torch.allclose(unpadded[0], unpadded[3], atol=1e-4), "the check above needs varied answers"


def test_synthetic_pairs_join_the_training_rows_of_their_own_fold(tmp_path, monkeypatch):
    monkeypatch.setattr(train, "RUNS", tmp_path)
    monkeypatch.setattr(train, "save_trained", lambda *args: None)
    monkeypatch.setattr(train, "load_labeled", lambda split, track: ROWS if track == 1 else [])
    monkeypatch.setattr(train, "evaluate", lambda by_track: {"overall": 0.0, "tracks": {}})
    monkeypatch.setattr(train, "predict_proba", lambda tok, model, pairs, config: np.full((len(pairs), 4), 0.25))
    trained_on = []
    monkeypatch.setattr(train, "fit", lambda config, rows, seed: (trained_on.append(rows), (None, None))[1])
    twins = {part: [Labeled(Pair(part, "en", "es", "a, b", 'un "c"'), "EQUIVALENCE", f"twin-{part}")] for part in ("fold0", "fold1", "all")}
    for part, rows in twins.items():
        save_labeled(tmp_path / "some-twins" / f"{part}.csv", rows)

    config = {**TINY, "synthetic": "some-twins"}
    train.cross_validate({**TINY, "name": "plain"}, [0, 1])
    train.cross_validate(config, [0, 1])
    plain, enlarged = trained_on[:2], trained_on[2:]
    assert enlarged == [plain[0] + twins["fold0"], plain[1] + twins["fold1"]]

    train.train_final(config, "all", seed=7)
    assert trained_on[-1] == ROWS + ROWS + twins["all"]
    with pytest.raises(SystemExit, match="dico.synthetic"):
        train.cross_validate(config, [2])
