"""Loading models, turning phrase pairs into inputs, and predicting."""

import json
from functools import partial
from pathlib import Path

import numpy as np
import torch
from peft import LoraConfig, PeftModel, get_peft_model
from safetensors import safe_open
from transformers import AutoModelForSequenceClassification, AutoTokenizer, BitsAndBytesConfig
from transformers.utils import cached_file

from .data import LABELS, RUNS

LANGUAGES = {"en": "English", "es": "Spanish", "eu": "Basque"}
FOUR_BIT = {
    "load_in_4bit": True,
    "bnb_4bit_quant_type": "nf4",
    "bnb_4bit_use_double_quant": True,
    "bnb_4bit_compute_dtype": torch.bfloat16,
}


def _device():
    return "cuda" if torch.cuda.is_available() else "cpu"


def limit_gpu_memory(gb=None):
    """Use at most gb of GPU memory. By default leave 2 GB of what is free now, so that the card never fills up."""
    if torch.cuda.is_available():
        total = torch.cuda.get_device_properties(0).total_memory
        free = total - torch.cuda.device_memory_used()  # on Windows, mem_get_info reports over 1 GB too much
        torch.cuda.set_per_process_memory_fraction((gb * 2**30 if gb else free - 2 * 2**30) / total)


def _pretrained(config, source):
    """The tokenizer and four-label model at source: a model name or a saved folder."""
    revision = config.get("revision") if source == config["model"] else None
    tokenizer = AutoTokenizer.from_pretrained(source, revision=revision, padding_side="right")
    if tokenizer.pad_token is None:  # Llama models have none; this one never occurs inside a question
        tokenizer.pad_token = tokenizer.eos_token
    half = config["kind"] == "llm" and _device() == "cuda"
    extra = {}
    if "dropout" in config:
        extra = {"hidden_dropout_prob": config["dropout"], "attention_probs_dropout_prob": config["dropout"]}
    if config.get("four_bit"):  # a 9B model in 4 bits takes about 6 GB instead of 19
        extra["device_map"] = {"": _device()}
        extra["quantization_config"] = BitsAndBytesConfig(**FOUR_BIT, llm_int8_skip_modules=["score"])
    model = AutoModelForSequenceClassification.from_pretrained(
        source,
        revision=revision,
        id2label=dict(enumerate(LABELS)),
        label2id={label: i for i, label in enumerate(LABELS)},
        ignore_mismatched_sizes=True,
        dtype=torch.bfloat16 if half else torch.float32,
        **extra,
    )
    if config["kind"] == "llm":
        model.config.get_text_config().pad_token_id = tokenizer.pad_token_id
    return tokenizer, model if config.get("four_bit") else model.to(_device())


def _answer_vectors(config, tokenizer, model):
    """The vectors with which the language model itself would score " A" to " D" as the next word."""
    letters = [tokenizer.encode(f" {c}", add_special_tokens=False) for c in "ABCD"]
    assert all(len(ids) == 1 for ids in letters)
    letters = [ids[0] for ids in letters]
    if model.config.get_text_config().tie_word_embeddings:
        return model.get_input_embeddings().weight.data[letters].clone()
    # These models answer with other vectors than they read with. A classification model leaves
    # them out, so they have to come from the checkpoint.
    find = partial(cached_file, config["model"], revision=config.get("revision"))
    index = find("model.safetensors.index.json", _raise_exceptions_for_missing_entries=False)
    name = json.loads(Path(index).read_text(encoding="utf-8"))["weight_map"]["lm_head.weight"] if index else "model.safetensors"
    with safe_open(find(name), "pt") as f:
        return f.get_tensor("lm_head.weight")[letters]


def nli_folder(config):
    """Where dico.nli saves the model that fine-tuning continues from. nli_first can name another run, to use that one's model."""
    run = config.get("nli_first")
    return RUNS / (run if isinstance(run, str) else config["name"]) / "nli-stage"


def load(config):
    """A tokenizer and a model ready to fine-tune."""
    stage = nli_folder(config)
    if config.get("nli_first") and not (stage / "dico.json").exists():
        raise SystemExit(f"{stage} is missing. First run: python -m dico.nli configs/{stage.parent.name}.json")
    tokenizer, model = _pretrained(config, config["model"])
    if config["kind"] == "llm":
        if config.get("nli_first"):
            model = PeftModel.from_pretrained(model, stage, is_trainable=True)
        else:
            # Begin by answering a multiple-choice question, as the language model would, instead of at random.
            model.score.weight.data = _answer_vectors(config, tokenizer, model).to(model.score.weight)
            r = config["lora_r"]
            lora = LoraConfig(
                task_type="SEQ_CLS",
                r=r,
                lora_alpha=2 * r,
                lora_dropout=0.05,
                target_modules="all-linear",
                exclude_modules=r".*visual.*",
            )
            model = get_peft_model(model, lora)
        # Recompute activations instead of storing them. A 2B model then trains in about 6 GB, not over 12.
        model.activation_checkpointing_enable(activation_checkpointing_kwargs={"use_reentrant": False})
    if config.get("freeze_embeddings"):
        model.get_input_embeddings().weight.requires_grad_(False)
    return tokenizer, model


def save_trained(folder, config, tokenizer, model):
    folder = Path(folder)
    model.save_pretrained(folder)
    tokenizer.save_pretrained(folder)
    (folder / "dico.json").write_text(json.dumps(config, indent=2), encoding="utf-8")


def load_trained(folder):
    """The config, tokenizer and model written by save_trained."""
    folder = Path(folder)
    config = json.loads((folder / "dico.json").read_text(encoding="utf-8"))
    if config["kind"] == "llm":
        tokenizer, base = _pretrained(config, config["model"])
        model = PeftModel.from_pretrained(base, folder)
    else:
        tokenizer, model = _pretrained(config, str(folder))
    return config, tokenizer, model


def question(pair, config):
    """The text a language model reads."""
    return config["prompt"].format(text1=pair.text1, text2=pair.text2, lang1=LANGUAGES[pair.lang1], lang2=LANGUAGES[pair.lang2])


def encode(tokenizer, pairs, config, pad_to=None):
    """Token tensors made from the two phrases and their languages, and nothing else."""
    if config["kind"] == "llm":
        batch = tokenizer([question(p, config) for p in pairs])
    else:
        batch = tokenizer([p.text1 for p in pairs], [p.text2 for p in pairs])
    longest = max(len(ids) for ids in batch["input_ids"])
    if longest > config["max_length"]:
        raise ValueError(f"an input has {longest} tokens; raise max_length (now {config['max_length']}) in the config, or for a saved model in its dico.json")
    return tokenizer.pad(batch, padding="max_length" if pad_to else "longest", max_length=pad_to, return_tensors="pt")


@torch.inference_mode()
def predict_proba(tokenizer, model, pairs, config, batch_size=None):
    """Class probabilities, one row per pair.

    Every input is padded to the same fixed length, so a pair's result does not depend
    on which other pairs are predicted with it.
    """
    batch_size = batch_size or (16 if config["kind"] == "llm" else 64)
    model.eval()
    rows = []
    for start in range(0, len(pairs), batch_size):
        batch = encode(tokenizer, pairs[start : start + batch_size], config, pad_to=config["max_length"]).to(model.device)
        with torch.autocast(model.device.type, dtype=torch.bfloat16, enabled=model.dtype == torch.bfloat16):
            logits = model(**batch).logits
        rows.append(logits.float().softmax(-1).cpu().numpy())
    return np.concatenate(rows)
