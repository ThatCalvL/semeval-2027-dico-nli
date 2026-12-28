"""Language models that learn to write short texts, for translations (dico.translate) and synthetic pairs (dico.synthetic)."""

import json
from pathlib import Path

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, set_seed

from .model import FOUR_BIT
from .train import descend


def _language_model(config):
    source = {"pretrained_model_name_or_path": config["model"], "revision": config.get("revision")}
    device = "cuda" if torch.cuda.is_available() else "cpu"
    extra = {"quantization_config": BitsAndBytesConfig(**FOUR_BIT)} if config.get("four_bit") else {}
    tokenizer = AutoTokenizer.from_pretrained(**source, padding_side="left")
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    return tokenizer, AutoModelForCausalLM.from_pretrained(**source, dtype=dtype, device_map={"": device}, **extra)


def load(folder):
    """The config, tokenizer and model written by save_trained."""
    config = json.loads((Path(folder) / "dico.json").read_text(encoding="utf-8"))
    tokenizer, model = _language_model(config)
    return config, tokenizer, PeftModel.from_pretrained(model, folder)


def prepare(config, seed):
    """A tokenizer and a model that is ready to learn."""
    set_seed(seed)
    tokenizer, model = _language_model(config)
    r = config["lora_r"]
    lora = LoraConfig(
        task_type="CAUSAL_LM",
        r=r,
        lora_alpha=2 * r,
        lora_dropout=0.05,
        target_modules="all-linear",
        exclude_modules=r".*(visual|lm_head).*",
    )
    return tokenizer, get_peft_model(model, lora)


def learn(tokenizer, model, examples, config, seed):
    """Teach the model in place to answer requests. examples are (request, answer)."""
    model.activation_checkpointing_enable(activation_checkpointing_kwargs={"use_reentrant": False})

    def losses(index):
        ids = [[tokenizer(text, add_special_tokens=False)["input_ids"] for text in (ask, answer + tokenizer.eos_token)] for ask, answer in (examples[i] for i in index)]
        words = sum(len(answer) for _, answer in ids)
        size = config.get("micro_batch", len(ids))
        for part in (ids[i : i + size] for i in range(0, len(ids), size)):
            longest = max(len(ask) + len(answer) for ask, answer in part)
            pad = lambda row, value: [value] * (longest - len(row)) + row
            batch = {
                "input_ids": [pad(ask + answer, tokenizer.pad_token_id) for ask, answer in part],
                "attention_mask": [pad([1] * len(ask + answer), 0) for ask, answer in part],
                "labels": [pad([-100] * len(ask) + answer, -100) for ask, answer in part],
            }
            batch = {name: torch.tensor(rows, device=model.device) for name, rows in batch.items()}
            end = max(len(answer) for _, answer in part) + 1  # score words only where the answers are, which saves gigabytes
            batch["labels"] = batch["labels"][:, -end:]
            with torch.autocast(model.device.type, dtype=torch.bfloat16, enabled=model.device.type == "cuda"):
                loss = model(**batch, logits_to_keep=end, use_cache=False).loss
            yield loss * (sum(len(answer) for _, answer in part) / words)  # a mean over words, so longer parts count more

    shuffle = torch.Generator().manual_seed(seed)
    epochs = [torch.randperm(len(examples), generator=shuffle) for _ in range(config["epochs"])]
    descend(model, losses, [index for epoch in epochs for index in epoch.split(config["batch_size"])], config)
    model.activation_checkpointing_disable()
