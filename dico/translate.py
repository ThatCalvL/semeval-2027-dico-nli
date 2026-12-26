"""Turn Spanish and Basque phrases into English, so that a pair can be answered in English too.

    python -m dico.translate configs/translator.json --cv                     translate every fold, learning from the others
    python -m dico.translate configs/translator.json --answer configs/NAME.json    then answer the folds in English as well
    python -m dico.translate configs/translator.json --final --data {train,all} --seed N

The training data teaches it, because it has every phrase in all three languages. Each phrase is translated on its own,
so an answer still depends on nothing but its own pair. --answer needs the models of the folds (dico.train --cv --keep)
and saves the run NAME-via-en, which dico.blend averages like any other.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, set_seed

from .data import RUNS, TRACKS, Pair, load_labeled, make_folds
from .model import FOUR_BIT, LANGUAGES, limit_gpu_memory, load_trained, predict_proba, save_trained
from .train import descend, read_run


def phrases(rows):
    """{(language, phrase): its English originals}, from training rows of one language."""
    # Both orders of an equivalent pair have the same label, so only the end of the ID tells them apart.
    place = lambda r: (r.pair_id, r.pair.instance_id.split("__")[-1])
    same_language = [r for r in rows if r.pair.lang1 == r.pair.lang2]
    english = {place(r): r.pair for r in same_language if r.pair.lang1 == "en"}
    found = defaultdict(set)
    for r in same_language:
        if r.pair.lang1 != "en":
            found[r.pair.lang1, r.pair.text1].add(english[place(r)].text1)
            found[r.pair.lang2, r.pair.text2].add(english[place(r)].text2)
    return dict(found)


def in_english(pair, table):
    """The pair with every phrase that is not English replaced by its translation."""
    text1, text2 = (text if lang == "en" else table[lang, text] for lang, text in ((pair.lang1, pair.text1), (pair.lang2, pair.text2)))
    return Pair(pair.instance_id, "en", "en", text1, text2)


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


def _request(tokenizer, key, config):
    lang, phrase = key
    message = {"role": "user", "content": config["prompt"].format(lang=LANGUAGES[lang], text=phrase)}
    return tokenizer.apply_chat_template([message], tokenize=False, add_generation_prompt=True, enable_thinking=False)


def fit(config, known, seed):
    """A tokenizer and a model that learned the known phrases: {(language, phrase): English originals}."""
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
    model = get_peft_model(model, lora)
    model.activation_checkpointing_enable(activation_checkpointing_kwargs={"use_reentrant": False})
    examples = [(_request(tokenizer, key, config), min(originals) + tokenizer.eos_token) for key, originals in sorted(known.items())]

    def losses(index):
        ids = [[tokenizer(part, add_special_tokens=False)["input_ids"] for part in examples[i]] for i in index]
        longest = max(len(ask) + len(answer) for ask, answer in ids)
        pad = lambda row, value: [value] * (longest - len(row)) + row
        batch = {
            "input_ids": [pad(ask + answer, tokenizer.pad_token_id) for ask, answer in ids],
            "attention_mask": [pad([1] * len(ask + answer), 0) for ask, answer in ids],
            "labels": [pad([-100] * len(ask) + answer, -100) for ask, answer in ids],
        }
        batch = {name: torch.tensor(rows, device=model.device) for name, rows in batch.items()}
        end = max(len(answer) for _, answer in ids) + 1  # score words only where the answers are, which saves gigabytes
        batch["labels"] = batch["labels"][:, -end:]
        with torch.autocast(model.device.type, dtype=torch.bfloat16, enabled=model.device.type == "cuda"):
            yield model(**batch, logits_to_keep=end, use_cache=False).loss

    shuffle = torch.Generator().manual_seed(seed)
    epochs = [torch.randperm(len(examples), generator=shuffle) for _ in range(config["epochs"])]
    descend(model, losses, [index for epoch in epochs for index in epoch.split(config["batch_size"])], config)
    model.activation_checkpointing_disable()
    return tokenizer, model


@torch.inference_mode()
def translate(tokenizer, model, asked, config, batch_size=1):
    """{(language, phrase): English} for the phrases asked. One at a time by default, so that none can influence another."""
    model.eval()
    asked = sorted(asked, key=lambda key: (len(key[1]), key))
    found = {}
    for start in range(0, len(asked), batch_size):
        part = asked[start : start + batch_size]
        batch = tokenizer([_request(tokenizer, key, config) for key in part], return_tensors="pt", padding=True, add_special_tokens=False)
        written = model.generate(
            **batch.to(model.device),
            do_sample=False,
            max_new_tokens=32,  # twice the longest English phrase; two of them still fit into every model's input
            eos_token_id=[tokenizer.eos_token_id, tokenizer.pad_token_id],
            pad_token_id=tokenizer.pad_token_id,
        )
        texts = tokenizer.batch_decode(written[:, batch["input_ids"].shape[1] :], skip_special_tokens=True)
        found.update((key, text.strip().split("\n")[0]) for key, text in zip(part, texts))
    return found


def _training_rows():
    """{track: rows} and {pair_id: fold}, with the same folds as dico.train."""
    rows = {t: load_labeled("train", t) for t in TRACKS}
    return rows, make_folds([r for t in TRACKS for r in rows[t]])


def cross_validate(config, folds):
    """Translate the phrases of each fold with a model that learned from the other folds only."""
    rows, fold_of = _training_rows()
    rows = [r for t in TRACKS for r in rows[t]]
    out = RUNS / config["name"]
    out.mkdir(parents=True, exist_ok=True)
    for fold in folds:
        path = out / f"fold{fold}.json"
        if path.exists():
            continue
        print(f"{config['name']} fold {fold}", flush=True)
        known = phrases([r for r in rows if fold_of[r.pair_id] != fold])
        asked = phrases([r for r in rows if fold_of[r.pair_id] == fold])
        # Some phrases occur in several pairs, also in the other folds. Those keep the translation learned there.
        tokenizer, model = fit(config, known, seed=fold)
        table = translate(tokenizer, model, asked, config, batch_size=32)
        path.write_text(json.dumps([[*key, text] for key, text in table.items()], ensure_ascii=False), encoding="utf-8")
        new = [key for key in asked if key not in known]
        print(f"  {sum(table[key] in asked[key] for key in new) / max(len(new), 1):.1%} of {len(new)} new phrases exactly as in the original", flush=True)
        del model
        torch.cuda.empty_cache()


def read_table(name, fold):
    """{(language, phrase): English} for the phrases of a fold."""
    return {(lang, phrase): text for lang, phrase, text in json.loads((RUNS / name / f"fold{fold}.json").read_text(encoding="utf-8"))}


def answer(config, folds, translator):
    """Answer the pairs of each fold in English with the kept model of that fold, and save the run NAME-via-en."""
    rows, fold_of = _training_rows()
    out = RUNS / f"{config['name']}-via-en"
    out.mkdir(parents=True, exist_ok=True)
    for fold in folds:
        path = out / f"fold{fold}.npz"
        if path.exists():
            continue
        table = read_table(translator, fold)
        _, tokenizer, model = load_trained(RUNS / config["name"] / f"fold{fold}-model")
        with np.load(RUNS / config["name"] / f"fold{fold}.npz") as written:
            arrays = {"ids1": written["ids1"], "probs1": written["probs1"]}  # these pairs are English already
        for t in TRACKS[1:]:
            pairs = [in_english(r.pair, table) for r in rows[t] if fold_of[r.pair_id] == fold]
            arrays[f"ids{t}"] = np.array([p.instance_id for p in pairs])
            arrays[f"probs{t}"] = predict_proba(tokenizer, model, pairs, config)
        partial = out / "partial.npz"
        np.savez(partial, **arrays)
        partial.replace(path)
        print(f"{config['name']} fold {fold} answered in English", flush=True)
        del model
        torch.cuda.empty_cache()


def train_final(config, data, seed):
    """Learn from the training set, or from training plus development data, and save the model for dico.predict."""
    splits = ("train", "dev") if data == "all" else ("train",)
    rows = [r for split in splits for t in TRACKS for r in load_labeled(split, t)]
    folder = RUNS / config["name"] / f"{data}-seed{seed}"
    save_trained(folder, config, *fit(config, phrases(rows), seed))
    print(f"saved {folder}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("config", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--cv", action="store_true")
    mode.add_argument("--answer", type=Path, metavar="CONFIG")
    mode.add_argument("--final", action="store_true")
    parser.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--data", choices=("train", "all"))
    parser.add_argument("--seed", type=int)
    parser.add_argument("--gpu-gb", type=float, help="use at most this much GPU memory (default: all that is free, less 2 GB)")
    args = parser.parse_args()
    if args.final and (args.data is None or args.seed is None):
        parser.error("--final needs --data and --seed")

    limit_gpu_memory(args.gpu_gb)
    config = json.loads(args.config.read_text(encoding="utf-8"))
    if args.cv:
        cross_validate(config, args.folds)
    elif args.answer:
        answer(json.loads(args.answer.read_text(encoding="utf-8")), args.folds, config["name"])
    else:
        train_final(config, args.data, args.seed)
    if torch.cuda.is_available():
        print(f"peak GPU memory {torch.cuda.max_memory_reserved() / 2**30:.1f} GB")


if __name__ == "__main__":
    main()
