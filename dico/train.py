"""Fine-tune one configured model.

    python -m dico.train configs/NAME.json --cv [--folds 0 1 2 3 4] [--keep]
    python -m dico.train configs/NAME.json --final --data {train,all} --seed N
"""

import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import cross_entropy
from transformers import get_linear_schedule_with_warmup, set_seed

from .data import LABELS, RUNS, TRACKS, add_swapped_negatives, load_labeled, make_folds, read_labeled
from .model import encode, limit_gpu_memory, load, load_trained, predict_proba, save_trained
from .score import overall, score

SAVE_EVERY = 100  # steps between two saves of an unfinished training


def descend(model, losses, batches, config, state=None, minutes=None):
    """Train the model in place. losses(rows) gives the loss of a batch in one or more parts that add up to it, which saves memory.

    With a state file, progress is saved there, and the next call goes on exactly where the last one stopped. Returns False if the
    minutes ran out before the end.
    """
    params = [p for p in model.parameters() if p.requires_grad]
    if config.get("adam_8bit"):  # a quarter of the optimizer memory, for large models on a shared GPU
        from bitsandbytes.optim import AdamW8bit

        optimizer = AdamW8bit(params, lr=config["lr"], weight_decay=0.01)
    else:
        optimizer = torch.optim.AdamW(params, lr=config["lr"], weight_decay=0.01, fused=model.device.type == "cuda")
    schedule = get_linear_schedule_with_warmup(optimizer, int(0.1 * len(batches)), len(batches))
    model.train()
    running, began, done = 0.0, time.time(), 0
    if state and state.exists():
        saved = torch.load(state, map_location="cpu")
        if saved["config"] != config:
            raise SystemExit(f"{state} was made with other settings; delete it to start again")
        for p, value in zip(params, saved["params"], strict=True):
            p.data.copy_(value)
        optimizer.load_state_dict(saved["optimizer"])
        schedule.load_state_dict(saved["schedule"])
        torch.random.set_rng_state(saved["random"][0])
        if torch.cuda.is_available():
            torch.cuda.set_rng_state(saved["random"][1])
        done, running = saved["step"], saved["running"]
        print(f"  going on after step {done}", flush=True)
    for step, index in enumerate(map(torch.as_tensor, batches), 1):
        if step <= done:
            continue
        for loss in losses(index):
            loss.backward()
            running += loss.item()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        optimizer.step()
        schedule.step()
        optimizer.zero_grad()
        if step % 100 == 0:
            print(f"  step {step}/{len(batches)}  loss {running / 100:.3f}  {time.time() - began:.0f}s", flush=True)
            running = 0.0
        if state and step % SAVE_EVERY == 0 and step < len(batches):
            random = [torch.random.get_rng_state(), torch.cuda.get_rng_state() if torch.cuda.is_available() else None]
            progress = {"config": config, "step": step, "running": running, "params": [p.data for p in params], "random": random}
            unfinished = state.with_suffix(".tmp")
            torch.save({**progress, "optimizer": optimizer.state_dict(), "schedule": schedule.state_dict()}, unfinished)
            unfinished.replace(state)
            if minutes is not None and time.time() - began >= 60 * minutes:
                print(f"  paused after step {step} of {len(batches)}; run the same command again to go on", flush=True)
                return False
    if state:
        state.unlink(missing_ok=True)
    return True


def optimise(tokenizer, model, pairs, targets, batches, config, **pause):
    """Train the model to answer pairs. targets holds the position of each pair's answer, batches the row numbers of each step."""
    present = sorted(set(targets))  # an answer that never occurs here is left out of the loss, not trained away
    targets = torch.tensor([present.index(t) for t in targets])
    device, smoothing = model.device, config.get("label_smoothing", 0.0)

    def losses(index):
        for part in index.split(config.get("micro_batch", len(index))):
            batch = encode(tokenizer, [pairs[i] for i in part], config).to(device)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logits = model(**batch).logits
            answers = logits.float()[:, present]
            yield cross_entropy(answers, targets[part].to(device), label_smoothing=smoothing, reduction="sum") / len(index)

    return descend(model, losses, batches, config, **pause)


def fit(config, rows, seed):
    """Fine-tune on rows and return the tokenizer and model."""
    set_seed(seed)
    tokenizer, model = load(config)
    rows = add_swapped_negatives(rows)
    shuffle = torch.Generator().manual_seed(seed)
    epochs = [torch.randperm(len(rows), generator=shuffle) for _ in range(config["epochs"])]
    batches = [index for epoch in epochs for index in epoch.split(config["batch_size"])]
    optimise(tokenizer, model, [r.pair for r in rows], [LABELS.index(r.label) for r in rows], batches, config)
    return tokenizer, model


def read_run(name):
    """Saved held-out predictions of a run: {track: ({instance_id: probabilities})}, and its folds."""
    by_track = {t: {} for t in TRACKS}
    paths = sorted((RUNS / name).glob("fold?.npz"))
    for path in paths:
        with np.load(path) as saved:
            for t in TRACKS:
                by_track[t].update(zip(saved[f"ids{t}"].tolist(), saved[f"probs{t}"]))
    return by_track, [int(p.stem[-1]) for p in paths]


def evaluate(by_track, split="train"):
    """Official scores of the most likely label, for the instances present."""
    tracks = {
        t: score(split, t, {i: LABELS[int(p.argmax())] for i, p in probs.items()}, partial=True)
        for t, probs in by_track.items()
    }
    return {"overall": overall(tracks), "tracks": tracks}


def show(result):
    for t, s in result["tracks"].items():
        print(f"  track {t}  F1 {s['weighted_f1']:.4f}  Soft {s['soft_cons']:.4f}  Hard {s['hard_cons']:.4f}")
    print(f"  overall  {result['overall']:.4f}", flush=True)


def synthetic_rows(config, part):
    """The pairs that dico.synthetic made for this fold or for the final models, if the config asks for them."""
    if "synthetic" not in config:
        return []
    path = RUNS / config["synthetic"] / f"{part}.csv"
    if not path.exists():
        raise SystemExit(f"{path} is missing. First run dico.synthetic with configs/{config['synthetic']}.json")
    return read_labeled(path)


def cross_validate(config, folds, keep=False):
    """Train on the other folds, predict each held-out fold, then score what is done so far. keep saves every fold's model."""
    out = RUNS / config["name"]
    out.mkdir(parents=True, exist_ok=True)
    saved = out / "dico.json"
    if saved.exists() and json.loads(saved.read_text(encoding="utf-8")) != config:
        raise SystemExit(f"{out} already holds results for different settings; use a new name")
    saved.write_text(json.dumps(config, indent=2), encoding="utf-8")

    rows = {t: load_labeled("train", t) for t in TRACKS}
    everything = [r for t in TRACKS for r in rows[t]]
    fold_of = make_folds(everything)
    for fold in folds:
        path = out / f"fold{fold}.npz"
        if path.exists():
            continue
        print(f"{config['name']} fold {fold}", flush=True)
        kept = out / f"fold{fold}-model"  # so that a crash while predicting does not cost the training
        if (kept / "dico.json").exists():
            _, tokenizer, model = load_trained(kept)
        else:
            others = [r for r in everything if fold_of[r.pair_id] != fold]
            tokenizer, model = fit(config, others + synthetic_rows(config, f"fold{fold}"), seed=fold)
            save_trained(kept, config, tokenizer, model)
        arrays = {}
        for t in TRACKS:
            pairs = [r.pair for r in rows[t] if fold_of[r.pair_id] == fold]
            arrays[f"ids{t}"] = np.array([p.instance_id for p in pairs])
            arrays[f"probs{t}"] = predict_proba(tokenizer, model, pairs, config)
        partial = out / "partial.npz"
        np.savez(partial, **arrays)
        partial.replace(path)  # a half-written fold must never look finished
        del model
        torch.cuda.empty_cache()
        if not keep:
            shutil.rmtree(kept, ignore_errors=True)

    by_track, done = read_run(config["name"])
    result = {"folds": done, **evaluate(by_track)}
    (out / "cv.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"{config['name']} folds {done}")
    show(result)


def train_final(config, data, seed):
    """Train on the training set, or on training plus development data, and save the model."""
    splits = ("train", "dev") if data == "all" else ("train",)
    rows = [r for split in splits for t in TRACKS for r in load_labeled(split, t)]
    folder = RUNS / config["name"] / f"{data}-seed{seed}"
    save_trained(folder, config, *fit(config, rows + synthetic_rows(config, data), seed))
    print(f"saved {folder}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("config", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--cv", action="store_true")
    mode.add_argument("--final", action="store_true")
    parser.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--keep", action="store_true", help="with --cv: also keep the model of every fold")
    parser.add_argument("--data", choices=("train", "all"))
    parser.add_argument("--seed", type=int)
    parser.add_argument("--gpu-gb", type=float, help="use at most this much GPU memory (default: all that is free, less 2 GB)")
    args = parser.parse_args()
    if args.final and (args.data is None or args.seed is None):
        parser.error("--final needs --data and --seed")

    limit_gpu_memory(args.gpu_gb)
    config = json.loads(args.config.read_text(encoding="utf-8"))
    if args.cv:
        cross_validate(config, args.folds, args.keep)
    else:
        train_final(config, args.data, args.seed)
    if torch.cuda.is_available():
        print(f"peak GPU memory {torch.cuda.max_memory_reserved() / 2**30:.1f} GB")


if __name__ == "__main__":
    main()
