"""Predict the official input files and package the answers for upload.

    python -m dico.predict --phase {dev,final} --track 1 FILE [--track 2 FILE ...]
        --models DIR [DIR ...] [--translator DIR] [--both-orders] --out ZIP [--description FILE]

With a translator, every model answers each pair as written and once more in English, and both answers count the same.
Prints counts only, never a phrase: the rules forbid inspecting the test data.
"""

import argparse
import csv
import hashlib
import io
import json
import subprocess
import zipfile
from collections import Counter
from itertools import permutations
from pathlib import Path

import numpy as np

from .data import LABELS, TRACKS, load_pairs

# Where each label of LABELS goes when the two phrases of a pair change places
TURNED = [LABELS.index(label) for label in ("EQUIVALENCE", "BACKWARD_ENTAILMENT", "FORWARD_ENTAILMENT", "NEGATIVE_OTHER")]


def turned(pair):
    return pair._replace(lang1=pair.lang2, lang2=pair.lang1, text1=pair.text2, text2=pair.text1)


def check_phase(phase, description):
    """The final phase requires a description file and the development phase forbids one."""
    if phase == "final":
        if description is None:
            raise SystemExit("the final phase needs --description: uploads without one may be discarded")
        if not Path(description).read_text(encoding="utf-8").strip():
            raise SystemExit(f"{description} is empty")
    elif description is not None:
        raise SystemExit("a development upload must not contain a description")


def check_languages(track, pairs):
    """Stop if this cannot be the file of that track. Files are easily swapped, and nobody may look into them to find out."""
    only = {1: "en", 2: "es", 3: "eu"}.get(track)
    allowed = {(only, only)} if only else set(permutations(("en", "es", "eu"), 2))
    wrong = sum((p.lang1, p.lang2) not in allowed for p in pairs)
    if wrong:
        raise SystemExit(f"track {track}: {wrong} of {len(pairs)} pairs are in the wrong languages. Is this the right file?")


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _commit():
    command = ["git", "describe", "--always", "--dirty", "--abbrev=40", "--exclude=*"]
    hidden = getattr(subprocess, "CREATE_NO_WINDOW", 0)  # no pop-up terminal on Windows
    folder = Path(__file__).parent
    return subprocess.run(command, cwd=folder, capture_output=True, text=True, check=True, creationflags=hidden).stdout.strip()


def write_zip(out, by_track, description=None, manifest=None):
    """Write {track: (pairs, probabilities)} as an upload-ready ZIP, or raise and write nothing.

    With a manifest of inputs and models, also write OUT.json recording exactly what made it.
    """
    if not by_track:
        raise ValueError("no tracks to write")
    commit = _commit() if manifest is not None else None
    files = {}
    counts = {}
    for t in sorted(by_track):
        pairs, probs = by_track[t]
        ids = [p.instance_id for p in pairs]
        if not ids:
            raise ValueError(f"track {t} is empty")
        if len(set(ids)) != len(ids):
            raise ValueError(f"track {t} repeats an instance_id")
        if len(probs) != len(ids):
            raise ValueError(f"track {t} has {len(ids)} instances but {len(probs)} predictions")
        if not np.isfinite(probs).all():
            raise ValueError(f"track {t} has invalid probabilities")
        labels = [LABELS[int(p.argmax())] for p in probs]
        counts[t] = dict(sorted(Counter(labels).items()))
        text = io.StringIO()
        writer = csv.writer(text, lineterminator="\n")
        writer.writerow(["instance_id", "label"])
        writer.writerows(zip(ids, labels))
        files[f"track{t}_predictions.csv"] = text.getvalue().encode("utf-8")
    if description is not None:
        files["description.txt"] = Path(description).read_bytes()

    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for name, data in files.items():
            z.writestr(name, data)
    if manifest is not None:
        record = {
            "zip_sha256": _sha256(out),
            "commit": commit,
            "models": [str(m) for m in manifest["models"]],
            "inputs": {str(p): _sha256(p) for p in manifest["inputs"]},
            "labels": counts,
        }
        out.with_name(out.name + ".json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    return counts


def _key(folder, pairs):
    """Changes whenever the model or the input does, so that saved answers are never used for anything else."""
    files = [(f.name, f.stat().st_size, f.stat().st_mtime_ns) for f in sorted(folder.iterdir())]
    return hashlib.sha256(repr((files, pairs)).encode()).hexdigest()


def _translate(folder, by_track, parts):
    """{track: pairs} with every phrase in English, for the tracks where that changes something."""
    import torch

    from . import translate, writer

    phrases = ((lang, text) for pairs in by_track.values() for p in pairs for lang, text in ((p.lang1, p.text1), (p.lang2, p.text2)))
    asked = sorted({(lang, text) for lang, text in phrases if lang != "en"})
    key = _key(folder, asked)
    part = parts and Path(parts) / "translations.json"
    saved = json.loads(part.read_text(encoding="utf-8")) if part and part.exists() else {}
    if saved.get("key") != key:
        config, tokenizer, model = writer.load(folder)
        table = translate.translate(tokenizer, model, asked, config)  # each phrase on its own
        saved = {"key": key, "english": [table[k] for k in asked]}
        del model
        torch.cuda.empty_cache()
        if part:
            part.parent.mkdir(parents=True, exist_ok=True)
            unfinished = part.with_suffix(".tmp")
            unfinished.write_text(json.dumps(saved), encoding="utf-8")
            unfinished.replace(part)
            print(f"{len(asked)} phrases translated", flush=True)
    table = dict(zip(asked, saved["english"]))
    english = {t: [translate.in_english(p, table) for p in pairs] for t, pairs in by_track.items()}
    return {t: pairs for t, pairs in english.items() if pairs != by_track[t]}


def predict(models, by_track, parts=None, translator=None, both_orders=False):
    """Combine the answers of saved models: {track: pairs} to {track: (pairs, scores per label)}.

    With a parts folder, every model's probabilities are saved there, and a repeated run does only what is missing.
    With a translator, the answers to the English version of each pair are combined with the others.
    With both_orders, every pair is also asked with its phrases exchanged, and those answers are turned back before they count.
    """
    import torch

    from .blend import decide
    from .model import limit_gpu_memory, load_trained, predict_proba

    limit_gpu_memory()
    questions = [(t, "", pairs) for t, pairs in by_track.items()]
    if translator:
        questions += [(t, "-in-english", pairs) for t, pairs in _translate(Path(translator), by_track, parts).items()]
    if both_orders:
        questions += [(t, f"{version}-turned", [turned(p) for p in pairs]) for t, version, pairs in list(questions)]

    probabilities = {t: [] for t in by_track}
    for folder in map(Path, models):
        loaded = model = None
        known = {}  # this model's answers by question. In English, many pairs are word for word the same
        for t, version, pairs in questions:
            key = _key(folder, pairs)
            part = parts and Path(parts) / f"{folder.parent.name}-{folder.name}-track{t}{version}.npz"
            if part and part.exists():
                with np.load(part) as saved:
                    if saved["key"] == key:
                        answers = saved["probabilities"]
                        probabilities[t].append(answers[:, TURNED] if version.endswith("-turned") else answers)
                        known.update(zip((p[1:] for p in pairs), answers))
                        continue
            new = [p for question, p in {p[1:]: p for p in pairs}.items() if question not in known]
            if new:
                if loaded is None:
                    loaded = load_trained(folder)
                config, tokenizer, model = loaded
                # One pair at a time: batching shifts half-precision results slightly, and rule 1
                # says a prediction must depend on its own instance alone.
                known.update(zip((p[1:] for p in new), predict_proba(tokenizer, model, new, config, batch_size=1)))
            answers = np.stack([known[p[1:]] for p in pairs])
            probabilities[t].append(answers[:, TURNED] if version.endswith("-turned") else answers)
            if part:
                part.parent.mkdir(parents=True, exist_ok=True)
                unfinished = part.with_suffix(".tmp.npz")
                np.savez(unfinished, key=key, ids=[p.instance_id for p in pairs], probabilities=answers)
                unfinished.replace(part)
                print(f"{part.stem}: {len(pairs)} instances", flush=True)
        loaded = model = None
        torch.cuda.empty_cache()
    return {t: (pairs, decide(np.stack(probabilities[t]))) for t, pairs in by_track.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--phase", choices=("dev", "final"), required=True)
    parser.add_argument("--track", nargs=2, action="append", required=True, metavar=("N", "FILE"))
    parser.add_argument("--models", nargs="+", type=Path, required=True)
    parser.add_argument("--translator", type=Path)
    parser.add_argument("--both-orders", action="store_true", help="also ask every pair with its phrases exchanged; must be declared in the description")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--description", type=Path)
    args = parser.parse_args()
    check_phase(args.phase, args.description)
    files = {int(n): Path(f) for n, f in args.track}
    if len(files) != len(args.track) or not set(files) <= set(TRACKS):
        parser.error("each --track must be a different number from 1 to 4")

    by_track = {t: load_pairs(f) for t, f in files.items()}
    for t, pairs in by_track.items():
        check_languages(t, pairs)
    models = [*args.models, *([args.translator] if args.translator else [])]
    missing = [str(folder) for folder in models if not (folder / "dico.json").exists()]
    if missing:
        raise SystemExit(f"no saved model in {', '.join(missing)}")

    parts = args.out.with_name(args.out.name + ".parts")
    answers = predict(args.models, by_track, parts, args.translator, args.both_orders)
    counts = write_zip(args.out, answers, args.description, {"inputs": files.values(), "models": models})
    for t, c in counts.items():
        print(f"track {t}: {sum(c.values())} instances  {c}")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
