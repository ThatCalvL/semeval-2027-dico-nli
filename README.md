# DiCo-NLI: directional inference between short phrases

Fine-tunes open multilingual language models to decide how two short phrases relate, in
English, Spanish and Basque. This is the code for an entry to
[SemEval-2027 Task 2, DiCo-NLI](https://inigolopezgazpio.net/SemEval-2027-Task-2-DiCo-NLI/),
a shared task of the SemEval workshop at ACL 2027.

> **Status (24 December 2026): in progress.** The full pipeline works and a baseline model is
> trained. Model selection is under way. The official evaluation runs from 10 to 31 January
> 2027, so there are no official results yet.

## The task

Given two phrases in order, predict one of four labels:

| Label | Meaning | First phrase | Second phrase |
|---|---|---|---|
| `EQUIVALENCE` | Both mean the same | *un perro grande* | *a large dog* |
| `FORWARD_ENTAILMENT` | The first implies the second | *a red bus* | *a bus* |
| `BACKWARD_ENTAILMENT` | The second implies the first | *a bus* | *a red bus* |
| `NEGATIVE_OTHER` | None of these | *in Paris* | *el lunes* |

The hard part is direction. When the phrases are swapped, forward entailment must become
backward entailment, and equivalence must stay the same. Three official scores measure this:

- **Weighted F1:** how well individual pairs are labelled.
- **SoftCons:** how often the answers for a pair and its reversal fit together, right or wrong.
- **HardCons:** how often both of those answers are correct.

There are four tracks: English, Spanish, Basque, and pairs that mix two of the languages.

## What this repository does

![Pipeline in two stages. First, choose a system: read the training data, split it into five folds, fine-tune candidates, score them, keep the best. Then, make the submission: train the final models, answer the test files one pair at a time, write the ZIP and a manifest.](docs/pipeline.svg)

| Step | Code | What happens |
|---|---|---|
| Load | `dico/data.py` | Reads the official CSV files. |
| Split | `dico/data.py` | Makes five folds. A source pair, its reversal and its translations always share a fold, so held-out scores are not inflated by near-copies. |
| Fine-tune | `dico/train.py`, `dico/model.py` | Trains one model on all four tracks together. `NEGATIVE_OTHER` pairs are added a second time with the phrases swapped, because the data has them in one order only. |
| Score | `dico/score.py` | Runs the organisers' own scorer on the held-out answers. |
| Combine | `dico/blend.py` | Averages the probabilities of several models and scores the result. |
| Submit | `dico/predict.py` | Answers the test files and writes the ZIP in the required format. The manifest beside it records the commit, the models, and SHA-256 hashes of the ZIP and its inputs. |

Two kinds of model are supported:

- **Encoders**, such as mDeBERTa and XLM-RoBERTa, already trained on sentence inference. They
  get a new four-way output layer.
- **LLMs**, adapted with LoRA. The model reads a multiple-choice question, and its output layer
  starts from the word vectors of the answers A to D.

### Example

Input, in the official file format:

```csv
instance_id,text1_lang,text2_lang,text1,text2
ex1,en,en,a red bus,a bus
ex2,en,en,a bus,a red bus
ex3,es,en,un perro grande,a large dog
ex4,eu,es,hiru gizon,tres hombres
ex5,en,es,in Paris,el lunes
```

Output, in the official submission format:

```csv
instance_id,label
ex1,FORWARD_ENTAILMENT
ex2,BACKWARD_ENTAILMENT
ex3,EQUIVALENCE
ex4,EQUIVALENCE
ex5,NEGATIVE_OTHER
```

These are the baseline model's real answers. The phrases are made up and do not occur in the
dataset.

## Results so far

Each cell shows weighted F1 / SoftCons / HardCons. Always answering with the most common label
scores 0.13 weighted F1. *Overall* is the plain mean of all twelve scores. It is this project's
own yardstick for choosing models, because the organisers name no single ranking score.

**Baseline on the official development set.** `mdeberta-nli-frozen`, trained on the training
set only:

| Overall | English | Spanish | Basque | Mixed |
|---|---|---|---|---|
| 0.810 | .825 / .870 / .834 | .789 / .866 / .805 | .761 / .841 / .773 | .752 / .844 / .756 |

Codabench, the official platform, gave the same scores when this submission was uploaded.

**Five-fold cross-validation on the training set.** Every training pair is answered once, by a
model that never saw it, its reversal or its translations. Candidates are added here as they finish
all five folds:

| Candidate | Overall | English | Spanish | Basque | Mixed |
|---|---|---|---|---|---|
| `mdeberta-nli-frozen` | 0.815 | .805 / .884 / .812 | .799 / .886 / .810 | .780 / .866 / .788 | .755 / .844 / .757 |
| `xlmr-large-xnli` | 0.807 | .812 / .871 / .817 | .793 / .880 / .805 | .765 / .850 / .768 | .750 / .831 / .745 |
| `mdeberta-nli-frozen` + `xlmr-large-xnli`, averaged | **0.831** | .826 / .892 / .838 | .810 / .896 / .826 | .790 / .884 / .802 | .771 / .861 / .780 |

Averaging the two architectures beats the better single model on all twelve scores, and in every one
of the five folds (by 0.010 to 0.020 overall). The larger encoder on its own does no better than the
smaller one. A third encoder, `bge-m3-zeroshot-c`, was dropped after the first fold: it scored 0.784
on its own, and adding it lowered the average on that fold from 0.832 to 0.823. Freezing the word
embeddings costs nothing measurable (0.812 against 0.816 on the first fold) and cuts peak GPU memory
from 6.4 to 4.5 GB.

**Large language models, first fold only.** They are fine-tuned with LoRA. The 4B, 8B and 9B are loaded in 4 bits:

| Candidate, first fold | Overall | English | Spanish | Basque | Mixed |
|---|---|---|---|---|---|
| `mdeberta-nli-frozen` | 0.812 | .787 / .883 / .802 | .799 / .883 / .825 | .774 / .860 / .774 | .747 / .848 / .757 |
| `xlmr-large-xnli` | 0.808 | .777 / .852 / .782 | .790 / .895 / .813 | .778 / .879 / .786 | .750 / .851 / .748 |
| `latxa-qwen-2b` | 0.787 | .786 / .813 / .759 | .795 / .833 / .786 | .791 / .809 / .763 | .765 / .808 / .741 |
| `latxa-qwen-4b` | 0.804 | .786 / .840 / .782 | .791 / .864 / .802 | .783 / .840 / .790 | .773 / .829 / .765 |
| `eu-qwen3-8b` | 0.812 | .806 / .860 / .805 | .809 / .833 / .786 | .808 / .852 / .798 | .785 / .831 / .772 |
| `qwen-9b` | 0.804 | .803 / .840 / .798 | .832 / .856 / .825 | .775 / .805 / .747 | .790 / .812 / .767 |
| Both encoders, averaged | 0.832 | .802 / .907 / .821 | .803 / .891 / .833 | .793 / .903 / .805 | .761 / .883 / .783 |
| Both encoders and `latxa-qwen-4b`, averaged | 0.835 | .807 / .875 / .809 | .819 / .903 / .840 | .802 / .891 / .813 | .787 / .872 / .798 |
| Both encoders and `eu-qwen3-8b`, averaged | 0.834 | .809 / .883 / .825 | .819 / .891 / .837 | .814 / .875 / .802 | .789 / .870 / .796 |
| Both encoders and `qwen-9b`, averaged | 0.827 | .803 / .856 / .802 | .827 / .899 / .848 | .800 / .868 / .786 | .785 / .857 / .789 |

All four have a better weighted F1 than the encoders. The best is `eu-qwen3-8b`, with 0.802 as a mean of the tracks, against
0.777 for the better encoder. But they change their answer more often when a pair is reversed, so a plain average
gains little from them, or even loses. The remaining folds are running.

**Do these scores hold on new data?** For the baseline, cross-validation gave 0.815 and the development
set, which played no part in training or in choosing it, gave 0.810. The baseline does memorise, though:
it reaches 0.996 weighted F1 on pairs it was trained on and 0.791 on new ones (average of English,
Spanish and Basque).

**Does stronger regularisation help? Not enough.** Four gentler versions of `mdeberta-nli-frozen` were
compared with it over all five folds. To be adopted, a version had to gain at least 0.005 overall and win
at least four folds. That rule was fixed before any of them ran, and none met it, so the settings stay
as they are:

| Version | Overall | Folds won |
|---|---|---|
| `mdeberta-nli-frozen`, for comparison | 0.815 | |
| `mdeberta-2ep`: two epochs instead of three | 0.813 | 2 of 5 |
| `mdeberta-smooth`: label smoothing of 0.1 | 0.816 | 1 of 5 |
| `mdeberta-drop`: dropout of 0.2 instead of 0.1 | 0.817 | 4 of 5 |
| `mdeberta-2ep-smooth`: two epochs with label smoothing | 0.818 | 4 of 5 |

**Two larger ideas that did not make it.** Both were judged by rules fixed before they ran, with trial scripts
that are not part of this repository.

- *Learn Basque and mixed-language inference first.* Neither encoder was taught inference in Basque or across
  languages. So `mdeberta-nli-frozen` first trained on 150,000 such pairs, built from
  [XNLI](https://huggingface.co/datasets/facebook/xnli) and
  [XNLIeu](https://huggingface.co/datasets/HiTZ/xnli-eu). It then scored 0.819 over five folds, against 0.815, and
  won three folds. The rule asked for a gain of 0.005 and four folds.
- *Translate everything into English.* Spanish and Basque phrases were machine-translated one at a time, for a
  strong English-only model (DeBERTa-v3-large). It scored 0.774 on the first fold, more than 0.03 behind the best
  single model, even with a better Basque translator.

## Setup

Developed and tested on Windows 11 with Python 3.13 and an NVIDIA RTX 5070 Ti (16 GB). Training
the encoders takes 4 to 6.5 GB of GPU memory. Other platforms have not been tested.

```bash
python -m venv .venv
source .venv/Scripts/activate        # in PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Download the official data and scorer at the commit used here:

```bash
git clone https://github.com/ilopezgazpio/SemEval-2027-Task-2-DiCo-NLI external/dico-nli
git -C external/dico-nli checkout 2c3e909bfa263a583976d30e2f3fcfc43fedff20
```

Run the tests. They use the CPU only and download two tiny public models the first time:

```bash
python -m pytest
```

## Usage

Commands are for Git Bash, from the repository folder. Models and saved probabilities go to
`~/dico-nli-runs`, or to the folder named in the `DICO_RUNS` environment variable.

**Compare candidates.** Each file in `configs/` is one experiment:

```bash
python -m dico.train configs/mdeberta-nli-frozen.json --cv            # all five folds
python -m dico.train configs/xlmr-large-xnli.json --cv                # another candidate
python -m dico.blend mdeberta-nli-frozen xlmr-large-xnli              # score them averaged
```

Add `--folds 0` for a quick look at one fold, or `--gpu-gb 6` to cap GPU memory; by default 2 GB is left
free for the desktop. If two runs share the card, give each its own `--gpu-gb`. Finished folds are kept, so
an interrupted run picks up where it stopped.

**Train a final model** on the training set (`train`), or on training plus development data (`all`):

```bash
python -m dico.train configs/mdeberta-nli-frozen.json --final --data train --seed 0
```

**Create a submission.** List one or more models to average:

```bash
D=external/dico-nli/final_data/dev/dico_nli_dev_track
python -m dico.predict --phase dev \
  --track 1 ${D}1_participant_labeled.csv --track 2 ${D}2_participant_labeled.csv \
  --track 3 ${D}3_participant_labeled.csv --track 4 ${D}4_participant_labeled.csv \
  --models ~/dico-nli-runs/mdeberta-nli-frozen/train-seed0 \
  --out submissions/dev.zip
```

For the final phase, use `--phase final` and add `--description description.txt`, the short system
description the organisers require. The command writes no ZIP if that description is missing, an ID
repeats, or a pair has no answer.

<details>
<summary><b>Settings in a config file</b></summary>

| Key | Meaning |
|---|---|
| `name` | Name of the run and of its results folder |
| `model`, `revision` | Base model on the Hugging Face Hub, pinned to a commit |
| `kind` | `encoder` or `llm` |
| `lr`, `epochs`, `batch_size` | Training settings. The optimizer is AdamW with 10% warm-up, then linear decay |
| `max_length` | Longest input in tokens. Anything longer is an error, never cut silently |
| `freeze_embeddings` | Keep the word embeddings fixed, to save GPU memory |
| `adam_8bit` | Use an 8-bit optimizer, to save more GPU memory |
| `micro_batch` | Work through each batch in parts of this size, to save GPU memory. The training step stays the same |
| `label_smoothing`, `dropout` | Optional, against overfitting. By default there is no smoothing and dropout is the base model's own |
| `lora_r`, `prompt`, `four_bit` | LLMs only: LoRA rank, question template, and loading the base model compressed to 4 bits |

</details>

## Following the competition rules

The [task terms](https://www.codabench.org/competitions/18038/) say a prediction may depend only on
that pair's two phrases and their languages.

- Every pair goes through the model on its own. Tests check that its answer is identical whether it
  is predicted alone, with others, or in another order, and that its ID has no effect.
- The prediction command prints counts only, never a phrase, because inspecting the test data is
  not allowed.
- The PhrasIS dataset, which the task is built from, is banned and not used. The related iSTS and STS
  benchmark data are avoided too. So is the organisers' trial data, because they have not confirmed
  that it may be used for training.
- Two techniques are left out until the organisers
  [rule on them](https://github.com/ilopezgazpio/SemEval-2027-Task-2-DiCo-NLI/issues/3): a
  consistency loss during training, and scoring one pair in both orders.

## Models

| Config | Base model | Licence | Type | Status |
|---|---|---|---|---|
| `mdeberta-nli-frozen`, `mdeberta-nli` | [mDeBERTa-v3-base, multilingual NLI](https://huggingface.co/MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7) | MIT | Encoder | Frozen: five folds. Unfrozen: one fold |
| `xlmr-large-xnli` | [XLM-RoBERTa-large, XNLI](https://huggingface.co/joeddav/xlm-roberta-large-xnli) | MIT | Encoder | Five folds |
| `bge-m3-zeroshot-c` | [BGE-M3 zero-shot, `-c` variant](https://huggingface.co/MoritzLaurer/bge-m3-zeroshot-v2.0-c) | MIT | Encoder | One fold, then dropped |
| `latxa-qwen-2b` | [Latxa-Qwen3.5-2B](https://huggingface.co/HiTZ/Latxa-Qwen3.5-2B), adapted for Basque | Apache-2.0 | LLM with LoRA | One fold tested |
| `latxa-qwen-4b` | [Latxa-Qwen3.5-4B](https://huggingface.co/HiTZ/Latxa-Qwen3.5-4B), adapted for Basque | Apache-2.0 | LLM with LoRA, in 4 bits | One fold tested |
| `eu-qwen3-8b` | [eu_Qwen3-8B-Base](https://huggingface.co/HiTZ/eu_Qwen3-8B-Base), adapted for Basque | Apache-2.0 | LLM with LoRA, in 4 bits | One fold tested |
| `qwen-9b` | [Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B) | Apache-2.0 | LLM with LoRA, in 4 bits | One fold tested |

Trained weights, predictions and the official data are not included in this repository. Library
versions, model revisions and the data commit are pinned and random seeds are fixed, but GPU training
is not repeatable to the last digit, so expect small differences.

## Repository layout

```
configs/            one JSON file per candidate model
dico/
  data.py           read the official files, make leak-free folds
  model.py          load, save and run encoders and LoRA models
  train.py          fine-tune, cross-validate, train final models
  score.py          the organisers' scorer, called from Python
  blend.py          average several models
  predict.py        answer test files and package the submission
tests/              tests, including the rule checks above
docs/pipeline.svg   the diagram above
requirements.txt    pinned versions
```

## Acknowledgements

The task, data and scorer are by Inigo Lopez-Gazpio, Jon F. Apaolaza, Aitor Soroa and Rodrigo Agerri
of the HiTZ Basque Center for Language Technology, University of the Basque Country. They are
downloaded from the [official repository](https://github.com/ilopezgazpio/SemEval-2027-Task-2-DiCo-NLI)
(GPL-3.0) during setup. The organisers' pilot study is
[Assessing Logical Consistency in Fine-Grained NLI](https://lrec.elra.info/lrec2026-main-423)
(LREC 2026).
