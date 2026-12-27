# DiCo-NLI: directional inference between short phrases

Fine-tunes open multilingual language models to decide how two short phrases relate, in
English, Spanish and Basque. This is the code for an entry to
[SemEval-2027 Task 2, DiCo-NLI](https://inigolopezgazpio.net/SemEval-2027-Task-2-DiCo-NLI/),
a shared task of the SemEval workshop at ACL 2027.

> **Status (26 December 2026): in progress.** A six-model system works from end to end and has been checked
> on the development set. Further improvements are being tested. The official evaluation runs from 10 to
> 31 January 2027, so there are no official results yet.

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
| Inference first | `dico/nli.py` | Optional, for language models. Teaches the model to infer one sentence from another, in all three languages, before it sees the task. |
| Fine-tune | `dico/train.py`, `dico/model.py` | Trains one model on all four tracks together. `NEGATIVE_OTHER` pairs are added a second time with the phrases swapped, because the data has them in one order only. |
| Translate | `dico/translate.py` | Optional. Learns from the training data to turn Spanish and Basque phrases into English, so that every model can answer each pair a second time, in English. |
| Score | `dico/score.py` | Runs the organisers' own scorer on the held-out answers. |
| Combine | `dico/blend.py` | Turns the probabilities of several models into one answer per pair, with a fixed [decision step](#results-so-far), and scores the result. |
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
own yardstick, because the organisers name no single ranking score. Weighted F1 still comes first: no
change is adopted if it lowers that score.

**Five-fold cross-validation on the training set.** Every training pair is answered once, by models that
never saw it, its reversal or its translations.

| System | Overall | English | Spanish | Basque | Mixed |
|---|---|---|---|---|---|
| **Current system:** six models and the decision step | **0.875** | .848 / .924 / .878 | .838 / .927 / .870 | .831 / .926 / .860 | .820 / .919 / .853 |
| The same six models, plain average | 0.852 | .855 / .895 / .853 | .841 / .894 / .843 | .826 / .885 / .824 | .820 / .873 / .815 |
| Previous system: both encoders, plain average | 0.831 | .826 / .892 / .838 | .810 / .896 / .826 | .790 / .884 / .802 | .771 / .861 / .780 |

| Single model | Overall | English | Spanish | Basque | Mixed |
|---|---|---|---|---|---|
| `mdeberta-nli-frozen` | 0.815 | .805 / .884 / .812 | .799 / .886 / .810 | .780 / .866 / .788 | .755 / .844 / .757 |
| `xlmr-large-xnli` | 0.807 | .812 / .871 / .817 | .793 / .880 / .805 | .765 / .850 / .768 | .750 / .831 / .745 |
| `latxa-qwen-2b` | 0.789 | .803 / .823 / .769 | .798 / .833 / .768 | .795 / .809 / .754 | .778 / .803 / .738 |
| `latxa-qwen-4b` | 0.812 | .818 / .838 / .796 | .813 / .852 / .798 | .802 / .836 / .783 | .797 / .832 / .776 |
| `eu-qwen3-8b` | 0.815 | .839 / .852 / .817 | .825 / .842 / .793 | .805 / .839 / .780 | .803 / .820 / .769 |
| `qwen-9b` | 0.816 | .839 / .860 / .824 | .839 / .867 / .823 | .794 / .807 / .752 | .803 / .821 / .772 |

The first two models are encoders, the other four are large language models. The language models label single
pairs better (a weighted F1 of 0.818 as a mean of the tracks for the 8B and the 9B, against 0.785 for the better
encoder), but they change their answer more often when a pair is reversed. Combined, the six beat the best single
model by 0.058 overall.

> **A mistake, now fixed.** The scores of `eu-qwen3-8b` and `qwen-9b`, also inside the system, come from before a fix made
> on 26 December 2026. Their output layer had started from the wrong word vectors: the ones these models read with, not
> the ones they answer with. So they began with a strong bias towards `EQUIVALENCE` and had to unlearn it. Both are being
> trained again.

**How the system was chosen.** Which models take part was decided on the first fold. The decision step and the
final test were fixed before any language model had results on another fold. The system was then judged on the
other four folds alone, where it scored 0.880 against 0.831 for the previous system, with a weighted F1 of 0.841 against
0.801. It was better in every fold.

**The decision step** turns the probabilities of all models into one answer per pair:

1. Soften each model's probabilities (temperature 3). On held-out pairs these models are 97% sure of their answer on average and
   right 79% of the time, so one overconfident model could otherwise outvote the rest.
2. Average them.
3. Halve the score of `NEGATIVE_OTHER`, then take the highest score. The scorer counts that label on a reversible
   pair as wrong in all three scores, while missing a true `NEGATIVE_OTHER` only lowers weighted F1.

This is a trade. On the two encoders alone it raised SoftCons from .883 to .914 and HardCons from .812 to .837, but
lowered weighted F1 from .799 to .792. With all six models the cost in weighted F1 is only 0.001. Both constants are
fixed in the code and never fitted to test data.

**The official development set** played no part in any choice. Each finished system is scored on it once, after
training on the training set only:

| System | Overall | English | Spanish | Basque | Mixed |
|---|---|---|---|---|---|
| **Current system** | **0.867** | .865 / .931 / .899 | .846 / .899 / .866 | .811 / .877 / .834 | .824 / .900 / .851 |
| First baseline, `mdeberta-nli-frozen` alone | 0.810 | .825 / .870 / .834 | .789 / .866 / .805 | .761 / .841 / .773 | .752 / .844 / .756 |

Both were uploaded to Codabench, the official platform, which gave exactly the same scores.

**Being tested: inference training first.** The two encoders had already been trained on natural language inference, the
language models had not. So they now first train on 75,000 sentence pairs in English, Spanish, Basque and every mix of two of
them, built from [XNLI](https://huggingface.co/datasets/facebook/xnli) and
[XNLIeu](https://huggingface.co/datasets/HiTZ/xnli-eu). The smaller the model, the more it helps. The 9B is being trained.

| Model, five folds | Weighted F1 before | after | Overall before | after |
|---|---|---|---|---|
| `latxa-qwen-2b-nli` | .794 | **.819** | 0.789 | **0.821** |
| `latxa-qwen-4b-nli` | .808 | **.823** | 0.812 | **0.824** |
| `eu-qwen3-8b-nli`, also with the fix above | .818 | **.826** | 0.815 | **0.823** |

**Being tested: a second answer in English.** The models label English pairs best. So a 4B language model learns from the
training data to translate single phrases into English. Of the phrases it has never seen, 44% come out exactly as in the
official English version. Every model then answers each pair as written and once more in English, and both answers count the
same. For both encoders and the three language models above, combined, this raised weighted F1 from .840 to .845 and the overall
score from 0.878 to 0.883 over five folds. That already beats the current system, although the 9B is still missing.

**Also tested.** A third encoder, `bge-m3-zeroshot-c`, was dropped after the first fold: it scored 0.784 on its own,
and adding it lowered the encoders' average on that fold from 0.832 to 0.823. Freezing the word embeddings costs
nothing measurable (0.812 against 0.816 on the first fold) and cuts peak GPU memory from 6.4 to 4.5 GB.

**Do these scores hold on new data?** Yes, so far. Cross-validation predicted a weighted F1 of .835 as a mean of the
tracks for the current system, and the development set gave .836. HardCons also agrees (.865 and .863). SoftCons came
out lower (.924 and .902). For the first baseline, cross-validation gave 0.815 overall and the development set 0.810. Single
models do memorise, though: that baseline reaches 0.996 weighted F1 on pairs it was trained on and 0.791 on new ones
(average of English, Spanish and Basque).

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

The same holds for the 2B language model. With one epoch instead of two its weighted F1 stayed the same (.820 against .819), but its
overall score fell from 0.821 to 0.815.

**Three larger ideas that did not make it.** All were judged by rules fixed before they ran, with trial scripts
that are not part of this repository.

- *Learn Basque and mixed-language inference first.* Neither encoder was taught inference in Basque or across
  languages. So `mdeberta-nli-frozen` first trained on 150,000 such pairs, built from
  [XNLI](https://huggingface.co/datasets/facebook/xnli) and
  [XNLIeu](https://huggingface.co/datasets/HiTZ/xnli-eu). It then scored 0.819 over five folds, against 0.815, and
  won three folds. The rule asked for a gain of 0.005 and four folds.
- *Translate everything into English.* Spanish and Basque phrases were machine-translated one at a time, for a
  strong English-only model (DeBERTa-v3-large). It scored 0.774 on the first fold, more than 0.03 behind the best
  single model, even with a better Basque translator.
- *Train with a second English wording of each pair*, made by this project's own translator. The combined weighted F1 of the three
  small models fell from .828 to .821 over five folds.

## Setup

Developed and tested on Windows 11 with Python 3.13 and an NVIDIA RTX 5070 Ti (16 GB). Training
the encoders takes 4 to 6.5 GB of GPU memory, and the language models 6 to 9 GB. One fold takes 2 to 8 minutes for
an encoder and 15 to 52 minutes for a language model. Other platforms have not been tested.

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
python -m dico.blend mdeberta-nli-frozen xlmr-large-xnli              # score them combined
```

Configs ending in `-nli` need one extra step before that, once per model. It downloads XNLI and XNLIeu, and takes between half an
hour and two hours. `--minutes 60` pauses it in time, and the same command then goes on where it stopped:

```bash
python -m dico.nli configs/latxa-qwen-2b-nli.json
```

To let the models also answer in English, keep the models of the folds, translate each fold, then answer it again. The answers in
English are saved as a run of their own, ending in `-via-en`:

```bash
python -m dico.train configs/mdeberta-nli-frozen.json --cv --keep
python -m dico.translate configs/translator.json --cv
python -m dico.translate configs/translator.json --answer configs/mdeberta-nli-frozen.json
python -m dico.blend mdeberta-nli-frozen mdeberta-nli-frozen-via-en
```

Add `--folds 0` to `--cv` for a quick look at one fold, or `--gpu-gb 6` to cap GPU memory; by default 2 GB is left
free for the desktop. If two runs share the card, give each its own `--gpu-gb`. Finished folds are kept, so
an interrupted run picks up where it stopped. `--keep` also saves the trained model of every fold.

**Train a final model** on the training set (`train`), or on training plus development data (`all`):

```bash
python -m dico.train configs/mdeberta-nli-frozen.json --final --data train --seed 0
python -m dico.translate configs/translator.json --final --data train --seed 0    # only for a second answer in English
```

**Create a submission.** List the models to combine:

```bash
M=~/dico-nli-runs
D=external/dico-nli/final_data/dev/dico_nli_dev_track
python -m dico.predict --phase dev \
  --track 1 ${D}1_participant_labeled.csv --track 2 ${D}2_participant_labeled.csv \
  --track 3 ${D}3_participant_labeled.csv --track 4 ${D}4_participant_labeled.csv \
  --models $M/mdeberta-nli-frozen/train-seed0 $M/xlmr-large-xnli/train-seed0 $M/latxa-qwen-2b/train-seed0 \
           $M/latxa-qwen-4b/train-seed0 $M/eu-qwen3-8b/train-seed0 $M/qwen-9b/train-seed0 \
  --out submissions/dev.zip
```

For the final phase, use `--phase final` and add `--description description.txt`, the short system
description the organisers require. The command writes no ZIP if that description is missing, an ID
repeats, or a pair has no answer. Each model's probabilities are saved next to the ZIP, in `dev.zip.parts`, so an
interrupted run picks up where it stopped. With `--translator $M/translator/train-seed0`, every model also answers in English.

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
| `nli_first` | LLMs only: continue from the model that `dico.nli` trained on inference pairs |
| `lora_r`, `prompt`, `four_bit` | LLMs only: LoRA rank, question template, and loading the base model compressed to 4 bits |

</details>

## Following the competition rules

The [task terms](https://www.codabench.org/competitions/18038/) say a prediction may depend only on
that pair's two phrases and their languages.

- Every pair goes through the model on its own. Tests check that its answer is identical whether it
  is predicted alone, with others, or in another order, and that its ID has no effect. The decision step also
  looks at one pair at a time.
- Translation follows the same rule. A phrase is translated from its own text alone. The English track, which has the same pairs in
  English, is never consulted.
- The prediction command prints counts only, never a phrase, because inspecting the test data is
  not allowed.
- The PhrasIS dataset, which the task is built from, is banned and not used. The related iSTS and STS
  benchmark data are avoided too. So is the organisers' trial data, because they have not confirmed
  that it may be used for training.
- Outside data is allowed if it is documented. The only outside data this project trains on is XNLI and XNLIeu (both CC
  BY-NC 4.0), for the optional inference training. They are downloaded when needed and not included here. None of the
  pairs used also occurs in the task's training or development data.
- Two techniques are left out until the organisers
  [rule on them](https://github.com/ilopezgazpio/SemEval-2027-Task-2-DiCo-NLI/issues/3): a
  consistency loss during training, and scoring one pair in both orders.

## Models

| Config | Base model | Licence | Type | Status |
|---|---|---|---|---|
| `mdeberta-nli-frozen`, `mdeberta-nli` | [mDeBERTa-v3-base, multilingual NLI](https://huggingface.co/MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7) | MIT | Encoder | Frozen: in the current system. Unfrozen: one fold |
| `xlmr-large-xnli` | [XLM-RoBERTa-large, XNLI](https://huggingface.co/joeddav/xlm-roberta-large-xnli) | MIT | Encoder | In the current system |
| `bge-m3-zeroshot-c` | [BGE-M3 zero-shot, `-c` variant](https://huggingface.co/MoritzLaurer/bge-m3-zeroshot-v2.0-c) | MIT | Encoder | One fold, then dropped |
| `latxa-qwen-2b` | [Latxa-Qwen3.5-2B](https://huggingface.co/HiTZ/Latxa-Qwen3.5-2B), adapted for Basque | Apache-2.0 | LLM with LoRA | In the current system |
| `latxa-qwen-4b` | [Latxa-Qwen3.5-4B](https://huggingface.co/HiTZ/Latxa-Qwen3.5-4B), adapted for Basque | Apache-2.0 | LLM with LoRA, in 4 bits | In the current system |
| `eu-qwen3-8b` | [eu_Qwen3-8B-Base](https://huggingface.co/HiTZ/eu_Qwen3-8B-Base), adapted for Basque | Apache-2.0 | LLM with LoRA, in 4 bits | In the current system |
| `qwen-9b` | [Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B) | Apache-2.0 | LLM with LoRA, in 4 bits | In the current system |

Trained weights, predictions and the official data are not included in this repository. Library
versions, model revisions and the data commit are pinned and random seeds are fixed, but GPU training
is not repeatable to the last digit, so expect small differences.

## Repository layout

```
configs/            one JSON file per candidate model
dico/
  data.py           read the official files, make leak-free folds
  model.py          load, save and run encoders and LoRA models
  nli.py            teach a language model inference before the task
  train.py          fine-tune, cross-validate, train final models
  score.py          the organisers' scorer, called from Python
  translate.py      turn phrases into English for a second answer
  blend.py          combine several models into one answer per pair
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
