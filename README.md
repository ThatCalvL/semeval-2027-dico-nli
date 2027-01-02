# DiCo-NLI: directional inference between short phrases

Fine-tunes open multilingual language models to decide how two short phrases relate, in
English, Spanish and Basque. This is the code for an entry to
[SemEval-2027 Task 2, DiCo-NLI](https://inigolopezgazpio.net/SemEval-2027-Task-2-DiCo-NLI/),
a shared task of the SemEval workshop at ACL 2027.

> **Status (29 December 2026): in progress.** A six-model system works from end to end. Before the official
> evaluation, which runs from 25 to 31 January 2027, it will be trained on all labelled data. There are no
> official results yet.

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

![Pipeline in two stages. First, choose a system: read the training data, split it into five folds, fine-tune candidates, score them, keep the best. Then, make the submission: train the final models, translate each phrase into English, answer each pair alone, as written and in English, write the ZIP and a manifest.](docs/pipeline.svg)

| Step | Code | What happens |
|---|---|---|
| Load | `dico/data.py` | Reads the official CSV files. |
| Split | `dico/data.py` | Makes five folds. A source pair, its reversal and its translations always share a fold, so held-out scores are not inflated by near-copies. |
| Inference first | `dico/nli.py` | For the LLMs. Teaches the model to infer one sentence from another, in all three languages, before it sees the task. |
| Fine-tune | `dico/train.py`, `dico/model.py` | Trains one model on all four tracks together. `NEGATIVE_OTHER` pairs are added a second time with the phrases swapped, because the data has them in one order only. |
| Enlarge | `dico/synthetic.py` | Writes a synthetic twin for each training pair: a new pair with the same label, lengths and form. It stays only if the models of the same fold agree with its label. Models trained with these pairs join the system. |
| Translate | `dico/translate.py` | Learns from the training data to turn Spanish and Basque phrases into English, so that every model can answer each pair a second time, in English. |
| Score | `dico/score.py` | Runs the organisers' own scorer on the held-out answers. |
| Combine | `dico/blend.py` | Turns the probabilities of several models into one answer per pair, with a fixed [decision step](#what-made-the-difference), and scores the result. |
| Submit | `dico/predict.py` | Answers the test files and writes the ZIP in the required format. The manifest beside it records the commit, the models, and SHA-256 hashes of the ZIP and its inputs. |

Two kinds of model are supported:

- **Encoders**, such as mDeBERTa and XLM-RoBERTa, already trained on sentence inference. They
  get a new four-way output layer.
- **LLMs**, adapted with LoRA. The model reads a multiple-choice question, and its output layer
  starts from the word vectors of the answers A to D.

The LLMs that write, for translations and synthetic pairs, learn through `dico/writer.py`.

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

These are the baseline model's real answers. The pairs are made up, and none of them occurs in the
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
| **Current system:** the six models below, each asked about every pair in both orders (2 January) | **0.902** | .857 / .963 / .905 | .848 / .959 / .893 | .847 / .959 / .893 | .847 / .958 / .894 |
| Six models, three of them trained with synthetic pairs, each also answering in English (29 December) | 0.887 | .855 / .931 / .886 | .847 / .936 / .876 | .845 / .938 / .878 | .844 / .930 / .874 |
| The same models, answering the pairs as written only | 0.883 | .855 / .931 / .886 | .849 / .941 / .880 | .836 / .927 / .866 | .836 / .925 / .866 |
| Without synthetic pairs (27 December) | 0.882 | .854 / .921 / .879 | .846 / .936 / .876 | .842 / .929 / .871 | .841 / .923 / .867 |
| First six-model system (26 December) | 0.875 | .848 / .924 / .878 | .838 / .927 / .870 | .831 / .926 / .860 | .820 / .919 / .853 |
| Both encoders, plain average | 0.831 | .826 / .892 / .838 | .810 / .896 / .826 | .790 / .884 / .802 | .771 / .861 / .780 |

As a mean of the four tracks, weighted F1 was .848 on 29 December, up from .835 for the first six-model system. Resampling the
source pairs 2,000 times gives a 95% interval of +.007 to +.020 for this gain. Asking in both orders mostly makes the answers more
consistent: SoftCons rises by .026 (+.021 to +.032) and HardCons by .017 (+.014 to +.022). Weighted F1 rises by .002, too little to be
certain (-.000 to +.005). A trial script measured this row, with the kept models of every fold. `dico.predict` does the same with `--both-orders`.

| Single model | Overall | English | Spanish | Basque | Mixed |
|---|---|---|---|---|---|
| `mdeberta-synthetic` | 0.830 | .814 / .902 / .832 | .804 / .898 / .820 | .782 / .882 / .796 | .775 / .868 / .783 |
| `xlmr-synthetic` | 0.829 | .820 / .895 / .835 | .806 / .898 / .819 | .788 / .879 / .797 | .773 / .859 / .777 |
| `latxa-qwen-2b-synthetic` | 0.840 | .835 / .876 / .830 | .836 / .892 / .834 | .820 / .871 / .809 | .814 / .864 / .804 |
| `latxa-qwen-4b-nli` | 0.824 | .832 / .854 / .816 | .830 / .866 / .810 | .815 / .849 / .793 | .813 / .834 / .782 |
| `eu-qwen3-8b-nli` | 0.823 | .840 / .863 / .822 | .831 / .854 / .807 | .821 / .829 / .790 | .813 / .828 / .781 |
| `qwen-9b-nli` | 0.828 | .847 / .867 / .835 | .837 / .885 / .830 | .803 / .833 / .775 | .810 / .835 / .784 |

The first two are encoders, the other four are large language models (LLMs). The LLMs label single pairs better, but
change their answer more often when a pair is reversed. The two kinds make different mistakes, so together they beat the
best single model by 0.047 overall.

### What made the difference

**Inference training first.** The encoders had already been trained on natural language inference, the LLMs had not. So
the LLMs first train on 75,000 sentence pairs in English, Spanish, Basque and every mix of two of them, built from
[XNLI](https://huggingface.co/datasets/facebook/xnli) and [XNLIeu](https://huggingface.co/datasets/HiTZ/xnli-eu).

| LLM | Weighted F1 before | after | Overall before | after |
|---|---|---|---|---|
| 2B | .794 | **.819** | 0.789 | **0.821** |
| 4B | .808 | **.823** | 0.812 | **0.824** |
| 8B * | .818 | **.826** | 0.815 | **0.823** |
| 9B * | .818 | **.824** | 0.816 | **0.828** |

\* The earlier versions of these two also had a mistake: their output layer started from the word vectors the model reads
with, not from the ones it answers with. It was fixed on 26 December 2026, and a test now covers it.

**Synthetic pairs.** The training set has only 1,760 source pairs. So an 8B LLM learns from them to write new ones: given a first
phrase, a label and a form, it writes the second phrase in all three languages at once. Each real pair gets one twin with the same
label, number of words, number of shared words, and use of prepositions and numbers. The twin stays only if the six models
without synthetic pairs agree with its label. About seven in eight pairs get one, and their shape matches the real data: 3.0
English words per phrase in both, and no word in common for 24% of the unrelated pairs in both.

| Model | Weighted F1 before | after | Overall before | after |
|---|---|---|---|---|
| mDeBERTa | .785 | **.794** | 0.815 | **0.830** |
| XLM-RoBERTa | .780 | **.797** | 0.807 | **0.829** |
| 2B LLM | .819 | **.826** | 0.821 | **0.840** |
| All six models together | .846 | **.848** | 0.882 | **0.887** |

The full system learns little new from labels that it checked itself, so its weighted F1 hardly moves. It gains consistency:
SoftCons rises from .927 to .934 and HardCons from .873 to .879. A first set of twins had shown this. The set used here was made
afterwards, with new random numbers, and confirmed it. The three larger LLMs do not use synthetic pairs yet.

**A second answer in English.** The models label English pairs best. So a 4B LLM learns from the training data to translate
single phrases into English. Of the phrases it has never seen, 44% come out exactly as in the official English version.
Every model then answers each pair as written and once more in English, and both answers count the same. The fewer models
take part, the more this helps: +.008 weighted F1 for the three small models, +.004 for all six (95% interval .000 to +.007).

**A fixed decision step** turns the probabilities of all models into one answer per pair:

1. Soften each model's probabilities (temperature 3). On held-out pairs a single model is 97% sure of its answer on average and
   right 79% of the time, so one overconfident model could otherwise outvote the rest.
2. Average them.
3. Halve the score of `NEGATIVE_OTHER`, then take the highest score. The scorer counts that label on a reversible
   pair as wrong in all three scores, while missing a true `NEGATIVE_OTHER` only lowers weighted F1.

On the system of 29 December, the third step hardly changes weighted F1 (.847 to .848), but raises SoftCons from .905 to .934 and
HardCons from .854 to .879. Both constants are fixed in the code and never fitted to test data.

### How changes are judged

Each change is tested under a rule written down before its result is known. A new system has to gain at least .003 weighted F1
over five folds without losing overall. With less than that, the version with the better overall score wins, but only if an independent
repeat confirms it: the repeat itself has to gain at least .003 overall, in at least four folds, without losing weighted F1. The synthetic
pairs came in this way. Until 25 December, while single models were compared, a change had to gain 0.005 overall and win four folds.
The first six-model system was put together on the first fold and judged on the other four, where it scored 0.880 against 0.831 for the
two encoders. The official development set plays no part in any choice.
Each finished system is scored on it once, after training on the training set only:

| System | Overall | English | Spanish | Basque | Mixed |
|---|---|---|---|---|---|
| The system of 29 December, one order only (31 December) | **0.877** | .856 / .921 / .884 | .849 / .939 / .892 | .823 / .888 / .848 | .835 / .916 / .871 |
| Without synthetic pairs (27 December) | 0.870 | .855 / .913 / .881 | .846 / .924 / .881 | .825 / .874 / .830 | .840 / .904 / .863 |
| First six-model system | 0.867 | .865 / .931 / .899 | .846 / .899 / .866 | .811 / .877 / .834 | .824 / .900 / .851 |
| `mdeberta-nli-frozen` alone | 0.810 | .825 / .870 / .834 | .789 / .866 / .805 | .761 / .841 / .773 | .752 / .844 / .756 |

All four were uploaded to Codabench, the official platform, which gave the same scores. By mistake, an unfinished
version of the 27 December system with four of its six models was scored as well. That had no influence on the system.

**Do these scores hold on new data?** Mostly. These are means of the four tracks:

| System | Weighted F1 predicted | measured | SoftCons predicted | measured | HardCons predicted | measured |
|---|---|---|---|---|---|---|
| The system of 29 December, one order only | .848 | .841 | .934 | .916 | .879 | .874 |
| Without synthetic pairs (27 December) | .846 | .842 | .927 | .904 | .873 | .864 |
| First six-model system | .835 | .836 | .924 | .902 | .865 | .863 |

The development set has only 383 source pairs, too few to separate these systems by weighted F1. From the first to the second the
difference is +.005, with a 95% interval of -.009 to +.019. From the second to the third it is -.001 (-.011 to +.009), while
SoftCons rises by .012 and HardCons by .010. Single models do memorise, though: `mdeberta-nli-frozen` reaches 0.996 weighted F1 on pairs it was
trained on and 0.791 on new ones (average of English, Spanish and Basque).

**How much is luck?** The six models were trained three times on the first two folds, each time with other random numbers. These are means of
those two folds, so they cannot be compared with the tables above:

| System | Weighted F1 | SoftCons | HardCons | Overall |
|---|---|---|---|---|
| Six models, mean of three repeats | .8285 | .9275 | .8674 | .8745 |
| Standard deviation between the repeats | .0012 | .0017 | .0005 | .0007 |
| All 18 models together | .8298 | .9330 | .8712 | .8780 |

A single model varies more: .003 to .005 in weighted F1. By a rule fixed beforehand, the final system therefore uses all 18: three
copies of each of the six models, trained on the training and development data together.

### What did not help

Trial scripts for these ideas are not part of this repository. Results are over five folds unless noted.

| Idea | Result |
|---|---|
| Stricter training of mDeBERTa: fewer epochs, label smoothing, more dropout | 0.813 to 0.818 overall against 0.815, less than the 0.005 asked for |
| Three times as much inference training for the 2B LLM: all usable pairs of XNLI and XNLIeu, and [WANLI](https://huggingface.co/datasets/alisawuffles/WANLI) | Weighted F1 down from .819 to .810, worse in four of five folds |
| One epoch instead of two for the 2B LLM | Same weighted F1, but overall down from 0.821 to 0.815 |
| 500 new phrase pairs labelled by an AI assistant (Claude), whose labels agreed with 48 of 60 hidden official ones, added to the training of the three small models | Their average loses .009 weighted F1, worse in four of five folds; the full system loses .003, worse in all five |
| The organisers' trial data: 162 pairs labelled by people that are not in the training or development data, added to the training of all six models | Weighted F1 of the system down by .003, better in one fold of five (95% interval -.008 to +.001), overall down by .001. The rule asked for neither to be lower |
| A third encoder, `bge-m3-zeroshot-c` | 0.784 overall on the first fold, and it lowered the encoders' average there |
| Teaching mDeBERTa Basque and mixed-language inference first | 0.819 overall against 0.815, better in three folds. The rule asked for 0.005 and four folds |
| An English-only DeBERTa on machine translations of everything | 0.774 overall on the first fold |
| An English specialist as one more voter on the English version | +.0004 weighted F1 on top of the 27 December system |
| A third answer to each pair, in Spanish | Weighted F1 unchanged. Overall up by .0036 with one translator, but by .0028 with a second one trained to confirm it, just short of the .003 it had to reach |
| Training with a second English wording of each pair | Weighted F1 of three small models down from .828 to .821 |
| Learning how to weight the models instead of averaging them | Weighted F1 up by .005, but overall down by .004 to .009 |
| [CLTE](https://aclanthology.org/D11-1062/), whole sentence pairs with the same four labels | Weighted F1 of three small models .826 with an extra training stage and .829 mixed into the training, against .827 without. No gain for all six |
| New pairs that follow by logic: if A implies B and B implies C, then A implies C. About 270 per fold, without any model | Weighted F1 of three small models down from .827 to .819, worse in all five folds |
| Synthetic pairs for the three largest LLMs too | Each of them gains, but weighted F1 of the system goes down by .003, better in one fold of five. SoftCons up by .010, HardCons by .007 |
| Softened labels: half the given label, half the opinion of models that never saw the pair | Each small model alone gains .007 to .011 weighted F1, but together they gain nothing, and the 27 December system loses .003 |
| A seventh model from another family, `Latxa-Llama-3.1-8B` | As good as the others alone, but weighted F1 of the system down by .001 on the first two folds |
| Word relations from WordNet | Right on 58% of the one-word differences they cover, where the models are right on 80% |

### What would help: more labelled pairs

With a third more labelled pairs, 1,408 instead of 1,056, the average of the three smallest models gains .014 weighted F1 (95% interval
.009 to .019), better in all five folds. The synthetic pairs, 88% more, gave the same average only .007 and .001 with the two sets tried,
although the single models gained about as much from them on average. So labels from people reach the average, while labels that the models
approved themselves mostly make it more consistent. The final models also learn from the development set, which gives them half as many
labelled pairs again as a model in cross-validation.

## Setup

Developed and tested on Windows 11 with Python 3.13 and an NVIDIA RTX 5070 Ti (16 GB). Training
the encoders takes 4 to 6.5 GB of GPU memory, and the language models 6 to 9 GB. One fold takes 2 to 8 minutes for
an encoder and 15 to 52 minutes for a language model. Synthetic pairs double that. Other platforms have not been tested.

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

Configs ending in `-synthetic` need the synthetic pairs of every fold. Making them takes about 45 minutes and up
to 11.5 GB of GPU memory per fold. The runs named are the ones whose models judge the labels, so their folds have to be finished
and kept first:

```bash
python -m dico.synthetic configs/synthetic-b.json --cv \
  --models mdeberta-nli-frozen xlmr-large-xnli latxa-qwen-2b-nli latxa-qwen-4b-nli eu-qwen3-8b-nli qwen-9b-nli
python -m dico.train configs/mdeberta-synthetic.json --cv --keep
```

Add `--folds 0` to `--cv` for a quick look at one fold, or `--gpu-gb 6` to cap GPU memory; by default 2 GB is left
free for the desktop. If two runs share the card, give each its own `--gpu-gb`. Finished folds are kept, so
an interrupted run picks up where it stopped. `--keep` also saves the trained model of every fold.

**Repeat these results.** These commands make the second row of the results table, which asks in one order only, in a little more than a day on the card above:

```bash
ENCODERS="mdeberta-nli-frozen xlmr-large-xnli"
LLMS="latxa-qwen-2b-nli latxa-qwen-4b-nli eu-qwen3-8b-nli qwen-9b-nli"
SYSTEM="mdeberta-synthetic xlmr-synthetic latxa-qwen-2b-synthetic latxa-qwen-4b-nli eu-qwen3-8b-nli qwen-9b-nli"
for c in $LLMS; do python -m dico.nli configs/$c.json; done
for c in $ENCODERS $LLMS; do python -m dico.train configs/$c.json --cv --keep; done
python -m dico.synthetic configs/synthetic-b.json --cv --models $ENCODERS $LLMS
for c in mdeberta-synthetic xlmr-synthetic latxa-qwen-2b-synthetic; do python -m dico.train configs/$c.json --cv --keep; done
python -m dico.translate configs/translator.json --cv
for c in $SYSTEM; do python -m dico.translate configs/translator.json --answer configs/$c.json; done
python -m dico.blend $(for c in $SYSTEM; do echo $c $c-via-en; done)
```

In that row, the synthetic pairs and the three models trained with them come from trial scripts with the same settings, older than
`dico/synthetic.py`. As a check, one fold was repeated with this code: it wrote exactly the same pairs, and mDeBERTa trained on them gave
exactly the same answers.

**Train a final model** on the training set (`train`), or on training plus development data (`all`):

```bash
python -m dico.train configs/mdeberta-nli-frozen.json --final --data train --seed 0
python -m dico.translate configs/translator.json --final --data train --seed 0
```

For the models with synthetic pairs, first train the six without them with `--seed 0`, because these judge the labels. Then make the pairs
with `python -m dico.synthetic configs/synthetic-b.json --final --data train --models ...`.

**Create a submission.** List the models to combine:

```bash
M=~/dico-nli-runs
D=external/dico-nli/final_data/dev/dico_nli_dev_track
python -m dico.predict --phase dev \
  --track 1 ${D}1_participant_labeled.csv --track 2 ${D}2_participant_labeled.csv \
  --track 3 ${D}3_participant_labeled.csv --track 4 ${D}4_participant_labeled.csv \
  --models $M/mdeberta-synthetic/train-seed0 $M/xlmr-synthetic/train-seed0 $M/latxa-qwen-2b-synthetic/train-seed0 \
           $M/latxa-qwen-4b-nli/train-seed0 $M/eu-qwen3-8b-nli/train-seed0 $M/qwen-9b-nli/train-seed0 \
  --translator $M/translator/train-seed0 \
  --out submissions/dev.zip
```

For the final phase, use `--phase final` and add `--description description.txt`, the short system
description the organisers require. The command writes no ZIP if that description is missing, a file does not have
the languages of its track, an ID repeats, or a pair has no answer. Without `--translator`, the models answer the pairs as written only. Add `--both-orders` to
ask about every pair with its phrases exchanged as well.

Each model's probabilities are saved next to the ZIP, in `dev.zip.parts`, so an interrupted run picks up where it stopped. They are used
again as long as the models and the input files are the same, so start with a new `--out` after changing the code. With a translator, that
folder also holds every phrase in English, in plain text. **In the final phase, nobody may open it or pass it on.**

**Test day.** The final ZIP comes from 18 models, three seeds (`all-seed0` to `all-seed2`) of each of the six, with the translator `all-seed0`:

```bash
R=~/dico-nli-runs; models=()
for s in 0 1 2; do for m in mdeberta-synthetic xlmr-synthetic latxa-qwen-2b-synthetic latxa-qwen-4b-nli eu-qwen3-8b-nli qwen-9b-nli; do
  models+=("$R/$m/all-seed$s"); done; done
python -m dico.predict --phase final --track 1 TRACK1.csv --track 2 TRACK2.csv --track 3 TRACK3.csv --track 4 TRACK4.csv \
  --models "${models[@]}" --translator $R/translator/all-seed0 --both-orders --description description.txt --out submissions/final.zip
```

This was rehearsed on 2 January 2027 with the development files in the format of the test files: new IDs, no `pair_id`, no labels, shuffled. All
5,940 pairs got an answer, in 3 hours and 37 minutes. That ZIP is not scored, because these models have learned from the development set.

<details>
<summary><b>Settings in a config file</b></summary>

| Key | Meaning |
|---|---|
| `name` | Name of the run and of its results folder |
| `model`, `revision` | Base model on the Hugging Face Hub, pinned to a commit |
| `kind` | `encoder` or `llm` |
| `lr`, `epochs`, `batch_size` | Training settings. The optimizer is AdamW with 10% warm-up, then linear decay |
| `max_length` | Longest input in tokens. Anything longer is an error, never cut silently |
| `freeze_embeddings` | Keep the word embeddings fixed. For mDeBERTa this cuts peak GPU memory from 6.4 to 4.5 GB at no measurable cost |
| `adam_8bit` | Use an 8-bit optimizer, to save more GPU memory |
| `micro_batch` | Work through each batch in parts of this size, to save GPU memory. The training step stays the same |
| `label_smoothing`, `dropout` | Optional, against overfitting. By default there is no smoothing and dropout is the base model's own |
| `nli_first` | LLMs only: continue from the model that `dico.nli` trained on inference pairs. Can name another config, to use its model |
| `synthetic` | Add the synthetic pairs made with this config to the training data |
| `lora_r`, `prompt`, `four_bit` | LLMs only: LoRA rank, question template, and loading the base model compressed to 4 bits |
| `seed` | `synthetic-*` only: the random numbers behind a set of pairs. The other commands take `--seed`, or the number of the fold |

</details>

## Following the competition rules

The [task terms](https://www.codabench.org/competitions/18038/) say a prediction may depend only on
that pair's two phrases and their languages.

- Every pair goes through the model on its own. When two pairs are word for word the same, the model is asked once, and both get that answer. Tests check that its answer is identical whether it
  is predicted alone, with others, or in another order, and that its ID has no effect. The decision step also
  looks at one pair at a time.
- Translation follows the same rule. A phrase is translated from its own text alone. The English track, which has the same pairs in
  English, is never consulted.
- The prediction command prints counts only, never a phrase, because inspecting the test data is
  not allowed.
- The PhrasIS dataset, which the task is built from, is banned and not used. The related iSTS and STS
  benchmark data are avoided too. The organisers' trial data is not used either.
  On 31 December 2026 they [confirmed](https://github.com/ilopezgazpio/SemEval-2027-Task-2-DiCo-NLI/issues/3) that it may be, and that it shares no pair with the test
  set. Adding it was tested on 2 January 2027 and did not help.
- Synthetic pairs are written from the labelled data alone, on this computer, and none repeats a training or development pair.
- Outside data is allowed if it is documented. This project itself trains on two outside sets, XNLI and XNLIeu (both CC
  BY-NC 4.0), for the inference training of the LLMs. They are downloaded when needed and not included here. None of the
  pairs used also occurs in the task's training or development data.
- More outside data is inside the base models. According to their model cards, the mDeBERTa checkpoint was fine-tuned on machine
  translations of MultiNLI, Fever-NLI, ANLI, LingNLI and WANLI and on the XNLI validation set, and the XLM-RoBERTa checkpoint on
  MultiNLI and on XNLI's validation and test sets. What the language models read in pre-training is not known in detail.
- Scoring one pair in both orders is allowed too, by the same answer, if it is declared. With `--both-orders`, `dico.predict` also asks
  each model about the pair with its phrases exchanged, turns that answer back, and averages. It uses nothing but the two phrases of that
  pair, and never looks for the reversed pair in the file. It joined the system on 2 January 2027, and the system
  description says so. With it, a pair and its reversal get matching answers by construction, unless both are called `NEGATIVE_OTHER`. A consistency loss during training is allowed as well, and is not used.

## Models

| Config | Base model | Licence | Type | Status |
|---|---|---|---|---|
| `mdeberta-synthetic`, `mdeberta-nli-frozen`, `mdeberta-nli` | [mDeBERTa-v3-base, multilingual NLI](https://huggingface.co/MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7) | MIT | Encoder | With synthetic pairs: in the current system. Frozen: in the earlier ones. Unfrozen: one fold |
| `xlmr-synthetic`, `xlmr-large-xnli` | [XLM-RoBERTa-large, XNLI](https://huggingface.co/joeddav/xlm-roberta-large-xnli) | MIT | Encoder | With synthetic pairs: in the current system. Without: in the earlier ones |
| `bge-m3-zeroshot-c` | [BGE-M3 zero-shot, `-c` variant](https://huggingface.co/MoritzLaurer/bge-m3-zeroshot-v2.0-c) | MIT | Encoder | One fold, then dropped |
| `latxa-qwen-2b-synthetic`, `latxa-qwen-2b-nli`, `latxa-qwen-2b` | [Latxa-Qwen3.5-2B](https://huggingface.co/HiTZ/Latxa-Qwen3.5-2B), adapted for Basque | Apache-2.0 | LLM with LoRA | With inference training and synthetic pairs: in the current system. The others: in the earlier ones |
| `latxa-qwen-4b-nli`, `latxa-qwen-4b` | [Latxa-Qwen3.5-4B](https://huggingface.co/HiTZ/Latxa-Qwen3.5-4B), adapted for Basque | Apache-2.0 | LLM with LoRA, in 4 bits | With inference training (`-nli`): in the current system. Without: in the first one |
| `eu-qwen3-8b-nli`, `eu-qwen3-8b` | [eu_Qwen3-8B-Base](https://huggingface.co/HiTZ/eu_Qwen3-8B-Base), adapted for Basque | Apache-2.0 | LLM with LoRA, in 4 bits | With inference training (`-nli`): in the current system. Without: in the first one |
| `qwen-9b-nli`, `qwen-9b` | [Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B) | Apache-2.0 | LLM with LoRA, in 4 bits | With inference training (`-nli`): in the current system. Without: in the first one |
| `synthetic-a`, `synthetic-b` | [eu_Qwen3-8B-Base](https://huggingface.co/HiTZ/eu_Qwen3-8B-Base) | Apache-2.0 | LLM with LoRA, in 4 bits | Write two different sets of synthetic pairs. The current system uses `synthetic-b` |
| `translator` | [Latxa-Qwen3.5-4B](https://huggingface.co/HiTZ/Latxa-Qwen3.5-4B) | Apache-2.0 | LLM with LoRA, in 4 bits | Translates phrases into English in the current system |

Trained weights, predictions and the official data are not included in this repository. Library
versions, model revisions and the data commit are pinned and random seeds are fixed, but GPU training
is not repeatable to the last digit, so expect small differences.

## Repository layout

```
configs/            one JSON file per candidate model, translator or set of synthetic pairs
dico/
  data.py           read the official files, make leak-free folds
  model.py          load, save and run encoders and LoRA models
  nli.py            teach a language model inference before the task
  train.py          fine-tune, cross-validate, train final models
  synthetic.py      write synthetic pairs with the shape of the real ones
  score.py          the organisers' scorer, called from Python
  translate.py      turn phrases into English for a second answer
  writer.py         teach a language model to write, for translations and synthetic pairs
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
