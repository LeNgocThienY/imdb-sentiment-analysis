# IMDB Sentiment Analysis

[![CI](https://github.com/LeNgocThienY/imdb-sentiment-analysis/actions/workflows/ci.yml/badge.svg)](https://github.com/LeNgocThienY/imdb-sentiment-analysis/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

English | [Tiếng Việt](README.vi.md)

Binary sentiment classification of IMDB movie reviews. The project is an evaluation: a TF-IDF baseline, three recurrent networks (LSTM, GRU, BiLSTM) and two fine-tuned transformers (DistilBERT, RoBERTa) are compared under the same protocol, on the 25,000-review test set and on a hand-written set of difficult sentences (negation, sarcasm, contrast), with a look at what each gain costs in training time.

## Key findings

- **RoBERTa is the best model: 95.4 % test accuracy and 88 % on the hard sentences**, against 90.3 % and 74 % for TF-IDF.
- **The TF-IDF baseline is hard to beat cheaply.** It outperforms all three recurrent networks (85.9-88.3 %) and trains in 17 seconds. DistilBERT adds 2.5 points for about 108 times the training time, RoBERTa 5.1 points for about 214 times.
- **Negation is where transformers separate from everything else**: RoBERTa 0.93 against 0.53 for TF-IDF on the negation sentences. Sarcasm is not solved by any model.

![Test and hard-set accuracy of each model](.github/assets/results.png)

## Contents

- [Setup](#setup)
- [Results](#results)
- [Hard set](#hard-set)
- [Cost of accuracy](#cost-of-accuracy)
- [Project structure](#project-structure)
- [How to run](#how-to-run)
- [Limitations](#limitations)
- [References](#references)

## Setup

| Item | Detail |
|---|---|
| Task | Classify a movie review as negative or positive |
| Data | IMDB: 25,000 train and 25,000 test reviews, balanced |
| Cleaning | Duplicate train reviews, and train reviews that also appear in the test set, are removed; train is then split 80/20 into train and validation (stratified, seed 42) |
| Metric | Accuracy (classes are balanced); F1 is reported alongside |
| Models | TF-IDF (1-2 grams) + Logistic Regression; LSTM, GRU, BiLSTM (2 layers, max length 400); `distilbert-base-uncased` and `roberta-base` (max length 512, 3 epochs, batch 16, learning rate 2e-5) |
| Runs | One run per model, seed 42, one T4 GPU |
| Hard set | `data/hard_set.csv`: 50 hand-written sentences: negation (15), sarcasm (10), contrast (10), plain (15) |
| Text handling | Lowercase, HTML stripped, regex tokenizer; stopwords kept so negation reaches the model |

## Results

| Model | Test acc | Test F1 | Hard-set acc | Train time (s) |
|---|---|---|---|---|
| TF-IDF (1-2 gram) + Logistic Regression | 0.9033 | 0.9037 | 0.74 | 17 |
| LSTM | 0.8826 | 0.8850 | 0.58 | 124 |
| GRU | 0.8618 | 0.8661 | 0.60 | 79 |
| BiLSTM | 0.8594 | 0.8650 | 0.72 | 130 |
| DistilBERT | 0.9282 | 0.9286 | 0.76 | 1841 |
| **RoBERTa** | **0.9539** | **0.9541** | **0.88** | 3641 |

- The transformers lead on the test set: RoBERTa +5.1 points and DistilBERT +2.5 points over TF-IDF.
- The recurrent models are 2-5 points below the baseline. Bidirectionality does not help on the test set (BiLSTM 0.859 against LSTM 0.883), although BiLSTM scores higher on the hard set (0.72 against 0.58).
- Each model was run once, so differences of a point or two should not be over-read.

Raw numbers are in `results/`.

## Hard set

![Accuracy of each model on the hard set, by category](.github/assets/hard_set.png)

- Negation is where the transformers separate from the rest: 0.93 for RoBERTa and 0.80 for DistilBERT against 0.53 for TF-IDF.
- Sarcasm is hard for every model (best 0.70, BiLSTM). DistilBERT is the worst here with 0.30, below the baseline.
- Plain sentences are solved by almost everyone, so the differences come from the difficult categories.
- Each category has only 10-15 sentences, so one sentence moves a score by 7-10 points. Category results are indicative.

Examples from `results/hard_set_predictions.csv`:

| Sentence | Label | TF-IDF | BiLSTM | DistilBERT | RoBERTa |
|---|---|---|---|---|---|
| This movie is not bad at all, I really enjoyed it. | positive | wrong | wrong | correct | correct |
| I can't say that I didn't like it. | positive | wrong | wrong | wrong | correct |
| The first half is slow and clumsy, but the ending is so powerful that it made the whole film worth it. | positive | wrong | correct | correct | correct |
| It is hardly the masterpiece critics claim it to be. | negative | wrong | wrong | wrong | wrong |
| Wow, what a thrilling plot. I only checked my watch forty times. | negative | wrong | wrong | wrong | wrong |

## Cost of accuracy

![Test accuracy against training time](.github/assets/cost.png)

TF-IDF sits far to the left of the plot: it trains in seconds on a CPU and is more accurate than every recurrent model. The transformers are the only models that are clearly better, and they take 30 to 60 minutes on a T4 GPU. Which one to choose depends on how much the last 2.5 to 5 points are worth.

## Project structure

```
src/
  config.py          paths and constants
  preprocess.py      tokenizer shared by training and inference
  data.py            loading, cleaning and splitting
  baseline.py        TF-IDF + Logistic Regression
  models.py          SentimentRNN
  rnn_data.py        vocabulary, encoding and batching for the RNNs
  train_rnn.py       RNN training and evaluation
  train_bert.py      transformer fine-tuning
  predict.py         inference for any trained model
  compare.py         results table
  analyze_errors.py  hard-set report
scripts/             figure generation for this README
data/hard_set.csv    hand-written evaluation sentences
notebooks/           Kaggle training notebook
results/             metrics of the reported run
tests/               unit tests
.github/             CI workflow and README figures
pyproject.toml       pytest and ruff settings
requirements.txt     dependencies (requirements-dev.txt: tests and lint)
```

## How to run

Install the dependencies first:

```bash
pip install -r requirements.txt
```

Place `train.csv` and `test.csv` (columns `text,label`) in `data/`; otherwise IMDB is downloaded from Hugging Face.

| Part | Command |
|---|---|
| TF-IDF baseline | `python src/baseline.py` |
| LSTM, GRU, BiLSTM | `python src/train_rnn.py --cell lstm [--bidirectional]` (or `--cell gru`) |
| DistilBERT | `python src/train_bert.py --model distilbert` |
| RoBERTa | `python src/train_bert.py --model roberta` |
| Results table | `python src/compare.py` |
| Hard-set report | `python src/analyze_errors.py` |
| Predict a review | `python src/predict.py --model roberta "I can't say that I didn't like it"` |
| Full pipeline on a Kaggle GPU | `notebooks/kaggle_train.ipynb` |
| Redraw the figures | `pip install matplotlib`, then `python scripts/make_figures.py` |
| Tests and lint | `pip install -r requirements-dev.txt`, then `pytest` and `ruff check src tests scripts` |

## Limitations

- English reviews and binary labels only.
- One run per model, no confidence intervals.
- The hard set has 50 hand-written sentences, and some labels (contrast sentences) are a judgement call.
- Reviews longer than the maximum length are truncated.
- Recurrent models use randomly initialised embeddings.

## References

- Maas et al., *Learning Word Vectors for Sentiment Analysis*, ACL 2011 (IMDB dataset).
- Sanh et al., *DistilBERT, a distilled version of BERT*, 2019.
- Liu et al., *RoBERTa: A Robustly Optimized BERT Pretraining Approach*, 2019.

## License

MIT
