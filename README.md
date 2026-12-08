# IMDB Sentiment Analysis

[![CI](https://github.com/LeNgocThienY/imdb-sentiment-analysis/actions/workflows/ci.yml/badge.svg)](https://github.com/LeNgocThienY/imdb-sentiment-analysis/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

English | [Tiếng Việt](README.vi.md)

This project classifies IMDB movie reviews as positive or negative. It compares a TF-IDF baseline, three recurrent networks and two fine-tuned transformers on the 25,000-review test set and on 50 hand-written difficult sentences, and measures what each gain costs in training time.

## Key findings

- **Best model:** RoBERTa reaches 95.4 % test accuracy and 88 % on the hard sentences. TF-IDF reaches 90.3 % and 74 %.
- **Strong baseline:** TF-IDF beats all three recurrent networks (85.9-88.3 %) and trains in 17 seconds. DistilBERT adds 2.5 points for about 108 times the training time, RoBERTa 5.1 points for about 214 times.
- **Negation:** Transformers separate from the rest here. RoBERTa scores 0.93 against 0.53 for TF-IDF. No model solves sarcasm.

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
| Task | Classify a movie review as negative or positive. |
| Data | IMDB with 25,000 train and 25,000 test reviews, balanced between classes. |
| Cleaning | Duplicate train reviews, and train reviews that also appear in the test set, are removed. The rest is split 80/20 into train and validation. |
| Metric | Accuracy, because the classes are balanced. F1 is reported alongside. |
| Models | TF-IDF with Logistic Regression, three recurrent networks (LSTM, GRU, BiLSTM), DistilBERT and RoBERTa. |
| Training | Transformers use maximum length 512, 3 epochs, batch size 16 and learning rate 2e-5. Recurrent networks have 2 layers and maximum length 400. |
| Runs | One run per model with seed 42 on one T4 GPU. |
| Hard set | 50 hand-written sentences in `data/hard_set.csv`, with 15 on negation, 10 on sarcasm, 10 on contrast and 15 plain. |
| Text handling | Text is lowercased and stripped of HTML. Stopwords are kept so negation reaches the model. |

## Results

| Model | Test acc | Test F1 | Hard-set acc | Train time (s) |
|---|---|---|---|---|
| TF-IDF + Logistic Regression | 0.9033 | 0.9037 | 0.74 | 17 |
| LSTM | 0.8826 | 0.8850 | 0.58 | 124 |
| GRU | 0.8618 | 0.8661 | 0.60 | 79 |
| BiLSTM | 0.8594 | 0.8650 | 0.72 | 130 |
| DistilBERT | 0.9282 | 0.9286 | 0.76 | 1841 |
| RoBERTa | 0.9539 | 0.9541 | 0.88 | 3641 |

- **Transformers:** RoBERTa is 5.1 points and DistilBERT 2.5 points above TF-IDF on the test set.
- **Recurrent networks:** They are 2-5 points below the baseline. Bidirectionality does not help on the test set (BiLSTM 0.859, LSTM 0.883), although BiLSTM scores higher on the hard set (0.72 against 0.58).
- **Single runs:** Each model ran once, so differences of a point or two are not reliable.

Raw numbers are in `results/`.

## Hard set

![Accuracy of each model on the hard set, by category](.github/assets/hard_set.png)

- **Negation:** RoBERTa scores 0.93 and DistilBERT 0.80, against 0.53 for TF-IDF.
- **Sarcasm:** Every model struggles. BiLSTM is best with 0.70, and DistilBERT is worst with 0.30, below the baseline.
- **Plain sentences:** Almost every model gets them right, so the differences come from the harder categories.
- **Sample size:** Each category has 10-15 sentences, so one sentence moves a score by 7-10 points.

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

TF-IDF trains in seconds on a CPU and beats every recurrent network. Only the transformers are clearly more accurate, and they need 30 to 60 minutes on a T4 GPU. Choose by how much the last 2.5 to 5 points are worth to you.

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

Install the dependencies:

```bash
pip install -r requirements.txt
```

Put `train.csv` and `test.csv` (columns `text,label`) in `data/`, or let the scripts download IMDB from Hugging Face.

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

- **Language and labels:** English reviews and binary labels only.
- **Single runs:** One run per model, so there are no confidence intervals.
- **Hard set:** It has 50 hand-written sentences, and some labels (contrast sentences) are a judgement call.
- **Truncation:** Reviews longer than the maximum length are cut.
- **Embeddings:** The recurrent networks use randomly initialised embeddings.

## References

- Maas et al., *Learning Word Vectors for Sentiment Analysis*, ACL 2011 (IMDB dataset).
- Sanh et al., *DistilBERT, a distilled version of BERT*, 2019.
- Liu et al., *RoBERTa: A Robustly Optimized BERT Pretraining Approach*, 2019.

## License

MIT
