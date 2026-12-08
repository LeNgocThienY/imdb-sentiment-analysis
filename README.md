# IMDB Sentiment Analysis

[![CI](https://github.com/LeNgocThienY/imdb-sentiment-analysis/actions/workflows/ci.yml/badge.svg)](https://github.com/LeNgocThienY/imdb-sentiment-analysis/actions/workflows/ci.yml)

Binary sentiment classification of IMDB movie reviews. A TF-IDF baseline, recurrent networks (LSTM, GRU, BiLSTM) and fine-tuned transformers (DistilBERT, RoBERTa) are compared on the 25,000-review test set and on a hand-written set of difficult sentences (negation, sarcasm, contrast).

**Fine-tuned RoBERTa reaches 95.4 % test accuracy and 88 % on the hard sentences, against 90.3 % and 74 % for the TF-IDF baseline.**

## Results

| Model | Test acc | Test F1 | Hard-set acc | Train time (s) |
|---|---|---|---|---|
| TF-IDF (1-2 gram) + Logistic Regression | 0.9033 | 0.9037 | 0.74 | 17 |
| LSTM | 0.8826 | 0.8850 | 0.58 | 124 |
| GRU | 0.8618 | 0.8661 | 0.60 | 79 |
| BiLSTM | 0.8594 | 0.8650 | 0.72 | 130 |
| DistilBERT | 0.9282 | 0.9286 | 0.76 | 1841 |
| RoBERTa | **0.9539** | **0.9541** | **0.88** | 3641 |

Single run per model, seed 42, one T4 GPU. Raw numbers are in `results/`.

### Hard set

`data/hard_set.csv` holds 50 hand-written sentences in four categories. Accuracy by category (number of sentences in brackets):

| Category | TF-IDF | LSTM | GRU | BiLSTM | DistilBERT | RoBERTa |
|---|---|---|---|---|---|---|
| Negation (15) | 0.53 | 0.40 | 0.47 | 0.53 | 0.80 | 0.93 |
| Sarcasm (10) | 0.60 | 0.40 | 0.50 | 0.70 | 0.30 | 0.60 |
| Contrast (10) | 0.80 | 0.50 | 0.40 | 0.70 | 0.80 | 0.90 |
| Plain (15) | 1.00 | 0.93 | 0.93 | 0.93 | 1.00 | 1.00 |

- The transformers lead on the test set (RoBERTa +5.1 points and DistilBERT +2.5 points over TF-IDF); the recurrent models are 2-5 points below the baseline, and bidirectionality does not help.
- Negation is where the transformers separate from the rest (0.93 for RoBERTa against 0.53 for TF-IDF). Sarcasm is hard for every model.
- Each category has only 10-15 sentences, so one sentence moves a score by 7-10 points: category results are indicative.

## Method

- **Data:** IMDB, 25,000 train and 25,000 test reviews. Duplicate train reviews and train reviews that also appear in the test set are removed; train is then split 80/20 into train and validation (stratified, seed 42).
- **Preprocessing:** lowercase, strip HTML, regex tokenizer. Stopwords are kept so negation reaches the model.
- **Baseline:** TF-IDF with unigrams and bigrams, Logistic Regression.
- **Recurrent models:** embedding, 2-layer LSTM or GRU (optionally bidirectional) over packed sequences, masked max and mean pooling, linear layer. Adam (learning rate 1e-3), gradient clipping, early stopping on validation loss, maximum length 400.
- **Transformers:** `distilbert-base-uncased` and `roberta-base` fine-tuned with the Hugging Face `Trainer` (maximum length 512, 3 epochs, batch size 16, learning rate 2e-5).

## Usage

```bash
pip install -r requirements.txt
```

Place `train.csv` and `test.csv` (columns `text,label`) in `data/`; otherwise IMDB is downloaded from Hugging Face.

```bash
python src/baseline.py
python src/train_rnn.py --cell lstm [--bidirectional]
python src/train_rnn.py --cell gru
python src/train_bert.py --model distilbert
python src/train_bert.py --model roberta
python src/compare.py            # results table
python src/analyze_errors.py     # hard-set report
python src/predict.py --model roberta "I can't say that I didn't like it"
```

`notebooks/kaggle_train.ipynb` runs the whole pipeline on a Kaggle GPU. Tests and lint: `pip install -r requirements-dev.txt`, then `pytest` and `ruff check src tests`.

## Repository layout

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
data/hard_set.csv    hand-written evaluation sentences
notebooks/           Kaggle training notebook
results/             metrics of the reported run
tests/
```

## Limitations

- English reviews and binary labels only.
- One run per model, no confidence intervals.
- The hard set has 50 hand-written sentences, and some labels (contrast sentences) are a judgement call.
- Reviews longer than the maximum length are truncated.
- Recurrent models use randomly initialised embeddings.

## License

MIT
