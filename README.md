# IMDB Sentiment Analysis

Binary sentiment classification of IMDB movie reviews. A TF-IDF baseline, recurrent networks (LSTM, GRU, BiLSTM) and fine-tuned transformers (DistilBERT, RoBERTa) are compared on the 25,000-review test set and on a small hand-written set of difficult sentences (negation, sarcasm, contrast).

## Results

| Model | Test acc | Test F1 | Hard-set acc | Train time (s) |
|---|---|---|---|---|
| TF-IDF (1-2 gram) + Logistic Regression | 0.9033 | 0.9037 | 0.74 | 17 |
| LSTM | 0.8826 | 0.8850 | 0.58 | 128 |
| GRU | 0.8618 | 0.8661 | 0.60 | 79 |
| BiLSTM | 0.8594 | 0.8650 | 0.72 | 128 |
| DistilBERT | 0.9282 | 0.9286 | 0.76 | 1841 |
| RoBERTa | **0.9539** | **0.9541** | **0.88** | 3641 |

Hard-set accuracy by category (number of sentences in brackets):

| Category | TF-IDF | LSTM | GRU | BiLSTM | DistilBERT | RoBERTa |
|---|---|---|---|---|---|---|
| Negation (15) | 0.53 | 0.40 | 0.47 | 0.53 | 0.80 | 0.93 |
| Sarcasm (10) | 0.60 | 0.40 | 0.50 | 0.70 | 0.30 | 0.60 |
| Contrast (10) | 0.80 | 0.50 | 0.40 | 0.70 | 0.80 | 0.90 |
| Plain (15) | 1.00 | 0.93 | 0.93 | 0.93 | 1.00 | 1.00 |

Single run per model, seed 42, one T4 GPU. Raw numbers are in `results/`.

### Analysis

- The fine-tuned transformers are clearly ahead on the test set: RoBERTa reaches 0.9539 and DistilBERT 0.9282, against 0.9033 for the TF-IDF baseline. RoBERTa takes about twice as long to train as DistilBERT.
- The recurrent models score 2-5 points below the baseline, and bidirectionality does not help.
- Negation is where the transformers separate from the rest (0.93 for RoBERTa and 0.80 for DistilBERT, against 0.53 for TF-IDF). Sarcasm is hard for every model; RoBERTa and TF-IDF both reach 0.60.
- The hard set is small, so a single sentence moves a category score by 7-10 points. Category results are indicative only.

## Approach

- **Data:** IMDB, 25,000 train and 25,000 test reviews. Duplicates in train and reviews that also appear in test are removed, then train is split 80/20 into train and validation (stratified, seed 42).
- **Preprocessing:** lowercase, strip HTML, regex word tokenizer. Stopwords are kept so that negation survives.
- **Baseline:** TF-IDF with unigrams and bigrams and Logistic Regression.
- **Recurrent models:** embedding, 2-layer LSTM or GRU (optionally bidirectional) over packed sequences, masked max and mean pooling, linear classifier. Adam with learning rate 1e-3, gradient clipping, early stopping on validation loss.
- **Transformers:** `distilbert-base-uncased` and `roberta-base` fine-tuned with the Hugging Face `Trainer`.
- **Hard set:** `data/hard_set.csv`, 50 sentences with a category column, evaluated for every model.

Training settings of the reported run: RNNs with maximum length 400 and the defaults of `train_rnn.py`; transformers with maximum length 512, 3 epochs, batch size 16, learning rate 2e-5 (the defaults of `train_bert.py`).

## Usage

```bash
pip install -r requirements.txt
```

Place `train.csv` and `test.csv` (columns `text,label`) in `data/`; otherwise the dataset is downloaded from Hugging Face.

```bash
python src/baseline.py
python src/train_rnn.py --cell lstm
python src/train_rnn.py --cell gru
python src/train_rnn.py --cell lstm --bidirectional
python src/train_bert.py --model distilbert
python src/train_bert.py --model roberta
python src/compare.py
python src/analyze_errors.py
```

Predict a single review with a trained model:

```bash
python src/predict.py --model tfidf "I can't say that I didn't like it"
```

Tests and lint:

```bash
pytest
ruff check src tests
```

`notebooks/kaggle_train.ipynb` runs the full pipeline on a Kaggle GPU.

## Project structure

```
src/
  preprocess.py      tokenizer shared by training and inference
  data.py            loading, de-duplication, train/validation split
  baseline.py        TF-IDF + Logistic Regression
  models.py          SentimentRNN (LSTM or GRU, optionally bidirectional)
  train_rnn.py       RNN training and evaluation
  train_bert.py      transformer fine-tuning
  predict.py         single-review inference
  compare.py         results table
  analyze_errors.py  hard-set report per sentence and category
data/hard_set.csv    hand-written evaluation sentences
notebooks/           Kaggle training notebook
results/             metrics of the reported run
tests/               preprocessing and model tests
```

## Limitations

- English reviews and binary labels only.
- One run per model, no confidence intervals.
- The hard set has 50 hand-written sentences, and some labels (contrast sentences) are a judgement call.
- Reviews longer than the maximum length are truncated.
- Recurrent models use randomly initialised embeddings.

## License

MIT
