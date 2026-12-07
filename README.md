# IMDB Sentiment Analysis

Binary sentiment classification of IMDB movie reviews, comparing a TF-IDF baseline, recurrent networks (LSTM / GRU / bidirectional) and a fine-tuned DistilBERT, with an error analysis on a hand-written set of hard sentences (negation, sarcasm, contrast).

## Results

Test set: 25,000 reviews. Hard set: 50 hand-written sentences in `data/hard_set.csv`.

| Model | Test acc | Test F1 | Hard-set acc |
|---|---|---|---|
| TF-IDF (1-2 gram) + Logistic Regression | 0.9028 | 0.9032 | 0.72 |
| LSTM | TBD | TBD | TBD |
| GRU | TBD | TBD | TBD |
| BiLSTM | TBD | TBD | TBD |
| DistilBERT (fine-tuned) | TBD | TBD | TBD |

`python src/compare.py` regenerates the table from `outputs/metrics_*.json`. `notebooks/kaggle_train.ipynb` trains every model on a Kaggle GPU and packages the metrics.

### Hard-set accuracy by category

| Category | TF-IDF | LSTM | GRU | BiLSTM | DistilBERT |
|---|---|---|---|---|---|
| negation (15) | 0.53 | TBD | TBD | TBD | TBD |
| sarcasm (10) | 0.60 | TBD | TBD | TBD | TBD |
| contrast (10) | 0.70 | TBD | TBD | TBD | TBD |
| plain (15) | 1.00 | TBD | TBD | TBD | TBD |

`python src/analyze_errors.py` writes the per-sentence predictions and this table (`outputs/hard_set_by_category.md`).

### First version vs. this version

The first version (three Colab notebooks) reached 79.2 % (LSTM), 77.9 % (BiGRU) and 76.8 % (BiLSTM), below the linear baseline. Causes found and fixed:

| Problem | Fix |
|---|---|
| NLTK stopword list removed "not", "no", so negation was lost | Stopwords are kept (`src/preprocess.py`) |
| Padding at the end, last hidden state used, so the RNN read mostly padding | Packed sequences and masked max/mean pooling (`src/models.py`) |
| Learning rate 5e-5 barely trained in the first epochs | 1e-3 with gradient clipping, early stopping on validation loss, best checkpoint kept |
| 123 reviews appeared in both train and test, test loss was never accumulated | Train is de-duplicated and cleaned against test, test loss is computed |
| Models were not comparable (different pooling, "GRU" was bidirectional) | One `SentimentRNN` class, cell and direction chosen by flags |

## Usage

```bash
pip install -r requirements.txt

# Data: place train.csv and test.csv (columns: text,label) in data/,
# otherwise the dataset is downloaded from Hugging Face.

python src/baseline.py                          # TF-IDF + LogReg
python src/train_rnn.py --cell lstm             # LSTM
python src/train_rnn.py --cell gru              # GRU
python src/train_rnn.py --cell lstm --bidirectional
python src/train_bert.py --epochs 2             # DistilBERT, GPU recommended
python src/compare.py
python src/analyze_errors.py

python src/predict.py --model tfidf "I can't say that I didn't like it"
pytest
```

## Structure

```
src/
  preprocess.py   tokenizer shared by training and inference
  data.py         loading, de-duplication, train/val split (seed 42)
  baseline.py     TF-IDF + Logistic Regression
  models.py       SentimentRNN (LSTM/GRU, uni/bidirectional)
  train_rnn.py    RNN training and evaluation
  train_bert.py   DistilBERT fine-tuning
  predict.py      single-review inference
  compare.py      results table
  analyze_errors.py  per-sentence / per-category hard-set report
data/hard_set.csv hand-written evaluation sentences (with category)
notebooks/kaggle_train.ipynb  one-click training on Kaggle
tests/            preprocessing and model tests
```

## License

MIT
