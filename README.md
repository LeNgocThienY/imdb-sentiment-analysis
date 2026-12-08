# IMDB Sentiment Analysis

Binary sentiment classification of IMDB movie reviews, comparing a TF-IDF baseline, recurrent networks (LSTM / GRU / bidirectional LSTM) and a fine-tuned DistilBERT, with an error analysis on a hand-written set of hard sentences (negation, sarcasm, contrast).

## Results

Test set: 25,000 reviews. Hard set: 50 hand-written sentences in `data/hard_set.csv`. Single run per model, seed 42, Kaggle T4 GPU. DistilBERT was trained with `--max-len 256 --epochs 2 --batch-size 32`; the current defaults of `train_bert.py` are `--max-len 512 --epochs 3 --batch-size 16`, so use the earlier flags to reproduce this table.

| Model | Test acc | Test F1 | Hard-set acc | Train time (s) |
|---|---|---|---|---|
| TF-IDF (1-2 gram) + Logistic Regression | 0.9033 | 0.9037 | 0.74 | 17 |
| LSTM | 0.8826 | 0.8850 | 0.58 | 128 |
| GRU | 0.8618 | 0.8661 | 0.60 | 79 |
| BiLSTM | 0.8594 | 0.8650 | 0.72 | 128 |
| DistilBERT (fine-tuned, 2 epochs) | 0.9057 | 0.9064 | 0.74 | 538 |

### Hard-set accuracy by category

| Category (n) | TF-IDF | LSTM | GRU | BiLSTM | DistilBERT |
|---|---|---|---|---|---|
| negation (15) | 0.53 | 0.40 | 0.47 | 0.53 | 0.73 |
| sarcasm (10) | 0.60 | 0.40 | 0.50 | 0.70 | 0.40 |
| contrast (10) | 0.80 | 0.50 | 0.40 | 0.70 | 0.70 |
| plain (15) | 1.00 | 0.93 | 0.93 | 0.93 | 1.00 |

Raw tables: `results/`. `python src/compare.py` and `python src/analyze_errors.py` regenerate them from a training run.

### Findings

- DistilBERT and the TF-IDF baseline are almost tied on the test set (0.9057 vs 0.9033). The difference is within what a single run can resolve.
- The RNNs are 2-5 points below the baseline. Bidirectional did not help over the unidirectional LSTM.
- Negation is where DistilBERT separates from the rest (0.73 vs 0.53 for TF-IDF). All models fail on most sarcastic sentences.
- Plain, unambiguous reviews are almost solved by every model, so the differences come from the hard cases.
- The hard set is small (10-15 sentences per category), so category numbers move by 7-10 points per sentence and should be read as indicative only.

### First version vs. this version

The first version (three Colab notebooks, kept in `legacy/`) reached 79.2 % (LSTM), 77.9 % (BiGRU) and 76.8 % (BiLSTM) on the same 25,000-review test set. The rewrite reaches 88.3 % (LSTM), 86.2 % (GRU) and 85.9 % (BiLSTM). Changes made together (no per-change ablation was run, so the gain cannot be attributed to one of them):

| Problem in the first version | Change |
|---|---|
| NLTK stopword list removed "not", "no", so negation was lost | Stopwords are kept (`src/preprocess.py`) |
| Padding at the end and last hidden state used | Packed sequences and masked max/mean pooling (`src/models.py`) |
| Learning rate 5e-5 barely trained in the first epochs | 1e-3 with gradient clipping, early stopping on validation loss, best checkpoint kept |
| 123 reviews appeared in both train and test; test loss was never accumulated | Train is de-duplicated and cleaned against test; test loss is computed |
| Models were not comparable (different pooling; the "GRU" was bidirectional) | One `SentimentRNN` class, cell and direction chosen by flags |

## Limitations

- English reviews only; sentiment is binary.
- One run per model; no confidence intervals.
- Hard set of 50 sentences, written by hand; some labels (contrast sentences) are a judgement call.
- DistilBERT trained for 2 epochs with max length 256; longer reviews are truncated.
- RNNs use randomly initialised embeddings (no pre-trained vectors).

## Usage

```bash
pip install -r requirements.txt

# Data: place train.csv and test.csv (columns: text,label) in data/,
# otherwise the dataset is downloaded from Hugging Face.

python src/baseline.py                          # TF-IDF + LogReg
python src/train_rnn.py --cell lstm             # LSTM
python src/train_rnn.py --cell gru              # GRU
python src/train_rnn.py --cell lstm --bidirectional
python src/train_bert.py --model distilbert     # DistilBERT, GPU recommended
python src/train_bert.py --model roberta        # RoBERTa-base
python src/compare.py
python src/analyze_errors.py

python src/predict.py --model tfidf "I can't say that I didn't like it"
pytest
```

`notebooks/kaggle_train.ipynb` runs all of the above on a Kaggle GPU.

## Structure

```
src/
  preprocess.py      tokenizer shared by training and inference
  data.py            loading, de-duplication, train/val split (seed 42)
  baseline.py        TF-IDF + Logistic Regression
  models.py          SentimentRNN (LSTM/GRU, uni/bidirectional)
  train_rnn.py       RNN training and evaluation
  train_bert.py      DistilBERT fine-tuning
  predict.py         single-review inference
  compare.py         results table
  analyze_errors.py  per-sentence / per-category hard-set report
legacy/               original Colab notebooks
data/hard_set.csv    hand-written evaluation sentences (with category)
notebooks/kaggle_train.ipynb  training on Kaggle
results/             metrics from the reported run
tests/               preprocessing and model tests
```

## License

MIT
