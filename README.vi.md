# Phân loại cảm xúc review phim IMDB

[![CI](https://github.com/LeNgocThienY/imdb-sentiment-analysis/actions/workflows/ci.yml/badge.svg)](https://github.com/LeNgocThienY/imdb-sentiment-analysis/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

[English](README.md) | Tiếng Việt

Phân loại nhị phân cảm xúc review phim IMDB. Dự án là một bài đánh giá: baseline TF-IDF, ba mạng hồi quy (LSTM, GRU, BiLSTM) và hai Transformer fine-tune (DistilBERT, RoBERTa) được so sánh theo cùng một quy trình, trên tập test 25.000 review và trên một bộ câu khó tự viết (phủ định, mỉa mai, đối lập), kèm theo đánh giá mỗi mức tăng độ chính xác tốn bao nhiêu thời gian huấn luyện.

## Phát hiện chính

- **RoBERTa là mô hình tốt nhất: 95,4 % accuracy trên tập test và 88 % trên bộ câu khó**, so với 90,3 % và 74 % của TF-IDF.
- **Baseline TF-IDF rất khó vượt bằng cách rẻ.** Nó tốt hơn cả ba mạng hồi quy (85,9-88,3 %) và chỉ train 17 giây. DistilBERT hơn 2,5 điểm với thời gian train gấp khoảng 108 lần, RoBERTa hơn 5,1 điểm với gấp khoảng 214 lần.
- **Phủ định là nơi Transformer tách biệt hẳn**: RoBERTa 0,93 so với 0,53 của TF-IDF trên nhóm câu phủ định. Chưa mô hình nào giải được câu mỉa mai.

![Độ chính xác trên tập test và bộ câu khó của từng mô hình](.github/assets/results_vi.png)

## Mục lục

- [Thiết lập](#thiết-lập)
- [Kết quả](#kết-quả)
- [Bộ câu khó](#bộ-câu-khó)
- [Cái giá của độ chính xác](#cái-giá-của-độ-chính-xác)
- [Cấu trúc repo](#cấu-trúc-repo)
- [Cách chạy](#cách-chạy)
- [Hạn chế](#hạn-chế)
- [Tài liệu tham khảo](#tài-liệu-tham-khảo)

## Thiết lập

| Mục | Chi tiết |
|---|---|
| Bài toán | Phân loại một review phim là tiêu cực hoặc tích cực |
| Dữ liệu | IMDB: 25.000 review train và 25.000 review test, cân bằng |
| Làm sạch | Loại review trùng trong train và review train xuất hiện cả trong test, sau đó chia train thành train và validation 80/20 (phân tầng, seed 42) |
| Chỉ số | Accuracy (các lớp cân bằng); báo cáo kèm F1 |
| Mô hình | TF-IDF (1-2 gram) + Logistic Regression; LSTM, GRU, BiLSTM (2 lớp, độ dài tối đa 400); `distilbert-base-uncased` và `roberta-base` (độ dài tối đa 512, 3 epoch, batch 16, learning rate 2e-5) |
| Lần chạy | Mỗi mô hình một lần, seed 42, một GPU T4 |
| Bộ câu khó | `data/hard_set.csv`: 50 câu viết tay: phủ định (15), mỉa mai (10), đối lập (10), câu thường (15) |
| Xử lý văn bản | Chữ thường, bỏ HTML, tách từ bằng regex; giữ stopword để không mất phủ định |

## Kết quả

| Mô hình | Acc test | F1 test | Acc câu khó | Thời gian train (s) |
|---|---|---|---|---|
| TF-IDF (1-2 gram) + Logistic Regression | 0,9033 | 0,9037 | 0,74 | 17 |
| LSTM | 0,8826 | 0,8850 | 0,58 | 124 |
| GRU | 0,8618 | 0,8661 | 0,60 | 79 |
| BiLSTM | 0,8594 | 0,8650 | 0,72 | 130 |
| DistilBERT | 0,9282 | 0,9286 | 0,76 | 1841 |
| **RoBERTa** | **0,9539** | **0,9541** | **0,88** | 3641 |

- Các Transformer dẫn đầu trên tập test: RoBERTa hơn TF-IDF 5,1 điểm, DistilBERT hơn 2,5 điểm.
- Các mô hình hồi quy thấp hơn baseline 2-5 điểm. Hai chiều không cải thiện kết quả trên tập test (BiLSTM 0,859, LSTM 0,883), dù BiLSTM cao hơn trên bộ câu khó (0,72 so với 0,58).
- Mỗi mô hình chỉ chạy một lần, nên chênh lệch một hai điểm không nên đọc quá sâu.

Số liệu gốc nằm trong `results/`.

## Bộ câu khó

![Độ chính xác của từng mô hình trên bộ câu khó, theo nhóm](.github/assets/hard_set_vi.png)

- Phủ định là nhóm các Transformer tách biệt rõ: RoBERTa 0,93 và DistilBERT 0,80 so với 0,53 của TF-IDF.
- Mỉa mai khó với mọi mô hình (cao nhất 0,70, BiLSTM). DistilBERT thấp nhất với 0,30, thấp hơn cả baseline.
- Câu thường gần như mô hình nào cũng làm đúng, nên khác biệt đến từ các nhóm khó.
- Mỗi nhóm chỉ có 10-15 câu, một câu làm lệch điểm 7-10 điểm, nên kết quả theo nhóm chỉ mang tính tham khảo.

Ví dụ từ `results/hard_set_predictions.csv`:

| Câu | Nhãn | TF-IDF | BiLSTM | DistilBERT | RoBERTa |
|---|---|---|---|---|---|
| This movie is not bad at all, I really enjoyed it. | tích cực | sai | sai | đúng | đúng |
| I can't say that I didn't like it. | tích cực | sai | sai | sai | đúng |
| The first half is slow and clumsy, but the ending is so powerful that it made the whole film worth it. | tích cực | sai | đúng | đúng | đúng |
| It is hardly the masterpiece critics claim it to be. | tiêu cực | sai | sai | sai | sai |
| Wow, what a thrilling plot. I only checked my watch forty times. | tiêu cực | sai | sai | sai | sai |

## Cái giá của độ chính xác

![Độ chính xác trên tập test so với thời gian huấn luyện](.github/assets/cost_vi.png)

TF-IDF nằm xa về bên trái: train trong vài giây trên CPU mà vẫn chính xác hơn mọi mô hình hồi quy. Chỉ các Transformer là tốt hơn rõ rệt, nhưng cần 30 đến 60 phút trên GPU T4. Chọn mô hình nào phụ thuộc vào việc 2,5 đến 5 điểm cuối cùng đáng giá bao nhiêu.

## Cấu trúc repo

```
src/
  config.py          đường dẫn và hằng số
  preprocess.py      tách từ, dùng chung cho train và dự đoán
  data.py            đọc, làm sạch và chia dữ liệu
  baseline.py        TF-IDF + Logistic Regression
  models.py          SentimentRNN
  rnn_data.py        từ điển, mã hóa và tạo batch cho RNN
  train_rnn.py       huấn luyện và đánh giá RNN
  train_bert.py      fine-tune Transformer
  predict.py         dự đoán với mọi mô hình đã train
  compare.py         bảng kết quả
  analyze_errors.py  báo cáo bộ câu khó
scripts/             tạo biểu đồ cho README
data/hard_set.csv    các câu đánh giá tự viết
notebooks/           notebook huấn luyện trên Kaggle
results/             số liệu của lần chạy đã báo cáo
tests/               unit test
.github/             CI và biểu đồ cho README
pyproject.toml       cấu hình pytest và ruff
requirements.txt     thư viện (requirements-dev.txt: test và lint)
```

## Cách chạy

Cài thư viện trước:

```bash
pip install -r requirements.txt
```

Đặt `train.csv` và `test.csv` (cột `text,label`) vào `data/`, nếu không có thì IMDB được tải từ Hugging Face.

| Phần | Lệnh |
|---|---|
| Baseline TF-IDF | `python src/baseline.py` |
| LSTM, GRU, BiLSTM | `python src/train_rnn.py --cell lstm [--bidirectional]` (hoặc `--cell gru`) |
| DistilBERT | `python src/train_bert.py --model distilbert` |
| RoBERTa | `python src/train_bert.py --model roberta` |
| Bảng kết quả | `python src/compare.py` |
| Báo cáo bộ câu khó | `python src/analyze_errors.py` |
| Dự đoán một review | `python src/predict.py --model roberta "I can't say that I didn't like it"` |
| Toàn bộ quy trình trên GPU Kaggle | `notebooks/kaggle_train.ipynb` |
| Vẽ lại biểu đồ | `pip install matplotlib`, sau đó `python scripts/make_figures.py` |
| Test và lint | `pip install -r requirements-dev.txt`, sau đó `pytest` và `ruff check src tests scripts` |

## Hạn chế

- Chỉ review tiếng Anh và nhãn nhị phân.
- Mỗi mô hình chạy một lần, không có khoảng tin cậy.
- Bộ câu khó gồm 50 câu viết tay, một số nhãn (nhóm đối lập) mang tính đánh giá chủ quan.
- Review dài hơn độ dài tối đa bị cắt.
- Embedding của mô hình hồi quy khởi tạo ngẫu nhiên.

## Tài liệu tham khảo

- Maas et al., *Learning Word Vectors for Sentiment Analysis*, ACL 2011 (bộ dữ liệu IMDB).
- Sanh et al., *DistilBERT, a distilled version of BERT*, 2019.
- Liu et al., *RoBERTa: A Robustly Optimized BERT Pretraining Approach*, 2019.

## Giấy phép

MIT
