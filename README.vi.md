# Phân loại cảm xúc review phim IMDB

[![CI](https://github.com/LeNgocThienY/imdb-sentiment-analysis/actions/workflows/ci.yml/badge.svg)](https://github.com/LeNgocThienY/imdb-sentiment-analysis/actions/workflows/ci.yml)

Phân loại nhị phân cảm xúc review phim IMDB. So sánh baseline TF-IDF, mạng hồi quy (LSTM, GRU, BiLSTM) và các Transformer fine-tune (DistilBERT, RoBERTa) trên tập test 25.000 review và trên một bộ câu khó tự viết (phủ định, mỉa mai, đối lập).

**RoBERTa fine-tune đạt 95,4 % accuracy trên tập test và 88 % trên bộ câu khó, so với 90,3 % và 74 % của baseline TF-IDF.**

## Kết quả

| Mô hình | Acc test | F1 test | Acc câu khó | Thời gian train (s) |
|---|---|---|---|---|
| TF-IDF (1-2 gram) + Logistic Regression | 0,9033 | 0,9037 | 0,74 | 17 |
| LSTM | 0,8826 | 0,8850 | 0,58 | 124 |
| GRU | 0,8618 | 0,8661 | 0,60 | 79 |
| BiLSTM | 0,8594 | 0,8650 | 0,72 | 130 |
| DistilBERT | 0,9282 | 0,9286 | 0,76 | 1841 |
| RoBERTa | **0,9539** | **0,9541** | **0,88** | 3641 |

Mỗi mô hình chạy một lần, seed 42, một GPU T4. Số liệu gốc nằm trong `results/`.

### Bộ câu khó

`data/hard_set.csv` gồm 50 câu viết tay chia thành bốn nhóm. Độ chính xác theo nhóm (số câu trong ngoặc):

| Nhóm | TF-IDF | LSTM | GRU | BiLSTM | DistilBERT | RoBERTa |
|---|---|---|---|---|---|---|
| Phủ định (15) | 0,53 | 0,40 | 0,47 | 0,53 | 0,80 | 0,93 |
| Mỉa mai (10) | 0,60 | 0,40 | 0,50 | 0,70 | 0,30 | 0,60 |
| Đối lập (10) | 0,80 | 0,50 | 0,40 | 0,70 | 0,80 | 0,90 |
| Thường (15) | 1,00 | 0,93 | 0,93 | 0,93 | 1,00 | 1,00 |

- Các Transformer dẫn đầu trên tập test (RoBERTa hơn TF-IDF 5,1 điểm, DistilBERT hơn 2,5 điểm); các mô hình hồi quy thấp hơn baseline 2-5 điểm, và hai chiều không cải thiện kết quả.
- Phủ định là nhóm các Transformer tách biệt rõ (RoBERTa 0,93, TF-IDF 0,53). Mỉa mai khó với mọi mô hình.
- Mỗi nhóm chỉ có 10-15 câu, một câu làm lệch điểm 7-10 điểm, nên kết quả theo nhóm chỉ mang tính tham khảo.

## Phương pháp

- **Dữ liệu:** IMDB, 25.000 review train và 25.000 review test. Loại review trùng trong train và review train xuất hiện cả trong test, sau đó chia train thành train và validation 80/20 (phân tầng, seed 42).
- **Tiền xử lý:** chữ thường, bỏ HTML, tách từ bằng regex. Giữ stopword để không mất phủ định.
- **Baseline:** TF-IDF unigram và bigram, Logistic Regression.
- **Mô hình hồi quy:** embedding, LSTM hoặc GRU 2 lớp (có thể hai chiều) trên chuỗi đã đóng gói, pooling max và mean có mask, lớp tuyến tính. Adam (learning rate 1e-3), gradient clipping, early stopping theo validation loss, độ dài tối đa 400.
- **Transformer:** `distilbert-base-uncased` và `roberta-base` fine-tune bằng `Trainer` của Hugging Face (độ dài tối đa 512, 3 epoch, batch 16, learning rate 2e-5).

## Cách chạy

```bash
pip install -r requirements.txt
```

Đặt `train.csv` và `test.csv` (cột `text,label`) vào `data/`, nếu không có thì IMDB được tải từ Hugging Face.

```bash
python src/baseline.py
python src/train_rnn.py --cell lstm [--bidirectional]
python src/train_rnn.py --cell gru
python src/train_bert.py --model distilbert
python src/train_bert.py --model roberta
python src/compare.py            # bảng kết quả
python src/analyze_errors.py     # báo cáo bộ câu khó
python src/predict.py --model roberta "I can't say that I didn't like it"
```

`notebooks/kaggle_train.ipynb` chạy toàn bộ quy trình trên GPU của Kaggle. Test và lint: `pip install -r requirements-dev.txt`, sau đó `pytest` và `ruff check src tests`.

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
data/hard_set.csv    các câu đánh giá tự viết
notebooks/           notebook huấn luyện trên Kaggle
results/             số liệu của lần chạy đã báo cáo
tests/
```

## Hạn chế

- Chỉ review tiếng Anh và nhãn nhị phân.
- Mỗi mô hình chạy một lần, không có khoảng tin cậy.
- Bộ câu khó gồm 50 câu viết tay, một số nhãn (nhóm đối lập) mang tính đánh giá chủ quan.
- Review dài hơn độ dài tối đa bị cắt.
- Embedding của mô hình hồi quy khởi tạo ngẫu nhiên.

## Giấy phép

MIT
