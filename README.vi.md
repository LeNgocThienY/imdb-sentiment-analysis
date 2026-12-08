# Phân loại cảm xúc review phim IMDB

Phân loại nhị phân cảm xúc review phim IMDB. So sánh baseline TF-IDF, mạng hồi quy (LSTM, GRU, BiLSTM) và các Transformer fine-tune (DistilBERT, RoBERTa) trên tập test 25.000 review và trên một bộ câu khó tự viết (phủ định, mỉa mai, đối lập).

## Kết quả

| Mô hình | Acc test | F1 test | Acc câu khó | Thời gian train (s) |
|---|---|---|---|---|
| TF-IDF (1-2 gram) + Logistic Regression | 0,9033 | 0,9037 | 0,74 | 17 |
| LSTM | 0,8826 | 0,8850 | 0,58 | 128 |
| GRU | 0,8618 | 0,8661 | 0,60 | 79 |
| BiLSTM | 0,8594 | 0,8650 | 0,72 | 128 |
| DistilBERT | 0,9282 | 0,9286 | 0,76 | 1841 |
| RoBERTa | **0,9539** | **0,9541** | **0,88** | 3641 |

Độ chính xác trên bộ câu khó theo nhóm (số câu trong ngoặc):

| Nhóm | TF-IDF | LSTM | GRU | BiLSTM | DistilBERT | RoBERTa |
|---|---|---|---|---|---|---|
| Phủ định (15) | 0,53 | 0,40 | 0,47 | 0,53 | 0,80 | 0,93 |
| Mỉa mai (10) | 0,60 | 0,40 | 0,50 | 0,70 | 0,30 | 0,60 |
| Đối lập (10) | 0,80 | 0,50 | 0,40 | 0,70 | 0,80 | 0,90 |
| Thường (15) | 1,00 | 0,93 | 0,93 | 0,93 | 1,00 | 1,00 |

Mỗi mô hình chạy một lần, seed 42, một GPU T4. Số liệu gốc nằm trong `results/`.

### Phân tích

- Các Transformer fine-tune dẫn đầu rõ rệt trên tập test: RoBERTa đạt 0,9539 và DistilBERT 0,9282, so với 0,9033 của baseline TF-IDF. RoBERTa train lâu gấp khoảng hai lần DistilBERT.
- Các mô hình hồi quy thấp hơn baseline 2-5 điểm, và hai chiều không cải thiện kết quả.
- Phủ định là nhóm các Transformer tách biệt rõ (RoBERTa 0,93, DistilBERT 0,80, so với 0,53 của TF-IDF). Mỉa mai khó với mọi mô hình; RoBERTa và TF-IDF đều đạt 0,60.
- Bộ câu khó nhỏ nên một câu làm lệch điểm nhóm 7-10 điểm. Kết quả theo nhóm chỉ mang tính tham khảo.

## Phương pháp

- **Dữ liệu:** IMDB, 25.000 review train và 25.000 review test. Loại review trùng trong train và review xuất hiện cả trong test, sau đó chia train thành train và validation theo tỉ lệ 80/20 (phân tầng, seed 42).
- **Tiền xử lý:** chữ thường, bỏ HTML, tách từ bằng regex. Giữ stopword để không mất phủ định.
- **Baseline:** TF-IDF unigram và bigram với Logistic Regression.
- **Mô hình hồi quy:** embedding, LSTM hoặc GRU 2 lớp (có thể hai chiều) trên chuỗi đã đóng gói, pooling max và mean có mask, lớp tuyến tính. Adam, learning rate 1e-3, gradient clipping, early stopping theo validation loss.
- **Transformer:** `distilbert-base-uncased` và `roberta-base`, fine-tune bằng `Trainer` của Hugging Face.
- **Bộ câu khó:** `data/hard_set.csv`, 50 câu có cột nhóm, đánh giá cho mọi mô hình.

Cấu hình của lần chạy đã báo cáo: RNN độ dài tối đa 400 với các giá trị mặc định của `train_rnn.py`; Transformer độ dài tối đa 512, 3 epoch, batch 16, learning rate 2e-5 (mặc định của `train_bert.py`).

## Cách chạy

```bash
pip install -r requirements.txt
```

Đặt `train.csv` và `test.csv` (cột `text,label`) vào `data/`, nếu không có thì dữ liệu được tải từ Hugging Face.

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

Dự đoán một review bằng mô hình đã train:

```bash
python src/predict.py --model tfidf "I can't say that I didn't like it"
```

Test và lint:

```bash
pytest
ruff check src tests
```

`notebooks/kaggle_train.ipynb` chạy toàn bộ quy trình trên GPU của Kaggle.

## Cấu trúc dự án

```
src/
  preprocess.py      tách từ, dùng chung cho train và dự đoán
  data.py            đọc dữ liệu, loại trùng, chia train/validation
  baseline.py        TF-IDF + Logistic Regression
  models.py          SentimentRNN (LSTM hoặc GRU, có thể hai chiều)
  train_rnn.py       huấn luyện và đánh giá RNN
  train_bert.py      fine-tune Transformer
  predict.py         dự đoán một review
  compare.py         bảng kết quả
  analyze_errors.py  báo cáo bộ câu khó theo câu và theo nhóm
data/hard_set.csv    các câu đánh giá tự viết
notebooks/           notebook huấn luyện trên Kaggle
results/             số liệu của lần chạy đã báo cáo
tests/               test tiền xử lý và mô hình
```

## Hạn chế

- Chỉ review tiếng Anh và nhãn nhị phân.
- Mỗi mô hình chạy một lần, không có khoảng tin cậy.
- Bộ câu khó gồm 50 câu viết tay, một số nhãn (nhóm đối lập) mang tính đánh giá chủ quan.
- Review dài hơn độ dài tối đa bị cắt.
- Embedding của mô hình hồi quy khởi tạo ngẫu nhiên.

## Giấy phép

MIT
