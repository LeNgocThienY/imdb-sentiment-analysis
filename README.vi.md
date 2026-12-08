# Phân loại cảm xúc review phim IMDB

Phân loại nhị phân cảm xúc (tích cực / tiêu cực) của review phim IMDB. So sánh baseline TF-IDF, mạng hồi quy (LSTM / GRU / BiLSTM) và DistilBERT fine-tune, kèm phân tích lỗi trên bộ câu khó tự viết (phủ định, mỉa mai, đối lập).

## Kết quả

Tập test: 25.000 review. Bộ câu khó: 50 câu viết tay trong `data/hard_set.csv`. Mỗi mô hình chạy một lần, seed 42, GPU T4 trên Kaggle. DistilBERT được train với `--max-len 256 --epochs 2 --batch-size 32`; mặc định hiện tại của `train_bert.py` là `--max-len 512 --epochs 3 --batch-size 16`, nên dùng cấu hình cũ để tái tạo bảng này.

| Mô hình | Acc test | F1 test | Acc bộ câu khó | Thời gian train (s) |
|---|---|---|---|---|
| TF-IDF (1-2 gram) + Logistic Regression | 0,9033 | 0,9037 | 0,74 | 17 |
| LSTM | 0,8826 | 0,8850 | 0,58 | 128 |
| GRU | 0,8618 | 0,8661 | 0,60 | 79 |
| BiLSTM | 0,8594 | 0,8650 | 0,72 | 128 |
| DistilBERT (fine-tune, 2 epoch) | 0,9057 | 0,9064 | 0,74 | 538 |

### Độ chính xác trên bộ câu khó theo nhóm

| Nhóm (n) | TF-IDF | LSTM | GRU | BiLSTM | DistilBERT |
|---|---|---|---|---|---|
| phủ định (15) | 0,53 | 0,40 | 0,47 | 0,53 | 0,73 |
| mỉa mai (10) | 0,60 | 0,40 | 0,50 | 0,70 | 0,40 |
| đối lập (10) | 0,80 | 0,50 | 0,40 | 0,70 | 0,70 |
| thường (15) | 1,00 | 0,93 | 0,93 | 0,93 | 1,00 |

### Nhận xét

- DistilBERT và baseline TF-IDF gần như ngang nhau trên tập test (0,9057 so với 0,9033), chênh lệch nằm trong sai số của một lần chạy.
- Các mô hình RNN thấp hơn baseline 2-5 điểm. Hai chiều không tốt hơn LSTM một chiều.
- Phủ định là nhóm DistilBERT tách biệt rõ (0,73 so với 0,53 của TF-IDF). Mọi mô hình đều sai phần lớn câu mỉa mai.
- Bộ câu khó nhỏ (10-15 câu mỗi nhóm), mỗi câu lệch 7-10 điểm, nên số theo nhóm chỉ mang tính tham khảo.

### Bản đầu tiên và bản hiện tại

Bản đầu (3 notebook Colab, lưu trong `legacy/`) đạt 79,2 % (LSTM), 77,9 % (BiGRU), 76,8 % (BiLSTM) trên cùng tập test 25.000 review. Bản viết lại đạt 88,3 % (LSTM), 86,2 % (GRU), 85,9 % (BiLSTM). Các thay đổi được làm đồng thời nên không tách được đóng góp của từng thay đổi:

- Giữ lại từ phủ định thay vì lọc stopword của NLTK.
- Dùng packed sequence và pooling có mask thay vì lấy hidden state cuối sau padding.
- Learning rate 1e-3 với gradient clipping, early stopping, lưu checkpoint tốt nhất (bản đầu dùng 5e-5).
- Loại review trùng trong train và trùng với test (123 review), tính test loss đúng.
- Một lớp `SentimentRNN` dùng chung cho mọi biến thể để so sánh công bằng.

## Hạn chế

- Chỉ review tiếng Anh, phân loại nhị phân.
- Mỗi mô hình chạy một lần, không có khoảng tin cậy.
- Bộ câu khó 50 câu viết tay, một số nhãn (nhóm đối lập) mang tính đánh giá chủ quan.
- DistilBERT train 2 epoch, độ dài tối đa 256 nên review dài bị cắt.
- Embedding của RNN khởi tạo ngẫu nhiên.

## Cách chạy

```bash
pip install -r requirements.txt
python src/baseline.py
python src/train_rnn.py --cell lstm
python src/train_rnn.py --cell gru
python src/train_rnn.py --cell lstm --bidirectional
python src/train_bert.py --model distilbert   # nên dùng GPU
python src/train_bert.py --model roberta
python src/compare.py
python src/analyze_errors.py
pytest
```

Dữ liệu: đặt `train.csv` và `test.csv` (cột `text,label`) vào `data/`, nếu không có thì tự tải từ Hugging Face. `notebooks/kaggle_train.ipynb` chạy toàn bộ trên Kaggle.

## Giấy phép

MIT
