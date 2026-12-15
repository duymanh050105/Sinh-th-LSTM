# Kết quả huấn luyện: LSTM, GRU, RNN thuần (sinh thơ lục bát mức ký tự)

Mỗi mô hình được huấn luyện từ đầu (khởi tạo ngẫu nhiên) trên cùng bộ dữ liệu, tối đa 100 epoch.

## Cấu hình (config.yaml)

| Mô hình | embed | hidden | lớp | dropout | lr | grad_clip |
|---|---|---|---|---|---|---|
| LSTM | 256 | 512 | 3 | 0,3 | 0,002 | 1,0 |
| GRU | 256 | 600 | 3 | 0,3 | 0,0003 | 1,0 |
| RNN thuần | 256 | 1056 | 3 | 0,3 | 0,0003 | 1,0 |

Chung: seq_len 128, stride 64, batch 128, AdamW (weight_decay 0,01), warmup + cosine về 5% lr, seed 42,
early stopping 15 epoch (không kích hoạt ở cả ba mô hình).

## Kết quả trên tập test (scripts/evaluate.py, 200 bài mỗi cấu hình, ép 6/8 tiếng)

| Mô hình | Tham số | Epoch tốt nhất | Test loss | Test ppl | Test acc | Đúng luật 2 cặp | Đúng luật 4 cặp |
|---|---|---|---|---|---|---|---|
| LSTM | 5.851.742 | 98 | 1,0710 | 2,918 | 68,11% | 92,0% | 78,5% |
| GRU | 5.952.158 | 99 | 1,1109 | 3,037 | 67,11% | 66,5% | 46,5% |
| RNN thuần | 5.975.774 | 99 | 1,2087 | 3,349 | 64,25% | 0,0% | 0,0% |

"Đúng luật" = bài sinh ra đúng số tiếng, vần lục–bát, vần bát–lục và thanh bằng/trắc.

## Hạn chế

- `lr` khác nhau giữa các mô hình: LSTM giữ 0,002 (chưa tinh chỉnh); GRU và RNN dùng 0,0003 vì 0,002 làm hai mô hình này mất ổn định, `lr` chỉ được chọn qua vài lần chạy thử ngắn.
- Chỉ một lần chạy (một seed), không có khoảng tin cậy. Tỉ lệ đúng luật đo trên 200 bài (sai số lấy mẫu khoảng ±3 điểm %).
- GRU bị lỗi cuDNN ở epoch 59 và bị gián đoạn ở epoch 95; hai lần đều được chạy tiếp từ `last.pt` bằng `--resume`
  (xem train_gru.log), nên kết quả không khớp từng bit so với một lần chạy liền mạch.
- "Đúng luật" chỉ kiểm tra hình thức, không kiểm tra nghĩa của câu thơ.

## Tệp

- `log_<mô hình>.csv`: train/val loss, ppl, acc và lr theo từng epoch.
- `train_<mô hình>.log`: log huấn luyện đầy đủ.
- Checkpoint (`*.pt`) không được đưa lên git (nằm trong .gitignore).
