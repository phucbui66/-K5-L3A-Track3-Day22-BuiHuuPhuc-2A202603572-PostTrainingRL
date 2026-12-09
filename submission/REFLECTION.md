# Phản tư Day 22

| Câu hỏi | Trả lời |
|---|---|
| 1 | Với p=0.95, G=8, zero-std = p^G + (1-p)^G = 0.6634204313. Log GPU cho thấy `frac_reward_zero_std` tăng mạnh khi model hội tụ, nên Dynamic Sampling của DAPO cần bù nhóm có tín hiệu. |
| 2 | C1 là điều kiện định dạng; held-out format rate của GRPO và DAPO đều là 1.0, sau đó pass@1 lần lượt là 0.9800 và 0.97875. Vì vậy kết quả correctness không bị giải thích bởi lỗi format. |
| 3 | pass@1 đo mẫu đơn, còn pass@4 hưởng lợi từ nhiều mẫu đúng; entropy cao có thể làm pass@4 tăng dù pass@1 thấp hơn. |
| 4 | Held-out paired bootstrap cho DAPO so với base có delta pass@1 `0.46125`, CI `[0.42375, 0.50000]`; delta pass@4 là `0.11500`, CI `[0.07000, 0.16000]`. DAPO không vượt GRPO ở pass@1, với delta `-0.00125`. |
| 5 | Vì dữ liệu, loss, clip, mask và reward cùng đổi nên chỉ kết luận được hiệu ứng tổng hợp. Đối chứng tiếp theo là giữ seed/prompt/decode cố định và bật từng thành phần DAPO trên dev. |
| 6 | FPR và score inflation của verifier yếu là tín hiệu cảnh báo. Reward train tăng chưa đủ vì model có thể học exploit thay vì đáp án đúng; cần verifier chặt và eval held-out. |
| 7 | RLVR phù hợp khi có verifier tự động đáng tin; SFT khi có dữ liệu đáp án chất lượng; DPO khi có preference tương đối. Tín hiệu cần thu là correctness, format, calibration, pass@k và chi phí sinh. |
| Khai báo AI | Dùng Codex để đọc hướng dẫn, triển khai các hàm theo docstring/test, chạy train/eval GPU và kiểm tra schema. Đã tự đối chiếu hash split, protocol, completion coverage và các số liệu held-out. |
