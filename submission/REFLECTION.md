# Phản tư Day 22

| Câu hỏi | Trả lời |
|---|---|
| 1 | Với p=0.95, G=8, zero-std = p^G + (1-p)^G = 0.6634204313. Nhóm này có advantage bằng 0, nên gradient policy từ nhóm bằng 0 khi beta=0. Không có log GPU để đối chiếu `frac_reward_zero_std`. |
| 2 | C1 là điều kiện định dạng; chỉ sau khi đạt C1 mới đo được P(đúng\|C1). Chưa có run GPU nên chưa kết luận mức tăng do format hay correctness. |
| 3 | pass@1 đo mẫu đơn, còn pass@4 hưởng lợi từ nhiều mẫu đúng; entropy cao có thể làm pass@4 tăng dù pass@1 thấp hơn. |
| 4 | Chưa có CI DAPO-GRPO vì không có run. Với 200 bài độc lập, sai số chuẩn của chênh lệch trung bình xấp xỉ sqrt(var_delta/200); cần giả định hoặc đo var_delta để kết luận mốc 0.03. |
| 5 | Vì dữ liệu, loss, clip, mask và reward cùng đổi nên chỉ kết luận được hiệu ứng tổng hợp. Đối chứng tiếp theo là giữ seed/prompt/decode cố định và bật từng thành phần DAPO trên dev. |
| 6 | FPR và score inflation của verifier yếu là tín hiệu cảnh báo. Reward train tăng chưa đủ vì model có thể học exploit thay vì đáp án đúng; cần verifier chặt và eval held-out. |
| 7 | RLVR phù hợp khi có verifier tự động đáng tin; SFT khi có dữ liệu đáp án chất lượng; DPO khi có preference tương đối. Tín hiệu cần thu là correctness, format, calibration, pass@k và chi phí sinh. |
| Khai báo AI | Dùng Codex để đọc hướng dẫn, triển khai các hàm theo docstring/test và kiểm tra bằng lệnh CPU. Đã tự đối chiếu hash split, công thức và schema; chưa dùng hay tạo dữ liệu GPU. |
