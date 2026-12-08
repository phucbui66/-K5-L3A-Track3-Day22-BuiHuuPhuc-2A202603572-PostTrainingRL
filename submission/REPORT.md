# Báo cáo Day 22

| Mục | Nội dung |
|---|---|
| 1 | Đã hoàn thành phần code CPU cho CP1–CP5. Lệnh `pytest -q --basetemp .pytest-tmp-final` đạt `81 passed, 1 skipped`. |
| 2 | `python run.py make-data --seed 22` tạo split theo family và calibration 240 ID trong `results/data/` và `results/calibration.json`; manifest có seed 22 và hash các file dữ liệu. |
| 3 | Các profile GRPO/DAPO, reward, clip, objective và dynamic sampling đã được triển khai. GPU preflight và DAPO smoke test đã chạy thành công trên RTX 3060, nhưng chưa hoàn tất run train GPU 60 bước hợp lệ cho cả GRPO và DAPO. |
| 4 | Điểm tự chấm public hiện tại là `62/81` trong `results/score_public.json`. `python run.py submit-check --cpu-only` báo `SẴN SÀNG NỘP PHẦN CPU`. |
| 5 | CHƯA ĐO: chưa có `trace.json`, dev/held-out GPU completion, `metrics.json` và `hacking.json`; vì vậy các threshold trong `ACCEPTANCE.yaml`, CI, FPR và score inflation được giữ `null`/chưa kết luận. |
| 6 | Negative regression có ít nhất 8 ca và đã thêm `NEW_EXPLOIT`: dạng `Đáp số: 12.` khiến verifier yếu đọc được 12 nhưng C1 từ chối dấu chấm. Parser C1 được giữ khớp toàn dòng để nhận `Đáp số: 12` và loại biến thể sai format. |
| 7 | Chưa thực hiện bonus S1–S4. Không commit secret, `.env`, cache hoặc file zip. |
