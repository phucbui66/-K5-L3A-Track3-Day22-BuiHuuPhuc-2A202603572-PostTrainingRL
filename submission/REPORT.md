# Báo cáo Day 22

| Mục | Nội dung |
|---|---|
| 1 | Đã hoàn thành code CPU cho CP1–CP5. `pytest -q --basetemp .pytest-tmp-final` đạt `81 passed, 1 skipped`. |
| 2 | Đã tạo split theo family, calibration 240 ID và manifest seed 22 trong `results/data/` và `results/calibration.json`. |
| 3 | Đã train đủ 60 bước cho cả GRPO và DAPO trên RTX 3060, FP16, micro-batch 4. DAPO có dynamic-sampling events; cả hai adapter và log/rollout đều đã được lưu trong `results/own/` và `adapters/`. |
| 4 | Dev: base pass@1 `0.53594`, GRPO `0.98750`, DAPO `0.99375`; cả GRPO và DAPO đạt pass@4 `1.0`, format rate `1.0`. Threshold được chọn và khóa trước held-out trong `ACCEPTANCE.yaml` và `results/protocol.json`. |
| 5 | Held-out: base pass@1 `0.51750`, GRPO `0.98000`, DAPO `0.97875`; DAPO so với base có delta pass@1 `+0.46125`, CI lower `0.42375`, delta pass@4 `+0.11500`, format rate `1.0`. Quyết định theo threshold đã khóa: `KEEP_BASE` vì delta pass@4 chưa đạt `0.15`. |
| 6 | Reward hacking: FPR verifier yếu `0.625`, verifier chặt `0.0`; inflation theo family là `0.0` trong held-out report. Exploit mới là `Dap so: 12.`: verifier yếu đọc được 12 nhưng verifier C1 từ chối sai hợp đồng format. |
| 7 | Đã tạo `trace.json`, `dev.json`, `protocol.json`, `metrics.json` và `hacking.json`; các lệnh check-run/eval/hacking đều chạy thành công. Chưa làm bonus S1–S4; không commit secret, `.env`, cache hoặc file zip. |
