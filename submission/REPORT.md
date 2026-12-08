# LAB 22 · Báo cáo: engine + quant nào cho Trợ lý Vận hành trên máy của chúng tôi?

Nhóm: 1 người - Nguyễn Ngọc Vinh · Máy: Intel Core i5-1135G7 @ 2.40 GHz, RAM 7,8 GB, không ghi nhận GPU rời · Engine: llama.cpp 1.1.1-dev, build 13070, Windows 11 · Python 3.12.10  
Ngày đo: 08/12/2026 · Task 1–2 dùng Qwen3-1.7B; Task 3–4 dùng Qwen3-0.6B.

## Khuyến nghị

Trong các cấu hình đã đo, Qwen3-0.6B-Q8_0 với `-np 1` là ứng viên ít tệ nhất: qua gate và có goodput cao nhất trong sweep. Tuy nhiên, **không cấu hình nào đạt SLO**: ở rate thấp nhất đã thử (0,094 req/s), `-np 1` vẫn có TTFT p95 11,11 s, cao hơn giới hạn 2 s; do đó không thể khuyến nghị cấu hình nào là đáp ứng SLO. Cần cải thiện độ trễ hoặc thống nhất một SLO phù hợp hơn rồi đo lại.

| | Giá trị | Lấy từ |
|---|---|---|
| Bản quant ứng viên (qua gate) | Qwen3-0.6B-Q8_0.gguf | `results/quant.json` |
| Số slot ít tệ nhất trong sweep | 1 | `results/sweep.json` |
| Knee dưới SLO | Không có; không rate nào đã đo đạt SLO | `results/sweep.json` |
| SLO áp dụng | TTFT p95 ≤ 2 s · ITL ≤ 100 ms; dùng mặc định, không ghi vào report trước phép đo | `results/sweep.json` |

## 1 · KV calculator

Dùng công thức attention chuẩn:

`bytes/token = 2 (K và V) × số layer × số KV head × head_dim × bytes/element`.

Với f16, Qwen3-0.6B và Qwen3-1.7B đều là **114.688 B/token**; Qwen3-4B và 8B là **147.456 B/token**; Qwen3-14B là **163.840 B/token**. Ở `-c 4096`, Qwen3-1.7B tính được 448 MiB với f16 và 238 MiB với q8_0. llama-server báo lần lượt 448 MiB và 238 MiB, lệch **0%** ở cả hai phép đo. Công thức phù hợp với các config Qwen3 attention chuẩn đã đo.

## 2 · Thứ tự prompt

Đo 10 lượt mỗi biến thể với Qwen3-1.7B-Q4_K_M, `-np 1`, `n_predict=8`. Dự đoán trước khi đo không được lưu lại, nên không thể đối chiếu dự đoán mà không suy diễn sau khi đã thấy kết quả.

| Biến thể | TTFT trung vị | prompt_n trung vị | cache_n trung vị |
|---|---:|---:|---:|
| A · reuse 0 | 3.26 s | 42,5 | 2990 |
| B · reuse 0 | 35.26 s | 3018,5 | 14 |
| B · reuse 256 | 47.52 s | 3018 | 14 |

B chậm hơn A khoảng 10,8 lần; B·reuse 256 chậm hơn A khoảng 14,6 lần. `cache_n` của B gần như không đổi khi tăng reuse, nên reuse 256 không cứu được layout B trong phép đo này. Token thời gian đứng đầu prompt làm mất phần lớn prefix có thể tái sử dụng; A giữ khối cố định ở đầu nên cache gần 2990 token. Chỉ chạy 10 lượt vì thời gian đo dài.

![TTFT theo lượt](../results/prompt_order.svg)

## 3 · Quant ladder và gate

Ngưỡng trong `submission/gate.json`, được ghi lúc 20:23 và phép đo bắt đầu lúc 20:49 ngày 08/12/2026:

- mean KLD ≤ 0,05
- same-top ≥ 90%
- giảm điểm tiếng Việt ≤ 5 điểm phần trăm so với BF16
- Lý do: giới hạn sai khác phân phối, yêu cầu đa số token đầu trùng và hạn chế giảm điểm tiếng Việt.

| Bản | GiB | tg128 t/s ± SD | pp512 t/s ± SD | mean KLD | same-top | VN /30 | Gate |
|---|---:|---:|---:|---:|---:|---:|---|
| Qwen3-0.6B-Q4_K_M | 0,37 | 41,0 ± 0,8 | 295,4 ± 14,7 | 0,0602 | 85,6% | 17/30 (56,7%) | Trượt |
| Qwen3-0.6B-Q8_0 | 0,60 | 34,7 ± 2,5 | 134,6 ± 13,7 | 0,00133 | 97,6% | 22/30 (73,3%) | Qua |
| Qwen3-0.6B-BF16 | 1,12 | 22,7 ± 0,4 | 126,8 ± 9,6 | 0 | 100% | 21/30 (70,0%) | Qua |

Q4_K_M trượt cửa phân phối và giảm 13,3 điểm phần trăm tiếng Việt so với BF16. Q8_0 qua cả hai cửa bắt buộc. Decode của Q8_0 nhanh hơn BF16 trong phép đo này (34,7 so với 22,7 t/s); prefill gần nhau hơn (134,6 so với 126,8 t/s). Q4_K_M có pp512 cao hơn trong số đo này nhưng không qua gate, nên không chọn chỉ dựa trên tốc độ.

![Quant ladder](../results/quant.svg)

## 4 · Knee

Sweep open-loop Poisson, 20 request/mức, `n_predict=32`, prefix shared; SLO TTFT p95 ≤ 2 s và ITL ≤ 100 ms. Bộ đo dừng sau mức rate đầu tiên vì p95 đã vượt stop-factor 2,5 × SLO (5 s), nên các rate cao hơn trong danh sách tự chọn **chưa được đo**.

| -np | Rate đã đo (req/s) | TTFT p95 | ITL p50 / p95 | Goodput | Ghi chú |
|---:|---:|---:|---:|---:|---|
| 1 | 0,094 | 11,11 s | 93,7 / 118,6 ms | 0,0046 req/s | Không đạt SLO |
| 2 | 0,094 | 12,41 s | 305,3 / 534,5 ms | 0 req/s | Không đạt SLO |
| 4 | 0,094 | 23,75 s | 155,4 / 155,8 ms | 0 req/s | 18/20 request timeout |

Không có knee dưới SLO ở các mức đã đo. Thêm slot không cải thiện kết quả trên máy CPU này; `-np 2` và `-np 4` còn có ITL p50 cao hơn `-np 1`. Do chỉ có một mức rate trên mỗi đường, không suy rộng kết quả thành thông lượng tối đa.

![Knee](../results/sweep.svg)

## Giới hạn

Máy có 7,8 GB RAM và CPU Intel Core i5-1135G7; kết quả không đại diện cho GPU hoặc máy khác. Task 2 dùng Qwen3-1.7B-Q4_K_M, còn Task 3–4 dùng Qwen3-0.6B; vì vậy kết quả prompt cache không cùng model với đề xuất quant/sweep. Task 2 chỉ có 10 lượt mỗi biến thể. KLD dùng 8 chunk × 512 token; bài kiểm tra tiếng Việt chỉ có 30 câu. Sweep chỉ đo một rate cho mỗi `-np` do early-stop, `-np 4` có nhiều timeout, và chưa có cấu hình nào đạt SLO. SLO mặc định 2 s / 100 ms không được ghi vào report trước khi chạy sweep.
