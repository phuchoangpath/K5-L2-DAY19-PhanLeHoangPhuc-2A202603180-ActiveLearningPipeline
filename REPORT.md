# Báo cáo Day 19 · Active learning

## 1. Dữ liệu

- **Weight khởi tạo:** `yolo26n.pt` (cấu hình cố định: `epochs=50`, `imgsz=640`, `batch=8`, `freeze=23`).
- **Số ảnh test và số box theo từng lớp:** `30 ảnh` (trong đó có 2 ảnh trống `d19_139.jpg` và `d19_267.jpg` được duyệt với 0 box), tổng 96 box gồm `car`: **79**, `truck`: **6**, `pedestrian`: **11**.
- **Cách tôi chọn 20 ảnh vòng 0 và lý do:** Chạy `python tools/al.py init --seed 42` để chọn ngẫu nhiên 20 ảnh từ `data/pool/images/` trải đều qua các đoạn ghi và đảm bảo các ảnh trong cùng đoạn ghi cách nhau tối thiểu 3 giây, giúp tập huấn luyện khởi tạo đa dạng bối cảnh đường, góc nhìn và mật độ phương tiện.
- **Quy ước tôi tự thêm khi gán nhãn:** Tuân thủ [docs/GUIDELINE.md](docs/GUIDELINE.md); với các trường hợp xe bán tải kéo rơ-moóc (`d19_253.jpg`, `d19_272.jpg`) hoặc xe bị che khuất một phần phía sau (`d19_060.jpg`), chỉ gán phần xe kéo nhìn thấy được và bỏ hẳn phần rơ-moóc, áp dụng nhất quán cho cả bộ test và các vòng train.

## 2. Kết quả từng phase

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.574 | 0.745 | 0.760 | 0.753 | 0.811 | 0.237 | 0.674 |
| round0 | 20 | 0.568 | 0.721 | 0.781 | 0.750 | 0.845 | 0.148 | 0.712 |
| round1 | 35 | 0.615 | 0.776 | 0.792 | 0.784 | 0.846 | 0.209 | 0.792 |
| round2 | 50 | 0.647 | 0.760 | 0.792 | 0.776 | 0.832 | 0.358 | 0.751 |
| round3 | 65 | 0.599 | 0.776 | 0.792 | 0.784 | 0.836 | 0.285 | 0.674 |

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng [IoU](docs/GUIDELINE.md#2-cách-vẽ-box) 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test.

## 3. Từng vòng active learning

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15 / 15 | 50 / 4 / 3 / 10 / 14 | `d19_207.jpg` (uncertainty `0.9584`): nhiều xe ở xa kích thước nhỏ gần ngưỡng 16 px và xe bị cắt ở mép ảnh nên độ tin cậy rơi vào vùng ~0,5. |
| round2 | 15 / 15 | 39 / 1 / 1 / 4 / 2 | `d19_113.jpg` (uncertainty `0.8561`): có xe đầu kéo (`truck`) đi sát/chồng lấn với xe con (`car`) phía trước, model phân vân giữa hai lớp và ranh giới box. |
| round3 | 15 / 15 | 25 / 1 / 0 / 4 / 2 | `d19_110.jpg` (uncertainty `0.5000`, 0 box gợi ý): ảnh chỉ có xe con ở xa, model không chắc chắn nên bỏ trống hoàn toàn. |

## 4. Phân tích

- **So sánh model sau train với baseline COCO:** Sau 3 vòng active learning (65 ảnh train), `mAP50` đạt đỉnh ở `round2` (`0.647`, +0,073 so với baseline `0.574`) rồi giảm về `0.599` ở `round3` (dù `Precision` tăng từ `0.760` lên `0.776` và `F1` tăng từ `0.776` lên `0.784`). Ở `round3`, 15 ảnh được chọn chủ yếu chứa `car` (29 box `car`, chỉ 1 `truck` và 0 `pedestrian`), khiến tỷ lệ mất cân bằng lớp tăng lên và kéo `AP50` của `truck` (`0.358 → 0.285`) và `pedestrian` (`0.751 → 0.674`) xuống.
- **Lớp nào cải thiện nhiều nhất, lớp nào kém nhất và vì sao?**
  - **Cải thiện nhiều nhất:** `truck` tăng từ `0.237` (baseline) và `0.148` (round0) lên `0.358` ở `round2` (+0,121 so với baseline; +0,210 so với round0), và `pedestrian` tăng từ `0.674` lên `0.751` (+0,077, đạt đỉnh `0.792` ở `round1`). Nhờ active learning chọn đúng các ảnh khó chứa xe tải và người đi bộ giúp model học lại đúng quy ước nhãn của bài lab thay vì nhãn COCO gốc.
  - **Kém nhất (nhưng vẫn ổn định cao):** `car` tăng nhẹ từ `0.811` lên `0.832` (+0,021) vì baseline COCO vốn đã nhận diện xe con khá tốt (chiếm 79/96 box test), dư địa tăng ít hơn; ngoài ra `truck` tuy cải thiện nhiều nhất nhưng giá trị tuyệt đối vẫn thấp nhất (`0.358`) do tổng số mẫu `truck` cả ở tập train (14 box qua 3 vòng) lẫn tập test (6 box) đều rất ít.
- **Lỗi theo ID ảnh (trên `results/round2/`):**
  - **Bỏ sót (FN):** `d19_035.jpg` bỏ sót `car` tại `(185, 149, 205, 165)` có chiều cao đúng `16 px`. *Giả thuyết:* vật thể ở rất xa, vừa chạm ngưỡng tối thiểu 16 px nên đặc trưng mờ và bị mất chi tiết khi qua lưới phát hiện ở `imgsz=640`.
  - **Nhận nhầm (FP):** `d19_070.jpg` dự đoán nhầm `car` (`conf = 0.93`) tại `(323, 125, 478, 194)` trong khi nhãn chuẩn là `truck` `(325, 127, 480, 196)`. *Giả thuyết:* xe tải cắt mép ảnh hoặc góc nhìn chưa lộ rõ thùng hàng kín, khiến model có độ tự tin cao nhầm sang `car` do số lượng mẫu `car` áp đảo trong tập train (127 box `car` so với 14 box `truck`).
- **Ảnh model chọn khác gì so với ảnh tôi tự chọn ở vòng 0?**
  - 20 ảnh vòng 0 được chọn ngẫu nhiên trải đều theo thời gian nên có nhiều ảnh đơn giản (ít xe hoặc ảnh trống không có vật như `d19_039.jpg`, `d19_155.jpg`, `d19_195.jpg`, `d19_278.jpg`).
  - Ngược lại, ảnh model chọn ở `round1` và `round2` tập trung vào các khung hình đông xe, vật thể xa sát ngưỡng 16 px, bị che khuất một phần hoặc có `truck`/`pedestrian` dễ nhầm lẫn — nhờ đó số lỗi pre-label cần sửa giảm mạnh từ `round1` (thêm 10, xóa 14, đổi lớp 3) xuống `round2` (thêm 4, xóa 2, đổi lớp 1).

## 5. Giới hạn

- **Bộ test 30 ảnh từ ba đoạn ghi giới hạn cách diễn giải kết quả như thế nào?**
  - Số lượng ảnh nhỏ và đặc biệt số box `truck` (6 box) và `pedestrian` (11 box) rất ít, nên chỉ cần model đoán đúng/sai thêm 1–2 box cũng làm `AP50` dao động mạnh (ví dụ `AP50 truck` biến động từ `0.237 → 0.148 → 0.209 → 0.358`).
  - Các khung hình đến từ 3 đoạn ghi có bối cảnh ánh sáng và góc camera tương đồng, chưa đại diện cho điều kiện ban đêm, mưa hoặc góc nhìn khác.
- **Tôi dừng ở vòng nào, vì sao và sẽ làm gì nếu có thêm hai giờ?**
  - Dừng ở **`round3`** (tổng 65 ảnh train) vì đã hoàn thành cả vòng tự chọn và thấy rõ hiện tượng bão hòa/mất cân bằng lớp khi các ảnh bất định ở vòng 3 không còn bổ sung mẫu `pedestrian` và `truck`.
  - Nếu có thêm 2 giờ: thực hiện tiếp `round3` để bổ sung thêm mẫu cho lớp thiểu số (`truck` và `pedestrian`), kiểm tra lại toàn bộ `results/round2/preview.jpg` và `test_predictions.csv` để tìm các mẫu cứng bị nhầm giữa `car` và `truck`, đồng thời thử nghiệm tăng độ phân giải đầu vào (`imgsz`) hoặc tinh chỉnh ngưỡng confidence trên tập validation tách riêng (không dùng tập test) nhằm cải thiện phát hiện xe nhỏ ở xa.
