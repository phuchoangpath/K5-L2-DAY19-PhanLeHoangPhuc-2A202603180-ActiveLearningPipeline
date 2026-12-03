# Báo cáo Day 19 · Active learning

## 1. Dữ liệu

Weight khởi tạo sử dụng xuyên suốt các vòng là yolo26n.pt với cấu hình cố định 50 epoch, kích thước ảnh 640, batch 8 và freeze 23.

Bộ test gồm 30 ảnh cố định (trong đó có 2 ảnh trống không có đối tượng là d19_139.jpg và d19_267.jpg), tổng cộng 96 box chia làm 3 lớp: car 79 box, truck 6 box và pedestrian 11 box.

Với 20 ảnh vòng 0, tôi dùng lệnh init với seed 42 để lấy ngẫu nhiên các khung hình trải đều qua các đoạn ghi, đảm bảo hai ảnh cùng đoạn ghi cách nhau ít nhất 3 giây nhằm giúp tập huấn luyện ban đầu đa dạng bối cảnh và mật độ xe.

Về quy ước gán nhãn, tôi áp dụng thống nhất hướng dẫn của bài cho cả bộ test lẫn các vòng train. Đối với xe bán tải kéo rơ-moóc như trong d19_253.jpg hay d19_272.jpg, hoặc xe bị che một phần như d19_060.jpg, tôi chỉ vẽ box ôm phần xe kéo nhìn thấy và bỏ hoàn toàn phần rơ-moóc.

## 2. Kết quả từng phase

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.574 | 0.745 | 0.760 | 0.753 | 0.811 | 0.237 | 0.674 |
| round0 | 20 | 0.568 | 0.721 | 0.781 | 0.750 | 0.845 | 0.148 | 0.712 |
| round1 | 35 | 0.615 | 0.776 | 0.792 | 0.784 | 0.846 | 0.209 | 0.792 |
| round2 | 50 | 0.647 | 0.760 | 0.792 | 0.776 | 0.832 | 0.358 | 0.751 |
| round3 | 65 | 0.599 | 0.776 | 0.792 | 0.784 | 0.836 | 0.285 | 0.674 |

## 3. Từng vòng active learning

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15 / 15 | 50 / 4 / 3 / 10 / 14 | d19_207.jpg (độ bất định 0.9584): nhiều xe ở xa nhỏ gần ngưỡng 16 px và bị cắt ở mép ảnh nên độ tin cậy rơi vào quanh mức 0.5. |
| round2 | 15 / 15 | 39 / 1 / 1 / 4 / 2 | d19_113.jpg (độ bất định 0.8561): xe đầu kéo đi sát và chồng lấn với xe con phía trước khiến model phân vân giữa hai lớp và ranh giới box. |
| round3 | 15 / 15 | 25 / 1 / 0 / 4 / 2 | d19_110.jpg (độ bất định 0.5000, 0 box gợi ý): ảnh chỉ có xe con ở xa nên model bỏ trống hoàn toàn. |

## 4. Phân tích

So với baseline COCO (mAP50 đạt 0.574), model giảm nhẹ ở round0 xuống 0.568 do 20 ảnh đầu chỉ có 6 box truck khiến AP50 của lớp này tụt xuống 0.148. Sang round1 và round2, hiệu quả active learning thể hiện rõ khi mAP50 tăng liên tục lên 0.615 rồi đạt đỉnh 0.647, vượt baseline 0.073 điểm. Đến round3, dù Precision tăng lên 0.776 và F1 lên 0.784, mAP50 lại giảm về 0.599 vì 15 ảnh được chọn chủ yếu chứa car (29 box car, chỉ 1 truck và 0 pedestrian), làm tăng mất cân bằng lớp.

Xét theo từng lớp, truck là lớp cải thiện nhiều nhất ở round2 (AP50 tăng từ 0.237 ở baseline và 0.148 ở round0 lên 0.358) nhờ các mẫu khó giúp model học lại đúng quy ước nhãn của bài. Ngược lại, car tăng ít nhất (từ 0.811 lên 0.836) do baseline vốn đã nhận diện tốt xe con, còn truck tuy tăng mạnh nhất nhưng giá trị tuyệt đối vẫn thấp nhất vì tổng số mẫu truck ở cả tập train lẫn tập test đều rất ít.

Kiểm tra lỗi trên kết quả round2, ở lỗi bỏ sót (FN), ảnh d19_035.jpg bị sót một xe car tại vùng (185, 149, 205, 165) có chiều cao đúng 16 px. Nguyên nhân có thể do xe ở quá xa, chạm đúng ngưỡng kích thước tối thiểu nên chi tiết bị mờ khi đưa qua ảnh đầu vào 640. Ở lỗi nhận nhầm (FP), ảnh d19_070.jpg dự đoán nhầm một xe truck ở mép phải (325, 127, 480, 196) thành car với độ tin cậy 0.93, nhiều khả năng vì xe bị cắt góc không lộ rõ phần thùng kín trong khi dữ liệu car áp đảo.

Nhìn chung, ảnh do model chọn ở round1 và round2 tập trung vào các cảnh đông xe, vật nhỏ gần ngưỡng 16 px hoặc chồng lấn dễ nhầm giữa car và truck, khác hẳn với tập vòng 0 vốn có nhiều ảnh thưa xe hoặc ảnh trống. Nhờ vậy, số lượng lỗi phải chỉnh tay giảm rõ rệt qua từng vòng, từ 10 thêm 14 xóa ở round1 xuống còn 4 thêm 2 xóa ở round2.

## 5. Giới hạn

Bộ test chỉ gồm 30 ảnh trích từ ba đoạn ghi nên số lượng mẫu của truck (6 box) và pedestrian (11 box) khá ít, khiến chỉ số AP50 dễ biến động mạnh chỉ sau một vài dự đoán đúng hoặc sai. Bên cạnh đó, bối cảnh ánh sáng và góc camera giữa các đoạn ghi tương đối giống nhau nên chưa phản ánh được khả năng tổng quát hóa ở các điều kiện thời tiết hay ban đêm.

Tôi dừng ở round3 với tổng cộng 65 ảnh train vì đã chạy qua vòng tự chọn và nhận thấy dữ liệu chọn thêm bắt đầu lệch mạnh về lớp car, không còn giúp cải thiện thêm hai lớp thiểu số. Nếu có thêm hai giờ, tôi sẽ lọc bổ sung thêm ảnh chứa truck và pedestrian để cân bằng dữ liệu thay vì chỉ dựa vào độ bất định thuần túy, đồng thời thử tăng độ phân giải ảnh đầu vào trên một tập validation tách riêng để cải thiện khả năng bắt các xe nhỏ ở xa.
