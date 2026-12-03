# Báo cáo Day 19 · Active learning

Giữ các đề mục và điền nội dung vào từng chỗ trống. Nếu chưa có dữ liệu, điền `N/A` và lý do. Giữ thông tin cá nhân ngoài báo cáo.

## 1. Dữ liệu

- **Weight khởi tạo** `yolo26n.pt` (pretrained COCO), cấu hình chuẩn `epochs=50`, `imgsz=640`, `freeze=23`.
- **Số ảnh test và số box theo từng lớp** (`car`, `truck`, `pedestrian`) 30 ảnh test; tổng 104 box gồm `car`: 83, `truck`: 11, `pedestrian`: 10.
- **Cách tôi chọn 20 ảnh vòng 0 và lý do** Dùng `python tools/al.py init --seed 42` để chọn 20 ảnh trải đều qua các đoạn ghi trong pool (các ảnh cùng đoạn ghi cách nhau ít nhất 3 giây), giúp tập train ban đầu đa dạng bối cảnh, ánh sáng và mật độ phương tiện trước khi model tự chọn ảnh khó.
- **Quy ước tôi tự thêm khi gán nhãn** Áp dụng nhất quán theo `docs/GUIDELINE.md` (ngưỡng cao ≥ 16 px trên ảnh 480×300; pickup thùng thấp chuẩn gán `car`; bỏ hẳn xe buýt, xe máy/đạp, rơ-moóc kể cả khi rơ-moóc che khuất xe kéo như trường hợp khung lưới rơ-moóc ở vòng 0). Không có ngoại lệ phát sinh ngoài guideline.

## 2. Kết quả từng phase

Dán bảng từ `results/summary.md` sau khi chạy `python3 tools/al.py summary`.

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng [IoU](docs/GUIDELINE.md#2-cách-vẽ-box) 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test. Dấu `–` nghĩa là chỉ số chưa xác định, chẳng hạn AP50 của một lớp không có nhãn test.

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.604 | 0.745 | 0.702 | 0.723 | 0.767 | 0.270 | 0.776 |
| round0 | 20 | 0.656 | 0.812 | 0.788 | 0.800 | 0.885 | 0.351 | 0.733 |
| round1 | 35 | 0.712 | 0.786 | 0.779 | 0.783 | 0.868 | 0.401 | 0.868 |
| round2 | 50 | 0.726 | 0.794 | 0.817 | 0.806 | 0.920 | 0.399 | 0.858 |

## 3. Từng vòng active learning

Dùng số ảnh trong `selections/roundN.txt` làm mẫu số. Lấy số box từ `labels/roundN.edits.json`. Nếu còn ảnh chưa duyệt, ghi lý do.

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15 / 15 | 61 / 0 / 0 / 4 / 2 | `d19_288.jpg` (`uncertainty = 0.9442`, 8 box ≥ 0,05): nhiều xe ở xa và che khuất một phần khiến độ tin cậy dự đoán dao động quanh ngưỡng 0,5. |
| round2 | 15 / 15 | 54 / 0 / 0 / 4 / 4 | `d19_119.jpg` (`uncertainty = 0.8053`, 5 box ≥ 0,05): khung hình có nhiều đối tượng ở khoảng cách trung bình–xa và ánh sáng phức tạp nên model phân vân về độ tin cậy. |

## 4. Phân tích

- **So sánh model sau train với baseline COCO** (dùng AP50 theo từng lớp nếu có) Sau 3 lượt train (50 ảnh), `mAP50` tăng từ `0.604` (baseline) lên `0.726` (`round2`, +0.122). `Precision` tăng từ `0.745` lên `0.794`, `Recall` tăng từ `0.702` lên `0.817`, và `F1` tăng từ `0.723` lên `0.806`. Theo từng lớp: `car` tăng từ `0.767` lên `0.920`, `truck` tăng từ `0.270` lên `0.399`, `pedestrian` tăng từ `0.776` lên `0.858`.
- Lớp nào cải thiện nhiều nhất, lớp nào kém nhất và vì sao? **`car`** cải thiện nhiều và ổn định nhất (+0.153 AP50) nhờ chiếm đa số trong dữ liệu train (42 + 60 + 50 = 152 box) và test (83 box). **`truck`** kém nhất (`0.399` ở `round2`, gần như chững từ `round1` `0.401`) do số mẫu train rất ít (4 + 2 + 4 = 10 box) và hình dáng dễ nhầm với các xe `car` cỡ lớn như SUV/pickup/van. **`pedestrian`** cải thiện khá (+0.082 so với baseline) nhưng Recall vẫn ở mức `0.500` (5/10) vì chỉ có 11 box train qua các vòng.
- **Lỗi theo ID ảnh** (một ví dụ bỏ sót và một ví dụ nhận nhầm nếu có, kèm giả thuyết cho từng lỗi)
  - **Bỏ sót (FN):** Ở `round2`, ảnh `d19_139.jpg` bị bỏ sót 1 `car` ở xa (`[185, 147, 202, 163]`, cao đúng 16 px) — giả thuyết: vật sát ngưỡng kích thước tối thiểu 16 px bị mất đặc trưng khi qua backbone đóng băng (`freeze=23`). Ngoài ra ảnh `d19_266.jpg` bỏ sót 2 `pedestrian` (`[277, 144, 300, 191]` và `[307, 136, 323, 188]`) — giả thuyết: số mẫu `pedestrian` trong tập train còn ít (11 box) nên model chưa khái quát tốt ở nền tối/xa.
  - **Nhận nhầm (FP):** Ở `round2`, ảnh `d19_168.jpg` model dự đoán nhầm `truck` (`conf = 0.64`, `[72, 147, 138, 192]`) cho một xe nhãn thật là `car` (`[67, 147, 138, 193]`) — giả thuyết: xe kích thước lớn/gầm cao dễ gây nhầm ranh giới giữa `car` và `truck` khi dữ liệu `truck` còn thiếu.
- Ảnh model chọn khác gì so với ảnh tôi tự chọn ở vòng 0? Vòng 0 dùng `seed 42` rải đều theo đoạn ghi nên mật độ vật thể vừa phải (50 box / 20 ảnh, trung bình 2,5 box/ảnh). Ngược lại, ảnh do model chọn ở vòng 1 (65 box / 15 ảnh) và vòng 2 (58 box / 15 ảnh) có mật độ cao hơn (~4 box/ảnh), tập trung vào các cảnh đông xe, vật ở xa hoặc dễ nhầm lớp nơi độ tin cậy quanh 0,5.

## 5. Giới hạn

- Bộ test 30 ảnh từ ba đoạn ghi giới hạn cách tôi diễn giải kết quả như thế nào? Số lượng mẫu test cho lớp hiếm rất nhỏ (`truck`: 11 box, `pedestrian`: 10 box), nên chỉ cần sai lệch 1–2 box là AP50 biến động mạnh; đồng thời 3 đoạn ghi chưa đại diện cho các điều kiện ánh sáng ban đêm, mưa hay góc camera khác.
- Tôi dừng ở vòng nào, vì sao và sẽ làm gì nếu có thêm hai giờ? Tôi dừng ở **round2** (50 ảnh train) vì đã hoàn thành đủ 2 vòng active learning cốt lõi và `mAP50` đạt xu hướng tăng rõ rệt (`0.604 → 0.656 → 0.712 → 0.726`). Nếu có thêm hai giờ, tôi sẽ chạy tiếp vòng 3 để bổ sung mẫu cho `truck` và `pedestrian`, thử giảm `freeze` để tinh chỉnh thêm đặc trưng cho vật nhỏ, và kiểm tra kỹ lại các ca nhầm lẫn `car`↔`truck`.
