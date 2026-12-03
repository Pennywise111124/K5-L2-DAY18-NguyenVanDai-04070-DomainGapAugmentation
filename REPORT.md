# Báo cáo Day 18

Giữ đúng bốn mục dưới đây. Mỗi mục cần ít nhất 80 ký tự văn xuôi. Bảng, tiêu đề và dòng gợi ý không được tính. Thay các dấu `…` ở chỗ cần điền.

Mã số: 04070
Link fork GitHub: https://github.com/Pennywise111124/K5-L2-DAY18-NguyenVanDai-04070-DomainGapAugmentation
Nơi train và thiết bị (CPU/GPU): Google Colab, GPU T4

Ghi chú về hỗ trợ AI: theo sự cho phép của LC, các câu giả thuyết và nội dung báo cáo này được soạn với AI (Claude), dựa trên XML nhãn đã rà, kết quả train và ảnh trong repo. Các nhận xét ảnh bên dưới do AI đọc từ ảnh.

## 1. Dữ liệu và rà nhãn

> Ghi số box giữ, chỉnh, thêm và xóa từ lệnh `labels`. Nêu lỗi gán nhãn và một trường hợp khó quyết định. Dẫn ít nhất hai tên ảnh.

| Tập | Giữ | Chỉnh | Thêm | Xóa | car sau rà | person sau rà |
|---|---:|---:|---:|---:|---:|---:|
| test_real (24 ảnh) | 120 | 3 | 0 | 20 | 102 | 21 |
| real_train (30 ảnh) | 140 | 3 | 3 | 34 | 133 | 13 |

Lỗi phổ biến nhất của nhãn gán sẵn là coi nắp capô của xe đang quay là `car`: 28 box ở tập train (ví dụ `r045`) và 2 box ở tập test (`r019`, `r030`) nằm sát đáy khung đã được xóa. Lỗi thứ hai là gán người đang đi xe đạp thành `person`, ví dụ ở `r011` và `r031`. Ngoài ra `r031` có một box `car` đặt lên tấm biển hiệu.

Trường hợp khó là `r029`: người đi cùng xe đạp trên vỉa hè, ảnh nhỏ và tối một phần nên khó phân biệt đang đứng dắt xe hay đang ngồi trên xe; nhãn cuối đã bỏ box này. Một khó khăn khác là vật rất nhỏ: một số box vẽ thêm ở `r011`, `r029`, `r060` có diện tích dưới 144 pixel vuông nên lab tự bỏ qua, không được dùng khi train hay chấm.

## 2. Baseline và domain gap

> Lấy số liệu từ hàng `synth_only` trong `compare`. Điền AP50 synth trừ AP50 thật vào dòng dưới, làm tròn đến một chữ số thập phân. Dẫn tên ảnh có vật bị bỏ sót và nêu một khác biệt giữa ảnh thật với ảnh mô phỏng.

Domain gap (điểm AP50): 63.4

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 47.8 | 63.0 | 32.5 | 79.8 |
| synth_only | 32.1 | 40.2 | 24.0 | 95.5 |

Model chỉ học ảnh mô phỏng đạt 95.5 trên ảnh mô phỏng nhưng chỉ 32.1 trên ảnh thật, ở ngưỡng 0,25 recall trên ảnh thật chỉ 26.8. Trong `results/synth_only_misses.jpg`, ảnh `r028` bị bỏ sót toàn bộ vật được đánh dấu, kể cả chiếc bán tải trắng rất lớn ở gần; ảnh `r019` cũng bỏ sót hai ô tô trắng đỗ gần bên phải. Như vậy lỗi không chỉ do vật nhỏ.

Một khác biệt rõ: ảnh synthetic thường có ít vật, đứng tách rời (437/448 ảnh chỉ có một người, 217/448 ảnh không có ô tô), trong khi ảnh thật có nhiều ô tô nhỏ, che nhau. Nhiều ảnh synthetic là đêm, mưa hoặc sương, còn các ảnh thật đã xem là ban ngày. Đây là các nguyên nhân khả dĩ, chưa được tách riêng bằng thí nghiệm.

## 3. Quá trình thử nghiệm

> Với mỗi lượt, ghi giả thuyết, thay đổi, kết quả và quyết định cho lượt sau. Nêu cách lọc và số ảnh mô phỏng đã dùng. Dẫn ảnh để nhận xét vật thể và box sau biến đổi.

Tất cả các lượt dùng 30 ảnh thật, 400 iterations, imgsz 480, freeze 10. Không sửa `scripts/augment.py`.

| Lượt | Thay đổi (số synth) | Giả thuyết | AP50 thật | Quyết định |
|---|---|---|---:|---|
| thu1 | thêm 200 synth, không lọc | Thêm ảnh mô phỏng để xem AP50 thật có tăng không | 54.3 | Tăng 6.5 so với real_only, giữ trộn synth |
| mix100 | 100 synth | Giảm nhẹ so với thu1, vẫn trên real_only | 49.9 | Đúng dự đoán, chọn mức 200 |
| mix100_day | 100 synth, night=0, rain=0 | Tăng nhẹ so với mix100 | 46.9 | Sai dự đoán, không lọc |
| aug_flip | 200 synth, fliplr 0.5 | Tăng nhẹ so với thu1 | 52.0 | Sai dự đoán, chưa thấy lợi ích |
| aug_color | như aug_flip, thêm hsv_v 0.4, hsv_s 0.5 | Tăng so với aug_flip | 54.1 | Đúng hướng, thử màu không lật |
| adv_mosaic | như aug_flip, thêm mosaic 0.5 | Tăng nhưng chưa chắc | 52.8 | Tăng rất nhỏ (0.8), không đưa vào |
| adv_paste | như aug_flip, 30 bản sao ảnh thật dán thêm ô tô | AP50 car tăng | 51.8 | car tăng 69.8 lên 72.3, person giảm, không đưa vào |
| best_color | 200 synth, hsv_v 0.4, hsv_s 0.5, không lật | Ngang hoặc hơn thu1 | 56.7 | Cao nhất, chọn |

Lượt thu1 dùng câu mẫu của hướng dẫn nên không nêu trước chiều thay đổi. Ba lượt `real_only_s1`, `thu1_s1`, `best_color_s1` chạy lại với seed 1 để xem độ dao động.

Nhận xét ảnh sau biến đổi:

- `results/adv_paste_augmented.jpg` (`r045`, `r055`, `r065`): box khớp với xe được dán, nhưng xe dán không có bóng đổ, màu mờ đục; ở `r065` xe nằm lệch sang mép đường bên trái, ở `r055` xe dán che một phần xe thật phía sau. Các điểm này có thể làm giảm giá trị của ảnh dán.
- `results/adv_mosaic_batch.jpg`: vật vẫn nhận ra được và box bám theo vật; vài vật ở mép mảnh ghép bị cắt mất một phần.
- `results/best_color_batch.jpg`: độ sáng thay đổi giữa các ảnh, box giữ đúng vị trí; ở ảnh đêm như `train-s-01-0010` ô tô rất khó thấy.

Giới hạn khi đọc ảnh soát: ở các lượt trộn đã xem (`thu1`, `adv_mosaic`, `best_color`), cả 8 ảnh trong batch đều là synthetic, nên chưa thấy tác động của augmentation lúc train lên ảnh thật. `adv_paste` đổi đồng thời hai yếu tố (thêm bản sao ảnh thật và dán xe) nên không tách được tác động riêng.

## 4. Kết quả và kết luận

> Dán bảng từ `python scripts/lab.py compare`. Ghi cấu hình đã chọn, chênh lệch AP50 so với `real_only` và một giới hạn của việc chọn cấu hình trên cùng 24 ảnh thật.

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real_only | 30+0+0 | 400 | 480 | 10 | 47.8 | 63.0 | 32.5 | 55.3 | 75.6 | 79.8 |
| synth_only | 0+448+0 | 400 | 480 | 10 | 32.1 | 40.2 | 24.0 | 26.8 | 78.6 | 95.5 |
| best_color | 30+200+0 | 400 | 480 | 10 | 56.7 | 71.4 | 41.9 | 57.7 | 79.8 | 99.8 |
| thu1 | 30+200+0 | 400 | 480 | 10 | 54.3 | 69.0 | 39.6 | 55.3 | 79.1 | 99.6 |
| aug_color | 30+200+0 | 400 | 480 | 10 | 54.1 | 70.3 | 38.0 | 56.1 | 74.2 | 99.8 |
| adv_mosaic | 30+200+0 | 400 | 480 | 10 | 52.8 | 70.5 | 35.1 | 55.3 | 71.6 | 99.8 |
| aug_flip | 30+200+0 | 400 | 480 | 10 | 52.0 | 69.8 | 34.1 | 57.7 | 71.7 | 99.8 |
| adv_paste | 30+200+30 | 400 | 480 | 10 | 51.8 | 72.3 | 31.4 | 60.2 | 72.5 | 99.8 |
| thu1_s1 | 30+200+0 | 400 | 480 | 10 | 50.2 | 70.0 | 30.5 | 54.5 | 72.0 | 99.8 |
| best_color_s1 | 30+200+0 | 400 | 480 | 10 | 50.1 | 68.0 | 32.3 | 53.7 | 72.5 | 99.8 |
| mix100 | 30+100+0 | 400 | 480 | 10 | 49.9 | 65.6 | 34.3 | 56.1 | 71.9 | 100.0 |
| mix100_day | 30+100+0 | 400 | 480 | 10 | 46.9 | 65.8 | 28.0 | 58.5 | 75.8 | 99.6 |
| real_only_s1 | 30+0+0 | 400 | 480 | 10 | 45.8 | 64.6 | 26.9 | 57.7 | 72.4 | 78.9 |

Cấu hình đã chọn: **best_color** (30 ảnh thật + 200 synth không lọc, `hsv_v` 0.4, `hsv_s` 0.5). AP50 thật 56.7, cao hơn `real_only` 8.9 điểm (47.8). car tăng 63.0 lên 71.4, person tăng 32.5 lên 41.9.

Kiểm bằng seed 1: `real_only_s1` 45.8, `thu1_s1` 50.2, `best_color_s1` 50.1. Trộn 200 synth vẫn hơn mốc ảnh thật (khoảng 4.3 đến 4.4 điểm), trung bình hai seed `best_color` hơn `real_only` 6.6 điểm. Tuy nhiên lợi ích riêng của đổi màu so với `thu1` không lặp lại: hơn 2.4 điểm ở seed 0 nhưng thấp hơn 0.1 ở seed 1.

Giới hạn: cấu hình được chọn trên chính 24 ảnh dùng để báo cáo nên 56.7 có thể lạc quan; tập này chỉ có 21 `person`; mới chạy hai seed, và seed đổi cả nhóm synth được chọn. `best_color` dao động 6.6 điểm giữa hai seed, lớn hơn phần lớn chênh lệch giữa các augmentation. Trong `results/best_color_misses.jpg`, xe lớn ở `r028` và `r019` đã được tìm thấy, nhưng nhiều vật nhỏ, ở xa vẫn bị bỏ sót.