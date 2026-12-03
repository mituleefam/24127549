# Tiền xử lý dữ liệu

Cuốn book này trình bày đồ án Tiền xử lý dữ liệu: phân tích thống kê, thiết kế pipeline tiền xử lý và đánh giá định lượng tác động của từng kỹ thuật trên hai dạng dữ liệu, dữ liệu dạng bảng (Phần a) và dữ liệu ảnh số (Phần b). Mỗi dạng dữ liệu gồm hai chương: một chương phân tích thống kê trước tiền xử lý, và một chương cài đặt, so sánh các kỹ thuật tiền xử lý.

## Dữ liệu

| Phần | Tập dữ liệu | Quy mô | Nhãn | Nguồn |
|---|---|---|---|---|
| (a) Dữ liệu bảng | Hotel Booking Demand | 119,390 đơn đặt phòng của hai khách sạn, 32 cột gồm cả thuộc tính số và phân loại | `is_canceled`: đơn có bị hủy hay không | [Kaggle](https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand) |
| (b) Dữ liệu ảnh số | HAM10000 | 10,015 ảnh soi da màu, kích thước 600×450, 7 lớp chẩn đoán | `dx`: loại tổn thương da | [Kaggle](https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000) |

Hai tập dữ liệu đạt điều kiện của đề. Tập bảng có hơn 10 thuộc tính và 10,000 bản ghi, có cả thuộc tính số lẫn phân loại, và `company` thiếu 94.31% (đề yêu cầu ít nhất một thuộc tính thiếu từ 5%). Tập ảnh có 7 lớp và hơn 5,000 ảnh. Cả hai được tải tự động từ Kaggle bằng `kagglehub` ngay trong notebook.

## Cấu trúc cuốn book

| Chương | Nội dung |
|---|---|
| [Phân tích khám phá dữ liệu bảng](01_EDA_tabular.ipynb) | Kiểm định phân phối chuẩn, tương quan Pearson và Spearman, đa cộng tuyến, ma trận thiếu, Little's MCAR test, phân loại cơ chế thiếu MCAR, MAR, MNAR |
| [Tiền xử lý dữ liệu bảng](02_preprocessing_tabular.ipynb) | Điền giá trị thiếu, phát hiện ngoại lai, chuẩn hóa, mã hóa biến phân loại, chọn và giảm chiều đặc trưng, `[Nâng cao]` xử lý mất cân bằng lớp |
| [Phân tích thống kê tập dữ liệu ảnh](04_EDA_image.ipynb) | Phân phối pixel theo kênh màu, mất cân bằng lớp, phát hiện ảnh trùng và gần trùng bằng pHash, độ sáng và độ tương phản theo lớp |
| [Tiền xử lý dữ liệu ảnh](05_preprocessing_image.ipynb) | Thay đổi kích thước (SSIM, PSNR), chuyển đổi không gian màu, chuẩn hóa (kiểm định KS), augmentation (t-SNE), `[Nâng cao]` PCA, `[Nâng cao]` phát hiện cạnh (Sobel, Prewitt, Canny, ANOVA); ablation study cho từng kỹ thuật |
| [Báo cáo: phân tích so sánh và thảo luận](report.md) | Tổng hợp và so sánh các kỹ thuật của hai phần, thảo luận điểm chung giữa hai dạng dữ liệu, hạn chế và hướng phát triển |

Số thứ tự notebook theo cấu trúc gợi ý của đề: 03 dành cho chuỗi thời gian và 06 dành cho văn bản, là hai dạng dữ liệu không được chọn trong đồ án này.

## Cách trình bày

Mỗi kỹ thuật được trình bày theo đúng yêu cầu của đề: một ô markdown giải thích lý thuyết kèm công thức, một ô code cài đặt, và một ô markdown phân tích kết quả. Các quy ước dùng chung trong cả book:

- Mức ý nghĩa $\alpha = 0.05$ và `random_state = 42`.
- Mọi kết quả số được in ra và lưu trong biến Python.
- Dữ liệu được chia trước mọi bước học từ dữ liệu: dữ liệu bảng chia train/test, dữ liệu ảnh chia theo nhóm tổn thương để ảnh của cùng một tổn thương không nằm ở cả hai phía. Các bước học từ dữ liệu chỉ `fit` trên phần train.
- Với cỡ mẫu lớn, kiểm định gần như luôn bác bỏ $H_0$, nên kết luận dựa thêm vào độ lớn hiệu ứng ($D$ của KS, Cramér's V, rank-biserial) chứ không chỉ dựa vào p-value.

## Kết quả chính

**Phần (a), dữ liệu bảng.** Các biến số đều không có phân phối chuẩn và lệch mạnh, không có cặp biến đa cộng tuyến, và dữ liệu thiếu không theo cơ chế MCAR. Pipeline cuối gồm: bỏ dòng trùng; xử lý `agent`, `company`, `country` theo nghĩa nghiệp vụ và điền `children` bằng MICE; giữ ngoại lai; Quantile (uniform); Frequency Encoding; chọn 10 đặc trưng theo độ quan trọng đặc trưng (feature importance) của Random Forest; Random Under-sampling chỉ trên tập train. Trên tập test, F1 của lớp hủy (lớp 1) đạt 0.6716 và AUC đạt 0.8863.

**Phần (b), dữ liệu ảnh.** Tập dữ liệu mất cân bằng nặng (lớp nhiều nhất gấp 58.30 lần lớp ít nhất) và có 247 ảnh thuộc 110 cụm gần trùng; sau khi loại 137 ảnh trùng còn 9,878 ảnh. Pipeline cuối gồm: resize về 32×32, chuyển sang không gian màu LAB, Z-score theo từng kênh, không dùng augmentation cho mô hình tuyến tính. F1-macro của Logistic Regression tăng từ 0.3426 lên 0.3723. Edge Density khác nhau có ý nghĩa thống kê giữa các lớp nhưng tự nó gần như không phân biệt được các lớp (F1-macro 0.1413). Các lớp vẫn chồng lấn mạnh trong không gian pixel, nên muốn cải thiện rõ hơn cần đặc trưng tốt hơn pixel.
