# Báo cáo: phân tích so sánh và thảo luận

Chương này tổng hợp kết quả của bốn notebook, so sánh các kỹ thuật tiền xử lý với nhau và thảo luận những điểm chung giữa hai dạng dữ liệu. Chi tiết về lý thuyết, cài đặt và từng kết quả nằm trong các chương tương ứng.

## 1. Tóm tắt

Phần (a) dùng tập Hotel Booking Demand (119,390 đơn đặt phòng, nhãn `is_canceled`). Pipeline cuối gồm bỏ dòng trùng, xử lý giá trị thiếu theo nghĩa nghiệp vụ, giữ ngoại lai, Quantile (uniform), Frequency Encoding, chọn 10 đặc trưng theo độ quan trọng đặc trưng (feature importance) của Random Forest và Random Under-sampling trên tập train. Trên tập test, F1 của lớp hủy (lớp 1) đạt 0.6716 và AUC đạt 0.8863.

Phần (b) dùng tập HAM10000 (10,015 ảnh soi da, 7 lớp). Pipeline cuối gồm loại ảnh gần trùng, chia dữ liệu theo nhóm tổn thương, resize về 32×32, chuyển sang LAB và Z-score theo từng kênh. F1-macro của mô hình PCA + Logistic Regression tăng từ 0.3426 lên 0.3723. Phần `[Nâng cao]` phát hiện cạnh cho thấy Edge Density khác nhau có ý nghĩa thống kê giữa các lớp nhưng tự nó gần như không phân biệt được các lớp.

Kết luận chung: các bước có tác động lớn nhất là những bước thay đổi **thông tin** mà mô hình nhận được (loại dữ liệu trùng, mã hóa biến nhiều nhóm, chọn đặc trưng, giữ thông tin màu), còn các bước chỉ thay đổi **thang đo** có tác dụng hay không tùy vào mô hình đánh giá.

## 2. Phần (a): Dữ liệu bảng

### 2.1. Từ phân tích khám phá đến lựa chọn tiền xử lý

| Phát hiện ở [notebook 01](01_EDA_tabular.ipynb) | Đề xuất | Kiểm chứng ở [notebook 02](02_preprocessing_tabular.ipynb) |
|---|---|---|
| Cả 13 biến số bác bỏ phân phối chuẩn; 10/13 biến có độ lệch (skewness) với $\lvert\text{skewness}\rvert > 1.5$ | Không dùng riêng `StandardScaler`; dùng Yeo-Johnson rồi `RobustScaler` cho biến lệch nặng | Với Logistic Regression, Quantile (uniform) đạt F1 cao nhất (0.3440), Yeo-Johnson + Robust đạt 0.3400, hai cách nằm trong một độ lệch chuẩn của nhau; Min-Max kém nhất (0.2113) |
| Không có cặp biến số nào có $\lvert r \rvert > 0.9$ (0/78 cặp) | Không cần loại hay gộp biến số | Đa cộng tuyến chỉ phát sinh sau khi mã hóa: One-Hot có 7 cột VIF > 10, lớn nhất 113.67 |
| Little's MCAR test theo mẫu hình thiếu bác bỏ MCAR ($d^2$ = 24770.12, p hoán vị = 0.0050); `company`, `agent` thiếu theo nghĩa nghiệp vụ (MNAR), `country` thiếu theo MAR, `children` chỉ thiếu 4 dòng | Giữ thông tin "không có" bằng cờ hoặc nhãn riêng, không điền bằng thống kê | `has_company`, `agent` = `none`, `country` = `Unknown`; MICE có RMSE chuẩn hóa thấp nhất (0.9457) nhưng chỉ áp dụng cho 4 ô thiếu thật |
| Biến lệch mạnh và tập trung ở giá trị 0 | Cẩn trọng với phương pháp giả định phân phối | Z-score gắn 17.91% số dòng là ngoại lai; IQR gắn 47.60% vì 7/12 cột có IQR bằng 0 |

Các đề xuất của notebook 01 nhìn chung được xác nhận, nhưng notebook 02 cho thấy hai điều mà phân tích khám phá không thấy được: đa cộng tuyến xuất hiện **sau** bước mã hóa, và lựa chọn chuẩn hóa chỉ có ý nghĩa với mô hình nhạy với thang đo.

### 2.2. So sánh các kỹ thuật theo từng bước

| Bước | Phương pháp so sánh | Thước đo | Kết quả chính | Lựa chọn |
|---|---|---|---|---|
| Điền giá trị thiếu | Mean, median, mode, k-NN ($k$ = 3, 5, 10), MICE | RMSE chuẩn hóa trên 10% ô thiếu nhân tạo | MICE 0.9457, mean 1.0061, k-NN $k=3$ kém nhất trong nhóm k-NN (1.1335), mode 1.2640 | MICE |
| Phát hiện ngoại lai | IQR, Z-score, Isolation Forest, LOF, DBSCAN | Tỉ lệ phát hiện, Jaccard, KS, F1 khi loại | Jaccard giữa LOF và các phương pháp khác chỉ 0.02–0.16; loại ngoại lai làm F1 giảm từ 0.6442 xuống 0.6399 ($p = 0.0687$) | Giữ ngoại lai |
| Chuẩn hóa | Min-Max, Z-score, Robust, Quantile (uniform, normal) | Levene's test, violin plot, F1 của Logistic Regression | Ba phương pháp tuyến tính cho cùng kết quả Levene giữa hai lớp; Quantile (uniform) có F1 cao nhất | Quantile (uniform) |
| Mã hóa | One-Hot, Ordinal, Target Encoding (CV), Binary, Frequency | VIF, F1 | Chỉ One-Hot có VIF > 10; Target CV + Frequency (0.6157), Target CV (0.6119) và Frequency (0.6112) ngang nhau trong một độ lệch chuẩn | Frequency |
| Chọn đặc trưng | ANOVA + Chi-square, Mutual Information, độ quan trọng của Random Forest và Gradient Boosting, RFE | F1 5-fold theo số đặc trưng $k$ | Ở $k = 10$, bốn phương pháp đạt ngưỡng một độ lệch chuẩn; Random Forest cao nhất (0.6442), cao hơn dùng cả 23 đặc trưng (0.6112) | Random Forest, $k = 10$ |
| Mất cân bằng lớp | SMOTE, ADASYN, Random Under-sampling | Precision, Recall, F1, F1-macro, AUC trên test | F1 lớp hủy tăng từ 0.6412 lên 0.6716 (Random Under-sampling) nhưng F1-macro giảm từ 0.7623 xuống 0.7438; AUC gần như không đổi (0.8832–0.8872) | Random Under-sampling |

### 2.3. Thảo luận

**Bước nào thực sự làm thay đổi kết quả.** Các bước tác động lên F1 theo mức độ rất khác nhau:

- **Lớn:** chọn đặc trưng tăng F1 từ 0.6112 lên 0.6442 khi giảm từ 23 xuống 10 đặc trưng, tức các cột yếu làm giảm hiệu năng. Biến phân loại nhiều nhóm (`agent`, `country`) mang nhiều thông tin: dùng các biến số cùng hai biến này (Frequency Encoding) cho F1 0.6234, trong khi dùng các biến số cùng các biến ít nhóm chỉ đạt khoảng 0.54.
- **Có tác động nhưng là đánh đổi:** resampling tăng Recall của lớp hủy từ 0.57 lên 0.87–0.91 và giảm Precision từ 0.73 xuống 0.51–0.55, trong khi AUC gần như không đổi. Resampling vì vậy không làm mô hình xếp hạng tốt hơn, mà chủ yếu dịch ngưỡng quyết định về phía lớp hủy. Lựa chọn cuối phụ thuộc chi phí của từng loại sai, mà dữ liệu không cung cấp.
- **Không đáng kể:** loại ngoại lai không giúp ích; điền giá trị thiếu chỉ ảnh hưởng 4 ô; chuẩn hóa không ảnh hưởng đến Random Forest vì cây chỉ dựa vào thứ tự giá trị. Riêng với Logistic Regression, chuẩn hóa tạo chênh lệch rất lớn (F1 từ 0.2113 với Min-Max lên 0.3440 với Quantile).

**Các bước có thể tương tác với nhau.** Target Encoding với cross-validation mã hóa mỗi phần của tập train bằng các phần còn lại, nên một nhóm nhận tới 5 giá trị trên train, còn tập test nhận một giá trị không trùng giá trị nào trên train. SMOTE nội suy giữa các mẫu lớp hủy nên có thể lấp đúng các khoảng trống này bằng mẫu tổng hợp, khiến mô hình học nhầm rằng giá trị nằm trong khoảng trống là đơn hủy. Vì vậy notebook 02 (mục 4.3) đặt quy tắc chọn: trong các cấu hình mã hóa ngang nhau, ưu tiên cấu hình không dùng nhãn. Ví dụ này cho thấy đánh giá từng bước riêng lẻ có thể bỏ sót lỗi chỉ xuất hiện khi ghép các bước lại.

**Kết luận phụ thuộc vào mô hình đánh giá.** Mọi lựa chọn từ mục mã hóa trở đi được đo bằng một Random Forest cố định, nên là tốt nhất với mô hình này. Bảng chọn đặc trưng cho thấy rõ điều đó: ở $k = 5$, RFE (dựa trên Logistic Regression) chỉ đạt F1 0.1558, trong khi độ quan trọng của Random Forest đạt 0.6259, vì RFE chọn những cột phù hợp với mô hình tuyến tính.

**Ý nghĩa thống kê và độ lớn hiệu ứng.** Với khoảng 70,000 dòng, hầu hết kiểm định đều có $p < 0.05$. Loại 5% ngoại lai bằng Isolation Forest làm 7/12 cột có $p < 0.05$ theo KS, nhưng $D$ lớn nhất chỉ 0.0215; cả 9 biến phân loại liên hệ có ý nghĩa với nhãn, nhưng Cramér's V của `hotel`, `meal`, `reserved_room_type` dưới 0.08. Các kết luận vì vậy dựa vào độ lớn hiệu ứng thay vì chỉ dựa vào p-value.

## 3. Phần (b): Dữ liệu ảnh

### 3.1. Từ phân tích thống kê đến lựa chọn tiền xử lý

| Phát hiện ở [notebook 04](04_EDA_image.ipynb) | Lựa chọn ở [notebook 05](05_preprocessing_image.ipynb) | Kết quả |
|---|---|---|
| Kênh R sáng hơn hẳn G, B; ba kênh có phân phối khác nhau | So sánh Z-score toàn tập với Z-score theo kênh | Z-score theo kênh chỉ có tác dụng trên LAB, nơi độ lệch chuẩn của $L$ (33.67) gấp khoảng 3 lần $a$, $b$ |
| Màu khác nhau giữa các lớp (ví dụ `vasc` có tương phản kênh G cao nhất) | So sánh RGB, Grayscale, HSV, LAB | Grayscale kém nhất (F1 0.2283), LAB tốt nhất (0.3723): thông tin màu có giá trị phân biệt |
| Mất cân bằng nặng: lớp nhiều nhất gấp 58.30 lần lớp ít nhất | F1-macro, `class_weight="balanced"`, chia phân tầng | Mốc luôn đoán `nv` có accuracy 0.6682 nhưng F1-macro chỉ 0.1144 |
| pHash đơn thuần không đủ đặc hiệu trên ảnh soi da; kết hợp pHash với tương quan chuẩn hóa (NCC) trên ảnh lọc thông cao tìm được 247 ảnh thuộc 110 cụm gần trùng; 44.94% ảnh thuộc tổn thương có nhiều ảnh | Loại 137 ảnh trùng, chia theo nhóm tổn thương (`StratifiedGroupKFold`) | Không có nhóm nào xuất hiện ở cả train và validation trong 5 fold |
| Độ sáng, độ tương phản khác nhau có ý nghĩa giữa các lớp (13/14 kiểm định) nhưng $D$ lớn nhất chỉ 0.353 | Không dùng đặc trưng toàn cục làm căn cứ chính | Phù hợp với kết quả PCA: các lớp chồng lấn mạnh trong không gian pixel |

### 3.2. Tổng hợp ablation study

Mô hình đánh giá là PCA 50 thành phần + Logistic Regression, F1-macro trung bình qua 5 fold; riêng dòng phát hiện cạnh dùng Logistic Regression trực tiếp trên 6 đặc trưng Edge Density:

| Kỹ thuật | Cấu hình | F1-macro | Nhận xét |
|---|---|---|---|
| Mốc trước tiền xử lý | RGB, 32×32, không chuẩn hóa | 0.3426 ± 0.0058 | Logistic Regression chưa hội tụ sau 2,000 vòng |
| Kích thước | 16×16 / 32×32 / 64×64 | 0.3455 / 0.3459 / 0.3474 | Không phân biệt được; chọn 32×32 |
| Không gian màu | RGB / Grayscale / HSV / LAB | 0.3459 / 0.2283 / 0.3096 / 0.3723 | LAB tốt nhất |
| Chuẩn hóa (trên LAB) | Không chuẩn hóa / Min-Max [0, 1] / Min-Max [−1, 1] / Z-score toàn tập | 0.3439 / 0.3448 / 0.3444 / 0.3435 | Như nhau; chỉ khác số vòng lặp để hội tụ |
| | Z-score theo kênh | 0.3723 ± 0.0118 | Phương pháp duy nhất cải thiện rõ |
| Augmentation | Không / có (train gấp đôi) | 0.3723 / 0.3695 | Không cải thiện |
| **Pipeline cuối** | LAB, 32×32, Z-score theo kênh, không augmentation | **0.3723 ± 0.0118** | Tăng 0.0297 so với mốc |
| `[Nâng cao]` Phát hiện cạnh | Chỉ dùng Edge Density của 6 cấu hình Sobel, Prewitt, Canny | 0.1413 ± 0.0103 | Gần mốc luôn đoán `nv` (0.1144); không đưa vào pipeline |

### 3.3. Thảo luận

**Giữ được nhiều thông tin không đồng nghĩa với phân biệt lớp tốt hơn.** Các thước đo mức giữ thông tin đều không dự báo được hiệu năng:
- SSIM tăng từ 0.817 (16×16) lên 0.946 (256×256) và PSNR tăng từ 30.85 dB lên 40.68 dB, nhưng F1 ở 16, 32 và 64 gần như bằng nhau.
- Grayscale có phương sai giải thích bởi 50 thành phần PCA cao nhất (95.71%) nhưng F1 thấp nhất.

Lý do là mô hình chỉ nhìn ảnh qua 50 thành phần chính đầu tiên, vốn là các mẫu trơn như tông màu, độ sáng chung, đốm tối ở giữa. Các mẫu này đã có đủ ở ảnh nhỏ, còn chi tiết nhỏ mà ảnh lớn giữ được nằm ở các thành phần bị PCA bỏ đi.

**Tác dụng đến từ sự kết hợp của hai kỹ thuật.** LAB không chuẩn hóa (0.3439) không tốt hơn RGB, và Z-score theo kênh trên RGB (0.3459) cũng không tốt hơn RGB không chuẩn hóa (0.3426). Chỉ khi kết hợp, F1 mới tăng lên 0.3723: trong LAB, kênh $L$ có độ lệch chuẩn lớn gấp khoảng 3 lần hai kênh màu, nên Z-score theo kênh mới cân bằng lại được trọng số giữa độ sáng và màu. Với RGB, ba kênh vốn có độ lệch chuẩn gần nhau nên chuẩn hóa theo kênh không thay đổi gì. Đây cũng là giới hạn của ablation thay đổi từng yếu tố: tương tác chỉ thấy được khi thử kết hợp.

**Chuẩn hóa dùng chung tham số chỉ ảnh hưởng đến tối ưu.** Ba phương pháp dùng chung $a$, $b$ cho mọi kênh có F1 như nhau, nhưng giảm số vòng lặp của Logistic Regression từ 2,000 vòng (vẫn chưa hội tụ) khi không chuẩn hóa xuống còn 100–390 vòng. Kiểm định KS cho thấy cùng ý: KS giữa trước và sau chuẩn hóa luôn bác bỏ $H_0$ vì giá trị bị dời và co giãn, còn KS giữa các kênh không đổi với ba phương pháp này, và chỉ giảm (0.4230, 0.6504, 0.5202 xuống 0.1680, 0.1346, 0.0794) với Z-score theo kênh.

**Augmentation giữ nguyên phân phối nhưng không giúp mô hình tuyến tính.** Trên t-SNE chung của ảnh gốc và ảnh augment, hai tập trộn lẫn hoàn toàn (silhouette 0.0007), và KS không phát hiện khác biệt về độ sáng ($p = 0.68$) hay độ tương phản ($p = 0.23$). Tuy vậy F1 không tăng, vì lật và xoay gần như không thay đổi hình chiếu của ảnh lên các thành phần chính trơn và gần đối xứng tròn.

**Hướng có phương sai lớn nhất phản ánh nguồn ảnh.** Phương sai tập trung rất mạnh: 21, 63 và 481 thành phần trên 3,072 chiều giải thích lần lượt 90%, 95% và 99% phương sai. Thành phần chính đầu tiên tách ảnh `nv` loại `follow_up` (ảnh chụp theo dõi định kỳ) khỏi mọi ảnh còn lại ($D = 0.8799$), kể cả ảnh `nv` có nguồn khác. Phần tách được của `nv` trên hình vì vậy đến từ điều kiện chụp chứ không phải từ đặc điểm bệnh; silhouette theo lớp âm (−0.0349) cho thấy các lớp gần như không tách biệt trong không gian pixel.

**Thông tin cạnh khác nhau giữa các lớp nhưng không đủ để phân biệt.** Sau khi làm mờ Gauss và đưa hai kernel về cùng đơn vị, Sobel và Prewitt cho Edge Density gần như trùng nhau (chênh dưới 0.13 điểm phần trăm), còn Canny cho Edge Density thấp hơn hẳn vì làm mỏng cạnh còn 1 pixel. Edge Density phụ thuộc mạnh vào ngưỡng, nên chỉ so sánh được giữa các lớp trong cùng một cấu hình. ANOVA một chiều trên 7,468 nhóm tổn thương bác bỏ $H_0$ ở cả 6 cấu hình, nhưng $\eta^2$ cao nhất chỉ 0.123, và Logistic Regression chỉ dùng Edge Density đạt F1-macro 0.1413, gần mốc luôn đoán `nv`. Kết quả này lặp lại điều đã thấy với độ sáng và độ tương phản ở notebook 04: khác biệt có ý nghĩa thống kê nhưng nhỏ. Edge Density gộp cạnh của cả khung hình thành một con số, nên trộn viền tổn thương với vạch thước đo và viền ống soi, và mất thông tin về vị trí, hình dạng của cạnh.

## 4. So sánh hai dạng dữ liệu

| Vấn đề | Dữ liệu bảng | Dữ liệu ảnh | Nhận xét |
|---|---|---|---|
| Dữ liệu trùng và rò rỉ | 31,994 dòng trùng hoàn toàn (26.8%), bỏ trước khi chia train/test | 137 ảnh gần trùng được loại; ảnh cùng tổn thương được giữ cùng một phía khi chia | Cùng một vấn đề: bản ghi giống nhau nằm ở cả hai phía làm điểm đánh giá cao giả. Dữ liệu bảng chỉ cần so khớp chính xác, dữ liệu ảnh cần pHash và tương quan chuẩn hóa |
| Mất cân bằng lớp | Nhẹ (gấp 2.64 lần); so sánh SMOTE, ADASYN, Random Under-sampling chỉ trên train | Nặng (gấp 58.30 lần); dùng `class_weight="balanced"` và F1-macro | Cả hai không dùng accuracy làm thước đo chính, và không thay đổi tỉ lệ lớp của tập dùng để đánh giá |
| Chuẩn hóa | Không ảnh hưởng đến Random Forest, nên đánh giá bằng Logistic Regression | Ảnh hưởng đến PCA + Logistic Regression khi thay đổi trọng số tương đối giữa các kênh | Tác dụng của chuẩn hóa phụ thuộc vào mô hình và vào việc nó có đổi tỉ lệ giữa các chiều hay không |
| Kiểm định trên mẫu lớn | Khoảng 70,000 dòng | Hàng triệu pixel; KS dùng mẫu 5,000 vị trí pixel, KS và ANOVA theo lớp dùng nhóm tổn thương làm đơn vị quan sát | Cả hai đọc độ lớn hiệu ứng ($D$, $W$, Cramér's V, $\eta^2$) và chú ý giả định quan sát độc lập |
| Trực quan hóa 2D | Silhouette theo nhãn: PCA −0.022, t-SNE 0.048 | Silhouette theo lớp: PCA −0.0349, t-SNE −0.0791 | Cả hai không tách lớp trên 2D, nhưng mô hình bảng vẫn đạt AUC 0.89 trong không gian đầy đủ; 2D chỉ là hình chiếu mất nhiều thông tin |
| Cách đánh giá | Random Forest cố định, 5-fold phân tầng | PCA + Logistic Regression cố định, 5-fold phân tầng theo nhóm | Giữ mô hình cố định để chênh lệch phản ánh tác động của tiền xử lý; các cấu hình chênh nhau dưới một độ lệch chuẩn được xem là ngang nhau |

## 5. Hạn chế và hướng phát triển

- **Đánh giá từng bước lần lượt:** mỗi bước được chọn khi cố định các bước trước, không thử mọi tổ hợp. Tương tác giữa LAB và Z-score theo kênh, cùng rủi ro khi ghép Target Encoding với SMOTE ở mục 2.3, cho thấy cách làm này có thể bỏ sót kết hợp tốt hơn hoặc lỗi chỉ xuất hiện khi ghép bước.
- **Một mô hình đánh giá cho mỗi phần, siêu tham số cố định:** kết luận đúng với Random Forest và PCA + Logistic Regression, chưa chắc đúng với mô hình khác.
- **Độ tin cậy của ước lượng:** dữ liệu bảng dùng một lần chia train/test; độ lệch chuẩn qua 5 fold có sai số lớn.
- **Thay đổi bài toán khi bỏ dòng trùng:** tỉ lệ hủy giảm từ 0.370 xuống 0.275, nên kết quả không so sánh trực tiếp được với các nghiên cứu trên dữ liệu chưa bỏ trùng.
- **Mô hình trên pixel:** F1-macro của phần ảnh vẫn thấp (0.37). Hướng phát triển là đặc trưng tốt hơn pixel, ví dụ kết cấu, hình dạng tổn thương hoặc CNN; với CNN, kết quả SSIM gợi ý dùng ảnh từ 128×128 và augmentation có nhiều khả năng giúp ích hơn.
- **Đặc trưng cạnh còn thô:** Edge Density là một con số cho cả ảnh. Đặc trưng cạnh cục bộ hơn, ví dụ chỉ tính trong vùng tổn thương hoặc đo độ không đều của viền, có thể phân biệt các lớp tốt hơn.

## 6. Kết luận

Tiền xử lý có tác dụng rõ nhất khi nó thay đổi thông tin đi vào mô hình: loại dữ liệu trùng để đánh giá không bị thổi phồng, giữ thông tin màu và cân bằng trọng số giữa các kênh ảnh, mã hóa hợp lý biến nhiều nhóm và bỏ các đặc trưng yếu. Các bước chỉ thay đổi thang đo hoặc tỉ lệ lớp có tác dụng tùy theo mô hình và mục tiêu, nên cần được kiểm chứng bằng chính mô hình sẽ dùng thay vì áp dụng theo quy tắc chung. Trong cả hai phần, kiểm định thống kê giúp mô tả dữ liệu và kiểm tra giả định, còn quyết định cuối dựa trên độ lớn hiệu ứng và hiệu năng đo bằng cross-validation: Edge Density là ví dụ rõ nhất, khác biệt có ý nghĩa thống kê ở mọi cấu hình nhưng gần như không giúp phân biệt lớp.
