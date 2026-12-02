# Đồ án Tiền xử lý dữ liệu

- **Sinh viên:** Họ và tên sinh viên
- **MSSV:** 24127549
- **Book đã xuất bản:** https://mituleefam.github.io/24127549/

Đồ án phân tích thống kê, thiết kế pipeline tiền xử lý và đánh giá định lượng tác động của từng kỹ thuật trên hai dạng dữ liệu: dữ liệu dạng bảng (Phần a) và dữ liệu ảnh số (Phần b). Toàn bộ nội dung được trình bày thành một Jupyter Book, nguồn nằm trong thư mục `book/`.

## Dữ liệu

| Phần | Tập dữ liệu | Mô tả | Link |
|---|---|---|---|
| (a) Dữ liệu bảng | Hotel Booking Demand | 119,390 đơn đặt phòng của hai khách sạn tại Bồ Đào Nha, 32 cột gồm thuộc tính số và phân loại, nhãn `is_canceled` (đơn có bị hủy hay không) | https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand |
| (b) Dữ liệu ảnh số | HAM10000 | 10,015 ảnh soi da màu kích thước 600×450, 7 lớp chẩn đoán (`dx`), kèm metadata về tổn thương | https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000 |

Dữ liệu thô không được đưa vào repository. Notebook tự tải dữ liệu từ Kaggle bằng `kagglehub` ở lần chạy đầu tiên; `kagglehub` lưu bản tải về trong thư mục cache riêng nên các lần sau không tải lại. Nếu đã có sẵn dữ liệu, có thể đặt vào repository để notebook dùng trực tiếp:

- Hotel Booking Demand: `data/kaggle/input/datasets/jessemostipak/hotel-booking-demand/hotel_bookings.csv`
- HAM10000: `data/HAM10000/` hoặc `data/raw/HAM10000/` (gồm `HAM10000_metadata.csv` và hai thư mục `HAM10000_images_part_*`)

Thư mục `data/processed/` chứa kết quả trung gian và được đưa vào repository:

- `ham10000_index.csv`: chỉ mục ảnh do notebook 04 tạo ra (nhóm tổn thương, cờ `keep` sau khi loại ảnh gần trùng), là đầu vào của notebook 05.
- `ham10000_32x32.npz`: ảnh đã resize do notebook 05 lưu lại.

## Cấu trúc repository

```
24127549/
├── README.md
├── requirements.txt                  # version cụ thể của các thư viện
├── book/                             # nguồn của Jupyter Book
│   ├── myst.yml                      # cấu hình và mục lục của book
│   ├── index.md                      # trang mở đầu
│   ├── 01_EDA_tabular.ipynb          # Phần (a): phân tích khám phá dữ liệu bảng
│   ├── 02_preprocessing_tabular.ipynb  # Phần (a): tiền xử lý dữ liệu bảng
│   ├── 04_EDA_image.ipynb            # Phần (b): phân tích thống kê dữ liệu ảnh
│   └── 05_preprocessing_image.ipynb  # Phần (b): tiền xử lý dữ liệu ảnh
└── data/
    ├── raw/                          # dữ liệu thô (không đưa lên repository)
    └── processed/                    # kết quả trung gian
```

## Cài đặt môi trường

Yêu cầu Python 3.13 và Node.js (Jupyter Book 2 dùng Node.js để dựng trang web).

```bash
git clone https://github.com/mituleefam/24127549.git
cd 24127549
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux, macOS: source .venv/bin/activate
pip install -r requirements.txt
```

## Chạy notebook

Mở notebook trong `book/` bằng VS Code (extension Jupyter) hoặc JupyterLab, rồi chạy toàn bộ các ô theo thứ tự:

1. `01_EDA_tabular.ipynb`
2. `02_preprocessing_tabular.ipynb`
3. `04_EDA_image.ipynb`
4. `05_preprocessing_image.ipynb`

Notebook 05 dùng file `data/processed/ham10000_index.csv` do notebook 04 tạo ra. Notebook 02 và 05 chạy lâu nhất, lần lượt khoảng 1 giờ và 25 phút trên máy cá nhân.

## Build book

Book hiển thị output đã lưu sẵn trong từng notebook, không chạy lại notebook khi build. Vì vậy cần chạy lại notebook trước khi build nếu có thay đổi code.

```bash
cd book
python -m jupyter book build --html   # kết quả nằm trong book/_build/html
python -m jupyter book start          # xem trước book tại máy
```

## Tài nguyên ngoài

- Hotel Booking Demand trên Kaggle: https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand
- HAM10000 trên Kaggle: https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000
- Jupyter Book: https://jupyterbook.org
