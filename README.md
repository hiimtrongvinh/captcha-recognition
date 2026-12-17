# Nhận Dạng CAPTCHA Bằng CRNN & CTC Loss

Ứng dụng nhận dạng chuỗi ký tự CAPTCHA (5 ký tự chữ và số) sử dụng kiến trúc **CRNN (CNN + Bidirectional LSTM)** kết hợp hàm mất mát **CTC Loss** trên TensorFlow/Keras, đi kèm giao diện desktop **Tkinter** hỗ trợ đánh giá độ chính xác hàng loạt và lọc các ảnh dự đoán sai.

---

## Tính năng chính

- **Mô hình CRNN-CTC**: Đọc trực tiếp chuỗi ký tự từ ảnh CAPTCHA kích thước `200 × 50` mà không cần bước tách từng ký tự (character segmentation).
- **Giao diện desktop (Tkinter)**:
  - Chọn thư mục ảnh cần nhận dạng (có sẵn thư mục `samples/` gồm 12 ảnh mẫu để chạy thử ngay).
  - Duyệt ảnh trực quan (`Trước`, `Sau`, hoặc nhảy tới số thứ tự bất kỳ).
  - Chạy suy luận toàn bộ thư mục trên luồng nền (không treo giao diện), tự động đối chiếu với nhãn từ tên file.
  - Thống kê độ chính xác, tổng thời gian xử lý, thời gian trung bình/ảnh và nút **Xem ảnh sai** để rà soát lỗi nhanh.

---

## Kiến trúc mô hình & Kết quả

- **Tập ký tự (19 ký tự + 1 CTC blank)**: `2, 3, 4, 5, 6, 7, 8, b, c, d, e, f, g, m, n, p, w, x, y`.
- **Tiền xử lý**: Đọc ảnh mức xám (grayscale), chuẩn hóa về `[0, 1]`, resize `(200, 50)` và chuyển trục thành `(200, 50, 1)` theo chiều thời gian (width).
- **Mạng nơ-ron (`ocr_model_v1`)**:
  - 2 khối `Conv2D` (`32` và `64` filters, `3×3`, ReLU) + `MaxPooling2D(2×2)`.
  - `Reshape((50, 768))` → `Dense(64, ReLU)` → `Dropout(0.2)`.
  - 2 lớp `Bidirectional(LSTM)` (`128` và `64` units, `dropout=0.25`).
  - `Dense(softmax)` + `CTCLayer` (tối ưu bằng `Adam`, giải mã suy luận bằng **CTC Greedy Decoder**).
- **Huấn luyện & Đánh giá** (xem chi tiết trong [train_captcha_ocr.ipynb](notebooks/train_captcha_ocr.ipynb)):
  - Chia dữ liệu cố định (`random_state=42`): **800 ảnh train** / **240 ảnh test**.
  - `EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True)`, dừng ở epoch **76/100** (best `val_loss = 1.0924`).
  - **Độ chính xác trên tập Train (800 ảnh)**: **99.75%**
  - **Độ chính xác trên tập Test (240 ảnh)**: **99.17%** (238/240 ảnh)

### Cải tiến sau báo cáo gốc

Trong phiên bản báo cáo đồ án ban đầu ([Report.pdf](docs/Report.pdf) & [Slide.pdf](docs/Slide.pdf)), bước suy luận trên ứng dụng desktop áp dụng thêm `cv2.bilateralFilter` và phân ngưỡng Otsu (`THRESH_OTSU`), trong khi mô hình khi huấn luyện lại học trên ảnh xám chuẩn hóa `[0, 1]` không qua nhị phân hóa. Sự khác biệt tiền xử lý này (*train-serving skew*) làm giảm độ chính xác khi kiểm thử thực tế.

Sau khi chuẩn hóa lại mã nguồn và đồng bộ tiền xử lý khớp hoàn toàn với pipeline huấn luyện, kết quả trên đúng tập **240 ảnh test** được cải thiện rõ rệt:

| Phiên bản | Tiền xử lý khi suy luận | Số ảnh đúng / 240 | Độ chính xác |
| :--- | :--- | :---: | :---: |
| Báo cáo gốc (`docs/Report.pdf`) | Grayscale + `bilateralFilter` + Otsu | 221 / 240 | 92.08% |
| Bản chuẩn hóa hiện tại (`src/predictor.py`) | Grayscale chuẩn hóa `[0, 1]` (khớp lúc train) | **238 / 240** | **99.17%** |

---

## Cấu trúc thư mục

```text
├── main.py                              # Điểm khởi chạy ứng dụng Tkinter
├── requirements.txt                     # Danh sách thư viện cần thiết
├── src/
│   ├── __init__.py
│   ├── predictor.py                     # Tiền xử lý ảnh, tải model và giải mã CTC
│   └── app.py                           # Giao diện người dùng Tkinter
├── models/
│   ├── captcha_ocr_prediction_model.keras   # Mô hình suy luận (dùng cho app)
│   └── captcha_ocr_full_model.keras         # Mô hình đầy đủ kèm CTCLayer
├── notebooks/
│   └── train_captcha_ocr.ipynb          # Notebook huấn luyện trên Google Colab
├── docs/
│   ├── Report.pdf                       # Báo cáo chi tiết dự án
│   └── Slide.pdf                        # Slide trình bày
└── samples/                             # 12 ảnh mẫu để chạy thử nhanh
```

---

## Cài đặt & Chạy thử

1. **Clone repository và tạo môi trường ảo**:
   ```bash
   git clone https://github.com/hiimtrongvinh/captcha-recognition.git
   cd captcha-recognition
   python -m venv .venv
   ```

2. **Kích hoạt môi trường ảo và cài thư viện**:
   - Windows (PowerShell):
     ```powershell
     .\.venv\Scripts\Activate.ps1
     pip install -r requirements.txt
     ```
   - Linux / macOS:
     ```bash
     source .venv/bin/activate
     pip install -r requirements.txt
     ```

3. **Chạy ứng dụng**:
   ```bash
   python main.py
   ```
   Bấm **Chọn thư mục ảnh** → chọn thư mục `samples/` (hoặc thư mục chứa ảnh CAPTCHA có tên file là nhãn) → bấm **Xử lý**.

---

## Nguồn dữ liệu & Tài liệu tham khảo

- **Dataset**: [CAPTCHA Images (v2) trên Kaggle](https://www.kaggle.com/datasets/fournierp/captcha-version-2-images) — gồm 1.040 ảnh PNG (`200×50`), nguồn gốc từ nghiên cứu *Wilhelmy, Rodrigo & Rosas, Horacio (2013)*.
- **Tham khảo kiến trúc huấn luyện**: [Keras Official Example — OCR model for reading Captchas](https://keras.io/examples/vision/captcha_ocr/) (tác giả *Aakash Kumar Nain*).

---

## Giấy phép

Dự án được phát hành theo giấy phép [MIT](LICENSE).
