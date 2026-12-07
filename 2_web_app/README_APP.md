# Hướng Dẫn Cài Đặt & Chạy Ứng Dụng Minh Họa (2_web_app)

Thư mục này là **ứng dụng Web Demo độc lập** — sử dụng trực tiếp mô hình Học máy truyền thống đã huấn luyện và rút gọn xuống **200 đặc trưng chọn lọc** (`artifacts/weather_ml_pipeline.joblib`, chỉ **0.89 MB**, chạy thuần CPU, không dùng Deep Learning và không cần tải lại bộ dataset gốc).

## 1. Cài đặt môi trường (Python 3.11)
Mở terminal bên trong thư mục `2_web_app/`:

```powershell
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
```

## 2. Khởi chạy ứng dụng
```powershell
.venv\Scripts\python.exe -m uvicorn server:app --host 127.0.0.1 --port 8000
```

Sau đó mở trình duyệt tại: **http://127.0.0.1:8000**

## 3. Các chức năng chính của ứng dụng
- **Tab 1 — Nhận diện trực tiếp:** Kéo-thả ảnh, chọn tệp, dán nhanh bằng `Ctrl + V`, chụp từ `Webcam`, hoặc bấm chọn 10 ảnh mẫu có sẵn → hiển thị kết quả thời tiết, khuyến nghị an toàn/tầm nhìn thực tế, xác suất 5 lớp, lịch sử phiên và mục mở rộng xem 3 ảnh trích đặc trưng + phân rã mô hình kết hợp + Top 5 đặc trưng vật lý.
- **Tab 2 — Bảng thực nghiệm:** Trình bày toàn bộ bảng đối chiếu công bằng giữa các thuật toán, chứng minh chống ăn gian độ nét và ma trận nhầm lẫn.
