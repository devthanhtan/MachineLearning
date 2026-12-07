# Mô Hình Dự Báo Thời Tiết (Thuần Học Máy Truyền Thống)

Đồ án kết thúc học phần Học máy (Đề tài 08 — HUIT): **Phân loại Thời tiết Đa lớp từ ảnh** sử dụng **100% thuật toán Học máy truyền thống** (không dùng Deep Learning), có đầy đủ quy trình thực nghiệm đối chứng công bằng trên bộ dữ liệu [Multiclass Weather Dataset (Kaggle)](https://www.kaggle.com/datasets/vijaygiitk/multiclass-weather-dataset).

## Cấu trúc dự án (Tách biệt hoàn toàn Code Train & Ứng dụng Demo)

```text
DoAn/
├── link_dataset.txt             # Link tải bộ dataset gốc trên Kaggle (không nộp dataset trực tiếp)
├── 1_training_code/             # [CODE HUẤN LUYỆN & THỰC NGHIỆM]
│   ├── README_TRAIN.md          # Hướng dẫn cài đặt & chạy lại 7 giai đoạn
│   ├── requirements.txt
│   ├── src/                     # 01_eda_and_clean.py → 07_final_eval_and_package.py + features.py
│   ├── data_splits/             # File CSV chia 5-Fold & Test cố định chống rò rỉ
│   └── experiments/             # BENCHMARK_REPORT.md, DECISION_LOG.md, CSV/JSON & biểu đồ
└── 2_web_app/                   # [ỨNG DỤNG WEB DEMO ĐỘC LẬP]
    ├── README_APP.md            # Hướng dẫn cài đặt & khởi chạy ứng dụng
    ├── requirements.txt         # Thư viện gọn nhẹ cho Web App
    ├── server.py                # FastAPI Backend
    ├── features.py              # Thư viện trích đặc trưng đóng gói riêng
    ├── static/                  # Giao diện tối giản (Hỗ trợ Light/Dark, Ctrl+V, Webcam, Batch CSV)
    ├── artifacts/               # weather_ml_pipeline.joblib (0.89 MB — 200 đặc trưng) + dashboard_data.json
    └── sample_images/           # 10 ảnh mẫu kiểm thử nhanh
```

## Kết quả nổi bật (Bản rút gọn `WeightedVoting_Compact200` — 200 đặc trưng chọn lọc)
- **Giảm 71% số chiều đặc trưng** (`692 → 200` bằng `SelectKBest ANOVA`), dung lượng model đóng gói chỉ còn **`0.89 MB`**, chạy thuần CPU (`~20–40 ms/ảnh`).
- **5-Fold CV (1,119 ảnh):** Macro-F1 = **`0.9185 ± 0.0089`** (độ ổn định cao nhất).
- **Internal Test (280 ảnh):** Macro-F1 = **`0.9119`**, Accuracy = **`91.43%`**, Log-Loss = `0.2658`.
- **External `alien_test` (30 ảnh niêm phong):** Macro-F1 = **`0.8408`**, Accuracy = **`86.67%` (26/30)**, Log-Loss = **`0.2534`** (tốt nhất trong các mô hình kết hợp).

## Chạy nhanh Ứng dụng Demo
```powershell
cd 2_web_app
..\.venv\Scripts\python.exe -m uvicorn server:app --host 127.0.0.1 --port 8000
```
Mở trình duyệt tại **http://127.0.0.1:8000**.
