# Hướng Dẫn Cài Đặt & Chạy Code Huấn Luyện Mô Hình (1_training_code)

Thư mục này chứa toàn bộ mã nguồn thực nghiệm **7 giai đoạn** từ kiểm toán dữ liệu, làm sạch chống rò rỉ, trích xuất đặc trưng, chuẩn hóa/chọn lọc đặc trưng, so sánh 8 thuật toán Học máy truyền thống + 4 kiến trúc kết hợp cho đến đóng gói mô hình `.joblib`.

## 1. Chuẩn bị dữ liệu & môi trường
1. Tải bộ dữ liệu từ link trong `link_dataset.txt` (`https://www.kaggle.com/datasets/vijaygiitk/multiclass-weather-dataset`) và giải nén vào thư mục `1_training_code/multiclass-weather-dataset/dataset/`.
2. Mở terminal bên trong thư mục `1_training_code/` và cài đặt thư viện (Python 3.11):
```powershell
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
```

## 2. Thứ tự chạy 7 giai đoạn thực nghiệm
Chạy lần lượt các lệnh sau bên trong thư mục `1_training_code/`:
```powershell
.venv\Scripts\python.exe src\01_eda_and_clean.py
.venv\Scripts\python.exe src\02_clean_and_split.py
.venv\Scripts\python.exe src\03_preprocessing_and_features.py
.venv\Scripts\python.exe src\04_quality_scaling_reduction.py
.venv\Scripts\python.exe src\05_single_models_benchmark.py
.venv\Scripts\python.exe src\06_layered_ensembles_and_calibration.py
.venv\Scripts\python.exe src\07_final_eval_and_package.py
```

Ý nghĩa từng bước:
1. `src/01_eda_and_clean.py` — Kiểm toán 1,530 ảnh, phát hiện kênh màu, độ phân giải & 147 cặp trùng lặp.
2. `src/02_clean_and_split.py` — Loại 101 ảnh trùng (gồm 2 ảnh rò rỉ `alien_test`) & chia cố định `StratifiedGroupKFold` (`1,119` Dev / `280` Internal Test / `30` External `alien_test`).
3. `src/03_preprocessing_and_features.py` — Thí nghiệm đối chứng Resize, độ phân giải, 4 nhóm đặc trưng (`F1–F4`) & bố cục không gian `Sky/Ground`.
4. `src/04_quality_scaling_reduction.py` — Khử lỗi ăn gian độ nét (`gaussian_s1` + Anti-Shortcut Stress Test), `Yeo-Johnson`, giảm chiều & cân bằng lớp.
5. `src/05_single_models_benchmark.py` — So sánh công bằng 8 thuật toán thuộc 6 họ (cùng 15 vòng tối ưu Optuna trên 5-Fold CV).
6. `src/06_layered_ensembles_and_calibration.py` — Hiệu chỉnh xác suất & so sánh 4 kiến trúc kết hợp nhiều mô hình theo tầng.
7. `src/07_final_eval_and_package.py` — Đánh giá cuối trên `Internal Test` & `alien_test`, kiểm định thống kê, rút gọn xuống **200 đặc trưng chọn lọc (`SelectKBest ANOVA`)** và xuất `weather_ml_pipeline.joblib` (`0.89 MB`).

## 3. Kết quả đã ghi nhận sẵn
- Bảng tổng hợp toàn bộ chỉ số: `experiments/BENCHMARK_REPORT.md`
- Nhật ký giải thích logic chọn/loại từng bước: `experiments/DECISION_LOG.md`
- Toàn bộ log CSV/JSON và biểu đồ PNG nằm trong `experiments/`.
