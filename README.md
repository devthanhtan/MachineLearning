# Multiclass Weather Classification (Pure Classical Machine Learning)

Đồ án môn Học máy (Đề tài 08 — HUIT): **Phân loại Thời tiết Đa lớp** sử dụng **100% thuật toán Học máy truyền thống** (không dùng Deep Learning), tuân thủ quy trình thực nghiệm đối chứng công bằng trên bộ dữ liệu [Multiclass Weather Dataset (Kaggle)](https://www.kaggle.com/datasets/vijaygiitk/multiclass-weather-dataset).

## Điểm nổi bật của quy trình
- **Kiểm toán & làm sạch dữ liệu chống rò rỉ (GĐ 1–2):** Phát hiện và loại bỏ `101` ảnh trùng lặp (`99` trùng tuyệt đối/`pHash=0` + `2` ảnh rò rỉ trực tiếp sang `alien_test`), gom `28` cụm gần trùng bằng `StratifiedGroupKFold` (`1,119` Dev 5-Fold / `280` Internal Test / `30` External `alien_test`).
- **Trích xuất đặc trưng vật lý đa góc nhìn (GĐ 3):** So sánh đối chứng `center_crop 128×128`, 4 nhóm đặc trưng (`F1 Màu HSV/Lab`, `F2 Khí quyển Dark Channel/Contrast/FFT`, `F3 Kết cấu LBP/GLCM/Gabor/HOG`, `F4b BoVW-ORB`) + phân vùng không gian `Sky/Ground` (`692` chiều).
- **Khử đường tắt nguồn ảnh & chuẩn hóa (GĐ 4):** Phát hiện thiên lệch độ phân giải/nén JPEG giữa 2 nhóm lớp, áp dụng `gaussian_s1` giảm mức rớt điểm trên Anti-Shortcut Stress Test từ `+0.0242` xuống **`+0.0007`**, kết hợp `Yeo-Johnson PowerTransformer`.
- **So sánh công bằng 8 thuật toán (6 họ) & 4 kiến trúc kết hợp theo tầng (GĐ 5–7):** Cùng ngân sách 15 vòng Optuna trên 5-Fold CV.

## Kết quả cuối cùng (Mô hình triển khai: `WeightedVoting_Top4`)
| Tập đánh giá | Macro-F1 | Accuracy | Log-Loss | Brier Score |
| :--- | :---: | :---: | :---: | :---: |
| **Internal Test (280 ảnh)** | **0.9181** | **92.14%** | **0.2463** | **0.1241** |
| **External `alien_test` (30 ảnh niêm phong)** | **0.8657** | **90.00% (27/30)** | 0.3185 | 0.1865 |

- **Dung lượng pipeline đóng gói:** `3.40 MB` (`artifacts/weather_ml_pipeline.joblib`) · **Tốc độ CPU:** `~19 ms/ảnh`.
- Chi tiết toàn bộ bảng so sánh và logic chọn/loại xem tại [`experiments/BENCHMARK_REPORT.md`](experiments/BENCHMARK_REPORT.md) và [`experiments/DECISION_LOG.md`](experiments/DECISION_LOG.md).

## Chạy Web Demo (FastAPI)

```powershell
# 1. Tạo môi trường ảo và cài thư viện (Python 3.11)
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt

# 2. Khởi chạy Web Demo
.venv\Scripts\python.exe -m uvicorn app.server:app --host 127.0.0.1 --port 8000
```

Mở trình duyệt tại `http://127.0.0.1:8000` (gồm 3 tab: **Nhận diện trực tiếp + giải thích đặc trưng**, **Phân loại hàng loạt + xuất CSV**, và **Bảng thực nghiệm**).
