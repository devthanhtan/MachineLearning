# TỔNG HỢP TOÀN BỘ QUY TRÌNH HUẤN LUYỆN & XÂY DỰNG MÔ HÌNH DỰ BÁO THỜI TIẾT
*(Tài liệu đối chiếu & dẫn chứng đầy đủ để đưa vào Báo cáo Word — 100% Thuần Học máy Truyền thống)*

> **Nguyên tắc thực nghiệm xuyên suốt:**
> - **100% Thuần Học máy truyền thống** (không sử dụng CNN, Transfer Learning hay bất kỳ mô hình Deep Learning nào).
> - **Không chọn theo cảm tính hay kinh nghiệm:** Mọi lựa chọn (cách resize, độ phân giải, nhóm đặc trưng, chuẩn hóa, thuật toán, mô hình nhiều tầng, rút gọn đặc trưng) đều được chứng minh bằng **thí nghiệm đối chứng có kiểm soát** trên cùng một bộ chia dữ liệu cố định.
> - **So sánh công bằng theo đúng điểm mạnh từng họ thuật toán** và **chống rò rỉ dữ liệu tuyệt đối**.

---

## Tổng Quan Sơ Đồ Quy Trình 7 Giai Đoạn
![Sơ đồ tổng thể quy trình huấn luyện và đóng gói mô hình](img/01_quy_trinh_tong_the.png)

---

## Giai Đoạn 1: Khám Phá & Kiểm Toán Chất Lượng Dữ Liệu (EDA)
- **Script:** `1_training_code/src/01_eda_and_clean.py`
- **Biểu đồ minh chứng:** `img/02_eda_phan_bo_du_lieu.png`

**Những việc đã thực hiện & phát hiện quan trọng:**
1. Quét toàn bộ **1,530 ảnh** (`1,500` ảnh `main` gồm `cloudy: 300`, `foggy: 300`, `rainy: 300`, `shine: 250`, `sunrise: 350` và `30` ảnh `alien_test` kèm nhãn trong `test.csv`): **0 ảnh hỏng**.
2. Phát hiện **kênh màu không đồng nhất**: `main` có 2 ảnh xám (`L`), 2 ảnh `RGBA`, 2 ảnh bảng màu (`P`); `alien_test` có 2 ảnh `RGBA` → quy chuẩn hóa mọi ảnh bằng `ImageOps.exif_transpose(img).convert("RGB")`.
3. Độ phân giải và tỷ lệ khung hình phân tán rất rộng: Width `158 → 6,757 px` (trung vị `333 px`), Height `110 → 4,507 px`, tỷ lệ khung hình `0.56 → 3.10`.
4. Phân tích tín hiệu vật lý theo lớp cho thấy:
   - `sunrise` có độ bão hòa cao nhất (`0.6022`), Dark Channel thấp nhất (`0.1955`).
   - `shine` có độ sáng cao nhất (`0.5662`), bão hòa cao (`0.4556`).
   - Cụm 3 lớp **`cloudy / foggy / rainy`** chồng lấn mạnh về độ sáng và bão hòa (`0.17–0.20`), riêng `foggy` có `Dark Channel Mean` cao nhất (`0.4530`).

---

## Giai Đoạn 2: Làm Sạch Chống Rò Rỉ & Chia Tập Cố Định (`StratifiedGroupKFold`)
- **Script:** `1_training_code/src/02_clean_and_split.py`
- **Biểu đồ minh chứng:** `img/03_lam_sach_va_chia_tap.png`

**Những việc đã thực hiện & logic khoa học:**
1. Quét trùng lặp toàn bộ 1,530 ảnh bằng **`MD5` (trùng file tuyệt đối)** và **`pHash / dHash` (trùng nội dung/gần trùng)**: phát hiện **147 cặp trùng/gần trùng** (0 cặp xung đột nhãn).
2. **Phát hiện 2 ảnh trong `main` bị trùng trực tiếp sang `alien_test`** (`rainy/rain221.jpeg` ↔ `alien_test/rain_3.jpg` có `pHash=0`; `shine/shine200.jpg` ↔ `alien_test/shine_1.jpg` có `pHash=2`).
3. **Quy tắc làm sạch:**
   - Loại bỏ **2 ảnh rò rỉ sang `alien_test`** khỏi `main` (giữ nguyên 30 ảnh `alien_test` làm tập kiểm thử ngoài độc lập).
   - Loại bỏ **99 ảnh trùng tuyệt đối / `pHash=0`** trong `main` (dùng Connected Components, luôn giữ lại bản có độ phân giải lớn nhất mỗi cụm).
   - Với **28 cụm gần trùng (`1 ≤ pHash ≤ 4`)** còn lại trong `1,399` ảnh sạch: gán chung `group_id` và chia bằng **`StratifiedGroupKFold` (`random_seed = 42`)** để ảnh gần giống nhau **không bao giờ bị xẻ đôi giữa Train và Val/Test**.
4. **Kết quả chia tập cố định (dùng chung cho 100% thí nghiệm về sau):**
   - **Dev (80% — 5-Fold CV):** `1,119` ảnh (`223–224` ảnh/fold).
   - **Internal Test (20% Hold-out):** `280` ảnh.
   - **External Test (`alien_test` — niêm phong đến GĐ 7):** `30` ảnh.

---

## Giai Đoạn 3: Thí Nghiệm Đối Chứng Tiền Xử Lý & Trích Xuất Đặc Trưng (Ablation Study)
- **Script:** `1_training_code/src/features.py`, `1_training_code/src/03_preprocessing_and_features.py`
- **Biểu đồ minh chứng:** `img/04_ablation_tien_xu_ly_dac_trung.png`

Đánh giá công bằng bằng 2 probe trái ngược họ (`LogReg` tuyến tính + `LightGBM` cây) trên 5-Fold CV:
1. **TN 3.1 (Chiến lược Resize):** So sánh `letterbox` (`0.8531`) vs `direct` (`0.8755`) vs **`center_crop` (`0.8775`)** → Chọn **`center_crop`** vì không làm méo tỷ lệ hay tạo viền giả.
2. **TN 3.2 (Độ phân giải):** So sánh `256×256` (`0.8999`, `47.61 ms/ảnh`) vs **`128×128` (`0.9041`, `16.50 ms/ảnh`)** → Chọn **`128×128`** vì điểm trung bình cao hơn và nhanh gấp **2.9 lần**.
3. **TN 3.3 (Ablation 4 nhóm đặc trưng vật lý):**
   - `F4b BoVW-ORB (64)`: `0.3500` (yếu khi đứng lẻ nhưng cung cấp tín hiệu điểm góc trực giao).
   - `F1 Màu sắc HSV/Lab/RGB (105)`: `0.7482`.
   - `F2 Vật lý khí quyển — Dark Channel, V−S, Contrast, Laplacian/Sobel/Canny, 2D FFT (38)`: `0.7796` (chỉ 38 chiều đã vượt 105 chiều màu!).
   - `F3 Kết cấu — LBP, GLCM, Gabor, HOG (380)`: `0.7892`.
   - Ghép dần: `F1+F2` (`0.8775`) → `F1+F2+F3` (`0.9041`) → **`F1+F2+F3+BoVW` (`0.9102`)** *(BoVW fit K-Means nghiêm ngặt trong từng train fold)*.
4. **TN 3.4 (Bố cục không gian):** So sánh `Global` (`0.9102`) vs **`Global + SkyGround` (`0.9171`, 692 chiều, `18.89 ms/ảnh`)** vs `Grid 2×2` (`0.9157`) vs `SkyGround + Grid 2×2` (`0.9169`, 832 chiều) → Chọn **`Global + SkyGround`** vì thời tiết phân tầng theo trục dọc *Bầu trời / Mặt đất* (+ hiệu số `Sky − Ground`).

---

## Giai Đoạn 4: Kiểm Toán Chống Học Vẹt, Khử Đường Tắt Nguồn Ảnh & Chuẩn Hóa Đặc Trưng
- **Script:** `1_training_code/src/04_quality_scaling_reduction.py`
- **Biểu đồ minh chứng:** `img/03_lam_sach_va_chia_tap.png` (hình B) và `img/05_chong_an_gian_va_scaling.png`

1. **Phát hiện thiên lệch nguồn ảnh (Clever Hans / Shortcut Audit):**
   - Nhóm `cloudy / shine / sunrise` là ảnh nhỏ nén mạnh (`~272–284 px`, `5.5–7.3 KB`), còn `foggy / rainy` là ảnh lớn sắc nét (`~660–799 px`, `62–65 KB`). Mô hình chỉ nhìn 4 số metadata (`width, height, aspect_ratio, file_size`) đã đạt `0.4558` Macro-F1!
2. **TN 4.0 (Khử đường tắt bằng Anti-Shortcut Stress Test):**
   - Tạo tập `Val-Stress` bằng cách hạ chuẩn mọi ảnh Val về ≤256 px & JPEG q=70 để xóa dấu vết độ nét.
   - Ảnh gốc (`none`) bị rớt **`-2.42%`** (riêng `LightGBM` rớt **`-3.50%`**).
   - Áp dụng làm mịn nhẹ **`gaussian_s1` ($\sigma = 1.0$)** kéo mức rớt xuống chỉ còn **`+0.0007` (0.07%)** (`Normal 0.9016` vs `Stress 0.9009`) → chứng minh máy học **thời tiết thật**.
3. **TN 4.1 (Chuẩn hóa thang đo — Feature Scaling):**
   - So sánh `none`, `StandardScaler`, `RobustScaler` (làm `SVM` vỡ xuống `0.6477` do `IQR=0`), `MinMaxScaler`, và **`Yeo-Johnson PowerTransformer`**.
   - **`Yeo-Johnson` thắng áp đảo** cho nhóm nhạy thang đo (`SVM-RBF`: `0.8586 → 0.9145`, `LogReg`: `0.8674 → 0.9122`, `StressAvg = 0.9085`). Nhóm cây (`LightGBM`, `XGBoost`, `RF`, `ET`) giữ dữ liệu gốc đúng sở trường.
4. **TN 4.2 & 4.3 (Giảm chiều sơ bộ & Cân bằng lớp):**
   - `PCA` làm `LightGBM` tụt mạnh (`0.8572`); `LDA (4 chiều)` overfit nặng (`0.7423`).
   - Chọn **`class_weight = 'balanced'`** (`0.9105`) thay vì `SMOTE` (`0.9088`).

---

## Giai Đoạn 5: So Sánh Công Bằng 8 Thuật Toán Học Máy Đơn Lẻ (6 Họ)
- **Script:** `1_training_code/src/05_single_models_benchmark.py`
- **Biểu đồ minh chứng:** `img/06_so_sanh_8_mo_hinh_don_le.png`

Cấp cùng ngân sách **15 vòng tối ưu Optuna TPE** trên 5-Fold CV cho cả 8 thuật toán:
1. **`LogReg` (Linear + Yeo-Johnson):** `0.9205 ± 0.0150` | Stress `0.9188` | Log-Loss `0.2782` | `0.002 ms/ảnh`
2. **`SVM_RBF` (Kernel + Yeo-Johnson):** `0.9137 ± 0.0213` | Stress `0.9110` | **Log-Loss tốt nhất `0.2664`** | Brier `0.1323`
3. **`XGBoost` (Boosting + Raw):** `0.9128 ± 0.0190` | Stress `0.9093` | Log-Loss `0.2823`
4. **`LightGBM` (Boosting + Raw):** `0.9089 ± 0.0136` (**Std thấp nhất**) | Stress `0.9088` (Drop `0.0001`)
5. `ExtraTrees` (Bagging): `0.8821` · `RandomForest` (Bagging): `0.8777` · `GaussianNB` (Probabilistic): `0.8424` · `k-NN` (Distance): `0.8344`.

---

## Giai Đoạn 6: Hiệu Chỉnh Xác Suất & So Sánh 4 Kiến Trúc Kết Hợp Theo Tầng
- **Script:** `1_training_code/src/06_layered_ensembles_and_calibration.py`
- **Dùng Nested 4-Fold Out-of-Fold (OOF)** bên trong từng outer fold để chống rò rỉ dữ liệu 100%:
  1. **Kiểm chứng Hiệu chỉnh xác suất (`CalibratedClassifierCV`):** Trên cỡ mẫu nhỏ (~895/fold), `sigmoid` và `isotonic` đều làm Log-Loss xấu đi trên cả 4 mô hình → **loại bỏ theo số liệu**.
  2. **So sánh 4 kiến trúc kết hợp** (`SoftVoting`, `WeightedVoting`, `Stacking 2-Tầng Đa họ`, `Multi-View 2-Tầng 3 chuyên gia vật lý`, `Cascade 2-Tầng` tinh chỉnh cặp nhầm nhiều nhất `foggy ↔ rainy` — 21 lỗi OOF):
     - Bộ tối ưu `SLSQP` trên OOF Log-Loss tự học trọng số: **`LightGBM 50.0% + SVM-RBF 46.8% + LogReg 3.2%`** (tự loại `XGBoost 0%` do trùng họ Boosting với `LightGBM`).
     - Các kiến trúc kết hợp giảm Log-Loss mạnh từ `0.2782` xuống **`0.2502–0.2505`** và giảm Brier xuống **`0.1221–0.1238`**.

---

## Giai Đoạn 7: Đánh Giá Cuối Cùng, Rút Gọn 200 Đặc Trưng & Đóng Gói Ứng Dụng Demo
- **Script:** `1_training_code/src/07_final_eval_and_package.py`
- **Biểu đồ minh chứng:** `img/07_so_sanh_mo_hinh_nhieu_tang_va_rut_gon.png` và `img/08_ma_tran_nham_lan_va_minh_hoa_dac_trung.png`

1. **Mở khóa 2 tập kiểm thử độc lập (`Internal Test` 280 ảnh & `alien_test` 30 ảnh niêm phong):**
   - `LogReg` (#1 CV) giảm xuống `0.9004` (`Internal`) và `0.7718` (`83.33%` Acc trên `alien_test`).
   - **`WeightedVoting_Top4` (692 chiều)** vượt trội: `Internal F1 = 0.9181` (`92.14%` Acc, Log-Loss `0.2463`) và `alien_test = 90.00%` (`27/30`).
2. **Thí nghiệm rút gọn đặc trưng trên chính mô hình kết hợp (`692 → 200` chiều bằng `SelectKBest ANOVA`):**
   - Giảm **71% số chiều** (`692 → 200`) và giảm **74% dung lượng model** (`3.40 MB → 0.89 MB`).
   - **5-Fold CV:** `0.9185 ± 0.0089` *(tăng điểm & độ lệch chuẩn giảm gần một nửa!)*.
   - **Internal Test (280 ảnh):** Macro-F1 = **`0.9119`**, Accuracy = **`91.43%`**, Log-Loss = `0.2658`.
   - **External `alien_test` (30 ảnh):** Macro-F1 = **`0.8408`**, Accuracy = **`86.67%` (26/30)**, **Log-Loss = `0.2534`** *(tốt nhất trong các mô hình kết hợp)*.
3. **Đóng gói & Tách cấu trúc dự án:**
   - `1_training_code/`: toàn bộ mã nguồn 7 bước thực nghiệm + hướng dẫn (`README_TRAIN.md`).
   - `2_web_app/`: ứng dụng Web Demo FastAPI độc lập tải trực tiếp `artifacts/weather_ml_pipeline.joblib` (`0.89 MB`), chạy thuần CPU (`~20–40 ms/ảnh`), hỗ trợ Upload / `Ctrl + V` / Webcam, khuyến nghị an toàn thời tiết, giải thích 3 ảnh trực quan + Top 5 đặc trưng vật lý và Bảng thực nghiệm.
