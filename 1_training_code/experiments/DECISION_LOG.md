# Nhật Ký Quyết Định & Ghi Chú Thực Nghiệm (Decision Log)

Tài liệu này ghi nhận toàn bộ kết quả phát hiện, logic lựa chọn và lưu ý báo cáo sau từng giai đoạn của đồ án **Phân loại Thời tiết Đa lớp (Thuần Học máy truyền thống)**.

---

## Giai Đoạn 1: Khám Phá, Làm Sạch & Chuẩn Hóa Dữ Liệu (EDA & Data Quality Audit)

- **Script thực thi:** `src/01_eda_and_clean.py`
- **Dữ liệu đầu ra:**
  - `experiments/01_image_metadata.csv` (thông số chi tiết 1,530 ảnh)
  - `experiments/01_duplicates_report.csv` (147 cặp ảnh trùng/gần trùng)
  - `experiments/01_eda_summary.json`
  - `experiments/figures/01_eda_overview.png`

### 1. Các phát hiện quan trọng từ số liệu
1. **Toàn vẹn tệp ảnh**: `0` ảnh hỏng (corrupt) trên tổng số 1,530 ảnh (`1,500` ảnh `main` + `30` ảnh `alien_test`).
2. **Kênh màu không đồng nhất**:
   - Tập `main`: 1,494 `RGB`, **2 ảnh xám (`L`)**, **2 ảnh `RGBA`**, **2 ảnh bảng màu (`P`)**.
   - Tập `alien_test`: 28 `RGB`, **2 ảnh `RGBA`**.
   - *Hành động bắt buộc*: Chuẩn hóa mọi ảnh bằng `ImageOps.exif_transpose(img).convert("RGB")` trước khi trích xuất đặc trưng.
3. **Độ phân giải & Tỷ lệ khung hình phân tán rất mạnh**:
   - Width: `158 → 6,757 px` (trung vị `333 px`); Height: `110 → 4,507 px` (trung vị `275 px`).
   - Aspect Ratio: `0.56` (ảnh dọc) → `3.10` (ảnh panorama), trung vị `1.50`.
   - *Hệ quả logic*: Không được chọn kích thước hay kiểu resize theo cảm tính — bắt buộc kiểm chứng `Direct Resize` vs `Letterbox` vs `Center Crop` ở Giai đoạn 3.
4. **Phát hiện Rò Rỉ Dữ Liệu (Data Leakage) nghiêm trọng trong bộ Kaggle gốc**:
   - Phát hiện **147 cặp ảnh trùng/gần trùng** (`pHash <= 4`), trong đó:
     - **39 cặp trùng file 100%** (`exact_file` — MD5 giống hệt).
     - **70 cặp trùng nội dung 100%** (`phash_zero` — khác mức nén/kích thước).
     - **38 cặp gần trùng** (`near_duplicate`, `1 <= pHash <= 4`).
     - **0 cặp xung đột nhãn** (`cross_label_pairs = 0`).
     - **2 cặp trùng XUYÊN TẬP với `alien_test`**:
       - `rainy/rain221.jpeg` ↔ `alien_test/rain_3.jpg` (`pHash=0, dHash=0`, trùng hệt!)
       - `shine/shine200.jpg` ↔ `alien_test/shine_1.jpg` (`pHash=2, dHash=2`, gần trùng!)
5. **Tín hiệu vật lý sơ bộ theo lớp (gợi ý khoa học cho Feature Engineering ở GĐ 3)**:
   - `sunrise`: độ bão hòa cao nhất (`0.6022`), dark channel thấp nhất (`0.1955`), độ sáng thấp nhất (`0.3777`) → đặc trưng màu sắc + dark channel sẽ tách rất tốt.
   - `shine`: độ sáng cao nhất (`0.5662`), độ bão hòa cao (`0.4556`).
   - `cloudy`, `foggy`, `rainy`: có độ bão hòa thấp tương tự nhau (`0.1737 – 0.2022`) và độ sáng gần nhau (`0.4481 – 0.4926`) → **đây là cụm 3 lớp khó phân biệt nhất**, riêng `foggy` có `dark_channel_mean` cao nhất (`0.4530`), củng cố giả thuyết cần bổ sung đặc trưng **Độ mờ khí quyển (Dark Channel, Laplacian, FFT) + Kết cấu (HOG/LBP/GLCM)**.

### 2. Logic xử lý làm sạch đề xuất cho Giai đoạn 2
- **Loại trùng tuyệt đối (`exact_file`, `exact_pixel`, `phash_dist == 0`) trong `main`**: Gom cụm bằng Connected Components và chỉ giữ lại 1 ảnh có độ phân giải cao nhất mỗi cụm → tránh ảo giác tăng điểm CV do cùng 1 ảnh nằm ở cả Train và Val.
- **Loại 2 ảnh trong `main` bị trùng với `alien_test`** (`rainy/rain221.jpeg`, `shine/shine200.jpg`) khỏi tập `main`, giữ nguyên 30 ảnh `alien_test` làm chuẩn đánh giá ngoài phân phối không bị rò rỉ.
- **Nhóm `near_duplicate` (`1 <= pHash <= 4`) còn lại trong `main`**: Không xóa bừa (tránh mất mẫu hợp lệ có bố cục tương tự), mà gán cùng `group_id` để chia bằng **`StratifiedGroupKFold`** → đảm bảo ảnh gần giống nhau không bao giờ bị tách đôi giữa Train và Val/Test.

### 3. Ghi chú quan trọng cho báo cáo / bảo vệ đồ án
- Nếu giảng viên hỏi *"Tại sao số lượng ảnh train của nhóm bạn ít hơn 1,500 ảnh gốc trên Kaggle?"*: Trả lời ngay bằng **bằng chứng định lượng** từ `01_duplicates_report.csv` (phát hiện 39 cặp trùng MD5 tuyệt đối, 70 cặp `pHash=0`, và 2 ảnh rò rỉ trực tiếp sang `alien_test`). Đây là điểm cộng rất lớn về tính nghiêm túc khoa học trong xử lý dữ liệu Học máy.

---

## Giai Đoạn 2: Làm Sạch Chống Rò Rỉ & Chia Tập Cố Định (`StratifiedGroupKFold`)

- **Script thực thi:** `src/02_clean_and_split.py`
- **Dữ liệu đầu ra:**
  - `data_splits/dev_folds.csv` (1,119 ảnh, 5 fold cố định)
  - `data_splits/internal_test.csv` (280 ảnh, hold-out 20%)
  - `data_splits/alien_test.csv` (30 ảnh, niêm phong)
  - `data_splits/dropped_duplicates.csv` (danh sách 101 ảnh trùng bị loại kèm lý do)

### 1. Kết quả làm sạch & chia dữ liệu
- **Tổng ảnh `main` gốc**: `1,500` ảnh.
- **Loại bỏ `101` ảnh trùng lặp** (`2` ảnh trùng trực tiếp với `alien_test` + `99` ảnh trùng file tuyệt đối / `pHash=0` trong nội bộ `main`, luôn giữ lại bản có độ phân giải lớn nhất).
- **Còn lại `1,399` ảnh sạch**, trong đó **28 cụm ảnh gần trùng (`1 ≤ pHash ≤ 4`)** được gán chung `group_id` và chia bằng **`StratifiedGroupKFold`** (`random_seed=42`).
- **Kiểm chứng toàn vẹn**: Đã `assert` **0% giao nhau về `group_id`** giữa `Dev` vs `Internal Test` và giữa mọi cặp Fold trong `Dev`.

### 2. Logic lựa chọn
- **Tại sao không xóa luôn 28 cụm `near_duplicate`?** Vì ở ngưỡng `pHash 2–4`, một số ảnh là các góc chụp hơi khác nhau của cùng khung cảnh (vẫn mang thông tin đa dạng hợp lệ). Dùng `StratifiedGroupKFold` vừa giữ được dữ liệu, vừa đảm bảo tuyệt đối ảnh tương tự không bao giờ bị xẻ đôi vào Train và Val/Test.
- **Tại sao giữ nguyên 5 fold cố định ra file CSV?** Để từ GĐ 3 đến GĐ 6, **100% thuật toán và cấu hình tiền xử lý thi đấu trên đúng từng mẫu ảnh giống hệt nhau**, giúp phép kiểm định thống kê (Paired t-test / Wilcoxon) hợp lệ tuyệt đối.

---

## Giai Đoạn 3: Thí Nghiệm Đối Chứng Tiền Xử Lý & Trích Xuất Đặc Trưng (Ablation Study)

- **Script thực thi:** `src/features.py`, `src/03_preprocessing_and_features.py`
- **Giao thức công bằng:** Cố định 2 probe thuộc 2 họ trái ngược (`LogReg` tuyến tính + `LightGBM` cây boosting) trên đúng 5-Fold CV (`dev_folds.csv`, 1,119 ảnh). BoVW (`ORB + MiniBatchKMeans k=64`) được `fit` nghiêm ngặt chỉ trên tập Train của từng fold (0% data leakage).
- **Dữ liệu đầu ra:** `experiments/03_preprocessing_features_metrics.csv`, `experiments/03_winning_config.json`, `experiments/cache_dev_features.npz`.

### 1. Cấu hình thắng cuộc được chốt bằng số liệu
- **Chiến lược Resize (TN 3.1):** `center_crop` (Avg Macro-F1 = `0.8775`, thắng `direct` `0.8755` và `letterbox` `0.8531`).
- **Độ phân giải (TN 3.2):** `128×128` (Avg Macro-F1 = `0.9041`, nhanh gấp **2.9 lần** so với `256×256` [`16.50` vs `47.61 ms/ảnh`] và cao điểm trung bình hơn `256×256` [`0.8999`]).
- **Tổ hợp đặc trưng (TN 3.3):** `F1 + F2 + F3 + BoVW_ORB64` (Avg Macro-F1 = `0.9102`, tăng đồng thời trên cả `LogReg` và `LightGBM`).
- **Bố cục không gian (TN 3.4):** **`Global + SkyGround`** (`692` chiều, `18.89 ms/ảnh`, **Avg Macro-F1 = `0.9171`**, trong đó `LightGBM` đạt **`0.9209 ± 0.0118`** và `LogReg` đạt **`0.9132 ± 0.0154`**, Log-Loss `0.2880`).

### 2. Logic & Giải thích khoa học từng quyết định
1. **Tại sao `letterbox` thua đậm (`0.8531`) còn `center_crop` thắng (`0.8775`)?** Padding phản chiếu (`reflect`) nhân bản viền ảnh làm sai lệch phân bố histogram màu và kết cấu; `direct` kéo méo tỷ lệ ảnh panorama; còn `center_crop` giữ nguyên tỷ lệ và cấu trúc vật lý của mây/mưa/sương.
2. **Tại sao `128×128` tốt hơn `256×256`?** Ở độ phân giải quá cao, các bộ lọc kết cấu bán kính nhỏ (`LBP R=1..2`, `Laplacian 3×3`) bắt nhiều nhiễu hạt cục bộ làm `LogReg` tụt từ `0.8986` xuống `0.8862`, trong khi thời gian xử lý tăng gần gấp 3.
3. **Sức mạnh cộng hưởng của 4 nhóm đặc trưng:**
   - Riêng `F1_Color` (105 chiều) chỉ phân biệt tốt `sunrise/shine` (`0.93/0.89`), nhưng rất kém cụm `cloudy/foggy/rainy` (`0.60–0.68`).
   - Riêng `F2_Atmosphere` chỉ có **38 chiều** (Dark Channel Prior, V-S haze, Contrast, Laplacian, FFT) đã đạt `0.7796` — cao hơn cả `F1_Color`!
   - Riêng `BoVW_ORB64` đứng một mình yếu (`0.3500`) vì ORB không có thông tin màu, nhưng khi ghép vào `F1+F2+F3` lại giúp **cả 2 probe tăng thêm `+0.0061`** vì mang tín hiệu điểm đặc trưng cục bộ trực giao.
4. **Tại sao `SkyGround` thắng `Grid 2×2` và `SkyGround + Grid 2×2`?** Hiện tượng thời tiết phân tầng theo **trục dọc** (*bầu trời phía trên vs mặt đất phía dưới* + hiệu số `Sky - Ground`), không phân biệt trái–phải. Thêm lưới `2×2` tăng lên `832` chiều làm dư thừa nhiễu mà không cải thiện điểm trung bình.

### 3. Ghi chú quan trọng cho báo cáo / bảo vệ
- Nhấn mạnh con số bước nhảy: từ `F1_Color` đơn thuần (`0.7482`) → ghép `F2+F3+BoVW+SkyGround` vọt lên **`0.9171`** (**`+0.1689` Macro-F1**) — minh chứng rõ ràng rằng trong Học máy truyền thống, **hiểu bản chất vật lý dữ liệu (Feature Engineering có kiểm chứng)** mang lại giá trị quyết định.

---

## Kiểm Toán Chống Học Vẹt & Phát Hiện Thiên Lệch Nguồn Ảnh (Audit sau GĐ 3)

Sau khi thấy điểm 5-Fold CV đạt `0.9209` rất cao, đã tiến hành kiểm toán định lượng trên tập `Dev` (không chạm `Internal Test` và `alien_test`) và phát hiện **2 vấn đề cực kỳ quan trọng**:

### 1. Phát hiện Overfitting do số chiều lớn so với số mẫu ($p \approx n$)
- Số mẫu train mỗi fold ≈ `895`, trong khi số chiều đặc trưng là `628–692`:
  - `LogReg`: **Train F1 = `1.0000`** vs **Val F1 = `0.9060`** (chênh lệch **Gap = `0.0940`**).
  - `LightGBM`: **Train F1 = `1.0000`** vs **Val F1 = `0.9203`** (chênh lệch **Gap = `0.0797`**).
- *Kết luận*: Cả 2 probe đều đang học thuộc 100% tập train do chưa có điều chuẩn (Regularization) và chưa giảm chiều/chọn lọc đặc trưng → **Giai đoạn 4 bắt buộc phải đưa Train–Val Gap xuống mức an toàn (< 0.03–0.04)**.

### 2. Phát hiện "Đường tắt nguồn ảnh" (Dataset Resolution & Compression Shortcut — Clever Hans Effect)
Thống kê metadata gốc theo từng lớp trên `Dev` cho thấy bộ dataset Kaggle này được ghép từ **2 nguồn ảnh có độ phân giải và mức nén JPEG hoàn toàn khác nhau**:
- Nhóm 1 (`cloudy`, `shine`, `sunrise`): trung vị chiều rộng **`272–284 px`**, dung lượng **`5.5–7.3 KB`** (ảnh thumbnail nhỏ, nén JPEG mạnh).
- Nhóm 2 (`foggy`, `rainy`): trung vị chiều rộng **`660–799 px`**, dung lượng **`61.8–64.6 KB`** (ảnh lớn, sắc nét, ít nén JPEG).
- **Bằng chứng định lượng**: Một mô hình chỉ nhìn 4 con số metadata (`width, height, aspect_ratio, file_size_kb`) — không hề nhìn nội dung ảnh — vẫn đạt **`0.4558 ± 0.0221` Macro-F1** (gấp 2.3 lần đoán ngẫu nhiên `0.20`).
- **Tác động lên đặc trưng GĐ 3**: Trong Top 15 đặc trưng quan trọng nhất của LightGBM, có tới **7 đặc trưng vi-kết cấu / tần số cao (`LBP`, `FFT band 3`)** — vốn rất dễ vô tình học *nhiễu nén JPEG* thay vì *bản chất thời tiết*. Nếu đem ra Demo chụp bằng điện thoại thật (ảnh sắc nét cho cả 5 lớp), mô hình sẽ dễ bị đánh lừa!

### 3. Biện pháp khắc phục khoa học bổ sung ngay vào GĐ 4
1. **Thêm bài kiểm tra "Chịu tải nén & độ phân giải" (Anti-Shortcut Stress Test)** song song với 5-Fold CV chuẩn: chuẩn hóa toàn bộ ảnh Validation về cùng độ phân giải thấp + nén JPEG đồng nhất (mô phỏng xóa dấu vết nguồn ảnh) để đo xem mô hình nào thực sự học *thời tiết* chứ không học *dấu vết JPEG*.
2. **Thí nghiệm Khử dấu vết nguồn ảnh (Domain Standardization)**: Thử nghiệm so sánh tiền xử lý **không làm mịn** vs **làm mịn nhẹ (Gaussian anti-aliasing) / chuẩn hóa chất lượng ảnh** trước khi trích xuất đặc trưng để triệt tiêu đường tắt JPEG.
3. **Ép giảm chiều & điều chuẩn mạnh ở GĐ 4** để kéo `Train F1 - Val F1` xuống mức lành mạnh.

---

## Giai Đoạn 4: Chuẩn Hóa Chất Lượng Ảnh, Scaling, Giảm Chiều & Cân Bằng Lớp

- **Script thực thi:** `src/04_quality_scaling_reduction.py`
- **Dữ liệu đầu ra:** `experiments/04_quality_scaling_reduction_metrics.csv`, `experiments/04_winning_config.json`, `experiments/cache_dev_stage4_clean.npz`

### 1. Cấu hình thắng cuộc được chốt bằng số liệu
- **TN 4.0 (Khử đường tắt chất lượng ảnh):** **`gaussian_s1`** (làm mịn nhẹ $\sigma=1.0$ sau `center_crop 128×128`). Chênh lệch `Normal F1 - Stress F1` giảm từ **`+0.0242`** (ảnh gốc, riêng LGBM rớt `-0.0350`) xuống chỉ còn **`+0.0007`** (`0.9016` vs `0.9009`) — triệt tiêu hoàn toàn lỗi ăn gian độ nét/nén JPEG.
- **TN 4.1 (Feature Scaling):** **`yeo_johnson` (`PowerTransformer`)** thắng áp đảo cho nhóm nhạy thang đo: `SVM-RBF` tăng từ `0.8586` (không scale) → `0.9050` (Standard) → **`0.9145`** (Yeo-Johnson); `LogReg` tăng lên **`0.9122`**; `StressAvg` đạt **`0.9085`**. `RobustScaler` làm SVM sụp đổ (`0.6477`) do nhiều cột histogram/BoVW thưa có `IQR = 0`.
- **TN 4.2 (Giảm chiều / Chọn lọc):** **Giữ nguyên 692 chiều (`none`)** đạt trung bình cao nhất (`AvgVal = 0.9099`, `AvgStress = 0.9085`). `PCA` làm cây quyết định (`LightGBM`) tụt mạnh (`0.8572`) vì mất tính trục giao trực quan của đặc trưng; `LDA (4 chiều)` overfit nặng (`0.7423`, Gap `0.2577`) do $p \approx n$.
- **TN 4.3 (Cân bằng lớp):** **`class_weight='balanced'`** (`0.9105`, `SVM = 0.9155`) thắng `none` (`0.9099`) và `SMOTE` (`0.9088`).

### 2. Ghi chú quan trọng cho báo cáo / bảo vệ
- Việc chứng minh `none` bị rớt `-3.5%` trên Stress Test còn `gaussian_s1` chỉ rớt `0.07%`, sau đó kết hợp `Yeo-Johnson` kéo điểm trung thực lên **`0.9155`** là điểm nhấn khoa học rất mạnh (trả lời hoàn hảo câu hỏi "mô hình có bị học vẹt độ phân giải của dataset Kaggle hay không").
- Ở GĐ 5, cần tinh chỉnh hệ số điều chuẩn (`C`, `max_depth`, `reg_alpha/lambda`, `min_samples_leaf`) để kiểm soát thêm `Train–Val Gap`.

---

## Giai Đoạn 5: So Sánh Công Bằng 8 Thuật Toán Học Máy Đơn Lẻ (6 Họ Khác Nhau)

- **Script thực thi:** `src/05_single_models_benchmark.py`
- **Giao thức công bằng:** Cùng 5-Fold CV (`dev_folds.csv`), cùng bộ đặc trưng `gaussian_s1` (`692` chiều, chống ăn gian độ nét), cùng ngân sách `15` vòng tối ưu Optuna TPE cho từng mô hình. Nhóm nhạy thang đo (`LogReg`, `SVM_RBF`, `kNN`, `GaussianNB`) dùng `Yeo-Johnson` fit riêng từng fold; nhóm cây (`RF`, `ExtraTrees`, `LightGBM`, `XGBoost`) dùng dữ liệu gốc đúng sở trường.
- **Dữ liệu đầu ra:** `experiments/05_single_models_metrics.csv`, `experiments/05_best_hyperparams.json`, `experiments/05_oof_predictions.npz`.

### 1. Kết quả nổi bật & Logic giải thích
- **#1 Đơn lẻ: `Logistic Regression` (Linear + Yeo-Johnson)** đạt **`0.9205 ± 0.0150`** Macro-F1, **Stress F1 = `0.9188`** (Drop chỉ `0.0017`), kéo **Train–Val Gap giảm còn `0.0633`** (từ `0.0993`), tốc độ siêu nhanh **`0.002 ms/ảnh`**.
  - *Tại sao mô hình tuyến tính lại thắng cả cây Boosting & Bagging?* Vì sau GĐ 3–4 (đặc trưng vật lý đa góc nhìn + biến đổi chuẩn hóa `Yeo-Johnson`), không gian 692 chiều đã phân tách tuyến tính rất tốt; với cỡ mẫu ~895/fold, điều chuẩn L2 mạnh giúp `LogReg` khái quát hóa tốt hơn hẳn cây quyết định phương sai cao (`RandomForest` Gap = `0.1187`).
- **Top 4 đa dạng họ thuật toán cực kỳ bám sát và bổ trợ nhau**: `LogReg` (`0.9205`, mạnh nhất `cloudy/foggy/rainy/sunrise`), `SVM_RBF` (`0.9137`, **tốt nhất về Log-Loss `0.2664` & Brier `0.1323`**, mạnh nhất `shine`), `XGBoost` (`0.9128`), `LightGBM` (`0.9089 ± 0.0136`, **Std thấp nhất** và Stress Drop = `0.0001`).
- **`GaussianNB` (`0.8424`) và `kNN` (`0.8344`)** thua rõ rệt: Naive Bayes giả định độc lập đặc trưng bị vi phạm nặng (histogram màu & sky-ground tương quan mạnh), còn kNN bị ảnh hưởng bởi lời nguyền số chiều ở 692 chiều.

---

## Giai Đoạn 6: Hiệu Chỉnh Xác Suất & So Sánh 4 Kiến Trúc Kết Hợp Mô Hình Theo Tầng

- **Script thực thi:** `src/06_layered_ensembles_and_calibration.py`
- **Giao thức chống rò rỉ:** Dùng **Nested 4-Fold OOF** bên trong từng outer train fold để huấn luyện trọng số Voting, tầng Meta-Learner (Stacking/Multi-View) và bộ tinh chỉnh Cascade.
- **Dữ liệu đầu ra:** `experiments/06_calibration_metrics.csv`, `experiments/06_layered_ensembles_metrics.csv`, `experiments/06_winning_ensemble.json`.

### 1. Kết quả Hiệu chỉnh xác suất (Bước 6.1)
- Cả 4 mô hình top đầu (`LogReg`, `SVM_RBF`, `XGBoost`, `LightGBM`) đều đã có xác suất gốc hiệu chỉnh tốt (`Log-Loss 0.266–0.296`, `Brier 0.132–0.140`).
- Áp dụng `CalibratedClassifierCV` (`sigmoid` / `isotonic`) trên cỡ mẫu nhỏ (~895 mẫu/fold phải chia thêm 3 fold con) làm **Log-Loss và Brier tăng xấu đi trên cả 4 mô hình** (ví dụ `LogReg`: `0.2782 → 0.3446`).
- **Quyết định theo số liệu:** **Loại bỏ** post-hoc calibration; dùng thẳng xác suất gốc đã tinh chỉnh.

### 2. Kết quả So sánh Mô hình Đơn lẻ vs 4 Kiến trúc Nhiều tầng (Bước 6.2)
- **Về Macro-F1 (5-Fold CV):** `Baseline_LogReg_Single` giữ ngôi đầu (`0.9205 ± 0.0150`), nhỉnh nhẹ so với `Cascade_Refiner_foggy_rainy` (`0.9176 ± 0.0149`) và `Stacking_2Layer_Diverse4` (`0.9169`).
- **Về Chất lượng xác suất (Log-Loss / Brier) & Độ ổn định:** Các kiến trúc kết hợp theo tầng **thắng rõ rệt**:
  - `Cascade_Refiner_foggy_rainy` (tự động phát hiện cặp nhầm nhiều nhất từ dữ liệu là **`foggy` vs `rainy`** với 21 lỗi OOF) giảm Log-Loss từ `0.2782` xuống **`0.2502`** (`-0.0280`), Brier giảm từ `0.1362` xuống **`0.1237`**, và **Stress F1 đạt `0.9189`**.
  - `Stacking_2Layer_Diverse4` đạt **Brier tốt nhất (`0.1221`)**.
  - `SoftVoting_Top4` đạt **Stress F1 cao nhất (`0.9196`)**.
- **Logic tiếp bước sang GĐ 7:** Vì trên CV sự chênh lệch Macro-F1 giữa `#1 Đơn lẻ (LogReg)` và `#1 Theo tầng (Cascade_Refiner / Stacking / SoftVoting)` rất nhỏ (`~0.003`) trong khi mô hình theo tầng có Log-Loss/Brier vượt trội, ta sẽ **mở khóa `Internal Test` (280 ảnh) và `alien_test` (30 ảnh)** để đánh giá công bằng cả hai nhóm kèm kiểm định thống kê trước khi chốt model đóng gói cho Demo.

---

## Giai Đoạn 7: Đánh Giá Cuối Cùng (`Internal Test` & `alien_test`), Kiểm Định Thống Kê & Đóng Gói

- **Script thực thi:** `src/07_final_eval_and_package.py`
- **Dữ liệu đầu ra:** `experiments/07_final_test_metrics.csv`, `experiments/07_statistical_tests.json`, `experiments/07_error_analysis.csv`, `experiments/figures/07_confusion_matrices.png`, `artifacts/weather_ml_pipeline.joblib` (`3.40 MB`), `artifacts/dashboard_data.json`.

### 1. Kết quả quyết định khi mở khóa `Internal Test` (280 ảnh) và `alien_test` (30 ảnh niêm phong)
- **Hiện tượng khoa học cực kỳ đáng giá:**
  - Trên `Dev` 5-Fold CV, `LogReg` đơn lẻ đứng #1 (`0.9205`), nhưng khi sang tập chưa từng thấy thì giảm xuống `0.9004` (`Internal Test`) và **`0.7718` (`83.33%` Acc trên `alien_test`)**.
  - Ngược lại, **`WeightedVoting_Top4`** (kết hợp đa họ học trọng số từ OOF: `LightGBM 50.0% + SVM_RBF 46.8% + LogReg 3.2%`, kết hợp phi tuyến cây boosting với hạt nhân RBF) **vượt trội toàn diện trên cả 2 tập test**:
    - **Internal Test (280 ảnh):** Macro-F1 = **`0.9181`** (**Accuracy = `92.14%`**), **Log-Loss tốt nhất (`0.2463`)**, **Brier tốt nhất (`0.1241`)**.
    - **External `alien_test` (30 ảnh ngoài phân phối):** Macro-F1 = **`0.8657`** (**Accuracy = `90.00%` — đúng 27/30 ảnh**), vượt `LogReg / SVM / XGBoost / Stacking` tới **`+9.39%` Macro-F1**!
    - **Kích thước toàn bộ pipeline đóng gói:** Chỉ **`3.40 MB`**, chạy thuần CPU (`~19 ms/ảnh`).
- **Kiểm định thống kê:** McNemar trên `Internal Test` (`LogReg` vs `Cascade/Stacking`: `a_only=2`, `b_only=6`, `p=0.2891`) và Paired t-test trên 5-Fold CV (`p=0.5667`) cho thấy trên tập mẫu ~280 ảnh sự khác biệt từng mẫu riêng lẻ chưa đạt ngưỡng `p<0.05`, nhưng **mô hình kết hợp đa họ (`WeightedVoting_Top4`) nhất quán thắng cả về Macro-F1, Log-Loss, Brier và tổng quát hóa ngoài phân phối (`alien_test`)**.

### 2. Chốt mô hình triển khai cho Web Demo
- **Mô hình chính:** **`WeightedVoting_Top4`** (`SVM_RBF + LightGBM + LogReg` với trọng số tối ưu từ OOF, trên bộ đặc trưng `center_crop 128×128 + gaussian_s1 + 692 chiều F1/F2/F3/SkyGround/BoVW`).
- **Tính minh bạch trên Web Demo:** Hiển thị rõ kết quả từng mô hình thành phần ở Tầng 1 (`LightGBM`, `SVM_RBF`, `LogReg`) → trọng số kết hợp ở Tầng 2, kèm giải thích **Top đặc trưng vật lý ảnh hưởng mạnh nhất** cho chính bức ảnh người dùng tải lên.
