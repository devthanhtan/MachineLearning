# Bảng Tổng Hợp Chỉ Số Thực Nghiệm (Master Benchmark Report)

Tài liệu tự động tổng hợp các bảng chỉ số so sánh công bằng xuyên suốt 7 giai đoạn của đồ án **Phân loại Thời tiết Đa lớp (Thuần Học máy truyền thống)**.

---

## Giai Đoạn 1: Thống Kê Chất Lượng & Phân Bố Dữ Liệu Gốc

### 1.1. Tổng quan toàn vẹn & kênh màu
| Tập dữ liệu | Tổng ảnh | Ảnh hỏng | Kênh màu gốc | Định dạng file |
| :--- | ---: | ---: | :--- | :--- |
| `main` (5 lớp) | 1,500 | 0 | RGB: 1,494 · L: 2 · RGBA: 2 · P: 2 | `.jpg`: 1,466 · `.jpeg`: 33 · `.png`: 1 |
| `alien_test` | 30 | 0 | RGB: 28 · RGBA: 2 | `.jpg`: 27 · `.png`: 2 · `.jpeg`: 1 |

### 1.2. Chỉ số vật lý trung bình theo lớp (`main`)
| Lớp (Label ID) | Số ảnh gốc | Độ sáng (Brightness) | Độ tương phản (Contrast) | Độ bão hòa (Saturation) | Dark Channel Mean |
| :--- | ---: | :---: | :---: | :---: | :---: |
| `cloudy` (0) | 300 | 0.4561 | 0.1932 | 0.2022 | 0.4171 |
| `foggy` (1) | 300 | 0.4926 | 0.2063 | 0.1737 | **0.4530** |
| `rainy` (2) | 300 | 0.4481 | 0.1909 | 0.1784 | 0.4106 |
| `shine` (3) | 250 | **0.5662** | 0.2046 | 0.4556 | 0.4236 |
| `sunrise` (4) | 350 | 0.3777 | 0.2099 | **0.6022** | **0.1955** |

### 1.3. Thống kê trùng lặp ảnh (`pHash <= 4`)
| Lớp | Trùng file 100% (`exact_file`) | Trùng nội dung (`pHash=0`) | Gần trùng (`1 ≤ pHash ≤ 4`) | Trùng với `alien_test` | Xung đột nhãn |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `cloudy` | 9 | 25 | 11 | 0 | 0 |
| `foggy` | 9 | 0 | 1 | 0 | 0 |
| `rainy` | 13 | 10 | 6 | **1** (`rain221.jpeg`) | 0 |
| `shine` | 3 | 22 | 8 | **1** (`shine200.jpg`) | 0 |
| `sunrise` | 5 | 12 | 11 | 0 | 0 |
| **Tổng cặp** | **39** | **69** *(+1 xuyên tập)* | **37** *(+1 xuyên tập)* | **2** | **0** |

*(Các bảng chỉ số của GĐ 2 → GĐ 7 sẽ được cập nhật liên tục bên dưới sau mỗi giai đoạn).*

---

## Giai Đoạn 2: Thống Kê Tập Dữ Liệu Sau Làm Sạch & Phân Chia Cố Định

| Lớp | `main` gốc | Đã loại trùng | `main` sạch | `Dev` (80% — 5-Fold CV) | `Internal Test` (20%) | `alien_test` (Niêm phong) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `cloudy` | 300 | -33 | 267 | 213 | 54 | 4 |
| `foggy` | 300 | -9 | 291 | 233 | 58 | 10 |
| `rainy` | 300 | -21 | 279 | 223 | 56 | 6 |
| `shine` | 250 | -22 | 228 | 183 | 45 | 3 |
| `sunrise` | 350 | -16 | 334 | 267 | 67 | 7 |
| **Tổng cộng** | **1,500** | **-101** | **1,399** | **1,119** | **280** | **30** |

*Phân bố 5 Fold trong `Dev` (`StratifiedGroupKFold`, bảo vệ 28 cụm gần trùng):*
- Fold 0: 224 (`42 / 47 / 45 / 37 / 53`)
- Fold 1: 224 (`43 / 46 / 45 / 37 / 53`)
- Fold 2: 223 (`42 / 46 / 44 / 37 / 54`)
- Fold 3: 224 (`43 / 47 / 44 / 36 / 54`)
- Fold 4: 224 (`43 / 47 / 45 / 36 / 53`)

---

## Giai Đoạn 3: Bảng Chỉ Số Đối Chứng Tiền Xử Lý & Đặc Trưng (5-Fold CV)

### TN 3.1 — Chiến lược Resize (`128×128`, `F1+F2`, 143 chiều)
| Phương án | LogReg Macro-F1 | LightGBM Macro-F1 | **Avg Macro-F1** | LogReg Log-Loss | Tốc độ (ms/ảnh) | Δ Avg F1 | Kết luận |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `direct` | 0.8707 ± 0.0270 | 0.8803 ± 0.0197 | 0.8755 | 0.4196 | 9.29 | 0.0000 | Mốc đối chiếu |
| `letterbox` | 0.8497 ± 0.0262 | 0.8564 ± 0.0159 | 0.8531 | 0.4457 | 8.21 | -0.0224 | Loại |
| **`center_crop`** | **0.8696 ± 0.0179** | **0.8854 ± 0.0109** | **0.8775** | **0.4215** | **8.35** | **+0.0020** | **Chọn** (Std thấp nhất) |

### TN 3.2 — Độ phân giải ảnh (`center_crop`, `F1+F2+F3`, 523 chiều)
| Độ phân giải | LogReg Macro-F1 | LightGBM Macro-F1 | **Avg Macro-F1** | LogReg Log-Loss | Tốc độ (ms/ảnh) | Δ Avg F1 | Kết luận |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`128×128`** | **0.8986 ± 0.0190** | **0.9095 ± 0.0119** | **0.9041** | **0.3489** | **16.50** | **0.0000** | **Chọn** (Nhanh gấp 2.9×) |
| `256×256` | 0.8862 ± 0.0145 | 0.9136 ± 0.0230 | 0.8999 | 0.3949 | 47.61 | -0.0042 | Loại |

### TN 3.3 — Feature Group Ablation (`center_crop`, `128×128`)
| Nhóm đặc trưng | Số chiều | LogReg Macro-F1 | LightGBM Macro-F1 | **Avg Macro-F1** | LGBM F1 từng lớp (`C / F / R / Sh / Su`) | Kết luận |
| :--- | ---: | :---: | :---: | :---: | :---: | :--- |
| `F1_Color` | 105 | 0.7213 ± 0.0209 | 0.7751 ± 0.0319 | 0.7482 | `0.68 / 0.71 / 0.66 / 0.89 / 0.94` | Đơn lẻ (mốc) |
| `F2_Atmosphere` | 38 | 0.7943 ± 0.0192 | 0.7649 ± 0.0227 | 0.7796 | `0.71 / 0.79 / 0.79 / 0.71 / 0.84` | Đơn lẻ (rất gọn) |
| `F3_Texture` | 380 | 0.7699 ± 0.0310 | 0.8084 ± 0.0240 | 0.7892 | `0.79 / 0.84 / 0.89 / 0.75 / 0.78` | Đơn lẻ (mạnh mưa/mù) |
| `F4b_BoVW_ORB64` | 64 | 0.3659 ± 0.0204 | 0.3342 ± 0.0231 | 0.3500 | `0.25 / 0.44 / 0.43 / 0.17 / 0.39` | Đơn lẻ yếu |
| `F1 + F2` | 143 | 0.8696 ± 0.0179 | 0.8854 ± 0.0109 | 0.8775 | `0.87 / 0.85 / 0.85 / 0.90 / 0.96` | +0.1293 so với F1 |
| `F1 + F2 + F3` | 523 | 0.8986 ± 0.0190 | 0.9095 ± 0.0119 | 0.9041 | `0.90 / 0.88 / 0.90 / 0.91 / 0.96` | +0.0266 |
| **`F1 + F2 + F3 + BoVW`** | **587** | **0.9049 ± 0.0165** | **0.9154 ± 0.0112** | **0.9102** | **`0.91 / 0.89 / 0.90 / 0.92 / 0.96`** | **Chọn (+0.0061)** |

### TN 3.4 — Bố cục Không gian (Spatial Layout Ablation)
| Bố cục không gian | Số chiều | LogReg Macro-F1 | LightGBM Macro-F1 | **Avg Macro-F1** | LogReg Log-Loss | Tốc độ (ms/ảnh) | Kết luận |
| :--- | ---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `Global_only` | 587 | 0.9049 ± 0.0165 | 0.9154 ± 0.0112 | 0.9102 | 0.3207 | 17.77 | Mốc |
| **`Global + SkyGround`** | **692** | **0.9132 ± 0.0154** | **0.9209 ± 0.0118** | **0.9171** | **0.2880** | **18.89** | **Chọn (+0.0069)** |
| `Global + Grid2x2` | 727 | 0.9161 ± 0.0089 | 0.9153 ± 0.0169 | 0.9157 | 0.2886 | 19.30 | Loại |
| `Global + SkyGround + Grid2x2` | 832 | 0.9124 ± 0.0134 | 0.9214 ± 0.0076 | 0.9169 | 0.2959 | 20.43 | Loại (dư 140 chiều) |

---

## Giai Đoạn 4: Bảng Chỉ Số Chuẩn Hóa, Giảm Chiều & Chống Ăn Gian (5-Fold CV)

### TN 4.0 — Khử đường tắt nguồn ảnh (`Anti-Shortcut Stress Test`, 3 họ mô hình)
| Tiền xử lý chất lượng | Avg Normal F1 | **Avg Stress F1** | **Shortcut Drop (↓ tốt)** | LGBM Drop | Tốc độ (ms/ảnh) | Kết luận |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `none` (ảnh gốc) | 0.9160 | 0.8917 | +0.0242 | **+0.0350** | 19.6 | Loại (bị ăn gian JPEG) |
| **`gaussian_s1`** | **0.9016** | **0.9009** | **+0.0007** | **-0.0036** | **18.9** | **Chọn** (Drop ≈ 0%) |
| `jpeg75_blur` | 0.9093 | 0.9007 | +0.0086 | +0.0113 | 18.9 | Loại |

### TN 4.1 — Chuẩn hóa đặc trưng (`Feature Scaling`, trên `gaussian_s1`)
| Scaler | LogReg Val F1 | SVM-RBF Val F1 | LightGBM Val F1 | **StressAvg F1** | Kết luận |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `none` | 0.8674 | 0.8586 | 0.9035 | 0.8838 | Thiệt nặng cho LR/SVM |
| `standard` | 0.9007 | 0.9050 | 0.8992 | 0.9009 | Tốt |
| `robust` | 0.8812 | **0.6477** | 0.9018 | 0.7741 | Loại (SVM hỏng do IQR=0) |
| `minmax` | 0.9054 | 0.9018 | 0.9008 | 0.8986 | Tốt |
| **`yeo_johnson`** | **0.9122** | **0.9145** | **0.9029** | **0.9085** | **Chọn (Vượt trội mọi mặt)** |

### TN 4.2 — Giảm chiều & Chọn lọc đặc trưng (`scaler=yeo_johnson`)
| Phương pháp | Số chiều | LogReg F1 | SVM-RBF F1 | LightGBM F1 | **Avg Val F1** | **Avg Stress F1** | Avg Gap | Kết luận |
| :--- | ---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`none` (Giữ đủ)** | **692** | 0.9122 | 0.9145 | **0.9029** | **0.9099** | **0.9085** | 0.0901 | **Chọn chung** |
| `pca_90` | 128 | 0.8961 | 0.9081 | 0.8620 | 0.8887 | 0.8830 | 0.1113 | Loại (hại LGBM) |
| `pca_95` | 183 | 0.9112 | 0.9128 | 0.8572 | 0.8937 | 0.8884 | 0.1063 | Loại (hại LGBM) |
| `kbest_f_150` | 150 | 0.9073 | 0.9033 | 0.8850 | 0.8985 | 0.8945 | 0.0906 | Loại |
| `kbest_f_300` | 300 | **0.9159** | 0.9083 | 0.8995 | 0.9079 | 0.9020 | 0.0919 | Đứng #2 (tốt cho LR) |
| `kbest_mi_200` | 200 | 0.9035 | **0.9158** | 0.8938 | 0.9044 | 0.9003 | 0.0919 | Tốt cho SVM |
| `lda_4` | 4 | 0.7765 | 0.7784 | 0.6721 | 0.7423 | 0.7255 | 0.2577 | Loại (overfit nặng) |

### TN 4.3 — Cân bằng lớp (`Class Imbalance`)
| Phương pháp | LogReg F1 | SVM-RBF F1 | LightGBM F1 | **Avg Val F1** | Kết luận |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `none` | 0.9122 | 0.9145 | **0.9029** | 0.9099 | Mốc |
| **`class_weight`** | **0.9132** | **0.9155** | 0.9027 | **0.9105** | **Chọn** |
| `smote` | 0.9132 | 0.9136 | 0.8996 | 0.9088 | Loại (nhiễu chiều cao) |

---

## Giai Đoạn 5: Bảng Xếp Hạng 8 Mô Hình Học Máy Đơn Lẻ (5-Fold CV, 15 Optuna Trials/Model)

| Hạng | Mô hình | Họ thuật toán | Tiền xử lý | Val Macro-F1 (Mean ± Std) | Stress F1 | Train-Val Gap | Log-Loss | Brier | F1 từng lớp (`C / F / R / Sh / Su`) | Suy luận (ms) |
| :---: | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | **`LogReg`** | Linear | Yeo-Johnson | **0.9205 ± 0.0150** | **0.9188** | 0.0633 | 0.2782 | 0.1362 | `0.90 / 0.90 / 0.93 / 0.91 / 0.97` | **0.002** |
| **2** | **`SVM_RBF`** | Kernel | Yeo-Johnson | **0.9137 ± 0.0213** | 0.9110 | 0.0863 | **0.2664** | **0.1323** | `0.89 / 0.89 / 0.91 / 0.92 / 0.96` | 0.130 |
| **3** | **`XGBoost`** | Boosting | Raw (Tree) | **0.9128 ± 0.0190** | 0.9093 | 0.0872 | 0.2823 | 0.1373 | `0.89 / 0.89 / 0.91 / 0.92 / 0.96` | 0.006 |
| **4** | **`LightGBM`** | Boosting | Raw (Tree) | **0.9089 ± 0.0136** | 0.9088 | 0.0911 | 0.2965 | 0.1399 | `0.88 / 0.88 / 0.90 / 0.92 / 0.96` | 0.017 |
| 5 | `ExtraTrees` | Bagging | Raw (Tree) | 0.8821 ± 0.0151 | 0.8757 | 0.1179 | 0.5043 | 0.2402 | `0.84 / 0.85 / 0.89 / 0.88 / 0.95` | 0.213 |
| 6 | `RandomForest` | Bagging | Raw (Tree) | 0.8777 ± 0.0176 | 0.8704 | 0.1187 | 0.4317 | 0.2081 | `0.82 / 0.85 / 0.89 / 0.88 / 0.95` | 0.224 |
| 7 | `GaussianNB` | Probabilistic | Yeo-Johnson | 0.8424 ± 0.0215 | 0.8392 | 0.0191 | 2.2771 | 0.3037 | `0.79 / 0.79 / 0.84 / 0.86 / 0.94` | 0.006 |
| 8 | `kNN` | Distance | Yeo-Johnson | 0.8344 ± 0.0172 | 0.8357 | 0.0521 | 1.4980 | 0.2281 | `0.75 / 0.76 / 0.85 / 0.86 / 0.96` | 0.292 |

---

## Giai Đoạn 6: Bảng So Sánh Hiệu Chỉnh Xác Suất & Mô Hình Nhiều Tầng (5-Fold Nested CV)

| Kiến trúc | Loại | Val Macro-F1 (Mean ± Std) | Stress F1 | **Log-Loss (↓ tốt)** | **Brier (↓ tốt)** | F1 từng lớp (`C / F / R / Sh / Su`) | Ghi chú |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`Baseline_LogReg_Single`** | Đơn lẻ (#1 GĐ5) | **0.9205 ± 0.0150** | 0.9188 | 0.2782 | 0.1362 | `0.90 / 0.90 / 0.93 / 0.91 / 0.97` | Cao nhất Macro-F1 CV |
| **`Cascade_Refiner_foggy_rainy`** | **2-Tầng Cascade** | 0.9176 ± 0.0149 | 0.9189 | **0.2502** | 0.1237 | `0.90 / 0.89 / 0.92 / 0.91 / 0.97` | **Log-Loss tốt nhất** |
| `Stacking_2Layer_Diverse4` | 2-Tầng Stacking | 0.9169 ± 0.0215 | 0.9181 | 0.2632 | **0.1221** | `0.90 / 0.89 / 0.91 / 0.92 / 0.97` | **Brier tốt nhất** |
| `WeightedVoting_Top4` | Voting có trọng số | 0.9168 ± **0.0124** | 0.9188 | 0.2505 | 0.1238 | `0.90 / 0.89 / 0.92 / 0.91 / 0.97` | **Std thấp nhất** |
| `SoftVoting_Top4` | Voting đồng đều | 0.9150 ± 0.0145 | **0.9196** | 0.2538 | 0.1243 | `0.90 / 0.89 / 0.92 / 0.91 / 0.96` | **Stress F1 cao nhất** |
| `MultiView_2Layer_Stacking` | 2-Tầng Multi-View | 0.9128 ± 0.0133 | 0.9150 | 0.2672 | 0.1302 | `0.90 / 0.88 / 0.91 / 0.91 / 0.97` | 3 chuyên gia vật lý |

---

## Giai Đoạn 7: Bảng Đánh Giá Cuối Cùng Trên `Internal Test` (280 ảnh) & `alien_test` (30 ảnh niêm phong)

| Mô hình | Loại | Internal Macro-F1 | Internal Acc | Internal Log-Loss | Internal Brier | **External `alien_test` F1** | **External Acc** | Internal F1 từng lớp (`C/F/R/Sh/Su`) | Kết luận |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`WeightedVoting_Top4`** | **Ensemble (OOF-Weighted)** | **0.9181** | **92.14%** | **0.2463** | **0.1241** | **0.8657** | **90.00%** | `0.90/0.92/0.95/0.87/0.95` | **CHỌN TRIỂN KHAI DEMO** |
| `SoftVoting_Top4` | Ensemble (Equal) | 0.9181 | 92.14% | 0.2494 | 0.1250 | 0.7718 | 83.33% | `0.90/0.92/0.95/0.87/0.95` | Kém trên `alien_test` |
| `Cascade_2Layer_foggy_rainy` | 2-Tầng Cascade | 0.9146 | 91.79% | 0.2473 | 0.1251 | 0.8657 | 90.00% | `0.90/0.92/0.94/0.87/0.95` | #2 (rất mạnh & ổn định) |
| `LightGBM` | Đơn lẻ (#4 CV) | 0.9150 | 91.79% | 0.3021 | 0.1375 | **0.8714** | **90.00%** | `0.89/0.91/0.96/0.87/0.94` | Đơn lẻ tốt nhất trên Test |
| `Stacking_2Layer_Diverse4` | 2-Tầng Stacking | 0.9146 | 91.79% | 0.2980 | 0.1363 | 0.7718 | 83.33% | `0.90/0.92/0.94/0.87/0.95` | Hơi overfit Meta-Learner |
| `SVM_RBF` | Đơn lẻ (#2 CV) | 0.9083 | 91.07% | 0.2671 | 0.1354 | 0.7697 | 83.33% | `0.87/0.91/0.94/0.89/0.94` | Tốt nhưng kém `alien_test` |
| `XGBoost` | Đơn lẻ (#3 CV) | 0.9083 | 91.07% | 0.2811 | 0.1363 | 0.7718 | 83.33% | `0.89/0.90/0.95/0.87/0.93` | Tốt nhưng kém `alien_test` |
| `LogReg` | Đơn lẻ (#1 CV) | 0.9004 | 90.36% | 0.2902 | 0.1395 | 0.7718 | 83.33% | `0.88/0.89/0.93/0.86/0.94` | #1 CV nhưng giảm trên Test |

*Ghi chú triển khai:* File đóng gói `artifacts/weather_ml_pipeline.joblib` dung lượng **`3.40 MB`**, tốc độ trích đặc trưng + dự đoán trên CPU **`~19 ms/ảnh`**, không dùng bất kỳ mô hình Deep Learning nào.

---

## Nâng Cấp Bản Rút Gọn 200 Đặc Trưng (`WeightedVoting_Compact200`)

Sau khi kiểm chứng chọn lọc đặc trưng trực tiếp trên mô hình kết hợp `WeightedVoting_Top4` đã tinh chỉnh (`SelectKBest ANOVA K=200`, giảm **71% số chiều** từ `692 → 200`):

| Phiên bản | Số chiều | 5-Fold CV Macro-F1 | Internal Test F1 / Acc | External `alien_test` F1 / Acc | External Log-Loss | Dung lượng `.joblib` |
| :--- | ---: | :---: | :---: | :---: | :---: | :---: |
| `WeightedVoting_Top4` | 692 | 0.9147 ± 0.0139 | **0.9181 / 92.14%** | **0.8657 / 90.00%** | 0.3185 | 3.40 MB |
| **`WeightedVoting_Compact200`** | **200** | **0.9185 ± 0.0089** | **0.9119 / 91.43%** | **0.8408 / 86.67%** | **0.2534** | **0.89 MB** |

- **Kết luận đóng gói:** Chọn bản **`WeightedVoting_Compact200`** triển khai trong thư mục độc lập `2_web_app/` vì gọn nhẹ gấp **3.8 lần** (`0.89 MB`), ổn định nhất trên 5-Fold CV (`Std = 0.0089`), Log-Loss trên `alien_test` tốt nhất (`0.2534`) và vẫn giữ nguyên khả năng giải thích đặc trưng vật lý.
