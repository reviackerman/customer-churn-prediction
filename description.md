# Báo Cáo Thực Nghiệm: Dự Đoán Customer Churn Bằng Random Forest

## 1. Mô tả thực nghiệm và các giải pháp áp dụng vào mô hình

### 1.1. Mục tiêu thực nghiệm
Thực nghiệm nhằm xây dựng hệ thống dự đoán khả năng khách hàng rời bỏ dịch vụ (**Customer Churn**) trên bộ dữ liệu viễn thông `blastchar/telco-customer-churn`, kết hợp:
- Phân chia dữ liệu theo tỷ lệ **Train / Validation / Test = 80% / 10% / 10%**, kết hợp **kiểm chứng chéo `StratifiedKFold(n_splits=5)`** trên toàn bộ tập **Train + Validation (6,338 mẫu)**.
- Mô hình phân loại **Random Forest** (`RandomForestClassifier` trong `scikit-learn`) với **ngưỡng quyết định cố định `0.50`**.
- Xử lý mất cân bằng lớp (`26.54%` Churn = Yes) để nâng cao khả năng phát hiện khách hàng rời mạng (**Recall**) tại ngưỡng cố định `0.50` mà vẫn giữ cân bằng Precision và PR-AUC.
- Giao diện người dùng bằng **Flet** ([app.py](app.py)) hỗ trợ dự đoán trực tiếp và trực quan hóa kết quả đánh giá.

### 1.2. Các giải pháp áp dụng vào mô hình
Để khắc phục tình trạng bỏ sót hơn một nửa số khách hàng rời mạng khi dùng `class_weight=None` ở ngưỡng `0.50` (trước đó Recall Test chỉ đạt `47.06%`, `88/187` ca), cùng với yêu cầu chống rò rỉ dữ liệu và đánh giá đa chiều, các giải pháp sau được áp dụng trong [train_model.py](train_model.py):

1. **Đóng gói quy trình bằng `scikit-learn Pipeline` & `ColumnTransformer`**:
   - Toàn bộ bước điền khuyết và mã hóa one-hot được bọc cùng `RandomForestClassifier`, chỉ `fit` trên tập huấn luyện tương ứng và áp dụng nhất quán cho Validation, từng fold CV, Test và suy luận từ UI.
2. **Xử lý mất cân bằng lớp bằng trọng số lớp (`class_weight`) ở ngưỡng cố định `0.50`**:
   - Thử nghiệm từ không dùng trọng số (`None`), các mức trọng số tăng cường cho lớp dương (`{0: 1.0, 1: 1.8}`, `{0: 1.0, 1: 2.0}`, `{0: 1.0, 1: 2.2}`) đến `"balanced_subsample"` và `"balanced"`.
   - Việc gán trọng số cao hơn cho lớp `Churn = Yes` giúp tăng xác suất dự báo cho nhóm thiểu số ngay trong quá trình tách nút của cây quyết định, từ đó cải thiện rõ rệt **Recall** mà không cần thay đổi ngưỡng quyết định `0.50`.
3. **Chọn mô hình trên Validation theo F1-Score (ưu tiên PR-AUC khi hòa)**:
   - Khi ngưỡng quyết định cố định ở `0.50`, tối ưu trực tiếp theo **F1-Score** trên tập Validation (kết hợp tie-break theo **PR-AUC**) giúp cân bằng giữa **Recall** (giảm bỏ sót khách hàng rời mạng) và **Precision** (tránh cảnh báo giả quá mức), thay vì chọn cấu hình bảo thủ có Recall thấp.
4. **Điền giá trị thiếu theo đúng ngữ nghĩa nghiệp vụ (`TotalCharges = 0.0`)**:
   - 11 dòng có `TotalCharges` rỗng đều là khách hàng mới (`tenure = 0`, chưa phát sinh hóa đơn). Nhánh `total_charges` sử dụng `SimpleImputer(strategy="constant", fill_value=0.0)` kết hợp `fillna(0.0)` khi nạp dữ liệu, thay thế cho giá trị trung vị `1,397.48`.
5. **Đánh giá bổ sung PR-AUC & Kiểm chứng chéo `StratifiedKFold(n_splits=5)`**:
   - Tính đồng thời **PR-AUC (`average_precision_score`)** và **ROC-AUC** ở mọi giai đoạn; chạy **5-Fold StratifiedKFold** trên toàn bộ `6,338` mẫu Train + Validation để kiểm chứng tính ổn định (Mean ± Std).

---

## 2. Mô tả tập dữ liệu và tiền xử lý

### 2.1. Tổng quan tập dữ liệu
- **Nguồn dữ liệu**: `blastchar/telco-customer-churn` ([WA_Fn-UseC_-Telco-Customer-Churn.csv](data/WA_Fn-UseC_-Telco-Customer-Churn.csv)).
- **Kích thước**: `7,043` bản ghi, `21` cột ban đầu.
- **Biến mục tiêu (`Churn`)**:
  - `No` (0 — ở lại): `5,174` mẫu (`73.46%`).
  - `Yes` (1 — rời bỏ): `1,869` mẫu (`26.54%`).
- **Biến loại bỏ**: `customerID`.
- **19 đặc trưng đầu vào**:
  - **4 đặc trưng số**: `SeniorCitizen`, `tenure`, `MonthlyCharges` (nhánh `num`), và `TotalCharges` (nhánh `total_charges`).
  - **15 đặc trưng phân loại**: `gender`, `Partner`, `Dependents`, `PhoneService`, `MultipleLines`, `InternetService`, `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies`, `Contract`, `PaperlessBilling`, `PaymentMethod`.

### 2.2. Tiền xử lý dữ liệu
1. **Chuyển đổi biến mục tiêu**: `Yes` → `1`, `No` → `0`.
2. **Làm sạch `TotalCharges`**: Ép kiểu `pd.to_numeric(..., errors="coerce")` và điền `0.0` cho `11` dòng rỗng (`tenure = 0`), kết hợp `SimpleImputer(strategy="constant", fill_value=0.0)` trong `Pipeline`.
3. **Biến số khác & biến phân loại**: `SimpleImputer(strategy="median")` cho `SeniorCitizen`, `tenure`, `MonthlyCharges`; `SimpleImputer(strategy="most_frequent")` + `OneHotEncoder(handle_unknown="ignore")` cho 15 biến phân loại.

### 2.3. Phân chia dữ liệu theo tỷ lệ 80 - 10 - 10
Chia hai bước bằng `train_test_split` với `stratify` và `random_state=42`:

| Tập dữ liệu | Số lượng mẫu | Tỷ lệ thực tế | Tỷ lệ Churn (`Yes`) |
| :--- | :---: | :---: | :---: |
| **Train** | 5,634 | 79.99% | 26.54% |
| **Validation** | 704 | 10.00% | 26.56% |
| **Test** | 705 | 10.01% | 26.52% |
| **Tổng cộng** | **7,043** | **100.00%** | **26.54%** |

*(Tập Train + Validation gồm `6,338` mẫu dùng cho `StratifiedKFold(n_splits=5)`; tập Test `705` mẫu được giữ độc lập hoàn toàn).*

---

## 3. Huấn luyện mô hình

### 3.1. Tìm kiếm siêu tham số trên Validation (Ngưỡng `0.50`)
Thử nghiệm 6 cấu hình `RandomForestClassifier(random_state=42, n_jobs=-1)` trên Train (`5,634` mẫu) và đánh giá trên Validation (`704` mẫu):

| Lần thử | `n_estimators` | `max_depth` | `min_samples_leaf` | `class_weight` | Val Accuracy | Val Precision | Val Recall | Val F1 | Val ROC-AUC | Val PR-AUC |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 200 | 8 | 3 | `None` | 81.68% | 69.08% | 56.15% | 61.95% | 0.8476 | 0.6767 |
| **2 (Chọn)** | **300** | **8** | **3** | **`{0: 1.0, 1: 1.8}`** | **78.12%** | **56.96%** | **72.19%** | **63.68%** | **0.8478** | **0.6754** |
| 3 | 300 | 12 | 5 | `{0: 1.0, 1: 2.0}` | 77.13% | 55.33% | 72.19% | 62.65% | 0.8482 | 0.6771 |
| 4 | 300 | 8 | 3 | `{0: 1.0, 1: 2.2}` | 75.99% | 53.41% | 75.40% | 62.53% | 0.8488 | 0.6750 |
| 5 | 300 | 12 | 5 | `"balanced_subsample"` | 76.56% | 54.23% | 75.40% | 63.09% | 0.8480 | 0.6717 |
| 6 | 300 | 10 | 8 | `"balanced"` | 73.72% | 50.34% | 79.14% | 61.54% | 0.8476 | 0.6736 |

### 3.2. Cấu hình được lựa chọn & Kiểm chứng chéo 5-Fold
- **Siêu tham số tối ưu (chọn theo Validation F1-Score)**: `n_estimators=300`, `max_depth=8`, `min_samples_leaf=3`, `class_weight={0: 1.0, 1: 1.8}`, ngưỡng quyết định cố định `0.50`.
- Kết quả `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` trên `6,338` mẫu Train + Validation:

| Fold | Accuracy | Precision | Recall | F1-Score | ROC-AUC | PR-AUC |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Fold 1 | 80.99% | 63.23% | 67.56% | 65.32% | 0.8641 | 0.7085 |
| Fold 2 | 78.63% | 59.07% | 63.80% | 61.34% | 0.8341 | 0.6415 |
| Fold 3 | 78.71% | 58.27% | 70.03% | 63.61% | 0.8449 | 0.6509 |
| Fold 4 | 78.14% | 56.91% | 72.32% | 63.70% | 0.8466 | 0.6667 |
| Fold 5 | 78.06% | 56.90% | 71.13% | 63.23% | 0.8509 | 0.6682 |
| **Mean ± Std** | **78.91% ± 1.20%** | **58.88% ± 2.60%** | **68.97% ± 3.38%** | **63.44% ± 1.42%** | **0.8481 ± 0.0109** | **0.6672 ± 0.0257** |

---

## 4. Kết quả và đánh giá mô hình

### 4.1. Tổng hợp kết quả Train / Validation / 5-Fold CV / Test (Ngưỡng `0.50`)

| Chỉ số (Metric) | Train (80% - 5,634) | Validation (10% - 704) | 5-Fold CV (Train+Val - 6,338) | Test (10% - 705) |
| :--- | :---: | :---: | :---: | :---: |
| **Accuracy** | 82.36% | 78.12% | 78.91% ± 1.20% | 77.59% |
| **Precision (`Churn=Yes`)** | 63.96% | 56.96% | 58.88% ± 2.60% | 56.68% |
| **Recall (`Churn=Yes`)** | 76.79% | 72.19% | 68.97% ± 3.38% | 65.78% |
| **F1-Score** | 69.79% | 63.68% | 63.44% ± 1.42% | 60.89% |
| **ROC-AUC** | 0.8987 | 0.8478 | 0.8481 ± 0.0109 | 0.8377 |
| **PR-AUC (`average_precision`)** | 0.7476 | 0.6754 | 0.6672 ± 0.0257 | 0.6300 |

### 4.2. Ma trận nhầm lẫn (Confusion Matrix) trên tập Test (705 mẫu, ngưỡng `0.50`)

| Thực tế \ Dự đoán | Dự đoán: No | Dự đoán: Yes |
| :--- | :---: | :---: |
| **Thực tế: No** | **424** (True Negative) | **94** (False Positive) |
| **Thực tế: Yes** | **64** (False Negative) | **123** (True Positive) |

- Số ca rời mạng (`Churn = Yes`) bắt được trên tập Test tăng từ **88 / 187 (`47.06%`)** lên **123 / 187 (`65.78%`)**, giảm số ca bỏ sót từ `99` xuống còn `64`.
- **F1-Score trên tập Test** tăng từ `55.17%` lên **`60.89%`**, đồng thời Accuracy vẫn duy trì ở mức `77.59%` và Precision đạt `56.68%`.

### 4.3. Top 10 đặc trưng quan trọng nhất (Feature Importances)

| Hạng | Đặc trưng | Mức độ quan trọng |
| :---: | :--- | :---: |
| 1 | `Contract_Month-to-month` | 0.1449 |
| 2 | `tenure` | 0.1319 |
| 3 | `TotalCharges` | 0.0907 |
| 4 | `OnlineSecurity_No` | 0.0703 |
| 5 | `Contract_Two year` | 0.0626 |
| 6 | `InternetService_Fiber optic` | 0.0625 |
| 7 | `TechSupport_No` | 0.0551 |
| 8 | `MonthlyCharges` | 0.0543 |
| 9 | `PaymentMethod_Electronic check` | 0.0422 |
| 10 | `InternetService_DSL` | 0.0213 |

### 4.4. Đánh giá tổng quan
- **Hiệu quả xử lý mất cân bằng ở ngưỡng `0.50`**: Việc áp dụng `class_weight={0: 1.0, 1: 1.8}` kết hợp tiêu chí chọn mô hình theo Validation F1-Score giúp mô hình vượt xa ngưỡng 50% Recall trên Test (`65.78%`, phát hiện `123/187` khách hàng rời mạng) và nâng F1 Test lên `60.89%`, trong khi vẫn giữ ROC-AUC ổn định (`0.8377` trên Test, `0.8481 ± 0.0109` trên 5-Fold CV).
- **Sự đánh đổi (Trade-off)**: Để bắt thêm `+35` khách hàng thực sự rời mạng trên tập Test, số cảnh báo nhầm (`False Positive`) tăng từ `44` lên `94`. Trong bài toán giữ chân khách hàng viễn thông, chi phí bỏ sót một khách hàng rời mạng thường lớn hơn nhiều so với chi phí gửi ưu đãi giữ chân nhầm, nên mức đánh đổi này hợp lý hơn rõ rệt. Nếu doanh nghiệp muốn bắt thêm nhiều hơn nữa (`~75–79%` Recall), có thể chọn cấu hình `class_weight="balanced"` hoặc `{0: 1.0, 1: 2.2}`.
