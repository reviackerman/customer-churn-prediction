# Customer Churn Prediction

Demo dự đoán khách hàng rời bỏ dịch vụ (Customer Churn) sử dụng bộ dữ liệu **blastchar/telco-customer-churn** (7,043 khách hàng), chia theo tỷ lệ **Train 80% / Validation 10% / Test 10%** với mô hình **Random Forest** và giao diện desktop bằng **Flet**.

## Cấu trúc thư mục

- `data/WA_Fn-UseC_-Telco-Customer-Churn.csv`: Dữ liệu Telco Customer Churn.
- `train_model.py`: Script tiền xử lý, chia Train/Validation/Test (80/10/10), chọn siêu tham số trên Validation, đánh giá trên Test và lưu model + metrics vào `artifacts/`.
- `app.py`: Giao diện Flet gồm 2 tab:
  1. **Dự đoán khách hàng**: Nhập thông tin khách hàng hoặc chọn mẫu thử từ tập Test để xem xác suất Churn.
  2. **Đánh giá mô hình**: Hiển thị tỷ lệ chia dữ liệu, Accuracy, Precision, Recall, F1, ROC-AUC, Confusion Matrix và Top 10 Feature Importances.

## Cách chạy

1. Cài đặt các thư viện python cần thiết:
   ```powershell
   pip install -r requirements.txt
   ```
2. Huấn luyện mô hình (tùy chọn — `app.py` tự động chạy nếu chưa có `artifacts/`):
   ```powershell
   python train_model.py
   ```
3. Khởi chạy giao diện Flet:
   ```powershell
   python app.py
   ```
