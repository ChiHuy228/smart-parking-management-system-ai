# Hệ thống Quản lý Bãi đỗ Xe Thông minh (Smart Parking Management System)

Hệ thống nhận diện biển số xe cho trạm BOT / bãi đỗ xe sử dụng YOLO (hướng tới YOLOv26), PaddleOCR, điều khiển barrier thời gian thực qua WebSockets, thanh toán tự động VietQR (PayOS Webhook) và thông báo SMS, kết hợp cùng Spring Boot, ReactJS và JavaFX.
3

- **Em gửi thầy link Drive( chứa model ):https://drive.google.com/drive/folders/1jX9Ec4dji4chS_nZAIey-xVszx1N4s_F?usp=sharing

---

## G2.2 — Tiền xử lý, Làm sạch & Thống kê Dataset Biển số

### 1. Kiến trúc & Quy ước chuẩn hóa dữ liệu
- **Nguồn dữ liệu:** https://drive.google.com/drive/folders/1UsW0bQIMbOKDrBRZJLKh4pNtY9bV2jK-?usp=sharing
- **Tổng số ảnh:** **9.117 ảnh** (chia chuẩn **Train: 7.293 (80.0%)** / **Valid: 912 (10.0%)** / **Test: 912 (10.0%)**).
- **Quy ước nhãn (`data.yaml`):** Gộp toàn bộ nhãn về **1 lớp duy nhất** `0: bien_so` (`nc: 1`, `names: ['bien_so']`), chuẩn hóa định dạng YOLO bounding box gồm 5 giá trị trên mỗi dòng (`class_id cx cy w h`).
- **Ảnh nền trống:** **0 ảnh (0.0%)** ở cả 3 tập sau bước rà soát và cập nhật bản mới.

### 2. Bảng thống kê tổng quan
| Tập dữ liệu | Số ảnh | Tỷ lệ ảnh | Ảnh nền trống | Số khung biển số | TB khung/ảnh |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Train** | 7,293 | 80.0% | 0 | 7,473 | 1.02 |
| **Valid** | 912 | 10.0% | 0 | 917 | 1.01 |
| **Test** | 912 | 10.0% | 0 | 923 | 1.01 |
| **Tổng cộng** | **9,117** | **100.0%** | **0 (0.0%)** | **9,313** | **1.02** |

### 3. Kiểm tra chất lượng nhãn & Phân bố khung
- **Phân bố `class_id`:** `{0: 9313}` (tổng **9.313 khung biển số** hợp lệ).
- **Lỗi định dạng (`!= 5 số`):** `0`.
- **Khung vượt biên `[0, 1]`:** `0`.
- **Phân bố kích thước khung (quy đổi `640×640`):**
  - Nhỏ (`< 32×32 px`): **767** (`8.2%`)
  - Vừa (`32×32 – 96×96 px`): **5.243** (`56.3%`)
  - Lớn (`>= 96×96 px`): **3.303** (`35.5%`)
- **Ước lượng dạng khung theo tỷ lệ `w/h` (tham khảo):**
  - Biển dài 1 dòng (`w/h > 2.5`): **4.497** (`48.3%`)
  - Biển vuông 2 dòng (`w/h <= 2.5`): **4.816** (`51.7%`)

### 4. Công cụ & Cấu trúc thư mục tiền xử lý
- `tienxuly/convert_labels.py`: Chuyển đổi nhãn đa giác (11 số) sang chuẩn YOLO bbox (5 số) và gộp về `class_id = 0`.
- `tienxuly/test_bbox.py`: Vẽ bounding box trực quan lên ảnh để kiểm chứng nhãn.
- `tienxuly/stats_dataset.py`: Quét toàn bộ dataset, kiểm tra lỗi định dạng/vượt biên, thống kê số lượng, kích thước khung và tỷ lệ `w/h`.
- `requirements.txt`: Danh sách thư viện Python cho bước tiền xử lý và thống kê.
- `.gitignore`: Loại trừ thư mục dữ liệu nặng (`dataset_bienso/`), file nén/trọng số và thư mục tạm khi đẩy code lên GitHub.

### 5. Hướng dẫn chạy nhanh
```bash
pip install -r requirements.txt

cd tienxuly
#Chuyển đổi nhãn đa giác (11 số) sang chuẩn YOLO bbox (5 số) và gộp về `class_id = 0`.
python3 convert_labels.py --src ../dataset_bienso/train/labels --dst ../dataset_bienso/train/labels_new --cls 0 --mode polygon
python3 convert_labels.py --src ../dataset_bienso/valid/labels --dst ../dataset_bienso/valid/labels_new --cls 0 --mode polygon
python3 convert_labels.py --src ../dataset_bienso/test/labels  --dst ../dataset_bienso/test/labels_new  --cls 0 --mode polygon
#Thay thế labels
rm -rf ../dataset_bienso/train/labels ../dataset_bienso/valid/labels ../dataset_bienso/test/labels
mv ../dataset_bienso/train/labels_new ../dataset_bienso/train/labels
mv ../dataset_bienso/valid/labels_new ../dataset_bienso/valid/labels
mv ../dataset_bienso/test/labels_new ../dataset_bienso/test/labels
#In ra thông số
python3 stats_dataset.py --root ../dataset_bienso --plot stats_chart.png


## THẦY LẤY CÁI FILE TRONG MODEL EM ĐỂ TRONG DRIVE THẦY ĐỂ VÀO TRONG ai-service/weights 


## THỬ NGHIỆM chạy test model
# 1. Tạo môi trường
conda create -n huanluyenbienso python=3.11 -y
conda activate huanluyenbienso

# 2. Cài thư viện
cd ai-service
pip install -r requirements.txt


# Có thể kiểm tra chạy thử em có làm 1 file demo cho thầy ở trong folder AI-service và thấy chạy lệnh ở dưới nha thầy 
uvicorn service:app --host 0.0.0.0 --port 8000


THẦY CÓ THỂ TẢI LÊN 1 ẢNH BIỂN SỐ 