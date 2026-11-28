"""
ai-service/config.py
Cấu hình chung cho ai-service. Đường dẫn, ngưỡng, bảng sửa lỗi OCR đều nằm ở đây,
các file khác chỉ import, không hard-code.
"""
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
WEIGHTS_DIR = Path(os.getenv("WEIGHTS_DIR", BASE_DIR / "weights"))

# =====================================================================
# 1. MODEL
# =====================================================================
def _model_path(env_name: str, default: Path) -> Path:
    """Đường dẫn model, ghi đè được bằng biến môi trường. Đường dẫn tương đối tính từ thư mục ai-service/."""
    p = Path(os.getenv(env_name, str(default)))
    return p if p.is_absolute() else BASE_DIR / p


# ĐỔI MODEL Ở ĐÂY (hoặc không sửa file, chỉ đặt biến môi trường, xem README):
#   PLATE_MODEL=weights/model_moi.pt python pipeline.py anh.jpg
# Chấp nhận cả .onnx (khi triển khai) lẫn .pt (khi thử nghiệm, cần torch).
VEHICLE_MODEL_PATH = _model_path("VEHICLE_MODEL", WEIGHTS_DIR / "yolo26n.onnx")            # COCO, detect xe
PLATE_MODEL_PATH = _model_path("PLATE_MODEL", WEIGHTS_DIR / "yolo26n_bienso_best.onnx")   # 1 class: bien_so

# imgsz phải trùng với imgsz lúc export từng file ONNX
VEHICLE_IMGSZ = 640
PLATE_IMGSZ = 640

DEVICE = os.getenv("DEVICE", "cpu")      # "cpu" hoặc "0" nếu dùng onnxruntime-gpu

# =====================================================================
# 2. DETECT XE (id class COCO)
# =====================================================================
VEHICLE_CLASSES = {
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
}
VEHICLE_CONF = 0.35
VEHICLE_IOU = 0.5
VEHICLE_PAD = 0.08                       # nới bbox xe, biển hay nằm sát mép dưới

# Không detect được xe thì chạy model biển trên toàn ảnh.
# Khi dùng cách này: vehicle_type = None và needs_review = True (backend không tự tính tiền)
# (chỉ áp dụng khi VEHICLE_SOURCE = "detector")
FALLBACK_DETECT_FULL_IMAGE = True

# ---- LOẠI XE LẤY TỪ ĐÂU? (quan trọng với camera chỉ chụp vùng biển ở đầu/đuôi xe) ----
#   "detector"     : chỉ dùng model COCO (cần thấy đủ phần xe trong ảnh)
#   "plate_layout" : KHÔNG chạy model xe; đoán loại xe từ dạng biển (2 dòng -> xe máy, 1 dòng -> ô tô)
#   "auto"         : thử model COCO trước; biển nào không gán được cho xe thì đoán từ dạng biển
# Camera chỉ chụp vùng biển: dùng "auto" hoặc "plate_layout".
VEHICLE_SOURCE = os.getenv("VEHICLE_SOURCE", "auto")
LAYOUT_TO_VEHICLE = {"2line": "motorcycle", "1line": "car"}
# Loại xe đoán từ dạng biển chỉ phân biệt được xe máy / ô tô (không tách xe tải, xe khách; ô tô biển vuông
# sẽ bị coi là xe máy). True: các ca này luôn chuyển nhân viên duyệt.
REVIEW_IF_VEHICLE_FROM_LAYOUT = False

# =====================================================================
# 3. DETECT BIỂN SỐ
# =====================================================================
PLATE_CONF = 0.30
PLATE_IOU = 0.5
PLATE_PAD = 0.05                         # nới bbox biển, tránh mất ký tự sát mép

# =====================================================================
# 4. CROP BIỂN TRƯỚC KHI OCR
# =====================================================================
TWO_LINE_RATIO = 2.5                     # w/h <= 2.5: biển 2 dòng, > 2.5: 1 dòng
OCR_MIN_HEIGHT = 64                      # dòng thấp hơn mức này thì upscale trước khi đọc
GAP_SEARCH_RANGE = (0.30, 0.70)          # tìm khe giữa 2 dòng trong khoảng 30-70% chiều cao
GAP_MAX_RATIO = 0.60                     # khe phải "thưa" hơn 60% mật độ trung bình, nếu không cắt giữa
MIN_LINE_HEIGHT = 8                      # dòng cắt ra thấp hơn mức này coi như cắt hỏng

# =====================================================================
# 5. OCR (PaddleOCR 3.7+, PP-OCRv6, chỉ dùng model nhận dạng chữ, không dùng detect)
# =====================================================================
OCR_MODEL = os.getenv("OCR_MODEL", "PP-OCRv6_small_rec")   # hoặc "PP-OCRv6_medium_rec"
OCR_CONF_MIN = 0.60                      # điểm thấp nhất của các dòng dưới mức này -> needs_review
PLATE_MIN_LEN = 7                        # độ dài biển dân sự (biển quân đội 6 ký tự xử lý nhánh riêng)
PLATE_MAX_LEN = 10                       # tối đa 10 ký tự (VD xe máy điện 29MD112345)

# =====================================================================
# 6. LƯU ẢNH GỠ LỖI (debug_crops/)
#    Mỗi lần đọc sinh 1 thư mục: crop.jpg, line_1.jpg, line_2.jpg, result.json
#    Khi chạy thật nên tắt hoặc để backend/StorageService lo việc lưu ảnh.
# =====================================================================
SAVE_DEBUG_CROPS = os.getenv("SAVE_DEBUG_CROPS", "1") == "1"
DEBUG_DIR = Path(os.getenv("DEBUG_DIR", BASE_DIR / "debug_crops"))
DEBUG_KEEP = 300                         # giữ tối đa 300 thư mục gần nhất, xóa bản cũ

# =====================================================================
# 7. QUY TẮC needs_review
# =====================================================================
REVIEW_IF_NO_REGEX_MATCH = True
REVIEW_IF_VEHICLE_PLATE_MISMATCH = True  # loại xe và dạng biển mâu thuẫn
REVIEW_IF_NO_VEHICLE = True              # đi theo FALLBACK_DETECT_FULL_IMAGE
REVIEW_IF_SPECIAL_PLATE = True           # <-- MỚI: quân đội/ngoại giao/tạm vẫn duyệt ưu tiên/miễn phí
REVIEW_IF_MULTIPLE_PLATES = True         # ảnh có nhiều biển -> nhân viên xác nhận xe nào

# =====================================================================
# 8. DANH SÁCH HỢP LỆ CỦA BIỂN VN
# =====================================================================
# Mã tỉnh (2 số đầu). Sau sáp nhập 34 tỉnh (01/07/2025) các mã cũ vẫn được dùng
# (Phụ lục II, Thông tư 51/2025/TT-BCA). Nên đối chiếu từng mã với phụ lục này trước khi nộp.
PROVINCE_CODES = {
    "11", "12", "14", "15", "16", "17", "18", "19", "20", "21", "22", "23", "24",
    "25", "26", "27", "28", "29", "30", "31", "32", "33", "34", "35", "36", "37",
    "38", "39", "40", "41", "43", "47", "48", "49", "50", "51", "52", "53", "54",
    "55", "56", "57", "58", "59", "60", "61", "62", "63", "64", "65", "66", "67",
    "68", "69", "70", "71", "72", "73", "74", "75", "76", "77", "78", "79", "80",
    "81", "82", "83", "84", "85", "86", "88", "89", "90", "92", "93", "94", "95",
    "97", "98", "99",
}

# Chữ series dân sự hợp lệ (không có I, J, O, Q, R, W).
# Chữ R dùng cho rơ-moóc (R, RM); biển quân đội/ngoại giao/tạm có danh sách riêng bên dưới.
VALID_SERIES_LETTERS = set("ABCDEFGHKLMNPSTUVXYZ")

# <-- MỚI: Mã đơn vị quân đội (biển đỏ: 2 chữ + 4 số)
MILITARY_PREFIXES = {
    "AA", "AB", "AC", "AD", "AM", "AN", "AP", "AT", "AV",
    "BB", "BC", "BH", "BK", "BL", "BP", "BT",
    "CA", "CB", "CC", "CD", "CH", "CK", "CM", "CP", "CT", "CV",
    "HA", "HB", "HC", "HD", "HE", "HH", "HN", "HQ", "HT",
    "KA", "KB", "KC", "KD", "KK", "KP", "KT", "KV",
    "PA", "PG", "PK", "PM", "PP", "PQ", "PT", "PX",
    "QA", "QB", "QH", "QK", "QM", "QP", "QT",
    "TC", "TH", "TK", "TM", "TN", "TT",
    "VB", "VH", "VK", "VT",
}

# <-- MỚI: Mã biển ngoại giao / nước ngoài / tổ chức quốc tế / nhân viên kỹ thuật
DIPLOMATIC_CODES = ("NG", "NN", "QT", "CV")

# =====================================================================
# 9. SỬA NHẦM KÝ TỰ OCR
#    Chỉ giữ các cặp thực sự xảy ra: sau khi đo OCR trên 100-200 biển
#    có đáp án, in ma trận nhầm lẫn rồi bỏ bớt cặp thừa.
# =====================================================================
# Vị trí phải là SỐ: chữ -> số
TO_DIGIT = {
    "O": "0", "Q": "0", "D": "0",
    "I": "1", "L": "1",
    "Z": "2",
    "S": "5",
    "G": "6",
    "B": "8",
}

# Vị trí phải là CHỮ: số -> chữ hợp lệ (không map sang I, O, Q, W)
TO_LETTER = {
    "0": "D",
    "2": "Z",
    "4": "A",
    "5": "S",
    "6": "G",
    "8": "B",
}

# Chữ OCR đọc ra nhưng không tồn tại trên biển dân sự -> chữ hợp lệ gần nhất
INVALID_LETTER_FIX = {"O": "D", "Q": "D", "I": "L", "W": "M"}

# Cặp số hay nhầm: thử thay thế rồi giữ phương án khớp PROVINCE_CODES
DIGIT_CONFUSION = {
    "3": ["8", "5"],
    "8": ["3", "6"],
    "5": ["6", "3"],
    "6": ["5", "8"],
    "1": ["7"],
    "7": ["1"],
    "4": ["9"],
    "9": ["4"],
}
# Nhầm chữ với chữ (B/R/P/D, M/N, U/V, E/F, C/G) KHÔNG sửa bằng luật:
# dùng conf thấp, vote nhiều frame hoặc needs_review.

# =====================================================================
# 10. SERVICE
# =====================================================================
MAX_IMAGE_MB = 10
RETURN_PLATE_CROP_B64 = True             # trả ảnh biển cắt nhỏ cho UI duyệt ca
CROP_JPEG_QUALITY = 85