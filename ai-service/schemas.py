from typing import Literal, Optional

from pydantic import BaseModel, Field


class RecognizeResponse(BaseModel):
    request_id: str                                   # do backend/desktop sinh, trả lại nguyên vẹn
    status: Literal["ok", "no_vehicle", "no_plate", "bad_image"]

    # ---- xe (từ model COCO) ----
    vehicle_type: Optional[str] = None                # motorcycle | car | bus | truck | None
    vehicle_type_source: Optional[str] = None         # detector (từ ảnh xe) | plate_layout (đoán từ dạng biển) | None
    vehicle_conf: Optional[float] = None
    vehicle_bbox: Optional[list[int]] = None          # [x1, y1, x2, y2] trên ảnh gốc

    # ---- biển số ----
    plate_text: Optional[str] = None                  # "50Z6788"  (không dấu, dùng tra DB)
    plate_display: Optional[str] = None               # "50Z-6788" (hiển thị)
    plate_type: Optional[str] = None                  # civil | electric_moto | trailer | military | diplomatic | temp | unknown
    plate_conf: Optional[float] = None                # điểm OCR thấp nhất các dòng (0-1)
    plate_valid: bool = False                         # đúng định dạng biển VN
    plate_layout: Optional[str] = None                # 1line | 2line
    plate_lines_raw: Optional[list[str]] = None       # chuỗi thô từng dòng, để đối soát
    plate_bbox: Optional[list[int]] = None
    plate_det_conf: Optional[float] = None            # độ tin cậy của khung biển (YOLO)
    plate_crop_b64: Optional[str] = None              # ảnh biển cắt, JPEG base64

    # ---- quyết định ----
    needs_review: bool = True                         # True: backend KHÔNG tự trừ tiền
    review_reasons: list[str] = Field(default_factory=list)

    # ---- thông tin phụ ----
    num_vehicles: int = 0
    num_plates: int = 0
    ocr_model: Optional[str] = None
    timings_ms: dict[str, float] = Field(default_factory=dict)