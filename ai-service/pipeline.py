from __future__ import annotations

import base64
import json
import threading
import time
import uuid
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

import config as C
from ocr_reader import _safe_tag, get_reader

# Các tùy chọn mới: nếu config.py chưa khai báo thì dùng mặc định (cùng cách với ocr_reader.py)
_REVIEW_IF_MULTIPLE = getattr(C, "REVIEW_IF_MULTIPLE_PLATES", True)


# =====================================================================
# Hình học
# =====================================================================
def _area(b) -> float:
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def _center(b) -> tuple[float, float]:
    return (b[0] + b[2]) / 2, (b[1] + b[3]) / 2


def _pad_box(b, pad: float, w: int, h: int) -> list[float]:
    """Nới khung ra pad (tỉ lệ theo kích thước khung) và kẹp trong ảnh."""
    pw, ph = (b[2] - b[0]) * pad, (b[3] - b[1]) * pad
    return [max(0.0, b[0] - pw), max(0.0, b[1] - ph), min(float(w), b[2] + pw), min(float(h), b[3] + ph)]


def _as_int_box(b) -> list[int]:
    return [int(round(v)) for v in b]


# =====================================================================
# Bước 1-2: detect (dùng chung cho model xe và model biển)
# =====================================================================
def _detect(model, img: np.ndarray, imgsz: int, conf: float, iou: float) -> list[dict]:
    r = model.predict(img, imgsz=imgsz, conf=conf, iou=iou, device=C.DEVICE, verbose=False)[0]
    if r.boxes is None or len(r.boxes) == 0:
        return []
    xyxy = r.boxes.xyxy.cpu().numpy()
    cf = r.boxes.conf.cpu().numpy()
    cl = r.boxes.cls.cpu().numpy().astype(int)
    return [{"box": [float(v) for v in xyxy[i]], "conf": float(cf[i]), "cls": int(cl[i])}
            for i in range(len(cf))]


def filter_vehicles(dets: list[dict]) -> list[dict]:
    """Chỉ giữ các class xe (VEHICLE_CLASSES) và gắn tên loại xe."""
    out = []
    for d in dets:
        if d["cls"] in C.VEHICLE_CLASSES:
            out.append({**d, "type": C.VEHICLE_CLASSES[d["cls"]]})
    return out


# =====================================================================
# Bước 3-4: gán biển cho xe, chọn cặp chính
# =====================================================================
def match_vehicle(plate_box, vehicles: list[dict], w: int, h: int) -> Optional[dict]:
    """Xe chứa tâm khung biển (khung xe nới VEHICLE_PAD). Nhiều xe chứa -> xe có khung nhỏ nhất."""
    cx, cy = _center(plate_box)
    cands = []
    for v in vehicles:
        x1, y1, x2, y2 = _pad_box(v["box"], C.VEHICLE_PAD, w, h)
        if x1 <= cx <= x2 and y1 <= cy <= y2:
            cands.append(v)
    return min(cands, key=lambda v: _area(v["box"])) if cands else None


def pick_primary(plates: list[dict]) -> dict:
    """Ưu tiên biển đã gán được xe, sau đó đến (độ tin cậy detect × diện tích khung)."""
    return max(plates, key=lambda p: (p["vehicle"] is not None, p["conf"] * _area(p["box"])))


# =====================================================================
# Bước 5: cắt biển
# =====================================================================
def crop_plate(img: np.ndarray, box) -> np.ndarray:
    h, w = img.shape[:2]
    x1, y1, x2, y2 = _as_int_box(_pad_box(box, C.PLATE_PAD, w, h))
    return img[y1:y2, x1:x2]


# =====================================================================
# Bước 6: đối chiếu loại xe với dạng biển  (SỬA LUẬT Ở ĐÂY)
# =====================================================================
def check_mismatch(vehicle_type: Optional[str], layout: str, plate_type: str) -> Optional[str]:
    """
    Trả lý do mâu thuẫn hoặc None. Chỉ gắn cờ cho các ca gần như chắc chắn sai:
      - xe máy mà biển 1 dòng dài
      - xe máy mà biển rơ-moóc
      - ô tô/xe khách/xe tải mà biển xe máy điện (MD)
    Ô tô có biển 2 dòng (vuông) là hợp lệ nên KHÔNG gắn cờ.
    """
    if vehicle_type is None:
        return None
    if vehicle_type == "motorcycle":
        if layout == "1line":
            return "mismatch:motorcycle_with_1line_plate"
        if plate_type == "trailer":
            return "mismatch:motorcycle_with_trailer_plate"
    else:
        if plate_type == "electric_moto":
            return f"mismatch:{vehicle_type}_with_electric_moto_plate"
    return None


# =====================================================================
# Vẽ ảnh gỡ lỗi
# =====================================================================
def draw_result(img: np.ndarray, vehicle: Optional[dict], plate: Optional[dict], res: dict) -> np.ndarray:
    out = img.copy()
    if vehicle is not None:
        x1, y1, x2, y2 = _as_int_box(vehicle["box"])
        cv2.rectangle(out, (x1, y1), (x2, y2), (0, 200, 0), 2)
        cv2.putText(out, f"{vehicle['type']} {vehicle['conf']:.2f}", (x1, max(15, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 0), 2)
    if plate is not None:
        x1, y1, x2, y2 = _as_int_box(plate["box"])
        cv2.rectangle(out, (x1, y1), (x2, y2), (0, 0, 255), 2)
        label = f"{res.get('plate_display') or '?'} ({res.get('plate_conf')})"
        cv2.putText(out, label, (x1, min(out.shape[0] - 6, y2 + 22)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    return out


def _save_pipeline_debug(tag: str, img, vehicle, plate, res: dict) -> None:
    d = Path(getattr(C, "DEBUG_DIR", C.BASE_DIR / "debug_crops")) / tag
    d.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(d / "annotated.jpg"), draw_result(img, vehicle, plate, res))
    slim = {k: v for k, v in res.items() if k != "plate_crop_b64"}
    (d / "pipeline_result.json").write_text(json.dumps(slim, ensure_ascii=False, indent=2), encoding="utf-8")


# =====================================================================
# Lớp chính
# =====================================================================
def _empty_result(status: str) -> dict:
    return {
        "status": status,
        "vehicle_type": None, "vehicle_type_source": None, "vehicle_conf": None, "vehicle_bbox": None,
        "plate_text": None, "plate_display": None, "plate_type": None,
        "plate_conf": None, "plate_valid": False,
        "plate_layout": None, "plate_lines_raw": None,
        "plate_bbox": None, "plate_det_conf": None, "plate_crop_b64": None,
        "needs_review": True, "review_reasons": [status],
        "num_vehicles": 0, "num_plates": 0,
        "ocr_model": None, "timings_ms": {},
    }


class Pipeline:
    """Tạo 1 lần khi khởi động service (load 3 model rất chậm), dùng lại cho mọi request."""

    def __init__(self, vehicle_model=None, plate_model=None, ocr=None):
        self.vehicle_mode = getattr(C, "VEHICLE_SOURCE", "auto")      # detector | plate_layout | auto
        need_vehicle = self.vehicle_mode != "plate_layout" and vehicle_model is None
        if plate_model is None or need_vehicle:
            from ultralytics import YOLO
            needed = ([C.VEHICLE_MODEL_PATH] if need_vehicle else []) + ([C.PLATE_MODEL_PATH] if plate_model is None else [])
            for p in needed:
                if not Path(p).exists():
                    raise FileNotFoundError(f"Thiếu file model: {p}. Chép file .onnx/.pt vào ai-service/weights/ hoặc đặt PLATE_MODEL / VEHICLE_MODEL")
            if need_vehicle:
                vehicle_model = YOLO(str(C.VEHICLE_MODEL_PATH), task="detect")
            if plate_model is None:
                plate_model = YOLO(str(C.PLATE_MODEL_PATH), task="detect")
        if self.vehicle_mode == "plate_layout":
            vehicle_model = None                                      # không dùng model xe
        self.vehicle_model = vehicle_model
        self.plate_model = plate_model
        self.ocr = ocr or get_reader()
        # Ultralytics/ONNX không đảm bảo an toàn khi nhiều luồng gọi cùng 1 model -> khóa lại
        self._lock = threading.Lock()
        self._ocr_lock = threading.Lock()   # PaddleOCR cũng không đảm bảo an toàn đa luồng

    def warmup(self) -> None:
        """Chạy thử 1 ảnh trắng để request đầu tiên không bị chậm. Gọi lúc service khởi động."""
        blank = np.full((C.PLATE_IMGSZ, C.PLATE_IMGSZ, 3), 114, np.uint8)
        with self._lock:
            if self.vehicle_model is not None:
                _detect(self.vehicle_model, blank, C.VEHICLE_IMGSZ, C.VEHICLE_CONF, C.VEHICLE_IOU)
            _detect(self.plate_model, blank, C.PLATE_IMGSZ, C.PLATE_CONF, C.PLATE_IOU)

    # ---- bước 0 ----
    def run(self, img_bytes: bytes, request_id: Optional[str] = None) -> dict:
        img = cv2.imdecode(np.frombuffer(img_bytes, np.uint8), cv2.IMREAD_COLOR)
        if img is None or img.size == 0:
            return _empty_result("bad_image")
        return self.run_array(img, request_id)

    # ---- bước 1-8 ----
    def run_array(self, img: np.ndarray, request_id: Optional[str] = None,
                  save_debug: Optional[bool] = None) -> dict:
        t0 = time.perf_counter()
        save_debug = getattr(C, "SAVE_DEBUG_CROPS", False) if save_debug is None else save_debug
        tag = _safe_tag(request_id or (time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]))
        H, W = img.shape[:2]
        timings: dict[str, float] = {}

        # 1-2. detect xe + detect biển (toàn ảnh)
        with self._lock:
            t = time.perf_counter()
            vehicles = [] if self.vehicle_model is None else filter_vehicles(
                _detect(self.vehicle_model, img, C.VEHICLE_IMGSZ, C.VEHICLE_CONF, C.VEHICLE_IOU))
            timings["detect_vehicle"] = (time.perf_counter() - t) * 1000
            t = time.perf_counter()
            plates = _detect(self.plate_model, img, C.PLATE_IMGSZ, C.PLATE_CONF, C.PLATE_IOU)
            timings["detect_plate"] = (time.perf_counter() - t) * 1000

        # Không có biển nào
        if not plates:
            res = _empty_result("no_plate" if (vehicles or self.vehicle_mode == "plate_layout") else "no_vehicle")
            res["num_vehicles"] = len(vehicles)
            if vehicles:
                v = max(vehicles, key=lambda x: _area(x["box"]))
                res.update(vehicle_type=v["type"], vehicle_conf=round(v["conf"], 3),
                           vehicle_bbox=_as_int_box(v["box"]))
            timings["total"] = (time.perf_counter() - t0) * 1000
            res["timings_ms"] = {k: round(x, 1) for k, x in timings.items()}
            if save_debug:
                _save_pipeline_debug(tag, img, None, None, res)
            return res

        # 3-4. gán biển cho xe, chọn cặp chính
        for p in plates:
            p["vehicle"] = match_vehicle(p["box"], vehicles, W, H)
        primary = pick_primary(plates)
        veh = primary["vehicle"]

        # Thấy biển nhưng không gán được xe, và không cho phép chạy "chỉ biển"
        if veh is None and self.vehicle_mode == "detector" and not C.FALLBACK_DETECT_FULL_IMAGE:
            res = _empty_result("no_vehicle")
            res.update(num_vehicles=len(vehicles), num_plates=len(plates),
                       plate_bbox=_as_int_box(primary["box"]), plate_det_conf=round(primary["conf"], 3))
            timings["total"] = (time.perf_counter() - t0) * 1000
            res["timings_ms"] = {k: round(x, 1) for k, x in timings.items()}
            if save_debug:
                _save_pipeline_debug(tag, img, None, primary, res)
            return res

        # 5. cắt biển + OCR
        crop = crop_plate(img, primary["box"])
        t = time.perf_counter()
        with self._ocr_lock:
            ocr = self.ocr.read(crop, tag=tag, save_debug=save_debug)
        timings["ocr"] = (time.perf_counter() - t) * 1000

        # 6-7. đối chiếu + tổng hợp needs_review
        reasons = list(ocr.get("review_reasons", []))
        needs_review = bool(ocr["needs_review"])

        vtype = veh["type"] if veh else None
        vsource = "detector" if veh else None
        if veh is None:
            guess = C.LAYOUT_TO_VEHICLE.get(ocr["layout"])
            if self.vehicle_mode in ("auto", "plate_layout") and guess:
                vtype, vsource = guess, "plate_layout"             # camera chỉ chụp vùng biển
                reasons.append("vehicle_type_from_plate_layout")
                if getattr(C, "REVIEW_IF_VEHICLE_FROM_LAYOUT", False):
                    needs_review = True
            else:
                reasons.append("plate_not_in_vehicle" if vehicles else "no_vehicle")
                if C.REVIEW_IF_NO_VEHICLE:
                    needs_review = True

        # đối chiếu chỉ có nghĩa khi loại xe đến từ ảnh xe (đoán từ dạng biển thì tự khớp)
        mm = check_mismatch(vtype, ocr["layout"], ocr.get("plate_type") or "unknown") if vsource == "detector" else None
        if mm:
            reasons.append(mm)
            if C.REVIEW_IF_VEHICLE_PLATE_MISMATCH:
                needs_review = True

        if len(plates) > 1:
            reasons.append(f"multiple_plates:{len(plates)}")
            if _REVIEW_IF_MULTIPLE:
                needs_review = True

        plate_b64 = None
        if C.RETURN_PLATE_CROP_B64 and crop.size:
            ok, buf = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, C.CROP_JPEG_QUALITY])
            if ok:
                plate_b64 = base64.b64encode(buf.tobytes()).decode("ascii")

        timings["total"] = (time.perf_counter() - t0) * 1000
        res = {
            "status": "ok",
            "vehicle_type": vtype,
            "vehicle_type_source": vsource,
            "vehicle_conf": round(veh["conf"], 3) if veh else None,
            "vehicle_bbox": _as_int_box(veh["box"]) if veh else None,
            "plate_text": ocr["plate_text"],
            "plate_display": ocr["plate_display"],
            "plate_type": ocr.get("plate_type"),
            "plate_conf": ocr["plate_conf"],
            "plate_valid": ocr["plate_valid"],
            "plate_layout": ocr["layout"],
            "plate_lines_raw": ocr["lines_raw"],
            "plate_bbox": _as_int_box(primary["box"]),
            "plate_det_conf": round(primary["conf"], 3),
            "plate_crop_b64": plate_b64,
            "needs_review": needs_review,
            "review_reasons": list(dict.fromkeys(reasons)),
            "num_vehicles": len(vehicles),
            "num_plates": len(plates),
            "ocr_model": ocr.get("model"),
            "timings_ms": {k: round(x, 1) for k, x in timings.items()},
        }
        if save_debug:
            _save_pipeline_debug(tag, img, veh, primary, res)
        return res


_pipeline: Optional[Pipeline] = None


def get_pipeline() -> Pipeline:
    """Singleton: service.py gọi hàm này lúc khởi động."""
    global _pipeline
    if _pipeline is None:
        _pipeline = Pipeline()
    return _pipeline


# =====================================================================
# Chạy thử từ dòng lệnh
#   python pipeline.py <ảnh gốc>                 in JSON (bỏ ảnh base64), lưu debug_crops/<tên ảnh>/
#   python pipeline.py <ảnh gốc> --draw out.jpg  thêm: xuất ảnh vẽ khung xe/biển
# =====================================================================
if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--draw", default=None, help="đường dẫn ảnh vẽ kết quả")
    ap.add_argument("--no-debug", action="store_true", help="không lưu debug_crops/")
    a = ap.parse_args()

    p = Path(a.image)
    img = cv2.imread(str(p))
    if img is None:
        raise SystemExit("Không đọc được ảnh")

    pipe = Pipeline()
    out = pipe.run_array(img, request_id=p.stem, save_debug=not a.no_debug)
    print(json.dumps({k: v for k, v in out.items() if k != "plate_crop_b64"}, ensure_ascii=False, indent=2))

    if a.draw:
        # vẽ lại từ bbox trong kết quả
        v = {"box": out["vehicle_bbox"], "type": out["vehicle_type"], "conf": out["vehicle_conf"] or 0} \
            if out["vehicle_bbox"] else None
        pl = {"box": out["plate_bbox"]} if out["plate_bbox"] else None
        cv2.imwrite(a.draw, draw_result(img, v, pl, out))
        print("Đã lưu", a.draw)