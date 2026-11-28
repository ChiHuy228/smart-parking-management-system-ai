from __future__ import annotations

import json
import os
import re
import shutil
import tempfile
import time
import uuid
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

import config as C

# Giá trị mặc định phòng trường hợp chưa khai báo trong config.py
_DEFAULT_MILITARY_PREFIXES = {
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
_MILITARY_PREFIXES = getattr(C, "MILITARY_PREFIXES", _DEFAULT_MILITARY_PREFIXES)
_DIPLOMATIC_CODES = tuple(getattr(C, "DIPLOMATIC_CODES", ("NG", "NN", "QT", "CV")))
_REVIEW_IF_SPECIAL = getattr(C, "REVIEW_IF_SPECIAL_PLATE", True)
_SPECIAL_TYPES = {"military", "diplomatic", "temp"}

# Chữ không tồn tại trên biển dân sự
_INVALID_LETTERS = set("IOQJW")


# =====================================================================
# Tiện ích ảnh
# =====================================================================
def decide_layout(crop: np.ndarray) -> str:
    """1 dòng hay 2 dòng, dựa vào tỉ lệ w/h của crop."""
    h, w = crop.shape[:2]
    return "2line" if (w / max(h, 1)) <= C.TWO_LINE_RATIO else "1line"


def _upscale(img: np.ndarray, min_h: int = C.OCR_MIN_HEIGHT) -> np.ndarray:
    h = img.shape[0]
    if h < min_h:
        s = min_h / h
        img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
    return img


def split_lines(crop: np.ndarray, layout: str) -> tuple[list[np.ndarray], dict]:
    """
    Trả (list ảnh từng dòng, info).
    2line: cắt theo khe trống (hàng ít điểm chữ nhất trong 30-70% chiều cao).
           Khe không đủ rõ thì cắt đúng giữa.
    """
    h = crop.shape[0]
    if layout == "1line":
        return [crop], {"method": "none", "cut_y": None}

    g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    _, b = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if b.mean() > 127:           # nền sáng, chữ tối -> đảo để chữ = trắng
        b = 255 - b
    rows = b.sum(axis=1).astype(float)
    rows = np.convolve(rows, np.ones(5) / 5, mode="same")

    gap_range = getattr(C, "GAP_SEARCH_RANGE", (0.30, 0.70))
    gap_max_ratio = getattr(C, "GAP_MAX_RATIO", 0.35)
    lo, hi = int(h * gap_range[0]), int(h * gap_range[1])
    cut = lo + int(np.argmin(rows[lo:hi]))
    method = "gap"
    if rows[cut] > gap_max_ratio * max(rows.mean(), 1e-6):
        cut, method = h // 2, "middle"      # khe không rõ -> cắt giữa

    return [crop[:cut], crop[cut:]], {"method": method, "cut_y": int(cut)}


# =====================================================================
# Sửa ký tự theo vị trí + kiểm tra định dạng các loại biển VN
# =====================================================================
def _clean(s: str) -> str:
    # Đổi Đ -> D trước khi lọc ASCII để không làm mất chữ của biển xe máy điện (MĐ)
    s = (s or "").upper().replace("Đ", "D")
    return re.sub(r"[^A-Z0-9]", "", s)


def _to_digit(ch: str) -> str:
    return C.TO_DIGIT.get(ch, ch) if ch.isalpha() else ch


def _to_letter(ch: str, allow_r: bool = False) -> str:
    if allow_r and ch == "R":
        return "R"
    if ch.isdigit():
        return C.TO_LETTER.get(ch, ch)
    return C.INVALID_LETTER_FIX.get(ch, ch)


def _to_military_letter(ch: str) -> str:
    """Biển quân đội cho phép dùng cả Q, R, O... nên chỉ đổi số bị nhầm sang chữ."""
    if ch.isdigit():
        return C.TO_LETTER.get(ch, ch)
    return ch


def _fix_province(p: str) -> tuple[str, bool]:
    """Mã tỉnh sai thì thử thay các chữ số hay nhầm; chỉ nhận nếu đúng 1 phương án hợp lệ."""
    if p in C.PROVINCE_CODES:
        return p, False
    cands = set()
    for i, ch in enumerate(p):
        for alt in C.DIGIT_CONFUSION.get(ch, []):
            q = p[:i] + alt + p[i + 1:]
            if q in C.PROVINCE_CODES:
                cands.add(q)
    if len(cands) == 1:
        return cands.pop(), True
    return p, False


def _format_tail(tail: str) -> str:
    return f"{tail[:3]}.{tail[3:]}" if len(tail) == 5 else tail


def _parse_tail(s: str, issues: list, min_len: int = 4, max_len: int = 5) -> tuple[str, bool]:
    s = _clean(s)
    out = "".join(_to_digit(c) for c in s)
    if not (min_len <= len(out) <= max_len):
        issues.append(f"tail_length:{len(out)}")
    if not out.isdigit():
        issues.append("tail_not_digit")
    return out, out != s


# ---- 1) Biển ngoại giao / nước ngoài (NG, NN, QT, CV) ----
def _try_parse_diplomatic(joined: str, issues: list) -> Optional[tuple[str, str, bool, bool, str]]:
    codes_pat = "|".join(_DIPLOMATIC_CODES)
    # Dạng chuẩn mới (9 ký tự): 80-123-NG-01
    m = re.match(rf"^([A-Z0-9]{{5}})({codes_pat})([A-Z0-9]{{2}})$", joined)
    if m:
        left, code, right = m.groups()
        left_d = "".join(_to_digit(c) for c in left)
        right_d = "".join(_to_digit(c) for c in right)
        prov, p_ch = _fix_province(left_d[:2])
        country = left_d[2:]
        changed = (left_d != left) or (right_d != right) or p_ch
        ok = prov in C.PROVINCE_CODES and country.isdigit() and right_d.isdigit()
        if not ok:
            issues.append("diplomatic_invalid")
        plate_text = f"{prov}{country}{code}{right_d}"
        plate_display = f"{prov}-{country}-{code}-{right_d}"
        return plate_text, plate_display, ok, changed, "diplomatic"

    # Dạng cũ (9 ký tự): 80-NG-123.45
    m = re.match(rf"^([A-Z0-9]{{2}})({codes_pat})([A-Z0-9]{{5}})$", joined)
    if m:
        prov_raw, code, tail_raw = m.groups()
        prov_d = "".join(_to_digit(c) for c in prov_raw)
        prov, p_ch = _fix_province(prov_d)
        tail_d = "".join(_to_digit(c) for c in tail_raw)
        changed = (prov_d != prov_raw) or (tail_d != tail_raw) or p_ch
        ok = prov in C.PROVINCE_CODES and tail_d.isdigit()
        if not ok:
            issues.append("diplomatic_invalid")
        plate_text = f"{prov}{code}{tail_d}"
        plate_display = f"{prov}-{code}-{_format_tail(tail_d)}"
        return plate_text, plate_display, ok, changed, "diplomatic"

    return None


# ---- 2) Biển quân đội (biển đỏ: 2 chữ + 4 số, VD: TM-12-34) ----
def _try_parse_military(raws: list[str], layout: str, issues: list) -> Optional[tuple[str, str, bool, bool, str]]:
    if layout == "2line":
        pre_raw, tail_raw = _clean(raws[0]), _clean(raws[1])
        if not (len(pre_raw) == 2 and len(tail_raw) == 4 and any(c.isalpha() for c in pre_raw)):
            return None
    else:
        s = _clean(raws[0])
        if not (len(s) == 6 and s[0].isalpha() and s[1].isalpha()):
            return None
        pre_raw, tail_raw = s[:2], s[2:]

    pre = "".join(_to_military_letter(c) for c in pre_raw)
    tail = "".join(_to_digit(c) for c in tail_raw)
    changed = (pre != pre_raw) or (tail != tail_raw)

    ok = (pre in _MILITARY_PREFIXES) and tail.isdigit() and len(tail) == 4
    if pre not in _MILITARY_PREFIXES:
        issues.append(f"military_prefix_unknown:{pre}")
    if not (tail.isdigit() and len(tail) == 4):
        issues.append("military_tail_invalid")

    plate_text = pre + tail
    plate_display = f"{pre}-{tail[:2]}-{tail[2:]}" if len(tail) == 4 else f"{pre}-{tail}"
    return plate_text, plate_display, ok, changed, "military"


# ---- 3) Biển tạm thời (T + 2 số tỉnh + 4-5 số, VD: T51-123.45) ----
def _try_parse_temp(raws: list[str], layout: str, issues: list) -> Optional[tuple[str, str, bool, bool, str]]:
    if layout == "2line":
        pre_raw, tail_raw = _clean(raws[0]), _clean(raws[1])
        if not (len(pre_raw) == 3 and pre_raw[0] == "T"):
            return None
    else:
        s = _clean(raws[0])
        if not (7 <= len(s) <= 8 and s[0] == "T"):
            return None
        pre_raw, tail_raw = s[:3], s[3:]

    prov_d = _to_digit(pre_raw[1]) + _to_digit(pre_raw[2])
    prov, p_ch = _fix_province(prov_d)
    tail, t_ch = _parse_tail(tail_raw, issues)
    changed = (prov_d != pre_raw[1:]) or p_ch or t_ch

    ok = (prov in C.PROVINCE_CODES) and tail.isdigit() and (4 <= len(tail) <= 5)
    if prov not in C.PROVINCE_CODES:
        issues.append("province_invalid")

    prefix = "T" + prov
    return prefix + tail, f"{prefix}-{_format_tail(tail)}", ok, changed, "temp"


# ---- 4) Biển dân sự, xe máy điện (MD1), rơ-moóc (R / RM) ----
def _parse_civil_prefix(s: str, issues: list) -> tuple[str, bool, str]:
    """
    Hỗ trợ prefix:
      - len 3: 2 số + 1 chữ           (50Z, 51G, 51R)
      - len 4: 2 số + 1 chữ + 1 số    (59P1, 51S2)
               2 số + 2 chữ           (59AA, 51LD, 51RM)
      - len 5: 2 số + MD + 1 số       (29MD1 - xe máy điện)
    Trả (prefix đã sửa, có sửa không, plate_type).
    """
    s = _clean(s)
    if not (3 <= len(s) <= 5):
        issues.append(f"prefix_length:{len(s)}")
        return s, False, "unknown"

    out = list(s)
    changed = False

    def put(i: int, v: str):
        nonlocal changed
        if out[i] != v:
            out[i] = v
            changed = True

    put(0, _to_digit(out[0]))
    put(1, _to_digit(out[1]))

    # Trường hợp len 5: xe máy điện 29MD1
    if len(out) == 5:
        put(2, _to_letter(out[2]))
        put(3, _to_letter(out[3]))
        put(4, _to_digit(out[4]))
        prov, p_ch = _fix_province("".join(out[:2]))
        if p_ch:
            out[0], out[1] = prov[0], prov[1]
            changed = True
        pre = "".join(out)
        ptype = "electric_moto" if (pre[2:4] == "MD" and pre[4].isdigit()) else "unknown"
        return pre, changed, ptype

    # len 3 hoặc len 4: cho phép chữ R ở vị trí 2 nếu là rơ-moóc (51R, 51RM)
    is_trailer_cand = (len(out) == 3 and out[2] == "R") or (
        len(out) == 4 and out[2] == "R" and out[3] in ("M", "W")
    )
    put(2, _to_letter(out[2], allow_r=is_trailer_cand))

    if len(out) == 4:
        c = out[3]
        if c.isdigit():
            pass                              # 59P1, 51S2: giữ nguyên số series
        elif c == "I":
            put(3, "1")                       # 59PI -> 59P1
        elif c in ("O", "Q"):
            put(3, "D")                       # series số xe máy là 1-9 (không có 0) -> O/Q là D (51LD, 59AD)
        elif c == "W":
            put(3, "M")                       # 51RW -> 51RM
        # còn lại là chữ hợp lệ (59AA, 51LD, 51RM): giữ nguyên

    prov, p_ch = _fix_province("".join(out[:2]))
    if p_ch:
        out[0], out[1] = prov[0], prov[1]
        changed = True

    pre = "".join(out)
    ptype = "trailer" if pre[2:] in ("R", "RM") else "civil"
    return pre, changed, ptype


def _split_one_line_civil(s: str, issues: list) -> tuple[str, str]:
    """Tách prefix/tail cho biển dân sự/xe máy điện/rơ-moóc 1 dòng."""
    s = _clean(s)
    n = len(s)
    if not (C.PLATE_MIN_LEN <= n <= C.PLATE_MAX_LEN):
        issues.append(f"length:{n}")
        return s, ""

    if n == 10:
        # 29MD112345 (5 + 5)
        pre_len = 5
    elif n == 9:
        # 29MD11234 (5 + 4) hoặc 59AA23432 / 51S212432 / 51LD12345 (4 + 5)
        if _to_letter(s[2]) == "M" and _to_letter(s[3]) == "D" and s[4].isdigit():
            pre_len = 5
        else:
            pre_len = 4
    elif n == 8:
        # Phân biệt 51LD1234 / 59AA1234 (4 + 4: vị trí 3 là chữ) với 51G12345 (3 + 5: vị trí 3 là số)
        if s[3].isalpha() and s[3] not in _INVALID_LETTERS:
            pre_len = 4
        else:
            pre_len = 3
    else:
        # n == 7: 50Z6677, 30A1234, 51R1234 (3 + 4)
        pre_len = 3

    return s[:pre_len], s[pre_len:]


def _validate_civil(prefix: str, tail: str, plate_type: str, issues: list) -> bool:
    ok = True
    if len(prefix) < 3 or prefix[:2] not in C.PROVINCE_CODES:
        issues.append("province_invalid")
        ok = False

    if plate_type == "electric_moto":
        if not (len(prefix) == 5 and prefix[2:4] == "MD" and prefix[4].isdigit()):
            issues.append("electric_series_invalid")
            ok = False
    elif plate_type == "trailer":
        if prefix[2:] not in ("R", "RM"):
            issues.append("trailer_series_invalid")
            ok = False
    elif plate_type == "civil":
        series = prefix[2:]
        if len(series) == 1:
            if series[0] not in C.VALID_SERIES_LETTERS:
                issues.append("series_letter_invalid")
                ok = False
        elif len(series) == 2:
            # Hợp lệ: 1 chữ + 1 số (P1, S2) HOẶC 2 chữ (AA, LD, KT, CD...)
            c1, c2 = series[0], series[1]
            c1_ok = c1 in C.VALID_SERIES_LETTERS
            c2_ok = c2.isdigit() or (c2 in C.VALID_SERIES_LETTERS)
            if not (c1_ok and c2_ok):
                issues.append("series_invalid")
                ok = False
        else:
            issues.append("series_length_invalid")
            ok = False
    else:
        issues.append("plate_type_unknown")
        ok = False

    if not (tail.isdigit() and 4 <= len(tail) <= 5):
        issues.append("tail_invalid")
        ok = False
    return ok


def parse_plate_lines(raws: list[str], layout: str) -> dict:
    """
    Hàm thuần túy: parse + sửa lỗi + validate từ danh sách chuỗi OCR từng dòng.
    Tách riêng để dễ viết unit test mà không cần load model PaddleOCR.
    """
    issues: list[str] = []
    raws = list(raws)
    if layout == "2line":
        raws = (raws + ["", ""])[:2]          # luôn đủ 2 phần tử, tránh IndexError
    elif not raws:
        raws = [""]
    joined = "".join(_clean(r) for r in raws)

    # 1. Thử nhóm biển ngoại giao (NG, NN, QT, CV)
    dip = _try_parse_diplomatic(joined, issues)
    if dip is not None:
        text, display, valid, corrected, ptype = dip
        return {
            "plate_text": text, "plate_display": display, "plate_type": ptype,
            "plate_valid": valid, "corrected": corrected, "issues": issues,
        }

    # 2. Thử nhóm biển quân đội (2 chữ + 4 số)
    mil = _try_parse_military(raws, layout, issues)
    if mil is not None:
        text, display, valid, corrected, ptype = mil
        return {
            "plate_text": text, "plate_display": display, "plate_type": ptype,
            "plate_valid": valid, "corrected": corrected, "issues": issues,
        }

    # 3. Thử nhóm biển tạm thời (T + 2 số + 4-5 số)
    tmp = _try_parse_temp(raws, layout, issues)
    if tmp is not None:
        text, display, valid, corrected, ptype = tmp
        return {
            "plate_text": text, "plate_display": display, "plate_type": ptype,
            "plate_valid": valid, "corrected": corrected, "issues": issues,
        }

    # 4. Nhóm biển dân sự / xe máy điện / rơ-moóc
    if layout == "2line":
        pre_raw = raws[0] if len(raws) > 0 else ""
        tail_raw = raws[1] if len(raws) > 1 else ""
    else:
        pre_raw, tail_raw = _split_one_line_civil(raws[0] if raws else "", issues)

    prefix, ch1, ptype = _parse_civil_prefix(pre_raw, issues)
    tail, ch2 = _parse_tail(tail_raw, issues)
    valid = _validate_civil(prefix, tail, ptype, issues)
    display = f"{prefix}-{_format_tail(tail)}" if tail else prefix

    return {
        "plate_text": prefix + tail,
        "plate_display": display,
        "plate_type": ptype if valid else "unknown",
        "plate_valid": valid,
        "corrected": ch1 or ch2,
        "issues": issues,
    }


# =====================================================================
# Lưu ảnh gỡ lỗi
# =====================================================================
def _safe_tag(tag: Optional[str]) -> str:
    tag = re.sub(r"[^A-Za-z0-9_.-]", "_", str(tag or "")).strip(".")[:80]   # strip(".") chặn ".." / "."
    return tag or (time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6])


def _prune_debug() -> None:
    root = Path(getattr(C, "DEBUG_DIR", C.BASE_DIR / "debug_crops"))
    keep = getattr(C, "DEBUG_KEEP", 200)
    if not root.exists():
        return
    dirs = sorted((d for d in root.iterdir() if d.is_dir()), key=lambda d: d.stat().st_mtime)
    for d in dirs[:-keep] if len(dirs) > keep else []:
        shutil.rmtree(d, ignore_errors=True)


def _save_debug(tag: str, crop: np.ndarray, lines: list[np.ndarray], result: dict) -> str:
    root = Path(getattr(C, "DEBUG_DIR", C.BASE_DIR / "debug_crops"))
    d = root / tag
    d.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(d / "crop.jpg"), crop)
    for i, ln in enumerate(lines, 1):
        cv2.imwrite(str(d / f"line_{i}.jpg"), ln)
    (d / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    _prune_debug()
    return str(d)


# =====================================================================
# Lớp chính
# =====================================================================
class PlateOCR:
    """Tạo 1 lần khi khởi động service (load model chậm), dùng lại cho mọi request."""

    def __init__(self, model_name: Optional[str] = None):
        from paddleocr import TextRecognition   # import trễ để file import được khi chưa cài Paddle
        self.model_name = model_name or getattr(C, "OCR_MODEL", "PP-OCRv5_mobile_rec")
        self.model = TextRecognition(model_name=self.model_name)
        self._ndarray_ok = True                 # thử đưa thẳng numpy vào, lỗi thì chuyển sang file tạm

    def _predict(self, img: np.ndarray):
        if self._ndarray_ok:
            try:
                return list(self.model.predict(input=img, batch_size=1))
            except Exception:
                self._ndarray_ok = False
        fd, path = tempfile.mkstemp(suffix=".jpg")
        os.close(fd)
        try:
            cv2.imwrite(path, img)
            return list(self.model.predict(input=path, batch_size=1))
        finally:
            os.remove(path)

    def recognize_line(self, img: np.ndarray) -> tuple[str, float]:
        out = self._predict(_upscale(img))
        if not out:
            return "", 0.0
        res = out[0]
        try:
            d = res["res"]
        except (KeyError, TypeError):
            d = res
        return str(d.get("rec_text", "")), float(d.get("rec_score", 0.0))

    def read(self, crop: np.ndarray, tag: Optional[str] = None,
             save_debug: Optional[bool] = None) -> dict:
        save_debug = getattr(C, "SAVE_DEBUG_CROPS", False) if save_debug is None else save_debug
        min_line_h = getattr(C, "MIN_LINE_HEIGHT", 12)
        issues: list[str] = []

        if crop is None or getattr(crop, "size", 0) == 0:       # khung biển suy biến -> không đọc
            return {
                "layout": "unknown", "split": {"method": "none", "cut_y": None},
                "lines_raw": [], "line_scores": [], "plate_text": "", "plate_display": "",
                "plate_type": "unknown", "plate_conf": 0.0, "plate_valid": False,
                "needs_review": True, "review_reasons": ["empty_crop"],
                "corrected": False, "model": self.model_name, "debug_dir": None,
            }

        layout = decide_layout(crop)
        lines, split_info = split_lines(crop, layout)
        if any(ln.shape[0] < min_line_h for ln in lines):
            issues.append("line_too_small")

        raws, scores = [], []
        for ln in lines:
            t, s = self.recognize_line(ln) if ln.size else ("", 0.0)
            raws.append(t)
            scores.append(s)

        parsed = parse_plate_lines(raws, layout)
        issues.extend(parsed["issues"])
        conf = min(scores) if scores else 0.0

        reasons = list(dict.fromkeys(issues))
        if conf < C.OCR_CONF_MIN:
            reasons.append(f"low_conf:{conf:.2f}")

        plate_type = parsed["plate_type"]
        is_special = plate_type in _SPECIAL_TYPES
        if is_special and _REVIEW_IF_SPECIAL:
            reasons.append(f"special_plate:{plate_type}")

        needs_review = (
            (not parsed["plate_valid"] and C.REVIEW_IF_NO_REGEX_MATCH)
            or conf < C.OCR_CONF_MIN
            or "line_too_small" in reasons
            or (is_special and _REVIEW_IF_SPECIAL)
        )

        result = {
            "layout": layout,
            "split": split_info,
            "lines_raw": raws,
            "line_scores": [round(s, 3) for s in scores],
            "plate_text": parsed["plate_text"],
            "plate_display": parsed["plate_display"],
            "plate_type": plate_type,
            "plate_conf": round(conf, 3),
            "plate_valid": parsed["plate_valid"],
            "needs_review": bool(needs_review),
            "review_reasons": reasons,
            "corrected": bool(parsed["corrected"]),
            "model": self.model_name,
            "debug_dir": None,
        }
        if save_debug:
            result["debug_dir"] = _save_debug(_safe_tag(tag), crop, lines, result)
            (Path(result["debug_dir"]) / "result.json").write_text(
                json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
            )
        return result


_reader: Optional[PlateOCR] = None


def get_reader() -> PlateOCR:
    """Singleton: pipeline.py gọi hàm này, model chỉ load 1 lần."""
    global _reader
    if _reader is None:
        _reader = PlateOCR()
    return _reader


# =====================================================================
# Chạy thử từ dòng lệnh
#   python ocr_reader.py --selftest                              (test logic mọi loại biển)
#   python ocr_reader.py <ảnh crop biển>
#   python ocr_reader.py <ảnh gốc dataset> --from-label
# =====================================================================
def _crop_from_label(img_path: Path) -> np.ndarray:
    lbl = None
    for d in ("labels", "labels_new"):
        p = img_path.parent.parent / d / (img_path.stem + ".txt")
        if p.exists():
            lbl = p
            break
    if lbl is None:
        raise FileNotFoundError("Không tìm thấy file nhãn của ảnh")
    img = cv2.imread(str(img_path))
    H, W = img.shape[:2]
    v = list(map(float, lbl.read_text().splitlines()[0].split()[1:]))
    if len(v) == 4:
        cx, cy, bw, bh = v
        x1, x2, y1, y2 = cx - bw / 2, cx + bw / 2, cy - bh / 2, cy + bh / 2
    else:
        x1, x2, y1, y2 = min(v[0::2]), max(v[0::2]), min(v[1::2]), max(v[1::2])
    pw, ph = (x2 - x1) * C.PLATE_PAD, (y2 - y1) * C.PLATE_PAD
    x1, x2 = max(0, x1 - pw), min(1, x2 + pw)
    y1, y2 = max(0, y1 - ph), min(1, y2 + ph)
    return img[int(y1 * H):int(y2 * H), int(x1 * W):int(x2 * W)]


def _run_selftest() -> None:
    cases = [
        (["50Z", "6677"], "2line"),
        (["59AA", "23432"], "2line"),
        (["51P1", "1232"], "2line"),
        (["51S2", "12432"], "2line"),
        (["59PI", "12345"], "2line"),       # sửa nhầm I -> 1
        (["51LO", "1234"], "2line"),        # sửa nhầm O -> D
        (["29MĐ1", "12345"], "2line"),      # xe máy điện có chữ Đ
        (["51RM", "12345"], "2line"),       # rơ-moóc
        (["51LD1234"], "1line"),            # 1 dòng 8 ký tự (4+4)
        (["51G12345"], "1line"),            # 1 dòng 8 ký tự (3+5)
        (["TM", "1234"], "2line"),          # quân đội 2 dòng
        (["KA5678"], "1line"),              # quân đội 1 dòng
        (["80-123", "NG-01"], "2line"),     # ngoại giao 2 dòng
        (["T51", "12345"], "2line"),        # biển tạm
    ]
    for raws, layout in cases:
        res = parse_plate_lines(raws, layout)
        print(f"{str(raws):24} ({layout}) -> {res['plate_display']:14} | "
              f"type={res['plate_type']:13} | valid={res['plate_valid']} | corr={res['corrected']}")


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("image", nargs="?")
    ap.add_argument("--from-label", action="store_true", help="ảnh gốc dataset, tự cắt biển theo nhãn")
    ap.add_argument("--model", default=None, help="Tên model PaddleOCR rec")
    ap.add_argument("--selftest", action="store_true", help="Chạy kiểm tra logic tất cả loại biển")
    a = ap.parse_args()

    if a.selftest:
        _run_selftest()
        raise SystemExit(0)

    if not a.image:
        ap.error("Cần truyền đường dẫn ảnh hoặc dùng --selftest")

    p = Path(a.image)
    crop = _crop_from_label(p) if a.from_label else cv2.imread(str(p))
    if crop is None or crop.size == 0:
        raise SystemExit("Không đọc được ảnh")

    reader = PlateOCR(a.model)
    out = reader.read(crop, tag=p.stem, save_debug=True)
    print(json.dumps(out, ensure_ascii=False, indent=2))