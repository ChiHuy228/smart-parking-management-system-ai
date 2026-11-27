#==========================================
# FILE CHÍNH THỨC CHUYỂN 11 số về 5 số bounding box
# CHUYỂN TOÀN BỘ CLASS VỀ 0 (biển số xe) ĐỂ TRAIN YOLO26
#==========================================
import argparse
from pathlib import Path

def to_bbox(vals, mode):
    # vals: các số sau class, đã chuẩn hóa 0-1
    if mode == "polygon":          # x1 y1 x2 y2 ...
        xs, ys = vals[0::2], vals[1::2]
        x1, x2, y1, y2 = min(xs), max(xs), min(ys), max(ys)
        return (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1
    if mode == "bbox_first":       # 4 số đầu đã là cx cy w h (kèm keypoints phía sau)
        return tuple(vals[:4])
    raise ValueError(mode)

def convert(src, dst, new_cls, mode):
    src, dst = Path(src), Path(dst)
    dst.mkdir(parents=True, exist_ok=True)
    n_files = n_lines = 0
    for f in src.glob("*.txt"):
        out = []
        for line in f.read_text().splitlines():
            p = line.split()
            if len(p) < 5:
                continue
            vals = list(map(float, p[1:]))
            if len(p) == 5:                      # đã đúng định dạng bbox
                cx, cy, w, h = vals
            else:
                cx, cy, w, h = to_bbox(vals, mode)
            out.append(f"{new_cls} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
            n_lines += 1
        (dst / f.name).write_text("\n".join(out) + ("\n" if out else ""))
        n_files += 1
    print(f"Done: {n_files} files, {n_lines} labels -> class {new_cls}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="thư mục labels gốc")
    ap.add_argument("--dst", required=True, help="thư mục labels mới")
    ap.add_argument("--cls", type=int, default=0, help="class id mới (mặc định 0)")
    ap.add_argument("--mode", choices=["polygon", "bbox_first"], default="polygon",
                    help="polygon: 10 số = 5 điểm x,y | bbox_first: 4 số đầu là bbox")
    a = ap.parse_args()
    convert(a.src, a.dst, a.cls, a.mode)