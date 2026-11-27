import argparse
from pathlib import Path
import cv2

def draw_single_image(img_path, lbl_path=None, out_path="preview_single.jpg"):
    img_path = Path(img_path)
    if not img_path.exists():
        print(f"Lỗi: Không tìm thấy ảnh tại '{img_path}'")
        return

    # Tự tìm file nhãn tương ứng trong thư mục labels/ nếu không truyền --lbl
    if lbl_path is None:
        lbl_path = img_path.parent.parent / "labels" / f"{img_path.stem}.txt"
    else:
        lbl_path = Path(lbl_path)

    img = cv2.imread(str(img_path))
    if img is None:
        print(f"Lỗi: Không đọc được ảnh '{img_path}'")
        return

    h_img, w_img = img.shape[:2]

    if not lbl_path.exists():
        print(f"Cảnh báo: Không tìm thấy file nhãn tại '{lbl_path}'")
        cv2.putText(img, "NO LABEL", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
    else:
        lines = lbl_path.read_text(encoding="utf-8").splitlines()
        print(f"Ảnh  : {img_path.name} ({w_img}x{h_img})")
        print(f"Nhãn : {lbl_path}")
        for i, line in enumerate(lines, 1):
            parts = line.strip().split()
            print(f"  Dòng {i} ({len(parts)} số): {line}")
            if len(parts) != 5:
                print("  -> [CẢNH BÁO] Nhãn chưa đúng chuẩn 5 số!")
                continue

            cls_id = int(parts[0])
            cx, cy, w, h = map(float, parts[1:5])

            x1 = int((cx - w / 2) * w_img)
            y1 = int((cy - h / 2) * h_img)
            x2 = int((cx + w / 2) * w_img)
            y2 = int((cy + h / 2) * h_img)

            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(
                img,
                f"class {cls_id}",
                (x1, max(20, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2,
            )

    cv2.imwrite(str(out_path), img)
    print(f"Đã lưu ảnh vẽ khung tại: {out_path}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--img", required=True, help="Đường dẫn tới ảnh muốn kiểm tra")
    ap.add_argument("--lbl", default=None, help="(Tùy chọn) Đường dẫn tới file nhãn .txt")
    ap.add_argument("--out", default="preview_single.jpg", help="File ảnh đầu ra")
    args = ap.parse_args()

    draw_single_image(args.img, args.lbl, args.out)