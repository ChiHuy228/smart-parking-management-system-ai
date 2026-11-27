"""
Thống kê chi tiết bộ dataset YOLO (G2.2):
- Số lượng ảnh, số ảnh nền trống (background), số khung biển số (boxes) theo từng tập Train/Valid/Test.
- Kiểm tra tính hợp lệ của nhãn (đúng 5 số, tọa độ trong [0, 1], kiểm tra class_id).
- Thống kê kích thước khung (Nhỏ / Vừa / Lớn theo chuẩn COCO quy đổi 640x640)
  và phân bố tỷ lệ khung w/h (ước lượng dạng biển dài 1 dòng vs biển vuông 2 dòng tham khảo).
- In sẵn bảng Markdown để copy vào README.md / báo cáo G2.2.

Cách chạy:
    python3 stats_dataset.py --root dataset_bienso
    python3 stats_dataset.py --root dataset_bienso --plot stats_chart.png
"""

import argparse
from collections import Counter
from pathlib import Path

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def analyze_split(root: Path, split: str, img_size: int = 640):
    img_dir = root / split / "images"
    lbl_dir = root / split / "labels"

    if not img_dir.exists():
        return None

    images = [p for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS]
    n_images = len(images)
    n_bg = 0
    n_missing_lbl = 0
    n_boxes = 0
    n_invalid_lines = 0
    n_out_of_bounds = 0

    class_counts = Counter()
    size_counts = {"small": 0, "medium": 0, "large": 0}
    shape_counts = {"long_1line": 0, "square_2line": 0}
    aspect_ratios = []
    box_areas_px = []

    for img_path in images:
        lbl_path = lbl_dir / f"{img_path.stem}.txt"
        if not lbl_path.exists():
            n_missing_lbl += 1
            n_bg += 1
            continue

        lines = [ln.strip() for ln in lbl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if not lines:
            n_bg += 1
            continue

        for ln in lines:
            parts = ln.split()
            if len(parts) != 5:
                n_invalid_lines += 1
                continue

            try:
                cls_id = int(float(parts[0]))
                cx, cy, w, h = map(float, parts[1:5])
            except ValueError:
                n_invalid_lines += 1
                continue

            if not (0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0 and 0.0 < w <= 1.0 and 0.0 < h <= 1.0):
                n_out_of_bounds += 1

            n_boxes += 1
            class_counts[cls_id] += 1

            # Diện tích khung quy đổi theo ảnh chuẩn 640x640 (chuẩn COCO: <32^2, 32^2..96^2, >=96^2)
            area_px = (w * img_size) * (h * img_size)
            box_areas_px.append(area_px)
            if area_px < 32 * 32:
                size_counts["small"] += 1
            elif area_px < 96 * 96:
                size_counts["medium"] += 1
            else:
                size_counts["large"] += 1

            # Ước lượng dạng biển theo tỷ lệ khung w/h (chỉ mang tính tham khảo)
            if h > 0:
                ratio = w / h
                aspect_ratios.append(ratio)
                if ratio > 2.5:
                    shape_counts["long_1line"] += 1
                else:
                    shape_counts["square_2line"] += 1

    return {
        "split": split,
        "images": n_images,
        "bg_images": n_bg,
        "missing_lbl": n_missing_lbl,
        "boxes": n_boxes,
        "invalid_lines": n_invalid_lines,
        "out_of_bounds": n_out_of_bounds,
        "class_counts": class_counts,
        "size_counts": size_counts,
        "shape_counts": shape_counts,
        "aspect_ratios": aspect_ratios,
        "box_areas_px": box_areas_px,
    }


def save_chart(results, out_path: str):
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("\n[Lưu ý] Chưa cài matplotlib nên bỏ qua bước vẽ biểu đồ. Cài bằng: pip install matplotlib")
        return

    splits = [r["split"] for r in results]
    img_counts = [r["images"] for r in results]
    box_counts = [r["boxes"] for r in results]

    total_small = sum(r["size_counts"]["small"] for r in results)
    total_med = sum(r["size_counts"]["medium"] for r in results)
    total_large = sum(r["size_counts"]["large"] for r in results)

    total_long = sum(r["shape_counts"]["long_1line"] for r in results)
    total_square = sum(r["shape_counts"]["square_2line"] for r in results)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    # 1. Số ảnh & số khung theo từng tập
    x = range(len(splits))
    w = 0.35
    axes[0].bar([i - w / 2 for i in x], img_counts, width=w, label="Số ảnh", color="#4C72B0")
    axes[0].bar([i + w / 2 for i in x], box_counts, width=w, label="Số khung biển số", color="#55A868")
    axes[0].set_xticks(list(x))
    axes[0].set_xticklabels([s.upper() for s in splits])
    axes[0].set_title("Phân bố Ảnh & Khung biển số")
    axes[0].legend()
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)

    # 2. Phân bố kích thước khung (640x640)
    size_labels = ["Nhỏ (<32²)", "Vừa (32²-96²)", "Lớn (≥96²)"]
    size_vals = [total_small, total_med, total_large]
    axes[1].bar(size_labels, size_vals, color=["#DD8452", "#4C72B0", "#55A868"])
    axes[1].set_title("Kích thước khung biển (quy đổi 640×640)")
    axes[1].grid(axis="y", linestyle="--", alpha=0.4)

    # 3. Ước lượng dạng khung theo w/h
    shape_labels = ["Biển dài (w/h > 2.5)", "Biển vuông (w/h ≤ 2.5)"]
    shape_vals = [total_long, total_square]
    axes[2].pie(
        shape_vals,
        labels=shape_labels,
        autopct="%1.1f%%",
        startangle=90,
        colors=["#4C72B0", "#C44E52"],
    )
    axes[2].set_title("Ước lượng dạng khung (tham khảo w/h)")

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    print(f"\nĐã lưu biểu đồ thống kê tại: {out_path}")


def main():
    ap = argparse.ArgumentParser(description="Thống kê dataset YOLO cho báo cáo G2.2")
    ap.add_argument("--root", default="dataset_bienso", help="Thư mục gốc dataset (mặc định: dataset_bienso)")
    ap.add_argument("--splits", nargs="+", default=["train", "valid", "test"], help="Danh sách tập cần thống kê")
    ap.add_argument("--imgsz", type=int, default=640, help="Kích thước ảnh chuẩn hóa (mặc định: 640)")
    ap.add_argument("--plot", default=None, help="(Tùy chọn) Đường dẫn lưu biểu đồ PNG, ví dụ: stats_chart.png")
    args = ap.parse_args()

    root = Path(args.root)
    if not root.exists():
        print(f"Lỗi: Không tìm thấy thư mục '{root}'")
        return

    results = []
    for sp in args.splits:
        res = analyze_split(root, sp, args.imgsz)
        if res is not None:
            results.append(res)

    if not results:
        print("Không tìm thấy dữ liệu trong các tập train/valid/test.")
        return

    total_imgs = sum(r["images"] for r in results)
    total_bg = sum(r["bg_images"] for r in results)
    total_boxes = sum(r["boxes"] for r in results)
    total_invalid = sum(r["invalid_lines"] for r in results)
    total_oob = sum(r["out_of_bounds"] for r in results)

    all_classes = Counter()
    all_sizes = Counter()
    all_shapes = Counter()
    for r in results:
        all_classes.update(r["class_counts"])
        all_sizes.update(r["size_counts"])
        all_shapes.update(r["shape_counts"])

    print("\n=== 1. BẢNG THỐNG KÊ TỔNG QUAN (COPY VÀO README.MD) ===\n")
    print("| Tập dữ liệu | Số ảnh | Tỷ lệ ảnh | Ảnh nền trống | Số khung biển số | TB khung/ảnh |")
    print("| :--- | :---: | :---: | :---: | :---: | :---: |")
    for r in results:
        pct = (r["images"] / total_imgs * 100) if total_imgs else 0
        avg_b = (r["boxes"] / r["images"]) if r["images"] else 0
        print(
            f"| **{r['split'].capitalize()}** | {r['images']:,} | {pct:.1f}% | "
            f"{r['bg_images']:,} | {r['boxes']:,} | {avg_b:.2f} |"
        )
    avg_total = (total_boxes / total_imgs) if total_imgs else 0
    bg_pct = (total_bg / total_imgs * 100) if total_imgs else 0
    print(
        f"| **Tổng cộng** | **{total_imgs:,}** | **100.0%** | "
        f"**{total_bg:,} ({bg_pct:.1f}%)** | **{total_boxes:,}** | **{avg_total:.2f}** |"
    )

    print("\n=== 2. KIỂM TRA CHẤT LƯỢNG NHÃN & PHÂN BỐ LỚP ===")
    print(f"- Phân bố class_id   : {dict(sorted(all_classes.items()))}")
    print(f"- Dòng nhãn sai định dạng (!= 5 số): {total_invalid}")
    print(f"- Khung vượt biên [0, 1]           : {total_oob}")

    if total_boxes > 0:
        print(f"\n=== 3. PHÂN BỐ KÍCH THƯỚC KHUNG (QUY ĐỔI {args.imgsz}x{args.imgsz}) ===")
        print(f"- Nhỏ (< 32x32 px)       : {all_sizes['small']:,} ({all_sizes['small']/total_boxes*100:.1f}%)")
        print(f"- Vừa (32x32 - 96x96 px) : {all_sizes['medium']:,} ({all_sizes['medium']/total_boxes*100:.1f}%)")
        print(f"- Lớn (>= 96x96 px)      : {all_sizes['large']:,} ({all_sizes['large']/total_boxes*100:.1f}%)")

        print("\n=== 4. ƯỚC LƯỢNG DẠNG KHUNG BIỂN THEO TỶ LỆ w/h (THAM KHẢO) ===")
        print(f"- Biển dài 1 dòng (w/h > 2.5)   : {all_shapes['long_1line']:,} ({all_shapes['long_1line']/total_boxes*100:.1f}%)")
        print(f"- Biển vuông 2 dòng (w/h <= 2.5): {all_shapes['square_2line']:,} ({all_shapes['square_2line']/total_boxes*100:.1f}%)")

    if args.plot:
        save_chart(results, args.plot)


if __name__ == "__main__":
    main()
