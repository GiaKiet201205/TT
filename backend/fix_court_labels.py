import glob
import os
import numpy as np


def order_4pts(pts: list[list[float]]) -> list[list[float]]:
    arr = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    y_sorted = arr[np.argsort(arr[:, 1])]
    top = y_sorted[:2][np.argsort(y_sorted[:2, 0])]
    bot = y_sorted[2:][np.argsort(y_sorted[2:, 0])]
    return [
        [float(top[0][0]), float(top[0][1])],
        [float(top[1][0]), float(top[1][1])],
        [float(bot[1][0]), float(bot[1][1])],
        [float(bot[0][0]), float(bot[0][1])],
    ]


def find_label_files() -> list[str]:
    candidates = [
        os.path.join("datasets", "court", "labels", "*", "*.txt"),
        os.path.join("backend", "datasets", "court", "labels", "*", "*.txt"),
    ]
    for pattern in candidates:
        files = sorted(glob.glob(pattern))
        if files:
            return files
    return []


def main():
    files = find_label_files()
    if not files:
        print("Khong tim thay file nhan trong datasets/court/labels/{train,val}/*.txt")
        return

    changed_files = 0
    total_lines = 0

    for path in files:
        with open(path, "r", encoding="utf-8") as f:
            raw_lines = [line.strip() for line in f if line.strip()]

        new_lines = []
        file_changed = False

        for line in raw_lines:
            parts = line.split()
            if len(parts) != 17:
                new_lines.append(line)
                continue

            cls_id = parts[0]
            vals = list(map(float, parts[5:]))
            pts = [[vals[i], vals[i + 1]] for i in range(0, 12, 3)]
            vis = [int(round(vals[i + 2])) for i in range(0, 12, 3)]
            ordered = order_4pts(pts)

            if any(abs(ordered[i][0] - pts[i][0]) > 1e-4 or abs(ordered[i][1] - pts[i][1]) > 1e-4 for i in range(4)):
                file_changed = True

            xs = [p[0] for p in ordered]
            ys = [p[1] for p in ordered]
            x_min = max(0.0, min(xs) - 0.01)
            x_max = min(1.0, max(xs) + 0.01)
            y_min = max(0.0, min(ys) - 0.01)
            y_max = min(1.0, max(ys) + 0.01)
            cx = (x_min + x_max) / 2.0
            cy = (y_min + y_max) / 2.0
            bw = max(1e-4, x_max - x_min)
            bh = max(1e-4, y_max - y_min)

            kpt_str = " ".join(f"{ordered[i][0]:.6f} {ordered[i][1]:.6f} {vis[i]}" for i in range(4))
            new_lines.append(f"{cls_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f} {kpt_str}")
            total_lines += 1

        if file_changed:
            changed_files += 1
        with open(path, "w", encoding="utf-8") as f:
            f.write("\n".join(new_lines) + "\n")

    print(f"Hoan tat: da xu ly {len(files)} file ({total_lines} nhan), sua thu tu {changed_files} file.")


if __name__ == "__main__":
    main()