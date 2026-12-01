import glob
import os
import random
import cv2
import numpy as np

VIDEO_DIR = "raw_videos"
OUT_DIR = "datasets/court"
STEP_FRAMES = 60
CUT_CORR_THRESHOLD = 0.65
VAL_RATIO = 0.2

clicked_points = []


def _on_mouse(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN and len(clicked_points) < 4:
        clicked_points.append((x, y))


def _compute_hist(frame: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [32, 32], [0, 180, 0, 256])
    cv2.normalize(hist, hist, alpha=0, beta=1, norm_type=cv2.NORM_MINMAX)
    return hist


def _format_yolo_pose(pts: list[tuple[int, int]], w: int, h: int) -> str:
    arr = np.array(pts, dtype=np.float32)
    x_min, y_min = np.min(arr, axis=0)
    x_max, y_max = np.max(arr, axis=0)

    cx = ((x_min + x_max) / 2.0) / w
    cy = ((y_min + y_max) / 2.0) / h
    bw = (x_max - x_min) / w
    bh = (y_max - y_min) / h

    kpt_str = " ".join(f"{x / w:.6f} {y / h:.6f} 2" for x, y in pts)
    return f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f} {kpt_str}\n"


def run_annotator():
    videos = sorted(glob.glob(os.path.join(VIDEO_DIR, "*.*")))
    if not videos:
        print("Khong tim thay tep video nao trong thu muc raw_videos.")
        return

    window_name = "Gan nhan san (S: Luu | N: Khung ke | C: Sang canh moi | R: Cham lai | Q: Thoat)"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, 1280, 720)
    cv2.setMouseCallback(window_name, _on_mouse)

    saved_count = 0
    for v_idx, v_path in enumerate(videos):
        cap = cv2.VideoCapture(v_path)
        if not cap.isOpened():
            continue

        f_idx = 0
        seg_idx = 0
        prev_hist = None
        current_split = "val" if random.random() < VAL_RATIO else "train"
        skip_until_cut = False

        while True:
            ok, frame = cap.read()
            if not ok:
                break

            curr_hist = _compute_hist(frame)
            is_cut = False
            if prev_hist is not None:
                corr = float(cv2.compareHist(prev_hist, curr_hist, cv2.HISTCMP_CORREL))
                if corr < CUT_CORR_THRESHOLD:
                    is_cut = True
                    seg_idx += 1
                    current_split = "val" if random.random() < VAL_RATIO else "train"
                    skip_until_cut = False
            prev_hist = curr_hist

            if skip_until_cut and not is_cut:
                f_idx += 1
                continue

            if not is_cut and (f_idx % STEP_FRAMES != 0):
                f_idx += 1
                continue

            h, w = frame.shape[:2]
            clicked_points.clear()

            while True:
                canvas = frame.copy()
                info = f"Video {v_idx + 1} | Doan {seg_idx + 1} [{current_split}] | Da luu: {saved_count}"
                cv2.putText(canvas, info, (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)

                for idx, pt in enumerate(clicked_points):
                    cv2.circle(canvas, pt, 6, (0, 255, 0), -1)
                    cv2.putText(
                        canvas,
                        str(idx + 1),
                        (pt[0] + 10, pt[1] - 10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (0, 255, 0),
                        2,
                    )
                if len(clicked_points) == 4:
                    cv2.polylines(canvas, [np.array(clicked_points, np.int32)], True, (0, 255, 255), 2)

                cv2.imshow(window_name, canvas)
                key = cv2.waitKey(30) & 0xFF

                if key == ord("r"):
                    clicked_points.clear()
                elif key == ord("n"):
                    break
                elif key == ord("c"):
                    skip_until_cut = True
                    break
                elif key == ord("q"):
                    cap.release()
                    cv2.destroyAllWindows()
                    print(f"Ket thuc. Tong so mau da luu: {saved_count}")
                    return
                elif key == ord("s") and len(clicked_points) == 4:
                    stem = f"court_v{v_idx}_s{seg_idx}_f{f_idx}"
                    img_path = os.path.join(OUT_DIR, "images", current_split, f"{stem}.jpg")
                    lbl_path = os.path.join(OUT_DIR, "labels", current_split, f"{stem}.txt")

                    cv2.imwrite(img_path, frame)
                    with open(lbl_path, "w", encoding="utf-8") as f:
                        f.write(_format_yolo_pose(clicked_points, w, h))

                    saved_count += 1
                    print(f"Da luu [{current_split}]: {stem} (Tong: {saved_count})")
                    break
            f_idx += 1
        cap.release()

    cv2.destroyAllWindows()
    print(f"Hoan tat toan bo video. Tong so mau da luu: {saved_count}")


if __name__ == "__main__":
    run_annotator()