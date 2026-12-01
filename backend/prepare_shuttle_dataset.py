import glob
import os
import random
import time
import cv2
import numpy as np
import torch
from ultralytics import YOLO

VIDEO_DIR = "raw_videos"
OUT_DIR = "datasets/shuttle"
WEIGHTS_PATH = "shuttle_det.pt"
STEP_FRAMES = 10
CUT_CORR_THRESHOLD = 0.65
VAL_RATIO = 0.2

CLASS_NAMES = {0: "Cau", 1: "Vot"}
CLASS_COLORS = {0: (0, 255, 0), 1: (255, 220, 0)}

state = {
    "drawing": False,
    "start_pt": None,
    "curr_pt": None,
    "mouse_pt": (0, 0),
    "active_cls": 0,
    "boxes": [],
    "default_size": 26,
}


def _ensure_dirs() -> None:
    for split in ("train", "val"):
        os.makedirs(os.path.join(OUT_DIR, "images", split), exist_ok=True)
        os.makedirs(os.path.join(OUT_DIR, "labels", split), exist_ok=True)


def _count_existing() -> tuple[int, int]:
    tr = len(glob.glob(os.path.join(OUT_DIR, "images", "train", "*.jpg")))
    va = len(glob.glob(os.path.join(OUT_DIR, "images", "val", "*.jpg")))
    return tr, va


def _compute_hist(frame: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [32, 32], [0, 180, 0, 256])
    cv2.normalize(hist, hist, alpha=0, beta=1, norm_type=cv2.NORM_MINMAX)
    return hist


def _on_mouse(event: int, x: int, y: int, flags: int, param: tuple[int, int]) -> None:
    w, h = param
    state["mouse_pt"] = (x, y)

    if event == cv2.EVENT_LBUTTONDOWN:
        state["drawing"] = True
        state["start_pt"] = (x, y)
        state["curr_pt"] = (x, y)
    elif event == cv2.EVENT_MOUSEMOVE and state["drawing"]:
        state["curr_pt"] = (x, y)
    elif event == cv2.EVENT_LBUTTONUP and state["drawing"]:
        state["drawing"] = False
        sx, sy = state["start_pt"]
        ex, ey = x, y
        cls_id = state["active_cls"]
        if abs(ex - sx) < 5 and abs(ey - sy) < 5:
            if cls_id == 0:
                half = state["default_size"] // 2
                x1 = max(0, sx - half)
                y1 = max(0, sy - half)
                x2 = min(w - 1, sx + half)
                y2 = min(h - 1, sy + half)
                state["boxes"].append((cls_id, x1, y1, x2, y2))
        else:
            x1, x2 = max(0, min(sx, ex)), min(w - 1, max(sx, ex))
            y1, y2 = max(0, min(sy, ey)), min(h - 1, max(sy, ey))
            if x2 - x1 >= 4 and y2 - y1 >= 4:
                state["boxes"].append((cls_id, x1, y1, x2, y2))


def _draw_magnifier(canvas: np.ndarray, raw_frame: np.ndarray, mx: int, my: int) -> None:
    h, w = raw_frame.shape[:2]
    crop_r = 36
    zoom = 4
    view_size = crop_r * 2 * zoom

    x1 = max(0, min(w - crop_r * 2, mx - crop_r))
    y1 = max(0, min(h - crop_r * 2, my - crop_r))
    patch = raw_frame[y1:y1 + crop_r * 2, x1:x1 + crop_r * 2]
    if patch.size == 0:
        return

    mag = cv2.resize(patch, (view_size, view_size), interpolation=cv2.INTER_NEAREST)
    rel_x = (mx - x1) * zoom
    rel_y = (my - y1) * zoom
    cv2.line(mag, (rel_x, 0), (rel_x, view_size), (0, 255, 255), 1)
    cv2.line(mag, (0, rel_y), (view_size, rel_y), (0, 255, 255), 1)
    cv2.rectangle(mag, (0, 0), (view_size - 1, view_size - 1), (255, 255, 255), 2)

    ox = w - view_size - 16
    oy = 16
    if ox > 0 and oy + view_size < h:
        canvas[oy:oy + view_size, ox:ox + view_size] = mag


def _format_yolo_labels(boxes: list[tuple[int, int, int, int, int]], w: int, h: int) -> str:
    lines = []
    for cls_id, x1, y1, x2, y2 in boxes:
        cx = ((x1 + x2) / 2.0) / w
        cy = ((y1 + y2) / 2.0) / h
        bw = (x2 - x1) / w
        bh = (y2 - y1) / h
        lines.append(f"{cls_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
    return "\n".join(lines) + ("\n" if lines else "")


def run_annotator() -> None:
    _ensure_dirs()
    ex_train, ex_val = _count_existing()
    print(f"Du lieu hien co trong kho: Train = {ex_train} anh, Val = {ex_val} anh")

    assist_model = None
    if os.path.exists(WEIGHTS_PATH):
        assist_model = YOLO(WEIGHTS_PATH)
        print(f"Da nap mo hinh hien tai ({WEIGHTS_PATH}) de ho tro kiem tra loi du doan.")

    device = 0 if torch.cuda.is_available() else "cpu"
    videos = sorted(glob.glob(os.path.join(VIDEO_DIR, "*.*")))
    if not videos:
        print("Khong tim thay tep video trong thu muc raw_videos.")
        return

    win = "Bo sung du lieu (1: Cau | 2: Vot | A: Nhan goi y | S: Luu | B: Nen trong | R: Xoa | N: Bo qua | C: Canh moi | Q: Thoat)"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, 1280, 720)

    added_pos = 0
    added_neg = 0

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
            state["boxes"] = []
            state["drawing"] = False
            cv2.setMouseCallback(win, _on_mouse, param=(w, h))

            suggested_boxes: list[tuple[int, int, int, int, int]] = []
            if assist_model is not None:
                res = assist_model.predict(frame, imgsz=960, conf=0.25, device=device, verbose=False)[0]
                if res.boxes is not None and len(res.boxes) > 0:
                    for (px1, py1, px2, py2), c_id in zip(
                        res.boxes.xyxy.cpu().numpy(),
                        res.boxes.cls.int().cpu().tolist(),
                    ):
                        suggested_boxes.append((int(c_id), int(px1), int(py1), int(px2), int(py2)))

            while True:
                canvas = frame.copy()
                mode_str = CLASS_NAMES[state["active_cls"]]
                info = (
                    f"Kho cu: {ex_train + ex_val} | Them moi: +{added_pos} (Nen: +{added_neg}) | "
                    f"Dang chon: {mode_str} | Goi y AI: {len(suggested_boxes)}"
                )
                cv2.putText(canvas, info, (16, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (0, 255, 255), 2)

                for c_id, sx1, sy1, sx2, sy2 in suggested_boxes:
                    cv2.rectangle(canvas, (sx1, sy1), (sx2, sy2), (180, 180, 180), 1)

                for cls_id, bx1, by1, bx2, by2 in state["boxes"]:
                    col = CLASS_COLORS[cls_id]
                    cv2.rectangle(canvas, (bx1, by1), (bx2, by2), col, 2)
                    cv2.putText(canvas, CLASS_NAMES[cls_id], (bx1, max(15, by1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2)

                if state["drawing"] and state["start_pt"] and state["curr_pt"]:
                    cv2.rectangle(canvas, state["start_pt"], state["curr_pt"], CLASS_COLORS[state["active_cls"]], 2)

                mx, my = state["mouse_pt"]
                _draw_magnifier(canvas, frame, mx, my)

                cv2.imshow(win, canvas)
                key = cv2.waitKey(20) & 0xFF

                if key == ord("1"):
                    state["active_cls"] = 0
                elif key == ord("2"):
                    state["active_cls"] = 1
                elif key == ord("a") and suggested_boxes:
                    state["boxes"] = list(suggested_boxes)
                elif key == ord("r"):
                    state["boxes"] = []
                elif key == ord("["):
                    state["default_size"] = max(12, state["default_size"] - 2)
                elif key == ord("]"):
                    state["default_size"] = min(64, state["default_size"] + 2)
                elif key == ord("n"):
                    break
                elif key == ord("c"):
                    skip_until_cut = True
                    break
                elif key == ord("q"):
                    cap.release()
                    cv2.destroyAllWindows()
                    print(f"Ket thuc. Da bo sung +{added_pos} mau co nhan, +{added_neg} mau nen.")
                    return
                elif key == ord("s") and len(state["boxes"]) > 0:
                    ts = int(time.time() * 1000)
                    stem = f"sr_{ts}_v{v_idx}_f{f_idx}"
                    img_path = os.path.join(OUT_DIR, "images", current_split, f"{stem}.jpg")
                    lbl_path = os.path.join(OUT_DIR, "labels", current_split, f"{stem}.txt")
                    cv2.imwrite(img_path, frame)
                    with open(lbl_path, "w", encoding="utf-8") as f:
                        f.write(_format_yolo_labels(state["boxes"], w, h))
                    added_pos += 1
                    print(f"Da luu bo sung [{current_split}]: {stem}")
                    break
                elif key == ord("b"):
                    ts = int(time.time() * 1000)
                    stem = f"bg_{ts}_v{v_idx}_f{f_idx}"
                    img_path = os.path.join(OUT_DIR, "images", current_split, f"{stem}.jpg")
                    lbl_path = os.path.join(OUT_DIR, "labels", current_split, f"{stem}.txt")
                    cv2.imwrite(img_path, frame)
                    with open(lbl_path, "w", encoding="utf-8") as f:
                        f.write("")
                    added_neg += 1
                    print(f"Da luu nen bo sung [{current_split}]: {stem}")
                    break

            f_idx += 1
        cap.release()

    cv2.destroyAllWindows()
    print(f"Hoan tat. Da bo sung +{added_pos} mau co nhan, +{added_neg} mau nen.")


if __name__ == "__main__":
    run_annotator()