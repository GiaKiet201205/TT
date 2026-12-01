import math
import os
import cv2
import numpy as np
from ultralytics import YOLO
from core.config import COURT_MODEL_PATH

_court_model = None


def _order_corners(pts: np.ndarray) -> list[list[float]]:
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    y_sorted = pts[np.argsort(pts[:, 1])]
    top = y_sorted[:2][np.argsort(y_sorted[:2, 0])]
    bottom = y_sorted[2:][np.argsort(y_sorted[2:, 0])]
    ordered = [top[0], top[1], bottom[1], bottom[0]]
    return [[round(float(p[0]), 1), round(float(p[1]), 1)] for p in ordered]


def _is_valid_trapezoid(pts: list[list[float]], w: int, h: int) -> bool:
    arr = np.array(pts, dtype=np.float32)
    if not cv2.isContourConvex(arr.astype(np.int32)):
        return False

    area = float(cv2.contourArea(arr))
    if not (0.06 * w * h <= area <= 0.88 * w * h):
        return False

    tl, tr, br, bl = arr
    top_w = float(np.linalg.norm(tr - tl))
    bot_w = float(np.linalg.norm(br - bl))
    left_h = float(np.linalg.norm(bl - tl))
    right_h = float(np.linalg.norm(br - tr))

    if top_w < 40.0 or bot_w <= top_w * 1.05:
        return False
    if left_h < 40.0 or right_h < 40.0:
        return False

    top_angle = abs(math.degrees(math.atan2(tr[1] - tl[1], tr[0] - tl[0])))
    bot_angle = abs(math.degrees(math.atan2(br[1] - bl[1], br[0] - bl[0])))
    if top_angle > 15.0 or bot_angle > 15.0:
        return False

    return True


def _snap_to_white_lines(frame: np.ndarray, pts: list[list[float]], radius: int = 22) -> list[list[float]]:
    h, w = frame.shape[:2]
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    snapped = []

    for idx, (px, py) in enumerate(pts):
        x1 = max(0, int(px - radius))
        y1 = max(0, int(py - radius))
        x2 = min(w, int(px + radius))
        y2 = min(h, int(py + radius))

        patch = gray[y1:y2, x1:x2]
        if patch.size == 0:
            snapped.append([px, py])
            continue

        thresh_val = float(np.percentile(patch, 92))
        if thresh_val < 140.0:
            snapped.append([px, py])
            continue

        mask = (patch >= thresh_val).astype(np.uint8)
        ys, xs = np.where(mask > 0)
        if len(xs) < 8:
            snapped.append([px, py])
            continue

        if idx == 0:
            sx, sy = float(np.percentile(xs, 15)), float(np.percentile(ys, 15))
        elif idx == 1:
            sx, sy = float(np.percentile(xs, 85)), float(np.percentile(ys, 15))
        elif idx == 2:
            sx, sy = float(np.percentile(xs, 85)), float(np.percentile(ys, 85))
        else:
            sx, sy = float(np.percentile(xs, 15)), float(np.percentile(ys, 85))

        snapped.append([round(x1 + sx, 1), round(y1 + sy, 1)])

    return snapped if _is_valid_trapezoid(snapped, w, h) else pts


def _load_court_model() -> YOLO | None:
    global _court_model
    if not os.path.exists(COURT_MODEL_PATH):
        print(f"[CourtDetector] Khong tim thay tep trong so tai: {COURT_MODEL_PATH}")
        return None
    if _court_model is None:
        _court_model = YOLO(COURT_MODEL_PATH)
        print(f"[CourtDetector] Da nap mo hinh tu: {COURT_MODEL_PATH}")
    return _court_model


class CourtDetector:
    def __init__(self, sample_count: int = 90):
        self.sample_count = sample_count
        self.model = _load_court_model()

    def detect_frame(self, frame: np.ndarray, min_conf: float = 0.30) -> tuple[list[list[float]] | None, str]:
        if self.model is None:
            return None, "missing_model"

        h, w = frame.shape[:2]
        res = self.model.predict(frame, conf=0.20, verbose=False)[0]
        if res.keypoints is None or len(res.keypoints.xy) == 0:
            return None, "no_detection"

        kpts = res.keypoints.xy[0].cpu().numpy()
        if kpts.shape[0] < 4:
            return None, "incomplete_kpts"

        if res.keypoints.conf is not None:
            confs = res.keypoints.conf[0].cpu().numpy()[:4]
            if float(np.min(confs)) < min_conf:
                return None, "low_conf"

        ordered = _order_corners(kpts[:4])
        if not _is_valid_trapezoid(ordered, w, h):
            return None, "invalid_geometry"

        refined = _snap_to_white_lines(frame, ordered)
        return refined, "pose_hybrid"

    def detect_from_video(self, path: str) -> tuple[list[list[float]], str]:
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            raise RuntimeError("Khong the mo tep video de nhan dien san")

        h, w = 720, 1280
        samples = []
        last_reason = "no_frames"

        try:
            for _ in range(self.sample_count):
                ok, frame = cap.read()
                if not ok:
                    break
                h, w = frame.shape[:2]
                pts, reason = self.detect_frame(frame, min_conf=0.30)
                last_reason = reason
                if pts is not None:
                    samples.append(np.array(pts, dtype=np.float32))
                    if len(samples) >= 7:
                        break
        finally:
            cap.release()

        if samples:
            median_pts = np.median(np.stack(samples, axis=0), axis=0)
            print(f"[CourtDetector] Da xac dinh toa do san tu {len(samples)} khung hinh.")
            return _order_corners(median_pts), "pose_hybrid"

        print(f"[CourtDetector] Chua tim thay san trong {self.sample_count} khung dau ({last_reason}).")
        default_pts = [
            [round(0.32 * w, 1), round(0.45 * h, 1)],
            [round(0.68 * w, 1), round(0.45 * h, 1)],
            [round(0.78 * w, 1), round(0.92 * h, 1)],
            [round(0.22 * w, 1), round(0.92 * h, 1)],
        ]
        return default_pts, "pending_lock"