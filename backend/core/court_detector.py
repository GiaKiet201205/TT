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

    top_angle = math.degrees(math.atan2(tr[1] - tl[1], tr[0] - tl[0]))
    bot_angle = math.degrees(math.atan2(br[1] - bl[1], br[0] - bl[0]))
    if abs(top_angle) > 8.0 or abs(bot_angle) > 8.0:
        return False
    if abs(top_angle - bot_angle) > 5.0:
        return False

    return True


def _white_line_score(frame: np.ndarray) -> np.ndarray:
    """Tạo bản đồ cường độ vạch trắng chỉ nằm trên vùng thảm sân xanh."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    # Mask thảm xanh lá / xanh ngọc
    green_mask = cv2.inRange(
        hsv,
        np.array([35, 35, 35], dtype=np.uint8),
        np.array([105, 255, 255], dtype=np.uint8),
    )
    # Lấp lỗ nhỏ và mở rộng nhẹ để giữ trọn các vạch trắng sát mép thảm
    close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    dilate_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    court_zone = cv2.morphologyEx(green_mask, cv2.MORPH_CLOSE, close_kernel)
    court_zone = cv2.dilate(court_zone, dilate_kernel, iterations=1)

    # Độ trắng = V - 1.2 * S (bắt vạch trắng rất sạch dù video tối hay sáng)
    s = hsv[:, :, 1].astype(np.float32)
    v = hsv[:, :, 2].astype(np.float32)
    white_score = np.clip(v - 1.2 * s, 0.0, 255.0)
    white_score[court_zone == 0] = 0.0
    return white_score


def _fit_outer_edge(
    score_map: np.ndarray,
    p1: np.ndarray,
    p2: np.ndarray,
    center: np.ndarray,
    in_px: int = 25,
    out_px: int = 45,
) -> tuple[np.ndarray, np.ndarray]:
    """Quét 32 lát cắt dọc theo cạnh, lấy vạch trắng ngoài cùng và khớp đường thẳng bằng RANSAC."""
    h, w = score_map.shape
    vec = p2 - p1
    length = float(np.linalg.norm(vec))
    if length < 20.0:
        return p1, p2

    u = vec / length
    n = np.array([-u[1], u[0]], dtype=np.float64)
    # Đảm bảo pháp tuyến n luôn hướng ra ngoài tâm sân
    if np.dot(n, (p1 + p2) * 0.5 - center) < 0:
        n = -n

    ds = np.arange(-in_px, out_px + 1, 1.0)
    candidates = []

    for t in np.linspace(0.12, 0.88, 32):
        base = p1 + t * vec
        xs = np.round(base[0] + ds * n[0]).astype(int)
        ys = np.round(base[1] + ds * n[1]).astype(int)

        valid = (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)
        if not np.any(valid):
            continue

        xs_v = xs[valid]
        ys_v = ys[valid]
        ds_v = ds[valid]
        vals = score_map[ys_v, xs_v]

        max_val = float(np.max(vals))
        if max_val < 65.0:
            continue

        # Tìm các cụm pixel sáng (tương ứng các vạch trắng trên lát cắt)
        hot = np.where(vals >= max(65.0, 0.58 * max_val))[0]
        if len(hot) == 0:
            continue

        # Tách thành từng cụm liên tiếp
        splits = np.where(np.diff(hot) > 2)[0] + 1
        clusters = np.split(hot, splits)

        # Chọn cụm hợp lệ nằm ngoài cùng (d lớn nhất, độ rộng vạch <= 14px để loại mảng trắng lớn)
        chosen_d = None
        for cl in reversed(clusters):
            if len(cl) <= 14:
                w_cl = vals[cl]
                chosen_d = float(np.sum(ds_v[cl] * w_cl) / np.sum(w_cl))
                break

        if chosen_d is not None:
            candidates.append(base + chosen_d * n)

    if len(candidates) < 8:
        return p1, p2

    pts = np.array(candidates, dtype=np.float64)
    best_inliers = None
    best_count = 0

    # RANSAC chính xác qua tất cả các cặp điểm (<= 496 cặp, chạy cực nhanh)
    num_pts = len(pts)
    for i in range(num_pts):
        for j in range(i + 1, num_pts):
            dv = pts[j] - pts[i]
            dnorm = float(np.linalg.norm(dv))
            if dnorm < 15.0:
                continue
            # Khoảng cách vuông góc từ mọi điểm tới đường thẳng (pts[i], pts[j])
            dists = np.abs((pts[:, 0] - pts[i, 0]) * dv[1] - (pts[:, 1] - pts[i, 1]) * dv[0]) / dnorm
            inliers = dists <= 3.0
            cnt = int(np.sum(inliers))
            if cnt > best_count:
                best_count = cnt
                best_inliers = inliers

    if best_inliers is None or best_count < 8:
        return p1, p2

    inlier_pts = pts[best_inliers].astype(np.float32)
    vx, vy, x0, y0 = cv2.fitLine(inlier_pts, cv2.DIST_L2, 0, 0.01, 0.01).flatten()
    line_dir = np.array([float(vx), float(vy)], dtype=np.float64)
    line_pt = np.array([float(x0), float(y0)], dtype=np.float64)
    return line_pt - 500.0 * line_dir, line_pt + 500.0 * line_dir


def _line_intersection(
    l1: tuple[np.ndarray, np.ndarray],
    l2: tuple[np.ndarray, np.ndarray],
) -> list[float] | None:
    p1, p2 = l1
    p3, p4 = l2
    x1, y1 = float(p1[0]), float(p1[1])
    x2, y2 = float(p2[0]), float(p2[1])
    x3, y3 = float(p3[0]), float(p3[1])
    x4, y4 = float(p4[0]), float(p4[1])

    denom = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
    if abs(denom) < 1e-6:
        return None
    px = ((x1 * y2 - y1 * x2) * (x3 - x4) - (x1 - x2) * (x3 * y4 - y3 * x4)) / denom
    py = ((x1 * y2 - y1 * x2) * (y3 - y4) - (y1 - y2) * (x3 * y4 - y3 * x4)) / denom
    return [round(px, 1), round(py, 1)]


def _refine_court_by_edges(frame: np.ndarray, pts: list[list[float]]) -> list[list[float]]:
    h, w = frame.shape[:2]
    arr = np.array(pts, dtype=np.float64)  # TL, TR, BR, BL
    center = np.mean(arr, axis=0)
    score_map = _white_line_score(frame)

    # Cạnh trên giới hạn quét ra ngoài 22px để tránh đụng băng trắng của lưới
    top_line = _fit_outer_edge(score_map, arr[0], arr[1], center, in_px=22, out_px=22)
    right_line = _fit_outer_edge(score_map, arr[1], arr[2], center, in_px=30, out_px=50)
    bottom_line = _fit_outer_edge(score_map, arr[2], arr[3], center, in_px=30, out_px=50)
    left_line = _fit_outer_edge(score_map, arr[3], arr[0], center, in_px=30, out_px=50)

    tl = _line_intersection(top_line, left_line)
    tr = _line_intersection(top_line, right_line)
    br = _line_intersection(bottom_line, right_line)
    bl = _line_intersection(bottom_line, left_line)

    if None in (tl, tr, br, bl):
        return pts

    refined = [tl, tr, br, bl]
    # Kiểm tra mỗi góc không bị kéo quá xa so với dự đoán gốc
    for i in range(4):
        if math.hypot(refined[i][0] - pts[i][0], refined[i][1] - pts[i][1]) > 65.0:
            return pts

    return refined if _is_valid_trapezoid(refined, w, h) else pts


def _robust_median_corners(samples: list[np.ndarray]) -> np.ndarray:
    stacked = np.stack(samples, axis=0)
    if len(samples) < 4:
        return np.median(stacked, axis=0)

    med = np.median(stacked, axis=0)
    dists = np.linalg.norm(stacked - med[None, :, :], axis=2).max(axis=1)
    thresh = max(12.0, float(np.median(dists)) * 1.8)
    inliers = stacked[dists <= thresh]
    if len(inliers) == 0:
        return med
    return np.median(inliers, axis=0)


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
    def __init__(self, sample_count: int = 300, sample_stride: int = 10, target_samples: int = 15):
        self.sample_count = sample_count
        self.sample_stride = sample_stride
        self.target_samples = target_samples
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

        refined = _refine_court_by_edges(frame, ordered)
        return refined, "pose_hybrid"

    def detect_from_video(self, path: str) -> tuple[list[list[float]], str]:
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            raise RuntimeError("Khong the mo tep video de nhan dien san")

        h, w = 720, 1280
        samples: list[np.ndarray] = []
        last_reason = "no_frames"

        try:
            for frame_idx in range(self.sample_count):
                ok, frame = cap.read()
                if not ok:
                    break
                h, w = frame.shape[:2]

                if frame_idx % self.sample_stride != 0:
                    continue

                pts, reason = self.detect_frame(frame, min_conf=0.30)
                last_reason = reason
                if pts is not None:
                    samples.append(np.array(pts, dtype=np.float32))
                    if len(samples) >= self.target_samples:
                        break
        finally:
            cap.release()

        if samples:
            median_pts = _robust_median_corners(samples)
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