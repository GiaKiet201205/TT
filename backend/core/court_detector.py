import math
import os
import cv2
import numpy as np
from ultralytics import YOLO
from core.config import COURT_MODEL_PATH, COURT_W, COURT_L

_court_model = None

COURT_CORNERS_2D = np.array(
    [[0.0, 0.0], [COURT_W, 0.0], [COURT_W, COURT_L], [0.0, COURT_L]],
    dtype=np.float32,
)

# 12 vạch sơn nằm trên mặt sân (bỏ vạch lưới ở giữa vì lưới cao hơn mặt sân)
_FLOOR_SEGMENTS = [
    ((0.0, 0.0), (COURT_W, 0.0)),          # Biên cuối trên
    ((0.0, COURT_L), (COURT_W, COURT_L)),  # Biên cuối dưới
    ((0.0, 0.0), (0.0, COURT_L)),          # Biên dọc đôi trái
    ((COURT_W, 0.0), (COURT_W, COURT_L)),  # Biên dọc đôi phải
    ((0.46, 0.0), (0.46, COURT_L)),        # Biên dọc đơn trái
    ((5.64, 0.0), (5.64, COURT_L)),        # Biên dọc đơn phải
    ((0.0, 0.76), (COURT_W, 0.76)),        # Vạch giao cầu dài đôi trên
    ((0.0, 12.64), (COURT_W, 12.64)),      # Vạch giao cầu dài đôi dưới
    ((0.0, 4.72), (COURT_W, 4.72)),        # Vạch giao cầu ngắn trên
    ((0.0, 8.68), (COURT_W, 8.68)),        # Vạch giao cầu ngắn dưới
    ((3.05, 0.0), (3.05, 4.72)),           # Đường giữa trên
    ((3.05, 8.68), (3.05, COURT_L)),       # Đường giữa dưới
]

_pts_2d = []
_weights = []
for _idx, (_p1, _p2) in enumerate(_FLOOR_SEGMENTS):
    _n = 28 if _idx < 4 else 18
    _w = 1.5 if _idx < 4 else 1.0
    for _x, _y in zip(np.linspace(_p1[0], _p2[0], _n), np.linspace(_p1[1], _p2[1], _n)):
        _pts_2d.append([_x, _y])
        _weights.append(_w)

_SAMPLE_PTS_2D = np.array(_pts_2d, dtype=np.float32).reshape(-1, 1, 2)
_SAMPLE_WEIGHTS = np.array(_weights, dtype=np.float32)
_SAMPLE_WEIGHT_SUM = float(np.sum(_SAMPLE_WEIGHTS))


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
    if not (0.06 * w * h <= area <= 0.90 * w * h):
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
    if abs(top_angle) > 10.0 or abs(bot_angle) > 10.0:
        return False
    if abs(top_angle - bot_angle) > 6.0:
        return False

    return True


def _extract_white_line_mask(frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Tự nhận diện màu thảm sân và tách riêng các vạch sơn trắng mảnh trên mặt sân."""
    h, w = frame.shape[:2]
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    # Tự lấy màu chủ đạo của thảm sân ở vùng trung tâm (hoạt động với mọi màu thảm xanh lá/xanh ngọc/xanh dương)
    roi = hsv[int(0.35 * h):int(0.85 * h), int(0.30 * w):int(0.70 * w)]
    sat_mask = (roi[:, :, 1] >= 35) & (roi[:, :, 2] >= 40)
    if int(np.sum(sat_mask)) > 100:
        h_med = float(np.median(roi[:, :, 0][sat_mask]))
        h_low = max(0, int(h_med - 12))
        h_high = min(179, int(h_med + 12))
    else:
        h_low, h_high = 35, 105

    floor_mask = cv2.inRange(
        hsv,
        np.array([h_low, 30, 35], dtype=np.uint8),
        np.array([h_high, 255, 255], dtype=np.uint8),
    )

    close_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
    floor_mask = cv2.morphologyEx(floor_mask, cv2.MORPH_CLOSE, close_k)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(floor_mask)
    if num_labels > 1:
        largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        court_mat = (labels == largest).astype(np.uint8) * 255
    else:
        court_mat = floor_mask

    contours, _ = cv2.findContours(court_mat, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled_mat = np.zeros_like(court_mat)
    if contours:
        biggest = max(contours, key=cv2.contourArea)
        cv2.drawContours(filled_mat, [biggest], -1, 255, thickness=-1)
    else:
        filled_mat = court_mat

    # White Top-Hat loại bỏ các mảng trắng lớn (logo HSBC, bảng tên, biển quảng cáo), chỉ giữ vạch sân mảnh
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    k_size = max(11, int(round(min(w, h) * 0.02)) | 1)
    tophat_k = cv2.getStructuringElement(cv2.MORPH_RECT, (k_size, k_size))
    tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, tophat_k)

    s = hsv[:, :, 1].astype(np.float32)
    v = hsv[:, :, 2].astype(np.float32)
    white_raw = (tophat >= 22) & (v >= 130) & (s <= 90) & (filled_mat > 0)
    white_mask = white_raw.astype(np.uint8) * 255
    white_mask = cv2.morphologyEx(white_mask, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    return white_mask, filled_mat


def _merge_lines_by_pos(
    lines: list[tuple[float, float, float, float]],
    axis: str,
    ref_coord: float,
    tol: float,
) -> list[tuple[float, float, tuple[np.ndarray, np.ndarray]]]:
    if not lines:
        return []

    items = []
    for x1, y1, x2, y2 in lines:
        length = math.hypot(x2 - x1, y2 - y1)
        if axis == "h":
            if abs(x2 - x1) < 1e-3:
                continue
            pos = y1 + (y2 - y1) * ((ref_coord - x1) / (x2 - x1))
        else:
            if abs(y2 - y1) < 1e-3:
                continue
            pos = x1 + (x2 - x1) * ((ref_coord - y1) / (y2 - y1))
        items.append((pos, length, (x1, y1, x2, y2)))

    items.sort(key=lambda t: t[0])
    clusters = []
    for pos, length, seg in items:
        if not clusters or abs(pos - clusters[-1]["pos"]) > tol:
            clusters.append({"pos": pos, "total_len": length, "pts": [(seg[0], seg[1]), (seg[2], seg[3])]})
        else:
            c = clusters[-1]
            new_total = c["total_len"] + length
            c["pos"] = (c["pos"] * c["total_len"] + pos * length) / new_total
            c["total_len"] = new_total
            c["pts"].extend([(seg[0], seg[1]), (seg[2], seg[3])])

    fitted = []
    for c in clusters:
        pts = np.array(c["pts"], dtype=np.float32)
        vx, vy, x0, y0 = cv2.fitLine(pts, cv2.DIST_HUBER, 0, 0.01, 0.01).flatten()
        p1 = np.array([float(x0 - 2500 * vx), float(y0 - 2500 * vy)], dtype=np.float64)
        p2 = np.array([float(x0 + 2500 * vx), float(y0 + 2500 * vy)], dtype=np.float64)
        fitted.append((c["pos"], c["total_len"], (p1, p2)))
    return fitted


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
    return [px, py]


def _make_score_map(white_mask: np.ndarray) -> np.ndarray:
    dilated = cv2.dilate(white_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    return cv2.GaussianBlur(dilated.astype(np.float32) / 255.0, (5, 5), 1.0)


def _score_court_candidate(corners: list[list[float]] | np.ndarray, score_map: np.ndarray) -> float:
    h, w = score_map.shape
    arr = np.asarray(corners, dtype=np.float32).reshape(4, 2)
    Hi = cv2.getPerspectiveTransform(COURT_CORNERS_2D, arr)
    proj = cv2.perspectiveTransform(_SAMPLE_PTS_2D, Hi).reshape(-1, 2)
    xs = np.round(proj[:, 0]).astype(int)
    ys = np.round(proj[:, 1]).astype(int)
    valid = (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)
    if float(np.mean(valid)) < 0.90:
        return 0.0
    vals = np.zeros(len(xs), dtype=np.float32)
    vals[valid] = score_map[ys[valid], xs[valid]]
    return float(np.sum(vals * _SAMPLE_WEIGHTS) / _SAMPLE_WEIGHT_SUM)


def _detect_court_universal(frame: np.ndarray) -> tuple[list[list[float]] | None, float, np.ndarray]:
    """Tự phát hiện 4 góc sân trên bất kỳ video/giải đấu nào dựa trên khớp 12 vạch sân BWF."""
    h, w = frame.shape[:2]
    white_mask, filled_mat = _extract_white_line_mask(frame)
    score_map = _make_score_map(white_mask)

    min_len = max(22, int(0.035 * min(w, h)))
    raw = cv2.HoughLinesP(white_mask, 1, np.pi / 180, threshold=24, minLineLength=min_len, maxLineGap=25)
    if raw is None:
        return None, 0.0, score_map

    nz = cv2.findNonZero(filled_mat)
    if nz is not None:
        mx, my, mw, mh = cv2.boundingRect(nz)
        cx_ref = mx + mw * 0.5
        cy_ref = my + mh * 0.5
    else:
        cx_ref, cy_ref = w * 0.5, h * 0.5

    h_segs = []
    left_segs = []
    right_segs = []

    for seg in raw.reshape(-1, 4):
        x1, y1, x2, y2 = float(seg[0]), float(seg[1]), float(seg[2]), float(seg[3])
        dx, dy = x2 - x1, y2 - y1
        angle = math.degrees(math.atan2(dy, dx))
        if angle < 0:
            angle += 180.0
        if angle <= 5.0 or angle >= 175.0:
            h_segs.append((x1, y1, x2, y2))
        elif 45.0 <= angle <= 135.0 and abs(dy) > 1e-3:
            x_mid = x1 + dx * ((cy_ref - y1) / dy)
            if x_mid < cx_ref - 0.08 * w and angle >= 90.0:
                left_segs.append((x1, y1, x2, y2))
            elif x_mid > cx_ref + 0.08 * w and angle <= 90.0:
                right_segs.append((x1, y1, x2, y2))

    h_lines = _merge_lines_by_pos(h_segs, "h", cx_ref, tol=max(4.0, 0.011 * h))
    l_lines = _merge_lines_by_pos(left_segs, "v", cy_ref, tol=max(5.0, 0.010 * w))
    r_lines = _merge_lines_by_pos(right_segs, "v", cy_ref, tol=max(5.0, 0.010 * w))

    if len(h_lines) < 2 or not l_lines or not r_lines:
        return None, 0.0, score_map

    top_cands = sorted([x for x in h_lines if x[0] < cy_ref], key=lambda x: x[1], reverse=True)[:6]
    bot_cands = sorted([x for x in h_lines if x[0] > cy_ref], key=lambda x: x[1], reverse=True)[:6]
    left_cands = sorted(l_lines, key=lambda x: x[1], reverse=True)[:5]
    right_cands = sorted(r_lines, key=lambda x: x[1], reverse=True)[:5]

    best_score = 0.0
    best_corners: list[list[float]] | None = None

    for _, _, t_line in top_cands:
        for _, _, b_line in bot_cands:
            for _, _, l_line in left_cands:
                for _, _, r_line in right_cands:
                    tl = _line_intersection(t_line, l_line)
                    tr = _line_intersection(t_line, r_line)
                    br = _line_intersection(b_line, r_line)
                    bl = _line_intersection(b_line, l_line)
                    if None in (tl, tr, br, bl):
                        continue
                    ordered = _order_corners(np.array([tl, tr, br, bl], dtype=np.float32))
                    if not _is_valid_trapezoid(ordered, w, h):
                        continue
                    score = _score_court_candidate(ordered, score_map)
                    if score > best_score:
                        best_score = score
                        best_corners = ordered

    return best_corners, best_score, score_map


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
    def __init__(self, sample_count: int = 240, sample_stride: int = 12, target_samples: int = 15):
        self.sample_count = sample_count
        self.sample_stride = sample_stride
        self.target_samples = target_samples
        self.model = _load_court_model()

    def _detect_yolo_only(self, frame: np.ndarray, min_conf: float = 0.30) -> list[list[float]] | None:
        if self.model is None:
            return None
        h, w = frame.shape[:2]
        res = self.model.predict(frame, conf=0.20, verbose=False)[0]
        if res.keypoints is None or len(res.keypoints.xy) == 0:
            return None
        kpts = res.keypoints.xy[0].cpu().numpy()
        if kpts.shape[0] < 4:
            return None
        if res.keypoints.conf is not None:
            confs = res.keypoints.conf[0].cpu().numpy()[:4]
            if float(np.min(confs)) < min_conf:
                return None
        ordered = _order_corners(kpts[:4])
        return ordered if _is_valid_trapezoid(ordered, w, h) else None

    def detect_frame(self, frame: np.ndarray, min_conf: float = 0.30) -> tuple[list[list[float]] | None, str]:
        geo_pts, geo_score, score_map = _detect_court_universal(frame)
        yolo_pts = self._detect_yolo_only(frame, min_conf=min_conf)
        yolo_score = _score_court_candidate(yolo_pts, score_map) if yolo_pts is not None else 0.0

        # Chọn kết quả khớp 12 vạch sân tốt hơn (ưu tiên hình học toàn sân nếu đạt >= 0.45)
        if geo_pts is not None and geo_score >= max(0.45, yolo_score - 0.03):
            return geo_pts, "pose_hybrid"
        if yolo_pts is not None and yolo_score >= 0.30:
            return yolo_pts, "pose_hybrid"
        if geo_pts is not None and geo_score >= 0.35:
            return geo_pts, "pose_hybrid"
        return None, "low_conf"

    def detect_from_video(self, path: str) -> tuple[list[list[float]], str]:
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            raise RuntimeError("Khong the mo tep video de nhan dien san")

        h, w = 720, 1280
        bg_frames: list[np.ndarray] = []

        try:
            for frame_idx in range(self.sample_count):
                ok, frame = cap.read()
                if not ok:
                    break
                h, w = frame.shape[:2]
                if frame_idx % self.sample_stride == 0:
                    bg_frames.append(frame)
                    if len(bg_frames) >= self.target_samples:
                        break
        finally:
            cap.release()

        # 1. Tạo ảnh nền trung vị (xóa người chơi đang di chuyển -> lộ rõ 100% 12 vạch sân)
        if bg_frames:
            bg = np.median(np.stack(bg_frames, axis=0), axis=0).astype(np.uint8)
            pts, reason = self.detect_frame(bg, min_conf=0.30)
            if pts is not None:
                print(f"[CourtDetector] Da khoa toa do san tu anh nen trung vi ({len(bg_frames)} khung).")
                return pts, "pose_hybrid"

            # 2. Nếu đầu video có cảnh chuyển/zoom làm ảnh trung vị bị nhòe -> thử từng frame đơn lẻ
            best_pts = None
            best_score = 0.0
            for f in bg_frames:
                g_pts, g_score, s_map = _detect_court_universal(f)
                if g_pts is not None and g_score > best_score:
                    best_score = g_score
                    best_pts = g_pts
                y_pts = self._detect_yolo_only(f, min_conf=0.30)
                if y_pts is not None:
                    y_score = _score_court_candidate(y_pts, s_map)
                    if y_score > best_score:
                        best_score = y_score
                        best_pts = y_pts

            if best_pts is not None and best_score >= 0.35:
                print(f"[CourtDetector] Da khoa toa do san tu khung tot nhat (score={best_score:.2f}).")
                return best_pts, "pose_hybrid"

        print("[CourtDetector] Chua tim thay san trong cac khung dau, chuyen sang pending_lock.")
        default_pts = [
            [round(0.32 * w, 1), round(0.45 * h, 1)],
            [round(0.68 * w, 1), round(0.45 * h, 1)],
            [round(0.78 * w, 1), round(0.92 * h, 1)],
            [round(0.22 * w, 1), round(0.92 * h, 1)],
        ]
        return default_pts, "pending_lock"