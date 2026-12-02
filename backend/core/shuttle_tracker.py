import math
import os
import cv2
import numpy as np
import torch
from ultralytics import YOLO
from core.config import SHUTTLE_MODEL_PATH

_shuttle_model = None
_DEVICE = 0 if torch.cuda.is_available() else "cpu"


def _load_shuttle_model() -> YOLO | None:
    global _shuttle_model
    if not os.path.exists(SHUTTLE_MODEL_PATH):
        return None
    if _shuttle_model is None:
        _shuttle_model = YOLO(SHUTTLE_MODEL_PATH)
    return _shuttle_model


class ShuttleTracker:
    def __init__(self, width: int, zone: np.ndarray):
        self.width = width
        self.model = _load_shuttle_model()
        s2 = (width / 1280.0) ** 2
        self.amin = max(3.5, 4.0 * s2)
        self.amax = 520.0 * s2
        self.prev2_gray: np.ndarray | None = None
        self.prev_gray: np.ndarray | None = None
        # (last_real_x, last_real_y, vx, vy, streak)
        self.trk: tuple[float, float, float, float, int] | None = None
        self.seg = 0
        self.miss_count = 0
        self.static_count = 0
        self.max_gap = 5
        self.zone = self._expand_flight_zone(zone)

    def set_zone(self, zone: np.ndarray) -> None:
        self.zone = self._expand_flight_zone(zone)

    def _expand_flight_zone(self, zone: np.ndarray) -> np.ndarray:
        h, w = zone.shape[:2]
        pts = cv2.findNonZero(zone)
        if pts is None:
            return np.full((h, w), 255, dtype=np.uint8)
        x, y, zw, zh = cv2.boundingRect(pts)
        pad_x = int(0.14 * w)
        x1 = max(0, x - pad_x)
        x2 = min(w, x + zw + pad_x)
        y2 = min(h, y + zh + int(0.05 * h))
        expanded = np.zeros((h, w), dtype=np.uint8)
        expanded[0:y2, x1:x2] = 255
        return expanded

    def _is_moving(self, gray: np.ndarray, cx: float, cy: float, radius: int = 10) -> bool:
        """Kiểm tra điểm có thực sự chuyển động không (loại bỏ cột lưới, vạch sơn, logo đứng im)."""
        if self.prev_gray is None:
            return True
        h, w = gray.shape[:2]
        x1 = max(0, int(cx - radius))
        y1 = max(0, int(cy - radius))
        x2 = min(w, int(cx + radius + 1))
        y2 = min(h, int(cy + radius + 1))
        if x2 <= x1 or y2 <= y1:
            return False
        diff = cv2.absdiff(gray[y1:y2, x1:x2], self.prev_gray[y1:y2, x1:x2])
        # Chỉ cần có ít nhất vài pixel thay đổi >= 16 là đang chuyển động
        return int(np.max(diff)) >= 16 and int(np.sum(diff >= 14)) >= 3

    def _in_player_shoe(
        self,
        cx: float,
        cy: float,
        p_boxes: list[tuple[float, float, float, float]] | None,
    ) -> bool:
        """Loại bỏ vùng bàn chân/giày trắng ở 22% đáy của mỗi VĐV."""
        if not p_boxes:
            return False
        for x1, y1, x2, y2 in p_boxes:
            bh = y2 - y1
            if x1 - 6 <= cx <= x2 + 6 and (y2 - 0.22 * bh) <= cy <= y2 + 8:
                return True
        return False

    def _detect_yolo(
        self,
        frame: np.ndarray,
        gray: np.ndarray,
        p_boxes: list[tuple[float, float, float, float]] | None,
    ) -> tuple[list[tuple[float, float, float]], list[tuple[float, float, float, float]]]:
        h, w = frame.shape[:2]
        res = self.model.predict(
            frame,
            conf=0.16,
            iou=0.45,
            device=_DEVICE,
            verbose=False,
        )[0]
        shuttles: list[tuple[float, float, float]] = []
        rackets: list[tuple[float, float, float, float]] = []
        if res.boxes is None or len(res.boxes) == 0:
            return shuttles, rackets

        xyxy_list = res.boxes.xyxy.cpu().numpy()
        conf_list = res.boxes.conf.cpu().numpy()
        cls_list = res.boxes.cls.int().cpu().tolist()

        for (x1, y1, x2, y2), conf, cls_id in zip(xyxy_list, conf_list, cls_list):
            c = float(conf)
            if cls_id == 1:
                if c >= 0.25:
                    rackets.append((float(x1), float(y1), float(x2), float(y2)))
                continue

            cx = float((x1 + x2) / 2.0)
            cy = float((y1 + y2) / 2.0)
            ix = max(0, min(w - 1, int(cx)))
            iy = max(0, min(h - 1, int(cy)))
            if self.zone[iy, ix] == 0:
                continue

            # 1. Loại vật thể đứng im (đầu cột lưới, vạch trắng, logo...)
            if not self._is_moving(gray, cx, cy):
                continue

            # 2. Loại giày trắng dưới chân VĐV (trừ khi độ tin cậy cực cao >= 0.78)
            if c < 0.78 and self._in_player_shoe(cx, cy, p_boxes):
                continue

            shuttles.append((cx, cy, c))

        return shuttles, rackets

    def _detect_with_cv(
        self,
        gray: np.ndarray,
        hsv: np.ndarray,
        p_boxes: list[tuple[float, float, float, float]] | None,
    ) -> list[tuple[float, float, float]]:
        cand: list[tuple[float, float, float]] = []
        if self.prev_gray is None or self.prev2_gray is None:
            return cand

        d1 = cv2.absdiff(self.prev_gray, self.prev2_gray)
        d2 = cv2.absdiff(gray, self.prev_gray)
        m1 = cv2.threshold(d1, 14, 255, cv2.THRESH_BINARY)[1]
        m2 = cv2.threshold(d2, 14, 255, cv2.THRESH_BINARY)[1]
        mask = cv2.bitwise_and(m1, m2)
        mask = cv2.bitwise_and(mask, self.zone)

        if p_boxes:
            h, w = mask.shape[:2]
            for x1, y1, x2, y2 in p_boxes:
                bw, bh = x2 - x1, y2 - y1
                bx1 = max(0, int(x1 + 0.15 * bw))
                bx2 = min(w, int(x2 - 0.15 * bw))
                by1 = max(0, int(y1 + 0.22 * bh))
                by2 = min(h, int(y2))
                if bx2 > bx1 and by2 > by1:
                    mask[by1:by2, bx1:bx2] = 0

        mask = cv2.dilate(mask, None, iterations=1)
        contours = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
        for c in contours:
            x, y, bw, bh = cv2.boundingRect(c)
            area = bw * bh
            if not (self.amin <= area <= self.amax):
                continue
            roi_hsv = hsv[y:y + bh, x:x + bw]
            bright_ratio = float(np.mean((roi_hsv[..., 1] < 120) & (roi_hsv[..., 2] > 120)))
            if bright_ratio >= 0.10:
                cand.append((x + bw / 2.0, y + bh / 2.0, bright_ratio))
        return cand

    def update(
        self,
        frame: np.ndarray,
        gray: np.ndarray,
        hsv: np.ndarray,
        p_boxes: list[tuple[float, float, float, float]] | None = None,
    ) -> tuple[tuple[float, float, int] | None, list[tuple[float, float, float, float]]]:
        yolo_rackets: list[tuple[float, float, float, float]] = []
        if self.model is not None:
            cand, yolo_rackets = self._detect_yolo(frame, gray, p_boxes)
        else:
            cand = self._detect_with_cv(gray, hsv, p_boxes)

        pos: tuple[float, float] | None = None

        if self.trk is not None:
            tx, ty, vx, vy, streak = self.trk
            steps = self.miss_count + 1
            pred_x = tx + vx * steps
            pred_y = ty + vy * steps
            speed = math.hypot(vx, vy)
            gate = max(0.06 * self.width, speed * steps * 1.5 + 26.0)

            nearest = min(
                cand,
                key=lambda item: math.hypot(item[0] - pred_x, item[1] - pred_y),
                default=None,
            )

            if nearest is not None and math.hypot(nearest[0] - pred_x, nearest[1] - pred_y) < gate:
                raw_vx = (nearest[0] - tx) / steps
                raw_vy = (nearest[1] - ty) / steps
                step_dist = math.hypot(nearest[0] - tx, nearest[1] - ty)

                # Nếu điểm gần như đứng im quá 3 frame liên tiếp -> không phải cầu đang bay, hủy ngay
                if step_dist < 2.2:
                    self.static_count += 1
                else:
                    self.static_count = 0

                if self.static_count >= 3:
                    self.trk = None
                    self.miss_count = 0
                    self.static_count = 0
                    self.seg += 1
                else:
                    new_streak = streak + 1
                    self.trk = (nearest[0], nearest[1], raw_vx, raw_vy, new_streak)
                    self.miss_count = 0
                    if new_streak >= 2 or nearest[2] >= 0.30:
                        pos = (nearest[0], nearest[1])
            else:
                self.miss_count += 1
                if self.miss_count > self.max_gap:
                    self.trk = None
                    self.miss_count = 0
                    self.static_count = 0
                    self.seg += 1

        if self.trk is None and cand:
            strong = [item for item in cand if item[2] >= 0.20]
            if strong:
                best = max(strong, key=lambda item: item[2])
                self.trk = (best[0], best[1], 0.0, 0.0, 1)
                self.miss_count = 0
                self.static_count = 0
                # Hiển thị ngay nếu độ tin cậy ổn để không bị trễ ở cú đánh đầu
                if best[2] >= 0.30:
                    pos = (best[0], best[1])

        self.prev2_gray = self.prev_gray
        self.prev_gray = gray
        s_out = (pos[0], pos[1], self.seg) if pos is not None else None
        return s_out, yolo_rackets