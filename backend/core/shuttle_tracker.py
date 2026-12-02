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
        self.trk: tuple[float, float, float, float, int] | None = None
        self.seg = 0
        self.miss_count = 0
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

    def _detect_yolo(
        self,
        frame: np.ndarray,
    ) -> tuple[list[tuple[float, float, float]], list[tuple[float, float, float, float]]]:
        h, w = frame.shape[:2]
        res = self.model.predict(
            frame,
            conf=0.14,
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
                if c >= 0.22:
                    rackets.append((float(x1), float(y1), float(x2), float(y2)))
                continue

            cx = float((x1 + x2) / 2.0)
            cy = float((y1 + y2) / 2.0)
            ix = max(0, min(w - 1, int(cx)))
            iy = max(0, min(h - 1, int(cy)))
            if self.zone[iy, ix] > 0:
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
            cand, yolo_rackets = self._detect_yolo(frame)
        else:
            cand = self._detect_with_cv(gray, hsv, p_boxes)

        pos: tuple[float, float] | None = None

        if self.trk is not None:
            tx, ty, vx, vy, streak = self.trk
            pred_x = tx + vx
            pred_y = ty + vy
            speed = math.hypot(vx, vy)
            gate = max(0.065 * self.width, speed * 1.7 + 24.0)

            nearest = min(
                cand,
                key=lambda item: math.hypot(item[0] - pred_x, item[1] - pred_y),
                default=None,
            )

            # Nếu YOLO miss ở frame cầu bay nhanh bị blur, dùng CV cứu trong vùng gate
            if (nearest is None or math.hypot(nearest[0] - pred_x, nearest[1] - pred_y) >= gate) and self.model is not None:
                cv_cand = self._detect_with_cv(gray, hsv, p_boxes)
                nearest_cv = min(
                    cv_cand,
                    key=lambda item: math.hypot(item[0] - pred_x, item[1] - pred_y),
                    default=None,
                )
                if nearest_cv is not None and math.hypot(nearest_cv[0] - pred_x, nearest_cv[1] - pred_y) < gate:
                    nearest = nearest_cv

            if nearest is not None and math.hypot(nearest[0] - pred_x, nearest[1] - pred_y) < gate:
                raw_vx = nearest[0] - tx
                raw_vy = nearest[1] - ty
                new_streak = streak + 1
                self.trk = (nearest[0], nearest[1], raw_vx, raw_vy, new_streak)
                self.miss_count = 0
                if new_streak >= 2 or nearest[2] >= 0.35:
                    pos = (nearest[0], nearest[1])
            else:
                self.miss_count += 1
                # Cho phép mất tối đa 2 frame liên tiếp do bị che bởi người/lưới trước khi ngắt nét
                if self.miss_count <= 2:
                    self.trk = (pred_x, pred_y, vx, vy, streak)
                else:
                    self.trk = None
                    self.miss_count = 0
                    self.seg += 1

        if self.trk is None and cand:
            # Khi khởi tạo track mới, chỉ nhận ứng viên có độ tin cậy tốt (>= 0.22)
            strong = [item for item in cand if item[2] >= 0.22]
            if strong:
                best = max(strong, key=lambda item: item[2])
                self.trk = (best[0], best[1], 0.0, 0.0, 1)
                self.miss_count = 0
                if best[2] >= 0.45:
                    pos = (best[0], best[1])

        self.prev2_gray = self.prev_gray
        self.prev_gray = gray
        s_out = (pos[0], pos[1], self.seg) if pos is not None else None
        return s_out, yolo_rackets