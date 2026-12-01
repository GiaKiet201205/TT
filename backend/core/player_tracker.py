import math
import cv2
import numpy as np
import torch
from ultralytics import YOLO
from core.config import COURT_L, COURT_W, YOLO_MODEL_PATH
from core.court import CourtMapper

_yolo_instance = None
_DEVICE = 0 if torch.cuda.is_available() else "cpu"


def _load_yolo() -> YOLO:
    global _yolo_instance
    if _yolo_instance is None:
        _yolo_instance = YOLO(YOLO_MODEL_PATH)
    _yolo_instance.predictor = None
    return _yolo_instance


def _extract_embedding(frame: np.ndarray, box: tuple[float, float, float, float]) -> np.ndarray:
    h, w = frame.shape[:2]
    x1 = max(0, min(w - 1, int(box[0])))
    y1 = max(0, min(h - 1, int(box[1])))
    x2 = max(x1 + 1, min(w, int(box[2])))
    y2 = max(y1 + 1, min(h, int(box[3])))

    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        return np.zeros(256, dtype=np.float32)

    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    mid = max(1, hsv.shape[0] // 2)
    upper = hsv[:mid, :]
    lower = hsv[mid:, :]

    hist_u = cv2.calcHist([upper], [0, 1], None, [16, 8], [0, 180, 0, 256]).flatten()
    hist_l = cv2.calcHist([lower], [0, 1], None, [16, 8], [0, 180, 0, 256]).flatten()
    vec = np.concatenate([hist_u, hist_l]).astype(np.float32)
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm > 1e-6 else vec


def _estimate_racket_boxes(
    kpts: np.ndarray | None,
    box: tuple[float, float, float, float],
    frame_w: int,
    frame_h: int,
) -> list[tuple[float, float, float, float]]:
    x1, y1, x2, y2 = box
    bh = max(20.0, y2 - y1)
    r_pad = max(18.0, 0.22 * bh)
    rackets: list[tuple[float, float, float, float]] = []

    if kpts is not None and kpts.shape[0] >= 11:
        for elbow_idx, wrist_idx in ((7, 9), (8, 10)):
            ex, ey = float(kpts[elbow_idx][0]), float(kpts[elbow_idx][1])
            wx, wy = float(kpts[wrist_idx][0]), float(kpts[wrist_idx][1])
            if wx <= 1.0 or wy <= 1.0:
                continue
            if ex > 1.0 and ey > 1.0:
                dx, dy = wx - ex, wy - ey
                arm_len = math.hypot(dx, dy)
                if arm_len > 5.0:
                    scale = min(1.8, max(1.1, (0.38 * bh) / arm_len))
                    tip_x = wx + dx * scale
                    tip_y = wy + dy * scale
                else:
                    tip_x, tip_y = wx, wy - 0.3 * bh
            else:
                tip_x, tip_y = wx, wy - 0.3 * bh

            rx1 = max(0.0, min(wx, tip_x) - r_pad)
            ry1 = max(0.0, min(wy, tip_y) - r_pad)
            rx2 = min(float(frame_w), max(wx, tip_x) + r_pad)
            ry2 = min(float(frame_h), max(wy, tip_y) + r_pad)
            rackets.append((rx1, ry1, rx2, ry2))

    if not rackets:
        bw = x2 - x1
        rackets.append((
            max(0.0, x1 - 0.35 * bw),
            max(0.0, y1 - 0.35 * bh),
            min(float(frame_w), x2 + 0.35 * bw),
            min(float(frame_h), y1 + 0.65 * bh),
        ))

    return rackets


class PlayerTracker:
    def __init__(self, court: CourtMapper, mode: str):
        self.model = _load_yolo()
        self.court = court
        self.num_players = 2 if mode == "single" else 4
        self.per_side = self.num_players // 2
        self.players: list = [None] * self.num_players
        self.slot_tids: list[int | None] = [None] * self.num_players
        self.gallery: list[np.ndarray | None] = [None] * self.num_players

    def _is_valid_half(self, slot: int, cy: float) -> bool:
        mid_y = COURT_L / 2.0
        if slot < self.per_side:
            return cy >= mid_y - 0.35
        return cy < mid_y + 0.35

    def update_court(self, court: CourtMapper) -> None:
        self.court = court
        for k in range(self.num_players):
            p = self.players[k]
            if p is None:
                continue
            cx, cy = self.court.to_court(p[2], p[3])
            if not (-0.5 <= cx <= COURT_W + 0.5 and -0.8 <= cy <= COURT_L + 0.8) or not self._is_valid_half(k, cy):
                self.players[k] = None
                self.slot_tids[k] = None
                self.gallery[k] = None
        if any(p is None for p in self.players):
            self.players = [None] * self.num_players
            self.slot_tids = [None] * self.num_players
            self.gallery = [None] * self.num_players

    def update(self, frame: np.ndarray) -> tuple[list | None, list | None, list | None]:
        h, w = frame.shape[:2]
        res = self.model.track(
            frame,
            classes=[0],
            conf=0.3,
            imgsz=640,
            device=_DEVICE,
            persist=True,
            tracker="botsort.yaml",
            verbose=False,
        )[0]

        dets = []
        if res.boxes is not None and len(res.boxes) > 0:
            xyxy_list = res.boxes.xyxy.cpu().numpy()
            id_list = (
                res.boxes.id.int().cpu().tolist()
                if res.boxes.id is not None
                else [None] * len(xyxy_list)
            )
            kpts_list = (
                res.keypoints.xy.cpu().numpy()
                if res.keypoints is not None and len(res.keypoints.xy) == len(xyxy_list)
                else [None] * len(xyxy_list)
            )
            for (x1, y1, x2, y2), tid, kpts in zip(xyxy_list, id_list, kpts_list):
                fx, fy = (x1 + x2) / 2.0, y2 - 0.03 * (y2 - y1)
                cx, cy = self.court.to_court(fx, fy)
                if -0.8 < cx < COURT_W + 0.8 and -1.2 < cy < COURT_L + 1.2:
                    box = (float(x1), float(y1), float(x2), float(y2))
                    emb = _extract_embedding(frame, box)
                    r_boxes = _estimate_racket_boxes(kpts, box, w, h)
                    dets.append((cx, cy, fx, fy, box, tid, emb, r_boxes))

        if self.players[0] is None:
            self._initialize(dets)
        else:
            self._match(dets)

        if self.players[0] is None:
            return None, None, None

        coords = [[round(p[0], 2), round(p[1], 2), int(p[2]), int(p[3])] for p in self.players]
        boxes = [p[4] for p in self.players]
        player_rackets = [p[7] for p in self.players]
        return coords, boxes, player_rackets

    def _initialize(self, dets: list) -> None:
        inside = [d for d in dets if 0.0 <= d[0] <= COURT_W and 0.0 <= d[1] <= COURT_L]
        near = sorted([d for d in inside if d[1] >= COURT_L / 2.0], key=lambda d: d[0])
        far = sorted([d for d in inside if d[1] < COURT_L / 2.0], key=lambda d: d[0])
        if len(near) >= self.per_side and len(far) >= self.per_side:
            selected = near[:self.per_side] + far[:self.per_side]
            self.players = selected
            self.slot_tids = [d[5] for d in selected]
            self.gallery = [d[6].copy() for d in selected]

    def _match(self, dets: list) -> None:
        used_dets = set()
        matched_slots = set()

        for k in range(self.num_players):
            if self.slot_tids[k] is None:
                continue
            for j, d in enumerate(dets):
                if j not in used_dets and d[5] == self.slot_tids[k] and self._is_valid_half(k, d[1]):
                    used_dets.add(j)
                    matched_slots.add(k)
                    self.players[k] = d
                    self._update_gallery(k, d[6])
                    break

        for k in range(self.num_players):
            if k in matched_slots:
                continue
            best, best_cost = None, 3.2
            for j, d in enumerate(dets):
                if j in used_dets or not self._is_valid_half(k, d[1]):
                    continue
                dist = math.hypot(d[0] - self.players[k][0], d[1] - self.players[k][1])
                if dist > 3.5:
                    continue
                sim = float(np.dot(self.gallery[k], d[6])) if self.gallery[k] is not None else 0.0
                cost = dist - 1.5 * sim
                if cost < best_cost:
                    best, best_cost = j, cost
            if best is not None:
                used_dets.add(best)
                self.players[k] = dets[best]
                self.slot_tids[k] = dets[best][5]
                self._update_gallery(k, dets[best][6])

    def _update_gallery(self, slot: int, emb: np.ndarray) -> None:
        if self.gallery[slot] is None:
            self.gallery[slot] = emb.copy()
            return
        updated = 0.92 * self.gallery[slot] + 0.08 * emb
        norm = float(np.linalg.norm(updated))
        if norm > 1e-6:
            self.gallery[slot] = updated / norm