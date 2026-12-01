import cv2
import numpy as np
from core.config import COURT_CORNERS_2D, COURT_L, COURT_SEGMENTS, COURT_W


class CourtMapper:
    def __init__(self, corners: list):
        self.corners = np.float32(corners)
        self.H = cv2.getPerspectiveTransform(self.corners, COURT_CORNERS_2D)
        self.Hi = np.linalg.inv(self.H)

    @staticmethod
    def _transform(M: np.ndarray, x: float, y: float) -> tuple[float, float]:
        p = cv2.perspectiveTransform(np.float32([[[x, y]]]), M)[0][0]
        return float(p[0]), float(p[1])

    def to_court(self, x: float, y: float) -> tuple[float, float]:
        return self._transform(self.H, x, y)

    def to_image(self, x: float, y: float) -> tuple[float, float]:
        return self._transform(self.Hi, x, y)

    def build_search_zone(self, width: int, height: int) -> np.ndarray:
        up = 0.45 * (self.corners[3][1] - self.corners[0][1])
        zone = np.zeros((height, width), np.uint8)
        poly = np.int32([
            self.corners[0] + [-0.05 * width, -up],
            self.corners[1] + [0.05 * width, -up],
            self.corners[2] + [0.05 * width, 0.0],
            self.corners[3] + [-0.05 * width, 0.0],
        ])
        cv2.fillConvexPoly(zone, poly, 255)
        return zone

    def lines_on_image(self) -> list[list[float]]:
        return [
            [round(v, 1) for v in (*self.to_image(a, b), *self.to_image(c, d))]
            for a, b, c, d in COURT_SEGMENTS
        ]

    def play_area_on_image(self, mode: str) -> list[list[float]]:
        xa = 0.46 if mode == "single" else 0.0
        xb = COURT_W - xa
        pts = [(xa, 0.0), (xb, 0.0), (xb, COURT_L), (xa, COURT_L)]
        return [[round(v, 1) for v in self.to_image(x, y)] for x, y in pts]