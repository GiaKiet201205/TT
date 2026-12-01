import math
import numpy as np
from core.config import COURT_L, COURT_W, MAX_PHYSICAL_KMH
from core.court import CourtMapper


def _dist_to_box(px: float, py: float, box: tuple[float, float, float, float]) -> float:
    x1, y1, x2, y2 = box
    dx = max(x1 - px, 0.0, px - x2)
    dy = max(y1 - py, 0.0, py - y2)
    return math.hypot(dx, dy)


class OnlineMetrics:
    def __init__(self, court: CourtMapper, fps: float, mode: str, num_players: int):
        self.court = court
        self.fps = fps
        self.mode = mode
        self.num_players = num_players
        self.xa = 0.46 if mode == "single" else 0.0

        self.k = max(2, round(fps * 0.07))
        self.step_frames = max(2, round(fps * 0.12))
        self.min_gap = int(0.28 * fps)
        self.rest_frames_threshold = max(4, round(0.25 * fps))

        self.shuttle_xy: list[tuple[float, float] | None] = []
        self.boxes_hist: list[list | None] = []
        self.rackets_hist: list[dict] = []
        self.hits: list[dict] = []
        self.pending_speed: list[dict] = []
        self.rallies: list[dict] = []
        self.active_rally: dict | None = None
        self.last_seen_t = -999.0
        self.stationary_frames = 0
        self.set_max_kmh = 0

        self.smooth_pos: list[np.ndarray | None] = [None] * num_players
        self.pos_history: list[list[np.ndarray]] = [[] for _ in range(num_players)]
        self.player_dist = [0.0] * num_players
        self.player_max_kmh = [0.0] * num_players
        self.player_total_hits = [0] * num_players
        self.player_rally_hits = [0] * num_players
        self.speed_win = max(1, int(fps * 0.4))

    def update(
        self,
        frame_idx: int,
        p_coords: list | None,
        p_boxes: list | None,
        player_rackets: list | None,
        yolo_rackets: list | None,
        s_pos: tuple | None,
    ) -> dict:
        s_xy = (float(s_pos[0]), float(s_pos[1])) if s_pos is not None else None
        self.shuttle_xy.append(s_xy)
        self.boxes_hist.append(p_boxes)
        self.rackets_hist.append({
            "player_rackets": player_rackets,
            "yolo_rackets": yolo_rackets or [],
        })

        if p_coords is not None:
            for pi in range(self.num_players):
                cur = np.array(p_coords[pi][:2], dtype=np.float32)
                if self.smooth_pos[pi] is None:
                    self.smooth_pos[pi] = cur
                else:
                    prev = self.smooth_pos[pi]
                    smoothed = 0.35 * cur + 0.65 * prev
                    step = float(np.linalg.norm(smoothed - prev))
                    if step > 0.02:
                        self.player_dist[pi] += step
                    self.smooth_pos[pi] = smoothed

                hist = self.pos_history[pi]
                hist.append(self.smooth_pos[pi].copy())
                if len(hist) > self.speed_win:
                    dist_w = float(np.linalg.norm(hist[-1] - hist[-1 - self.speed_win]))
                    spd_ms = dist_w / (self.speed_win / self.fps)
                    if spd_ms < 9.0:
                        kmh = spd_ms * 3.6
                        if kmh > self.player_max_kmh[pi]:
                            self.player_max_kmh[pi] = kmh

        new_hit = self._check_hit(frame_idx)
        self._resolve_pending_speeds(frame_idx)
        self._update_rally_state(frame_idx, new_hit)

        return {
            "newHit": new_hit,
            "setMaxKmh": self.set_max_kmh,
            "activeRally": self.active_rally,
            "players": [
                {
                    "rallyHits": self.player_rally_hits[pi],
                    "hits": self.player_total_hits[pi],
                    "dist": round(self.player_dist[pi], 1),
                    "maxKmh": round(self.player_max_kmh[pi], 1),
                }
                for pi in range(self.num_players)
            ],
            "rallies": self.rallies,
        }

    def _get_shuttle_at(self, idx: int) -> tuple[float, float] | None:
        if idx < 0 or idx >= len(self.shuttle_xy):
            return None
        pt = self.shuttle_xy[idx]
        if pt is not None:
            return pt
        for offset in (1, 2):
            if idx - offset >= 0 and idx + offset < len(self.shuttle_xy):
                p_prev = self.shuttle_xy[idx - offset]
                p_next = self.shuttle_xy[idx + offset]
                if p_prev is not None and p_next is not None:
                    return ((p_prev[0] + p_next[0]) / 2.0, (p_prev[1] + p_next[1]) / 2.0)
        return None

    def _match_racket_owner(self, frame_j: int, sx: float, sy: float) -> int | None:
        boxes_j = self.boxes_hist[frame_j]
        if boxes_j is None:
            return None

        r_data = self.rackets_hist[frame_j]
        yolo_rackets = r_data["yolo_rackets"]
        player_rackets = r_data["player_rackets"]

        for r_box in yolo_rackets:
            if _dist_to_box(sx, sy, r_box) <= 16.0:
                rx = (r_box[0] + r_box[2]) / 2.0
                ry = (r_box[1] + r_box[3]) / 2.0
                best_p = min(
                    range(len(boxes_j)),
                    key=lambda pi: math.hypot(
                        rx - (boxes_j[pi][0] + boxes_j[pi][2]) / 2.0,
                        ry - (boxes_j[pi][1] + boxes_j[pi][3]) / 2.0,
                    ),
                )
                return best_p

        if player_rackets is not None:
            best_player = None
            best_gap = 18.0
            for pi, r_list in enumerate(player_rackets):
                for r_box in r_list:
                    gap = _dist_to_box(sx, sy, r_box)
                    if gap <= best_gap:
                        best_gap = gap
                        best_player = pi
            if best_player is not None:
                return best_player

        return None

    def _check_hit(self, current_idx: int) -> dict | None:
        j = current_idx - self.k
        if j < self.k:
            return None
        if self.hits and j - self.hits[-1]["i"] <= self.min_gap:
            return None

        a = self._get_shuttle_at(j - self.k)
        b = self._get_shuttle_at(j)
        c = self._get_shuttle_at(j + self.k)
        if a is None or b is None or c is None:
            return None

        v1 = np.array([b[0] - a[0], b[1] - a[1]], dtype=np.float32)
        v2 = np.array([c[0] - b[0], c[1] - b[1]], dtype=np.float32)
        n1, n2 = float(np.linalg.norm(v1)), float(np.linalg.norm(v2))
        if n1 < 1.5 or n2 < 1.5:
            return None

        cos_val = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
        angle = math.degrees(math.acos(cos_val))
        ratio = max(n1, n2) / min(n1, n2)
        if angle <= 26.0 and ratio <= 1.8:
            return None

        best_player = self._match_racket_owner(j, b[0], b[1])
        if best_player is None:
            return None

        hit = {"t": round(j / self.fps, 2), "i": j, "p": best_player, "kmh": None}
        self.hits.append(hit)
        self.pending_speed.append(hit)
        self.player_total_hits[best_player] += 1
        return hit

    def _resolve_pending_speeds(self, current_idx: int) -> None:
        remaining = []
        for hit in self.pending_speed:
            j0 = hit["i"]
            j1 = j0 + self.step_frames
            if current_idx < j1:
                remaining.append(hit)
                continue
            p0 = self._get_shuttle_at(j0)
            p1 = self._get_shuttle_at(j1)
            if p0 is not None and p1 is not None:
                x0, y0 = self.court.to_court(p0[0], p0[1])
                x1, y1 = self.court.to_court(p1[0], p1[1])
                est_kmh = (math.hypot(x1 - x0, y1 - y0) / (self.step_frames / self.fps)) * 3.6
                if 10.0 <= est_kmh <= MAX_PHYSICAL_KMH:
                    hit["kmh"] = round(est_kmh)
                    if hit["kmh"] > self.set_max_kmh:
                        self.set_max_kmh = hit["kmh"]
                    if self.active_rally is not None and hit["i"] >= self.active_rally["startIdx"]:
                        self.active_rally["maxKmh"] = max(self.active_rally["maxKmh"], hit["kmh"])
                    elif self.rallies:
                        self.rallies[-1]["maxKmh"] = max(self.rallies[-1]["maxKmh"], hit["kmh"])
        self.pending_speed = remaining

    def _finalize_active_rally(self, end_t: float) -> None:
        if self.active_rally is None:
            return
        r = self.active_rally
        r["end"] = round(max(r["start"], end_t), 2)
        r["dur"] = round(max(0.1, r["end"] - r["start"]), 1)
        self.rallies.append(r)
        self.active_rally = None
        self.stationary_frames = 0
        self.player_rally_hits = [0] * self.num_players

    def _update_rally_state(self, current_idx: int, new_hit: dict | None) -> None:
        now_t = round(current_idx / self.fps, 2)
        cur_s = self.shuttle_xy[current_idx]

        if new_hit is not None:
            if self.active_rally is not None and (new_hit["t"] - self.active_rally["lastHitT"] > 3.2):
                self._finalize_active_rally(
                    self.last_seen_t if self.last_seen_t > self.active_rally["start"] else self.active_rally["lastHitT"]
                )

            if self.active_rally is None:
                self.player_rally_hits = [0] * self.num_players
                self.player_rally_hits[new_hit["p"]] = 1
                self.stationary_frames = 0
                self.active_rally = {
                    "n": len(self.rallies) + 1,
                    "startIdx": new_hit["i"],
                    "start": new_hit["t"],
                    "end": now_t,
                    "dur": round(max(0.0, now_t - new_hit["t"]), 1),
                    "hits": 1,
                    "maxKmh": new_hit["kmh"] or 0,
                    "landing": None,
                    "lastHitT": new_hit["t"],
                }
            else:
                r = self.active_rally
                r["hits"] += 1
                r["lastHitT"] = new_hit["t"]
                r["end"] = now_t
                r["dur"] = round(max(0.0, now_t - r["start"]), 1)
                self.player_rally_hits[new_hit["p"]] += 1
                self.stationary_frames = 0
                if new_hit["kmh"]:
                    r["maxKmh"] = max(r["maxKmh"], new_hit["kmh"])

        if self.active_rally is None:
            if cur_s is not None:
                self.last_seen_t = now_t
            return

        r = self.active_rally
        if cur_s is not None:
            prev_s = self.shuttle_xy[current_idx - 1] if current_idx > 0 else None
            if prev_s is not None and (now_t - r["lastHitT"]) >= 0.35:
                move_px = math.hypot(cur_s[0] - prev_s[0], cur_s[1] - prev_s[1])
                if move_px < 2.2:
                    self.stationary_frames += 1
                else:
                    self.stationary_frames = 0
            else:
                self.stationary_frames = 0

            sx, sy = cur_s
            lx, ly = self.court.to_court(sx, sy)
            r["landing"] = {
                "x": round(lx, 2),
                "y": round(ly, 2),
                "in": bool(self.xa <= lx <= COURT_W - self.xa and 0.0 <= ly <= COURT_L),
            }

            if self.stationary_frames >= self.rest_frames_threshold:
                land_t = now_t - (self.stationary_frames / self.fps)
                self._finalize_active_rally(land_t)
                return

            self.last_seen_t = now_t
            r["end"] = now_t
            r["dur"] = round(max(0.0, now_t - r["start"]), 1)
        else:
            if (now_t - self.last_seen_t) >= 1.1 and (now_t - r["lastHitT"]) >= 1.1:
                self._finalize_active_rally(self.last_seen_t)

    def _get_shuttle_at(self, idx: int) -> tuple[float, float] | None:
        if idx < 0 or idx >= len(self.shuttle_xy):
            return None
        pt = self.shuttle_xy[idx]
        if pt is not None:
            return pt
        if idx > 0 and idx + 1 < len(self.shuttle_xy):
            p_prev = self.shuttle_xy[idx - 1]
            p_next = self.shuttle_xy[idx + 1]
            if p_prev is not None and p_next is not None:
                if math.hypot(p_next[0] - p_prev[0], p_next[1] - p_prev[1]) < 85.0:
                    return ((p_prev[0] + p_next[0]) / 2.0, (p_prev[1] + p_next[1]) / 2.0)
        return None