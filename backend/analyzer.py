import cv2
from core.court import CourtMapper
from core.court_detector import CourtDetector
from core.online_metrics import OnlineMetrics
from core.player_tracker import PlayerTracker
from core.shuttle_tracker import ShuttleTracker

BATCH_SIZE = 3


def analyze_stream(path: str, mode: str = "double", corners: list | None = None):
    detector = CourtDetector(sample_count=90)
    detector_source = "manual"
    if corners is None:
        corners, detector_source = detector.detect_from_video(path)

    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise RuntimeError("Khong the mo tep video dau vao")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    court = CourtMapper(corners)
    zone = court.build_search_zone(width, height)
    player_tracker = PlayerTracker(court, mode)
    shuttle_tracker = ShuttleTracker(width, zone)
    metrics = OnlineMetrics(court, fps, mode, player_tracker.num_players)

    yield {
        "type": "init",
        "fps": fps,
        "w": width,
        "h": height,
        "totalFrames": total_frames,
        "mode": mode,
        "corners": corners,
        "courtSource": detector_source,
        "lines": court.lines_on_image(),
        "play": court.play_area_on_image(mode),
    }

    frame_idx = 0
    emit_batch: list[dict] = []

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            if detector_source == "pending_lock" and frame_idx % 5 == 0:
                new_pts, new_src = detector.detect_frame(frame, min_conf=0.30)
                if new_pts is not None:
                    if emit_batch:
                        yield {"type": "frames", "items": emit_batch}
                        emit_batch = []
                    detector_source = new_src
                    court = CourtMapper(new_pts)
                    zone = court.build_search_zone(width, height)
                    player_tracker.update_court(court)
                    shuttle_tracker.set_zone(zone)
                    metrics.court = court
                    yield {
                        "type": "court_update",
                        "idx": frame_idx,
                        "corners": new_pts,
                        "courtSource": new_src,
                        "lines": court.lines_on_image(),
                        "play": court.play_area_on_image(mode),
                    }

            gray = cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (5, 5), 0)
            hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

            p_coords, p_boxes, player_rackets = player_tracker.update(frame)
            s_pos, yolo_rackets = shuttle_tracker.update(frame, gray, hsv, p_boxes)
            state = metrics.update(frame_idx, p_coords, p_boxes, player_rackets, yolo_rackets, s_pos)

            emit_batch.append({
                "idx": frame_idx,
                "p": p_coords,
                "s": [int(s_pos[0]), int(s_pos[1]), int(s_pos[2])] if s_pos is not None else None,
                "newHit": state["newHit"],
                "setMaxKmh": state["setMaxKmh"],
                "activeRally": state["activeRally"],
                "players": state["players"],
                "rallies": state["rallies"],
            })

            if len(emit_batch) >= BATCH_SIZE:
                yield {"type": "frames", "items": emit_batch}
                emit_batch = []

            frame_idx += 1

        if emit_batch:
            yield {"type": "frames", "items": emit_batch}
    finally:
        cap.release()

    if metrics.active_rally is not None:
        metrics._finalize_active_rally(metrics.last_seen_t)

    yield {
        "type": "done",
        "totalFrames": frame_idx,
        "hits": metrics.hits,
        "setMaxKmh": metrics.set_max_kmh,
        "rallies": metrics.rallies,
    }