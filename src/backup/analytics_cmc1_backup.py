"""Analytics state, Kalman smoothing, track stitching, and spatial pitch mapping."""

from collections import deque
import math
import cv2
import numpy as np
from sklearn.cluster import KMeans

from kalman import KalmanFilter2D
from pitch_config import PITCH_POINTS


class CameraMotionTracker:
    """Fast (<1 ms on 4K) camera pan & scene-change tracker using strided thumbnails."""

    def __init__(self, stride: int = 16, motion_thresh: float = 11.0):
        self.stride = max(4, stride)
        self.motion_thresh = motion_thresh
        self._prev_gray_f32: np.ndarray | None = None
        self._pitch_ref_gray: np.ndarray | None = None
        self.last_mad: float = 0.0

    def step(self, frame_bgr: np.ndarray) -> tuple[float, float, bool]:
        """Estimate frame-to-frame camera shift (dx, dy) in full-frame pixels and pitch-motion flag."""
        thumb_bgr = frame_bgr[:: self.stride, :: self.stride]
        gray_u8 = cv2.cvtColor(thumb_bgr, cv2.COLOR_BGR2GRAY)
        gray_f32 = gray_u8.astype(np.float32)

        dx, dy = 0.0, 0.0
        if self._prev_gray_f32 is not None:
            (shift_x, shift_y), response = cv2.phaseCorrelate(self._prev_gray_f32, gray_f32)
            if response > 0.12:
                dx = -float(shift_x) * self.stride
                dy = -float(shift_y) * self.stride
                if abs(dx) > frame_bgr.shape[1] * 0.25 or abs(dy) > frame_bgr.shape[0] * 0.25:
                    dx, dy = 0.0, 0.0
        self._prev_gray_f32 = gray_f32

        pitch_moved = False
        if self._pitch_ref_gray is None:
            pitch_moved = True
            self.last_mad = 255.0
        else:
            self.last_mad = float(cv2.absdiff(gray_u8, self._pitch_ref_gray).mean())
            pitch_moved = self.last_mad >= self.motion_thresh

        return dx, dy, pitch_moved

    def update_pitch_reference(self, frame_bgr: np.ndarray):
        """Record current frame thumbnail as the reference for pitch re-calibration."""
        thumb_bgr = frame_bgr[:: self.stride, :: self.stride]
        self._pitch_ref_gray = cv2.cvtColor(thumb_bgr, cv2.COLOR_BGR2GRAY)


class FootballAnalyticsState:
    """Milestone 1 core: Kalman ball & pitch tracking, RANSAC/EMA homography, and ID stitching."""

    def __init__(
        self,
        fps: float,
        frame_width: int = 3840,
        target_id: int = 25,
        ball_conf_thresh: float = 0.2,
        player_conf_thresh: float = 0.5,
        kp_conf_thresh: float = 0.3,
        ball_jump_thresh: float | None = None,
        team_update_interval: int = 30,
        record_telemetry: bool = True,
    ):
        self.fps = float(fps) if fps and fps > 0 else 30.0
        self.frame_width = max(640, int(frame_width))
        self.target_id = target_id
        self.ball_conf_thresh = ball_conf_thresh
        self.player_conf_thresh = player_conf_thresh
        self.kp_conf_thresh = kp_conf_thresh
        self.ball_jump_thresh = (
            float(ball_jump_thresh)
            if ball_jump_thresh is not None
            else max(45.0, self.frame_width * 0.025)
        )
        self.team_update_interval = max(1, team_update_interval)
        self.record_telemetry = record_telemetry

        # Player analytics (pixel-based legacy counters preserved; pitch coords Kalman-smoothed)
        self.player_positions: dict[int, tuple[int, int]] = {}
        self.total_distance: dict[int, float] = {}
        self.player_speed: dict[int, float] = {}
        self.player_paths: dict[int, deque] = {}
        self.heatmap_data: dict[int, dict[tuple[int, int], int]] = {}

        # Pitch-coordinate Kalman filters & tracklet stitching
        self._player_pitch_kf: dict[int, KalmanFilter2D] = {}
        self._player_last_seen: dict[int, int] = {}
        self._player_last_pitch: dict[int, tuple[float, float]] = {}
        self._id_remap: dict[int, int] = {}

        # Team classification
        self.player_colors: dict[int, list[float]] = {}
        self.player_teams: dict[int, int] = {}
        self._team_centers: np.ndarray | None = None
        self._last_kmeans_color_count = 0

        # Ball Kalman tracking (camera-compensated)
        self.ball_position: tuple[int, int] | None = None
        self._ball_kf: KalmanFilter2D | None = None
        self._pending_ball: tuple[int, int] | None = None
        self._ball_missed_frames: int = 0
        self._ball_streak: int = 0
        self.ball_path: deque = deque(maxlen=28)
        self.ball_positions: list[tuple[int, int] | None] = []
        self.total_frames = 0
        self.ball_detected_frames = 0

        # Homography / pitch calibration state
        self.homography_matrix: np.ndarray | None = None
        self.last_keypoints_vis: list[tuple[int, int, int]] = []
        self.last_valid_kp_count = 0
        self.last_mapped_kp_count = 0
        self.last_homography_inliers = 0
        self.last_homography_rmse = 0.0
        self.homography_status = "UNINITIALIZED"

        # 2D mini-pitch heatmap grid (68 x 105 cells -> 1m x 1m pitch resolution)
        self.pitch_heatmap = np.zeros((68, 105), dtype=np.float32)

        # Structured telemetry log (populated in full-accuracy Mode B)
        self.telemetry_frames: list[dict] = []

    def apply_camera_compensation(self, dx: float, dy: float):
        """Shift stored screen coordinates & Kalman position state by camera pan (dx, dy)."""
        if abs(dx) < 0.25 and abs(dy) < 0.25:
            return

        if self._ball_kf is not None:
            self._ball_kf.shift_position(dx, dy)
        if self.ball_position is not None:
            self.ball_position = (
                int(round(self.ball_position[0] + dx)),
                int(round(self.ball_position[1] + dy)),
            )
        if self._pending_ball is not None:
            self._pending_ball = (
                int(round(self._pending_ball[0] + dx)),
                int(round(self._pending_ball[1] + dy)),
            )

        if self.ball_path:
            shifted = deque(maxlen=self.ball_path.maxlen)
            for pt in self.ball_path:
                if pt is None:
                    shifted.append(None)
                else:
                    shifted.append((int(round(pt[0] + dx)), int(round(pt[1] + dy))))
            self.ball_path = shifted

        target_path = self.player_paths.get(self.target_id)
        if target_path:
            shifted_p = deque(maxlen=target_path.maxlen)
            for pt in target_path:
                shifted_p.append((int(round(pt[0] + dx)), int(round(pt[1] + dy))))
            self.player_paths[self.target_id] = shifted_p

    def update_pitch(self, pitch_result, camera_mad: float = 0.0) -> tuple[bool, int]:
        """Extract pitch keypoints and compute RANSAC + RMSE-gated smoothed homography."""
        image_points = []
        pitch_points = []
        keypoints_vis = []
        valid_count = 0

        kps = pitch_result.keypoints
        if kps is not None and len(kps.xy) > 0 and kps.conf is not None:
            pts = kps.xy[0].cpu().numpy()
            confs = kps.conf[0].cpu().numpy()

            for i, ((x, y), conf) in enumerate(zip(pts, confs)):
                if conf > self.kp_conf_thresh:
                    ix, iy = int(x), int(y)
                    valid_count += 1
                    keypoints_vis.append((i, ix, iy))
                    if i in PITCH_POINTS:
                        image_points.append((ix, iy))
                        pitch_points.append(PITCH_POINTS[i])

        self.last_keypoints_vis = keypoints_vis
        self.last_valid_kp_count = valid_count
        self.last_mapped_kp_count = len(image_points)

        if len(image_points) >= 4:
            img_arr = np.asarray(image_points, dtype=np.float32)
            pitch_arr = np.asarray(pitch_points, dtype=np.float32)
            H, mask = cv2.findHomography(img_arr, pitch_arr, cv2.RANSAC, 1.8)
            inliers = int(mask.sum()) if mask is not None else 0
            if H is not None and inliers >= 4 and abs(float(H[2, 2])) > 1e-8:
                H = H / H[2, 2]
                det = abs(float(np.linalg.det(H)))
                if det > 1e-10:
                    # Measure pitch-meter RMSE across RANSAC inliers
                    inlier_mask = mask.ravel().astype(bool)
                    proj = cv2.perspectiveTransform(
                        img_arr[inlier_mask].reshape(-1, 1, 2), H
                    ).reshape(-1, 2)
                    errs = np.linalg.norm(proj - pitch_arr[inlier_mask], axis=1)
                    rmse = float(np.sqrt(np.mean(errs ** 2)))

                    if rmse <= 2.2:
                        self.last_homography_inliers = inliers
                        self.last_homography_rmse = rmse
                        if self.homography_matrix is None:
                            self.homography_matrix = H
                        else:
                            # Smooth H when steady; adapt rapidly when camera pans
                            alpha = 0.78 if camera_mad >= 3.5 else 0.35
                            blended = (1.0 - alpha) * self.homography_matrix + alpha * H
                            if abs(float(blended[2, 2])) > 1e-8:
                                self.homography_matrix = blended / blended[2, 2]
                            else:
                                self.homography_matrix = H
                        self.homography_status = f"H READY ({inliers}in/{rmse:.1f}m)"
                        return True, inliers

        if self.homography_matrix is not None:
            self.homography_status = "H CACHED"
        else:
            self.homography_status = "H SEARCHING"
        return False, len(image_points)

    def mark_pitch_cached(self):
        """Update homography status when reusing a recent homography matrix."""
        if self.homography_matrix is not None:
            self.homography_status = "H CACHED"

    def process_ball(
        self, ball_result, frame_height: int = 2160
    ) -> tuple[int, int, int, int, float] | None:
        """Kalman-predicted, velocity-gated, camera-compensated ball tracking."""
        ball_draw_info = None
        chosen_cand = None
        min_y_crowd = int(frame_height * 0.16)

        # Advance Kalman prediction before matching
        pred_pos = None
        if self._ball_kf is not None:
            pred_pos = self._ball_kf.predict(dt=1.0, damping=0.95)

        boxes = ball_result.boxes
        candidates: list[tuple[int, int, int, int, int, int, float]] = []
        if boxes is not None and len(boxes) > 0:
            xyxy = boxes.xyxy.cpu().numpy()
            confs = boxes.conf.cpu().numpy()
            for box_coords, conf in zip(xyxy, confs):
                c = float(conf)
                if c < self.ball_conf_thresh:
                    continue
                x1, y1, x2, y2 = map(int, box_coords)
                cx = (x1 + x2) // 2
                cy = (y1 + y2) // 2
                if cy < min_y_crowd:
                    continue
                candidates.append((x1, y1, x2, y2, cx, cy, c))

            # Optional pitch-bounds sanity filter to drop distant crowd/ad-board artifacts
            if candidates and self.homography_matrix is not None:
                pts_b = np.asarray(
                    [[c[4], c[5]] for c in candidates], dtype=np.float32
                ).reshape(-1, 1, 2)
                proj_b = cv2.perspectiveTransform(pts_b, self.homography_matrix)
                on_pitch = []
                for cand, pr in zip(candidates, proj_b):
                    px, py = float(pr[0][0]), float(pr[0][1])
                    if -6.0 <= px <= 111.0 and -6.0 <= py <= 74.0:
                        on_pitch.append(cand)
                if on_pitch:
                    candidates = on_pitch

        if candidates:
            if pred_pos is not None and self._ball_missed_frames <= 7:
                max_gate = self.ball_jump_thresh * (1.0 + 0.45 * self._ball_missed_frames)
                best_score = -1e9
                for cand in candidates:
                    _, _, _, _, cx, cy, c = cand
                    d_pred = math.hypot(cx - pred_pos[0], cy - pred_pos[1])
                    d_last = (
                        math.hypot(cx - self.ball_position[0], cy - self.ball_position[1])
                        if self.ball_position is not None
                        else d_pred
                    )
                    d = min(d_pred, d_last)
                    if d <= max_gate:
                        score = c * 100.0 - d * 0.8
                        if score > best_score:
                            best_score = score
                            chosen_cand = cand
                if chosen_cand is not None:
                    self._pending_ball = None
            else:
                # Re-acquire cleanly after prolonged loss: require 2-frame consistency or high confidence
                if self._pending_ball is not None:
                    best_d = 1e9
                    for cand in candidates:
                        _, _, _, _, cx, cy, _ = cand
                        d = math.hypot(cx - self._pending_ball[0], cy - self._pending_ball[1])
                        if d <= self.ball_jump_thresh * 1.5 and d < best_d:
                            best_d = d
                            chosen_cand = cand
                    if chosen_cand is not None:
                        self._pending_ball = None
                        self._ball_kf = None
                        self.ball_path.clear()
                    else:
                        self._pending_ball = (candidates[0][4], candidates[0][5])
                else:
                    c0 = candidates[0]
                    if c0[6] >= 0.55:
                        chosen_cand = c0
                        self._ball_kf = None
                        self.ball_path.clear()
                    else:
                        self._pending_ball = (c0[4], c0[5])

        if chosen_cand is not None:
            bx1, by1, bx2, by2, cx, cy, c = chosen_cand
            if self._ball_kf is None:
                self._ball_kf = KalmanFilter2D(
                    cx, cy, process_noise=18.0, measurement_noise=6.0
                )
                smooth_x, smooth_y = float(cx), float(cy)
            else:
                smooth_x, smooth_y = self._ball_kf.update(cx, cy)

            smooth_pos = (int(round(smooth_x)), int(round(smooth_y)))
            ball_draw_info = (bx1, by1, bx2, by2, c)

            # Bridge brief 1-3 frame occlusion smoothly using Kalman path
            if (
                1 <= self._ball_missed_frames <= 3
                and self.ball_position is not None
                and self.ball_path
                and self.ball_path[-1] is not None
            ):
                gap = self._ball_missed_frames
                sx, sy = self.ball_position
                for g in range(1, gap + 1):
                    t = g / (gap + 1)
                    self.ball_path.append(
                        (
                            int(round(sx + (smooth_pos[0] - sx) * t)),
                            int(round(sy + (smooth_pos[1] - sy) * t)),
                        )
                    )

            self.ball_position = smooth_pos
            self._ball_missed_frames = 0
            self._ball_streak += 1
            self.ball_path.append(smooth_pos)
            self.ball_positions.append(smooth_pos)
            self.ball_detected_frames += 1
        else:
            self._ball_missed_frames += 1
            self._ball_streak = 0
            self.ball_positions.append(None)
            # Coast visually for up to 3 frames on Kalman prediction, then clear if lost longer
            if (
                self._ball_kf is not None
                and self._ball_missed_frames <= 3
                and self.ball_path
            ):
                px, py = self._ball_kf.position
                coast_pos = (int(round(px)), int(round(py)))
                self.ball_position = coast_pos
                self.ball_path.append(coast_pos)
            elif self._ball_missed_frames > 6:
                self.ball_position = None
                self._ball_kf = None
                self.ball_path.clear()

        if len(self.ball_positions) >= 3:
            p1, p2, p3 = self.ball_positions[-3:]
            if p1 is not None and p2 is None and p3 is not None:
                self.ball_positions[-2] = ((p1[0] + p3[0]) // 2, (p1[1] + p3[1]) // 2)

        return ball_draw_info

    def _resolve_track_id(
        self,
        raw_id: int,
        frame_index: int,
        pitch_xy: tuple[float, float] | None,
        color_bgr: list[float] | None,
        used_ids_this_frame: set[int],
    ) -> int:
        """Stitch fragmented ByteTrack IDs using pitch proximity + jersey color similarity."""
        if raw_id in self._id_remap:
            mapped = self._id_remap[raw_id]
            if mapped not in used_ids_this_frame:
                return mapped

        # If this raw_id is genuinely new and we have pitch coordinates, search lost tracks
        if (
            raw_id not in self.player_positions
            and pitch_xy is not None
            and color_bgr is not None
        ):
            best_tid = None
            best_score = 1e9
            px, py = pitch_xy
            c_arr = np.asarray(color_bgr, dtype=np.float32)

            for old_tid, last_frame in self._player_last_seen.items():
                gap = frame_index - last_frame
                if gap < 2 or gap > 120 or old_tid in used_ids_this_frame:
                    continue
                old_pitch = self._player_last_pitch.get(old_tid)
                old_col = self.player_colors.get(old_tid)
                if old_pitch is None or old_col is None:
                    continue

                dt_s = gap / self.fps
                max_sprint_m = 1.8 + 10.5 * dt_s
                dist_m = math.hypot(px - old_pitch[0], py - old_pitch[1])
                if dist_m > max_sprint_m:
                    continue

                col_dist = float(np.linalg.norm(c_arr - np.asarray(old_col, dtype=np.float32)))
                if col_dist > 50.0:
                    continue

                score = dist_m + col_dist * 0.05
                if score < best_score:
                    best_score = score
                    best_tid = old_tid

            if best_tid is not None:
                self._id_remap[raw_id] = best_tid
                return best_tid

        return raw_id

    def process_players(
        self,
        frame_bgr: np.ndarray,
        player_result,
        player_names: dict[int, str],
        frame_index: int,
    ) -> tuple[
        list[dict],
        list[tuple[int, int, int, int | None]],
        tuple[int, int] | None,
    ]:
        """Extract tracked players once, stitch IDs, Kalman-smooth pitch coords, and log telemetry."""
        self.total_frames += 1
        frame_h, frame_w = frame_bgr.shape[:2]
        self.pitch_heatmap *= 0.985

        boxes = player_result.boxes
        raw_entries = []
        raw_centers = []

        if boxes is not None and len(boxes) > 0 and boxes.id is not None:
            xyxy_arr = boxes.xyxy.cpu().numpy()
            confs_arr = boxes.conf.cpu().numpy()
            cls_arr = boxes.cls.cpu().numpy().astype(int)
            ids_arr = boxes.id.cpu().numpy().astype(int)

            for box_coords, conf, cls_id, raw_id in zip(
                xyxy_arr, confs_arr, cls_arr, ids_arr
            ):
                label = player_names.get(int(cls_id), "")
                if label != "player" or conf < self.player_conf_thresh:
                    continue

                x1, y1, x2, y2 = (
                    max(0, int(box_coords[0])),
                    max(0, int(box_coords[1])),
                    min(frame_w, int(box_coords[2])),
                    min(frame_h, int(box_coords[3])),
                )
                if x2 <= x1 or y2 <= y1:
                    continue

                cx = (x1 + x2) // 2
                cy = (y1 + y2) // 2
                foot_pos = (cx, y2)

                cw, ch = x2 - x1, y2 - y1
                jy1, jy2 = y1 + int(ch * 0.2), y1 + int(ch * 0.5)
                jx1, jx2 = x1 + int(cw * 0.2), x1 + int(cw * 0.8)
                color_bgr = None
                if jy2 > jy1 and jx2 > jx1:
                    avg_bgr = cv2.mean(frame_bgr[jy1:jy2, jx1:jx2])
                    color_bgr = [avg_bgr[0], avg_bgr[1], avg_bgr[2]]

                raw_entries.append(
                    {
                        "raw_id": int(raw_id),
                        "label": label,
                        "bbox": (x1, y1, x2, y2),
                        "center": (cx, cy),
                        "foot": foot_pos,
                        "color": color_bgr,
                    }
                )
                raw_centers.append([cx, y2])

        # Batched homography projection BEFORE ID stitching so stitcher uses pitch meters
        projected_pitch: list[tuple[float, float] | None] = [None] * len(raw_entries)
        pitch_ball: tuple[int, int] | None = None
        ball_pitch_xy: tuple[float, float] | None = None

        if self.homography_matrix is not None:
            pts_list = list(raw_centers)
            has_live_ball = self.ball_position is not None and self._ball_missed_frames == 0
            if has_live_ball:
                pts_list.append([self.ball_position[0], self.ball_position[1]])

            if pts_list:
                pts_arr = np.asarray(pts_list, dtype=np.float32).reshape(-1, 1, 2)
                projected = cv2.perspectiveTransform(pts_arr, self.homography_matrix)
                for i in range(len(raw_entries)):
                    px = float(projected[i][0][0])
                    py = float(projected[i][0][1])
                    if -2.0 <= px <= 107.0 and -2.0 <= py <= 70.0:
                        projected_pitch[i] = (
                            min(104.9, max(0.0, px)),
                            min(67.9, max(0.0, py)),
                        )
                if has_live_ball:
                    bx = float(projected[-1][0][0])
                    by = float(projected[-1][0][1])
                    if 0.0 <= bx < 105.0 and 0.0 <= by < 68.0:
                        ball_pitch_xy = (round(bx, 3), round(by, 3))
                        pitch_ball = (
                            int(20.0 + bx * (1010.0 / 105.0)),
                            int(20.0 + by * (640.0 / 68.0)),
                        )

        players_data = []
        pitch_players: list[tuple[int, int, int, int | None]] = []
        used_ids_this_frame: set[int] = set()
        telemetry_players = []

        for entry, raw_pitch_xy in zip(raw_entries, projected_pitch):
            track_id = self._resolve_track_id(
                entry["raw_id"],
                frame_index,
                raw_pitch_xy,
                entry["color"],
                used_ids_this_frame,
            )
            used_ids_this_frame.add(track_id)

            if entry["color"] is not None:
                self.player_colors[track_id] = entry["color"]

            new_center = entry["center"]
            foot_pos = entry["foot"]

            if track_id not in self.player_positions:
                self.player_positions[track_id] = new_center
                self.total_distance[track_id] = 0.0
                self.player_speed[track_id] = 0.0
                self.player_paths[track_id] = deque([foot_pos], maxlen=30)
                self.heatmap_data[track_id] = {}
            else:
                old_pos = self.player_positions[track_id]
                distance = math.dist(old_pos, new_center)
                self.player_speed[track_id] = distance * self.fps
                self.total_distance[track_id] += distance
                self.player_positions[track_id] = new_center
                self.player_paths[track_id].append(foot_pos)
                hm = self.heatmap_data[track_id]
                hm[new_center] = hm.get(new_center, 0) + 1

            self._player_last_seen[track_id] = frame_index

            # Kalman-smooth pitch coordinates for Mini-Pitch stability
            smooth_pitch_xy = None
            if raw_pitch_xy is not None:
                px, py = raw_pitch_xy
                kf = self._player_pitch_kf.get(track_id)
                if kf is None:
                    kf = KalmanFilter2D(px, py, process_noise=0.15, measurement_noise=0.55)
                    self._player_pitch_kf[track_id] = kf
                    spx, spy = px, py
                else:
                    pred_px, pred_py = kf.predict(dt=1.0, damping=0.92)
                    # Spike gate: reject sudden homography glitches (>3.5m in 1 frame)
                    if math.hypot(px - pred_px, py - pred_py) <= 3.5:
                        spx, spy = kf.update(px, py)
                    else:
                        spx, spy = pred_px, pred_py

                spx = min(104.9, max(0.0, spx))
                spy = min(67.9, max(0.0, spy))
                smooth_pitch_xy = (round(spx, 3), round(spy, 3))
                self._player_last_pitch[track_id] = (spx, spy)

                draw_x = int(20.0 + spx * (1010.0 / 105.0))
                draw_y = int(20.0 + spy * (640.0 / 68.0))
                pitch_players.append(
                    (draw_x, draw_y, track_id, self.player_teams.get(track_id))
                )
                self.pitch_heatmap[int(spy), int(spx)] += 0.35

            players_data.append(
                {
                    "track_id": track_id,
                    "label": entry["label"],
                    "bbox": entry["bbox"],
                    "center": new_center,
                    "foot": foot_pos,
                }
            )
            if self.record_telemetry:
                telemetry_players.append(
                    {
                        "id": track_id,
                        "team": self.player_teams.get(track_id),
                        "bbox": list(entry["bbox"]),
                        "pitch_xy": list(smooth_pitch_xy) if smooth_pitch_xy else None,
                    }
                )

        # Team classification via K-Means (periodic + immediate nearest-centroid for new IDs)
        n_colors = len(self.player_colors)
        if n_colors >= 4 and (
            frame_index % self.team_update_interval == 0
            or not self.player_teams
            or n_colors >= self._last_kmeans_color_count + 4
        ):
            self._update_teams()
        elif self._team_centers is not None:
            for p_info in players_data:
                tid = p_info["track_id"]
                if tid not in self.player_teams and tid in self.player_colors:
                    col = np.asarray(self.player_colors[tid], dtype=np.float32)
                    d0 = float(np.linalg.norm(col - self._team_centers[0]))
                    d1 = float(np.linalg.norm(col - self._team_centers[1]))
                    self.player_teams[tid] = 0 if d0 <= d1 else 1

        if self.record_telemetry:
            self.telemetry_frames.append(
                {
                    "frame": frame_index,
                    "t_sec": round(frame_index / self.fps, 4),
                    "homography_ready": self.homography_matrix is not None,
                    "ball_detected": self._ball_missed_frames == 0 and self.ball_position is not None,
                    "ball_screen_xy": list(self.ball_position) if self.ball_position else None,
                    "ball_pitch_xy": list(ball_pitch_xy) if ball_pitch_xy else None,
                    "players": telemetry_players,
                }
            )

        return players_data, pitch_players, pitch_ball

    def _update_teams(self):
        """Cluster player jersey colors into Team A (0) and Team B (1) with stable ordering."""
        player_ids = list(self.player_colors.keys())
        color_data = np.asarray([self.player_colors[pid] for pid in player_ids], dtype=np.float32)

        kmeans = KMeans(n_clusters=2, random_state=0, n_init=3, max_iter=100)
        labels = kmeans.fit_predict(color_data)
        centers = kmeans.cluster_centers_

        lum0 = 0.114 * centers[0][0] + 0.587 * centers[0][1] + 0.299 * centers[0][2]
        lum1 = 0.114 * centers[1][0] + 0.587 * centers[1][1] + 0.299 * centers[1][2]
        if lum0 <= lum1:
            remap = {0: 0, 1: 1}
            self._team_centers = np.asarray([centers[0], centers[1]], dtype=np.float32)
        else:
            remap = {0: 1, 1: 0}
            self._team_centers = np.asarray([centers[1], centers[0]], dtype=np.float32)

        self.player_teams = {
            pid: remap[int(lbl)] for pid, lbl in zip(player_ids, labels)
        }
        self._last_kmeans_color_count = len(player_ids)
