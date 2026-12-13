"""Analytics state: CMC 2.0, dual-coord ball tracking, grass-masked teams, and calibrated metric stats."""

from collections import deque
from dataclasses import dataclass
import math
import cv2
import numpy as np
from sklearn.cluster import KMeans

from camera_motion import CameraMotionResult, warp_point_3x3, warp_points_3x3
from geometry_hardening import (
    AttackDirectionEstimator,
    GeometryThresholds,
    HomographyQuality,
    SceneClassification,
    SceneClassifier,
    decay_propagated_quality,
    evaluate_homography_spatial_quality,
    projection_confidence_at_point,
)
from kalman import KalmanFilter2D
from pitch_config import PITCH_POINTS


def extract_jersey_color_bgr(crop_bgr: np.ndarray) -> list[float] | None:
    """Extract average BGR jersey color while masking out green pitch turf pixels."""
    if crop_bgr is None or crop_bgr.size == 0:
        return None
    h, w = crop_bgr.shape[:2]
    if h < 4 or w < 4:
        return None

    hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
    # Standard grass turf hue in OpenCV HSV (0..179): ~35..85 with moderate saturation
    grass_mask = (
        (hsv[:, :, 0] >= 35)
        & (hsv[:, :, 0] <= 85)
        & (hsv[:, :, 1] >= 45)
        & (hsv[:, :, 2] >= 35)
    )
    non_grass = (~grass_mask).astype(np.uint8) * 255
    non_grass_ratio = float(np.count_nonzero(non_grass)) / float(h * w)

    if non_grass_ratio >= 0.22:
        mean_bgr = cv2.mean(crop_bgr, mask=non_grass)
        return [float(mean_bgr[0]), float(mean_bgr[1]), float(mean_bgr[2])]

    # Fallback for green-kit teams: sample tight central torso core to minimize turf bleed
    cy1, cy2 = int(h * 0.25), max(int(h * 0.25) + 1, int(h * 0.75))
    cx1, cx2 = int(w * 0.25), max(int(w * 0.25) + 1, int(w * 0.75))
    mean_bgr = cv2.mean(crop_bgr[cy1:cy2, cx1:cx2])
    return [float(mean_bgr[0]), float(mean_bgr[1]), float(mean_bgr[2])]


def _bgr_to_weighted_lab(bgr_list: list[list[float]] | np.ndarray) -> np.ndarray:
    """Convert BGR color triplets into perceptually balanced CIE Lab vectors for robust team clustering.

    De-weights lightness (L*) slightly while emphasizing a*/b* chroma so yellow vs. white jerseys
    (similar luminance) stay well separated across lighting shifts.
    """
    arr = np.asarray(bgr_list, dtype=np.float32).reshape(-1, 1, 3)
    arr_u8 = np.clip(np.round(arr), 0, 255).astype(np.uint8)
    lab = cv2.cvtColor(arr_u8, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)
    out = np.empty_like(lab)
    out[:, 0] = lab[:, 0] * 0.45
    out[:, 1] = (lab[:, 1] - 128.0) * 1.35
    out[:, 2] = (lab[:, 2] - 128.0) * 1.35
    return out


def _torso_overlap_ratio(torso_box: tuple[int, int, int, int], other_boxes: list[tuple[int, int, int, int]], self_idx: int) -> float:
    """Compute max fraction of torso_box overlapped by any other player/referee/GK box."""
    tx1, ty1, tx2, ty2 = torso_box
    area = max(1, (tx2 - tx1) * (ty2 - ty1))
    max_ov = 0.0
    for idx, (ox1, oy1, ox2, oy2) in enumerate(other_boxes):
        if idx == self_idx:
            continue
        ix1 = max(tx1, ox1)
        iy1 = max(ty1, oy1)
        ix2 = min(tx2, ox2)
        iy2 = min(ty2, oy2)
        if ix2 > ix1 and iy2 > iy1:
            ov = float((ix2 - ix1) * (iy2 - iy1)) / float(area)
            if ov > max_ov:
                max_ov = ov
    return max_ov


@dataclass
class BallState:
    """Explicit separation of image-space vs pitch-space and real detection vs prediction."""

    image_pos: tuple[int, int] | None
    predicted_image_pos: tuple[int, int] | None
    pitch_pos: tuple[float, float] | None
    is_real_detection: bool
    is_airborne: bool
    confidence: float
    bbox: tuple[int, int, int, int] | None
    det_conf: float
    detector_source: str = "none"  # "ball_model", "player_model", "consensus", "predicted", "none"
    tracking_status: str = "LOST"  # "DETECTED", "PREDICTED", "LOST"
    consecutive_missing: int = 0
    pitch_confidence: float = 0.0


def extract_dynamic_boxes(player_result, ball_result, conf_thresh: float = 0.25) -> list[tuple[int, int, int, int]]:
    """Collect player/goalkeeper/referee/ball boxes so CMC masks out moving foreground objects."""
    boxes_out: list[tuple[int, int, int, int]] = []
    for res in (player_result, ball_result):
        b = res.boxes
        if b is None or len(b) == 0:
            continue
        xyxy = b.xyxy.cpu().numpy()
        confs = b.conf.cpu().numpy()
        for coords, c in zip(xyxy, confs):
            if float(c) >= conf_thresh:
                boxes_out.append((int(coords[0]), int(coords[1]), int(coords[2]), int(coords[3])))
    return boxes_out


class FootballAnalyticsState:
    """Holds dual-coordinate tracking, calibrated metric analytics, heatmaps, and telemetry."""

    MAX_HUMAN_SPEED_MPS = 10.8  # ~38.9 km/h physical sprint ceiling
    MIN_MOVE_SPEED_MPS = 0.40   # ~1.44 km/h noise deadband for stationary jitter

    def __init__(
        self,
        fps: float,
        frame_width: int = 3840,
        target_id: int = 25,
        ball_conf_thresh: float = 0.2,
        ball_gated_conf_thresh: float = 0.08,
        player_conf_thresh: float = 0.40,
        gk_conf_thresh: float = 0.35,
        ref_conf_thresh: float = 0.45,
        kp_conf_thresh: float = 0.3,
        ball_jump_thresh: float | None = None,
        team_update_interval: int = 30,
        record_telemetry: bool = True,
    ):
        self.fps = float(fps) if fps and fps > 0 else 30.0
        self.frame_width = max(640, int(frame_width))
        self.frame_height = max(360, int(round(self.frame_width * 9.0 / 16.0)))
        self.target_id = target_id
        self.ball_conf_thresh = ball_conf_thresh
        self.ball_gated_conf_thresh = ball_gated_conf_thresh
        self.player_conf_thresh = player_conf_thresh
        self.gk_conf_thresh = gk_conf_thresh
        self.ref_conf_thresh = ref_conf_thresh
        self.kp_conf_thresh = kp_conf_thresh
        self.ball_jump_thresh = (
            float(ball_jump_thresh)
            if ball_jump_thresh is not None
            else max(50.0, self.frame_width * 0.03)
        )
        self.team_update_interval = max(1, team_update_interval)
        self.record_telemetry = record_telemetry

        # Legacy pixel-space tracking counters (preserved)
        self.player_positions: dict[int, tuple[int, int]] = {}
        self.total_distance: dict[int, float] = {}
        self.player_speed: dict[int, float] = {}
        self.player_paths: dict[int, deque] = {}
        self.heatmap_data: dict[int, dict[tuple[int, int], int]] = {}

        # Milestone 2 & Phase 1: Calibrated metric analytics (meters, km/h, thirds)
        self.player_roles: dict[int, str] = {}
        self._player_role_counts: dict[int, dict[str, int]] = {}
        self._player_role_conf_scores: dict[int, dict[str, float]] = {}
        self.player_pitch_confidence: dict[int, float] = {}
        self.player_distance_m: dict[int, float] = {}
        self.player_speed_kmh: dict[int, float] = {}
        self.player_max_speed_kmh: dict[int, float] = {}
        self._player_speed_samples: dict[int, list[float]] = {}
        self._player_metric_window: dict[int, deque] = {}  # stores (frame_idx, spx, spy)
        self._player_active_time_s: dict[int, float] = {}
        self._player_rejected_speed_frames: dict[int, int] = {}
        self._player_committed_dist_m: dict[int, float] = {}
        self._player_committed_time_s: dict[int, float] = {}
        self._player_dist_anchor: dict[int, tuple[int, float, float]] = {}
        self.player_zone_frames: dict[int, list[int]] = {}  # [left(0..35), mid(35..70), right(70..105)]
        self._speed_window_len = max(4, int(round(self.fps * 0.25)))

        # Pitch-coordinate Kalman filters & tracklet stitching
        self._player_pitch_kf: dict[int, KalmanFilter2D] = {}
        self._player_last_seen: dict[int, int] = {}
        self._player_last_pitch: dict[int, tuple[float, float]] = {}
        self._player_outlier_streak: dict[int, tuple[int, tuple[float, float]]] = {}
        self._id_remap: dict[int, int] = {}

        # Grass-masked team classification & dual-zone Re-ID appearance
        self.player_colors: dict[int, list[float]] = {}
        self._player_shorts_colors: dict[int, list[float]] = {}
        self.player_teams: dict[int, int] = {}
        self._player_team_votes: dict[int, list[int]] = {}  # [votes_team_a, votes_team_b]
        self._team_centers: np.ndarray | None = None
        self._team_centers_lab: np.ndarray | None = None
        self._team_cluster_spreads_lab: tuple[float, float] | None = None
        self._last_kmeans_color_count = 0

        # Dual-coordinate Ball Tracking
        self.ball_position: tuple[int, int] | None = None
        self._ball_img_kf: KalmanFilter2D | None = None
        self._ball_pitch_kf: KalmanFilter2D | None = None
        self._pending_ball: tuple[int, int] | None = None
        self._ball_missed_frames: int = 0
        self._ball_is_airborne: bool = False
        self.ball_path: deque = deque(maxlen=30)
        self.ball_pitch_path: deque = deque(maxlen=40)
        self.ball_positions: list[tuple[int, int] | None] = []
        self.last_ball_state: BallState | None = None
        self.total_frames = 0
        self.ball_detected_frames = 0

        # Homography / pitch calibration state & Phase 1 geometry hardening
        self.geometry_thresholds = GeometryThresholds(
            max_prop_high_age_frames=max(6, int(round(self.fps * 0.25))),
            max_prop_med_age_frames=max(16, int(round(self.fps * 0.65))),
            max_prop_low_age_frames=max(36, int(round(self.fps * 1.40))),
        )
        self.homography_matrix: np.ndarray | None = None
        self.homography_quality: HomographyQuality | None = None
        self._base_homography_quality: HomographyQuality | None = None
        self._candidate_homography_quality: HomographyQuality | None = None
        self.calibration_age: int = 0
        self.scene_classifier = SceneClassifier()
        self.last_scene: SceneClassification | None = None
        self.attack_dir_estimator = AttackDirectionEstimator(fps=self.fps)
        self.last_keypoints_vis: list[tuple[int, int, int]] = []
        self.last_valid_kp_count = 0
        self.last_mapped_kp_count = 0
        self.last_homography_inliers = 0
        self.last_homography_rmse = 0.0
        self.homography_status = "UNINITIALIZED"
        self.last_cmc_result: CameraMotionResult | None = None

        # 2D mini-pitch heatmaps (68 x 105 cells -> 1m x 1m pitch resolution)
        # Visual decayed grids keep live overlay readable; cumulative_* grids record true undecayed player-seconds
        self.pitch_heatmap = np.zeros((68, 105), dtype=np.float32)
        self.pitch_heatmap_team_a = np.zeros((68, 105), dtype=np.float32)
        self.pitch_heatmap_team_b = np.zeros((68, 105), dtype=np.float32)
        self.cumulative_heatmap = np.zeros((68, 105), dtype=np.float32)
        self.cumulative_heatmap_team_a = np.zeros((68, 105), dtype=np.float32)
        self.cumulative_heatmap_team_b = np.zeros((68, 105), dtype=np.float32)

        # Structured telemetry log
        self.telemetry_frames: list[dict] = []

    def evaluate_pitch_homography(
        self,
        pitch_result,
        frame_w: int = 0,
        frame_h: int = 0,
    ) -> tuple[np.ndarray | None, bool]:
        """Estimate and strictly validate image->pitch homography spatial spread & conditioning."""
        fw = frame_w if frame_w > 0 else self.frame_width
        fh = frame_h if frame_h > 0 else self.frame_height
        self.frame_width = max(640, int(fw))
        self.frame_height = max(360, int(fh))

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
        self._candidate_homography_quality = None

        if len(image_points) >= 4:
            img_arr = np.asarray(image_points, dtype=np.float32)
            pitch_arr = np.asarray(pitch_points, dtype=np.float32)
            H, mask = cv2.findHomography(img_arr, pitch_arr, cv2.RANSAC, 1.8)
            inliers = int(mask.sum()) if mask is not None else 0
            if H is not None and inliers >= 4 and abs(float(H[2, 2])) > 1e-8:
                H = H / H[2, 2]
                det = abs(float(np.linalg.det(H)))
                if det > 1e-10:
                    inlier_mask = mask.ravel().astype(bool)
                    proj = cv2.perspectiveTransform(
                        img_arr[inlier_mask].reshape(-1, 1, 2), H
                    ).reshape(-1, 2)
                    errs = np.linalg.norm(proj - pitch_arr[inlier_mask], axis=1)
                    rmse = float(np.sqrt(np.mean(errs ** 2)))
                    hq = evaluate_homography_spatial_quality(
                        H,
                        img_arr[inlier_mask],
                        pitch_arr[inlier_mask],
                        rmse,
                        fw,
                        fh,
                        self.geometry_thresholds,
                    )
                    self._candidate_homography_quality = hq
                    if hq.tier == "INVALID":
                        return None, False
                    # Do NOT overwrite a recent fresh HIGH/MEDIUM wide calibration with a narrow LOW cluster
                    if (
                        hq.tier == "LOW"
                        and self.homography_matrix is not None
                        and self._base_homography_quality is not None
                        and self._base_homography_quality.tier in ("HIGH", "MEDIUM")
                        and self.calibration_age <= self.geometry_thresholds.max_prop_med_age_frames
                    ):
                        return None, False

                    # Reject one-sided touchline extrapolation spikes when high-confidence CMC propagation is available
                    if (
                        self.homography_matrix is not None
                        and self.last_cmc_result is not None
                        and self.last_cmc_result.reliable
                        and self.last_cmc_result.confidence >= 0.80
                        and self.calibration_age <= 8
                        and hq.inlier_pitch_bounds is not None
                    ):
                        px_min, py_min, px_max, py_max = hq.inlier_pitch_bounds
                        if py_max < 48.0 or py_min > 20.0:
                            try:
                                M_inv = np.linalg.inv(self.last_cmc_result.transform_3x3)
                                H_prop = self.homography_matrix @ M_inv
                                if abs(float(H_prop[2, 2])) > 1e-8:
                                    H_prop = H_prop / H_prop[2, 2]
                                    probe_y = float(fh * 0.88) if py_max < 48.0 else float(fh * 0.30)
                                    probe_pt = np.array([[[fw * 0.5, probe_y]]], dtype=np.float32)
                                    p_new = cv2.perspectiveTransform(probe_pt, H)[0][0]
                                    p_prop = cv2.perspectiveTransform(probe_pt, H_prop)[0][0]
                                    drift = math.hypot(float(p_new[0] - p_prop[0]), float(p_new[1] - p_prop[1]))
                                    if drift > 3.5:
                                        return None, False
                            except Exception:
                                pass

                    self.last_homography_inliers = inliers
                    self.last_homography_rmse = rmse
                    return H.astype(np.float64), True

        return None, False

    def commit_homography(
        self,
        H_new: np.ndarray | None,
        valid_h: bool,
        cmc: CameraMotionResult,
        allow_recalibration: bool = True,
    ):
        """Update homography from landmarks or propagate via reliable 3x3 M_cam; decay & invalidate on cuts/staleness."""
        self.last_cmc_result = cmc

        if cmc.is_camera_cut:
            self.calibration_age = 0
            if allow_recalibration and valid_h and H_new is not None:
                self.homography_matrix = H_new
                self.homography_quality = self._candidate_homography_quality
                self._base_homography_quality = self._candidate_homography_quality
                tier = self.homography_quality.tier if self.homography_quality else "READY"
                self.homography_status = f"H RESET {tier} ({self.last_homography_inliers}in/{self.last_homography_rmse:.1f}m)"
            else:
                self.homography_matrix = None
                self.homography_quality = None
                self._base_homography_quality = None
                self.homography_status = "H RESET (CUT)"
            return

        if allow_recalibration and valid_h and H_new is not None:
            self.homography_matrix = H_new
            self.calibration_age = 0
            self.homography_quality = self._candidate_homography_quality
            self._base_homography_quality = self._candidate_homography_quality
            tier = self.homography_quality.tier if self.homography_quality else "READY"
            self.homography_status = f"H {tier} ({self.last_homography_inliers}in/{self.last_homography_rmse:.1f}m)"
            return

        if self.homography_matrix is not None and cmc.reliable and allow_recalibration:
            try:
                M_inv = np.linalg.inv(cmc.transform_3x3)
                H_prop = self.homography_matrix @ M_inv
                if abs(float(H_prop[2, 2])) > 1e-8:
                    self.calibration_age += 1
                    if self._base_homography_quality is not None:
                        q_prop = decay_propagated_quality(
                            self._base_homography_quality,
                            self.calibration_age,
                            cmc.confidence,
                            self.geometry_thresholds,
                        )
                    else:
                        q_prop = None
                    if q_prop is not None and q_prop.tier == "INVALID":
                        self.homography_matrix = None
                        self.homography_quality = q_prop
                        self.homography_status = "H STALE (INVALID)"
                        return
                    self.homography_matrix = H_prop / H_prop[2, 2]
                    self.homography_quality = q_prop
                    tier = q_prop.tier if q_prop else "PROP"
                    self.homography_status = f"H PROP-{tier} (age {self.calibration_age})"
                    return
            except np.linalg.LinAlgError:
                pass

        if not allow_recalibration:
            self.homography_status = "H HELD (SCENE GATE)"
        elif self.homography_matrix is not None:
            self.calibration_age += 1
            if self._base_homography_quality is not None:
                self.homography_quality = decay_propagated_quality(
                    self._base_homography_quality,
                    self.calibration_age,
                    cmc.confidence if cmc.reliable else 0.5,
                    self.geometry_thresholds,
                )
                if self.homography_quality.tier == "INVALID":
                    self.homography_matrix = None
                    self.homography_status = "H STALE (INVALID)"
                    return
            self.homography_status = f"H CACHED (age {self.calibration_age})"
        else:
            self.homography_status = "H SEARCHING"

    def apply_camera_motion(self, cmc: CameraMotionResult):
        """Apply exact 3x3 camera transform to image-space trackers & trails, or reset on camera cuts."""
        if cmc.is_camera_cut:
            self._ball_img_kf = None
            self._ball_pitch_kf = None
            self._pending_ball = None
            self.ball_position = None
            self._ball_missed_frames = 99
            self.ball_path.clear()
            self.ball_pitch_path.clear()
            for p_path in self.player_paths.values():
                p_path.clear()
            return

        if not cmc.reliable:
            return

        M = cmc.transform_3x3
        if self._ball_img_kf is not None:
            self._ball_img_kf.transform_3x3(M)
        if self.ball_position is not None:
            nx, ny = warp_point_3x3(M, self.ball_position)
            self.ball_position = (int(round(nx)), int(round(ny)))
        if self._pending_ball is not None:
            px, py = warp_point_3x3(M, self._pending_ball)
            self._pending_ball = (int(round(px)), int(round(py)))

        if self.ball_path:
            valid_pts = [(pt[0], pt[1]) for pt in self.ball_path if pt is not None]
            flags = [pt[2] for pt in self.ball_path if pt is not None]
            warped_pts = warp_points_3x3(M, valid_pts)
            new_q = deque(maxlen=self.ball_path.maxlen)
            w_iter = iter(zip(warped_pts, flags))
            for item in self.ball_path:
                if item is None:
                    new_q.append(None)
                else:
                    (wx, wy), is_real = next(w_iter)
                    new_q.append((wx, wy, is_real))
            self.ball_path = new_q

        target_path = self.player_paths.get(self.target_id)
        if target_path:
            warped_p = warp_points_3x3(M, list(target_path))
            self.player_paths[self.target_id] = deque(warped_p, maxlen=target_path.maxlen)

    def _project_point_to_pitch(self, x: float, y: float) -> tuple[float, float] | None:
        """Project single image point to pitch coordinates (meters) using current homography."""
        if self.homography_matrix is None:
            return None
        pt = np.array([[[x, y]]], dtype=np.float32)
        proj = cv2.perspectiveTransform(pt, self.homography_matrix)[0][0]
        px, py = float(proj[0]), float(proj[1])
        if not (math.isfinite(px) and math.isfinite(py)):
            return None
        return px, py

    def process_ball(
        self,
        ball_result,
        player_result=None,
        player_names: dict[int, str] | None = None,
        frame_height: int = 2160,
    ) -> BallState:
        """Dual-detector (ball_model + player_model ball class) Kalman tracking in image & pitch space."""
        min_y_crowd = int(frame_height * 0.16)
        chosen_cand = None

        pred_img = None
        if self._ball_img_kf is not None:
            pred_img = self._ball_img_kf.predict(dt=1.0, damping=0.95)

        pred_pitch = None
        if self._ball_pitch_kf is not None:
            pred_pitch = self._ball_pitch_kf.predict(dt=1.0, damping=0.96)

        candidates: list[tuple[int, int, int, int, int, int, float, int]] = []
        boxes = ball_result.boxes
        if boxes is not None and len(boxes) > 0:
            xyxy = boxes.xyxy.cpu().numpy()
            confs = boxes.conf.cpu().numpy()
            for box_coords, conf in zip(xyxy, confs):
                c = float(conf)
                if c < self.ball_gated_conf_thresh:
                    continue
                x1, y1, x2, y2 = map(int, box_coords)
                cx = (x1 + x2) // 2
                cy = (y1 + y2) // 2
                if cy < min_y_crowd:
                    continue
                candidates.append((x1, y1, x2, y2, cx, cy, c, 0))

        if player_result is not None and player_result.boxes is not None and len(player_result.boxes) > 0:
            pb = player_result.boxes
            p_xyxy = pb.xyxy.cpu().numpy()
            p_confs = pb.conf.cpu().numpy()
            p_cls = pb.cls.cpu().numpy().astype(int)
            for box_coords, conf, cls_id in zip(p_xyxy, p_confs, p_cls):
                lbl = (player_names or {}).get(int(cls_id), "").lower()
                if lbl != "ball":
                    continue
                c = float(conf)
                if c < 0.15:
                    continue
                x1, y1, x2, y2 = map(int, box_coords)
                cx = (x1 + x2) // 2
                cy = (y1 + y2) // 2
                if cy < min_y_crowd:
                    continue
                candidates.append((x1, y1, x2, y2, cx, cy, c, 1))

        if candidates and self.homography_matrix is not None:
            pts_b = np.asarray([[c[4], c[5]] for c in candidates], dtype=np.float32).reshape(-1, 1, 2)
            proj_b = cv2.perspectiveTransform(pts_b, self.homography_matrix)
            filtered = []
            for cand, pr in zip(candidates, proj_b):
                px, py = float(pr[0][0]), float(pr[0][1])
                if (-6.0 <= px <= 111.0 and -6.0 <= py <= 74.0) or cand[6] >= 0.55:
                    filtered.append(cand)
            if filtered:
                candidates = filtered

        if candidates:
            if pred_img is not None and self._ball_missed_frames <= 6:
                max_gate = self.ball_jump_thresh * (1.0 + 0.45 * self._ball_missed_frames)
                best_score = -1e9
                for cand in candidates:
                    _, _, _, _, cx, cy, c, src = cand
                    d_pred = math.hypot(cx - pred_img[0], cy - pred_img[1])
                    d_last = (
                        math.hypot(cx - self.ball_position[0], cy - self.ball_position[1])
                        if self.ball_position is not None
                        else d_pred
                    )
                    d = min(d_pred, d_last)
                    if d <= max_gate:
                        consensus = any(
                            other[7] != src and math.hypot(cx - other[4], cy - other[5]) <= 35.0
                            for other in candidates
                        )
                        if c < self.ball_conf_thresh and not consensus and d > max_gate * 0.65:
                            continue
                        score = c * 100.0 - d * 0.8 + (25.0 if consensus else 0.0) - (5.0 if src == 1 else 0.0)
                        if score > best_score:
                            best_score = score
                            chosen_cand = cand
                if chosen_cand is not None:
                    self._pending_ball = None
            else:
                strong_cands = [c for c in candidates if c[6] >= self.ball_conf_thresh]
                strong_cands.sort(key=lambda item: item[6], reverse=True)
                if strong_cands:
                    if self._pending_ball is not None:
                        best_d = 1e9
                        for cand in strong_cands:
                            d = math.hypot(cand[4] - self._pending_ball[0], cand[5] - self._pending_ball[1])
                            if d <= self.ball_jump_thresh * 1.4 and d < best_d:
                                best_d = d
                                chosen_cand = cand
                        if chosen_cand is not None:
                            self._pending_ball = None
                            self._ball_img_kf = None
                            self._ball_pitch_kf = None
                            self.ball_path.clear()
                            self.ball_pitch_path.clear()
                        else:
                            self._pending_ball = (strong_cands[0][4], strong_cands[0][5])
                    else:
                        c0 = strong_cands[0]
                        if c0[6] >= 0.50:
                            chosen_cand = c0
                            self._ball_img_kf = None
                            self._ball_pitch_kf = None
                            self.ball_path.clear()
                            self.ball_pitch_path.clear()
                        else:
                            self._pending_ball = (c0[4], c0[5])

        if chosen_cand is not None:
            bx1, by1, bx2, by2, cx, cy, det_conf, cand_src = chosen_cand
            src_label = "player_model" if cand_src == 1 else "ball_model"
            if any(
                other[7] != cand_src and math.hypot(cx - other[4], cy - other[5]) <= 35.0
                for other in candidates
            ):
                src_label = "consensus"

            if self._ball_img_kf is None:
                self._ball_img_kf = KalmanFilter2D(cx, cy, process_noise=16.0, measurement_noise=6.0)
                ix, iy = float(cx), float(cy)
            else:
                ix, iy = self._ball_img_kf.update(cx, cy)

            img_pos = (int(round(ix)), int(round(iy)))
            self.ball_position = img_pos
            self._ball_missed_frames = 0
            self.ball_detected_frames += 1
            self.ball_positions.append(img_pos)
            self.ball_path.append((img_pos[0], img_pos[1], True))

            proj_allowed = (
                self.homography_matrix is not None
                and (self.last_scene is None or self.last_scene.projection_allowed)
                and (self.homography_quality is None or self.homography_quality.tier != "INVALID")
            )
            raw_pitch = self._project_point_to_pitch(ix, iy) if proj_allowed else None
            pitch_pos = None
            pitch_conf = 0.0
            is_airborne = False
            if raw_pitch is not None:
                rpx, rpy = raw_pitch
                on_field = 0.0 <= rpx < 105.0 and 0.0 <= rpy < 68.0
                if on_field:
                    p_conf = (
                        projection_confidence_at_point(rpx, rpy, self.homography_quality)
                        if self.homography_quality is not None
                        else 0.85
                    )
                    max_ground_step_m = max(2.8, (45.0 / self.fps) * 2.5)
                    if pred_pitch is not None:
                        step_m = math.hypot(rpx - pred_pitch[0], rpy - pred_pitch[1])
                        if step_m <= max_ground_step_m:
                            spx, spy = self._ball_pitch_kf.update(rpx, rpy)
                            pitch_pos = (min(104.9, max(0.0, spx)), min(67.9, max(0.0, spy)))
                            pitch_conf = p_conf
                            self.ball_pitch_path.append(pitch_pos)
                        else:
                            is_airborne = True
                            self._ball_pitch_kf = None
                    else:
                        self._ball_pitch_kf = KalmanFilter2D(rpx, rpy, process_noise=0.4, measurement_noise=0.6)
                        pitch_pos = (rpx, rpy)
                        pitch_conf = p_conf
                        self.ball_pitch_path.append(pitch_pos)
                else:
                    is_airborne = True
                    self._ball_pitch_kf = None

            self._ball_is_airborne = is_airborne
            state = BallState(
                image_pos=img_pos,
                predicted_image_pos=(int(round(pred_img[0])), int(round(pred_img[1]))) if pred_img else img_pos,
                pitch_pos=pitch_pos,
                is_real_detection=True,
                is_airborne=is_airborne,
                confidence=round(min(1.0, det_conf), 3),
                bbox=(bx1, by1, bx2, by2),
                det_conf=det_conf,
                detector_source=src_label,
                tracking_status="DETECTED",
                consecutive_missing=0,
                pitch_confidence=pitch_conf,
            )
        else:
            self._ball_missed_frames += 1
            self.ball_positions.append(None)

            pred_int = None
            pitch_pred = None
            conf = 0.0
            track_status = "LOST"
            if self._ball_img_kf is not None and self._ball_missed_frames <= 5 and pred_img is not None:
                pred_int = (int(round(pred_img[0])), int(round(pred_img[1])))
                self.ball_position = pred_int
                track_status = "PREDICTED"
                conf = round(max(0.1, 0.75 * (0.78 ** self._ball_missed_frames)), 3)
                proj_allowed = (
                    self.homography_matrix is not None
                    and (self.last_scene is None or self.last_scene.projection_allowed)
                    and (self.homography_quality is None or self.homography_quality.tier in ("HIGH", "MEDIUM"))
                )
                if proj_allowed and not self._ball_is_airborne and pred_pitch is not None:
                    px, py = pred_pitch
                    if 0.0 <= px < 105.0 and 0.0 <= py < 68.0:
                        pitch_pred = (px, py)
                if self.ball_path and self.ball_path[-1] is not None:
                    self.ball_path.append(None)
            else:
                self.ball_position = None
                self._ball_img_kf = None
                self._ball_pitch_kf = None
                self._ball_is_airborne = False
                if self._ball_missed_frames > 8:
                    self.ball_path.clear()
                    self.ball_pitch_path.clear()

            state = BallState(
                image_pos=pred_int,
                predicted_image_pos=pred_int,
                pitch_pos=pitch_pred,
                is_real_detection=False,
                is_airborne=self._ball_is_airborne,
                confidence=conf,
                bbox=None,
                det_conf=0.0,
                detector_source="predicted" if track_status == "PREDICTED" else "none",
                tracking_status=track_status,
                consecutive_missing=self._ball_missed_frames,
                pitch_confidence=round(conf * 0.6, 3) if pitch_pred is not None else 0.0,
            )

        if len(self.ball_positions) >= 3:
            p1, p2, p3 = self.ball_positions[-3:]
            if p1 is not None and p2 is None and p3 is not None:
                self.ball_positions[-2] = ((p1[0] + p3[0]) // 2, (p1[1] + p3[1]) // 2)

        self.last_ball_state = state
        return state

    def _resolve_track_id(
        self,
        raw_id: int,
        role: str,
        frame_index: int,
        pitch_xy: tuple[float, float] | None,
        color_bgr: list[float] | None,
        used_ids_this_frame: set[int],
        shorts_bgr: list[float] | None = None,
    ) -> int:
        """Stitch fragmented ByteTrack IDs using role, pitch proximity, and torso+shorts similarity."""
        if raw_id in self._id_remap:
            mapped = self._id_remap[raw_id]
            if mapped not in used_ids_this_frame:
                return mapped

        if (
            raw_id not in self.player_positions
            and pitch_xy is not None
        ):
            best_tid = None
            best_score = 1e9
            px, py = pitch_xy
            c_arr = np.asarray(color_bgr, dtype=np.float32) if color_bgr is not None else None
            s_arr = np.asarray(shorts_bgr, dtype=np.float32) if shorts_bgr is not None else None

            short_max_gap = min(45, max(10, int(round(self.fps * 1.0))))
            ext_max_gap = min(90, max(20, int(round(self.fps * 2.0))))
            for old_tid, last_frame in self._player_last_seen.items():
                gap = frame_index - last_frame
                if gap < 2 or gap > ext_max_gap or old_tid in used_ids_this_frame:
                    continue
                if self.player_roles.get(old_tid) != role:
                    continue
                old_pitch = self._player_last_pitch.get(old_tid)
                if old_pitch is None:
                    continue

                dt_s = gap / self.fps
                is_ext = gap > short_max_gap
                max_sprint_m = (1.2 + 7.5 * dt_s) if is_ext else (1.2 + 9.0 * dt_s)
                dist_m = math.hypot(px - old_pitch[0], py - old_pitch[1])
                if dist_m > max_sprint_m:
                    continue

                col_penalty = 0.0
                if role == "player":
                    if is_ext and c_arr is None:
                        continue
                    if c_arr is not None:
                        old_col = self.player_colors.get(old_tid)
                        if old_col is None and is_ext:
                            continue
                        if old_col is not None:
                            col_dist = float(np.linalg.norm(c_arr - np.asarray(old_col, dtype=np.float32)))
                            lab_pair = _bgr_to_weighted_lab([c_arr.tolist(), list(old_col)])
                            lab_dist = float(np.linalg.norm(lab_pair[0] - lab_pair[1]))
                            max_col = 26.0 if is_ext else 40.0
                            max_lab = 18.0 if is_ext else 30.0
                            if col_dist > max_col or lab_dist > max_lab:
                                continue
                            if self._team_centers_lab is not None and old_tid in self.player_teams:
                                d0 = float(np.linalg.norm(lab_pair[0] - self._team_centers_lab[0]))
                                d1 = float(np.linalg.norm(lab_pair[0] - self._team_centers_lab[1]))
                                cand_team = 0 if d0 <= d1 else 1
                                if cand_team != self.player_teams[old_tid]:
                                    continue
                            col_penalty = col_dist * 0.05
                    if s_arr is not None and old_tid in self._player_shorts_colors:
                        old_sh = self._player_shorts_colors[old_tid]
                        sh_pair = _bgr_to_weighted_lab([s_arr.tolist(), list(old_sh)])
                        sh_lab_dist = float(np.linalg.norm(sh_pair[0] - sh_pair[1]))
                        if sh_lab_dist > (22.0 if is_ext else 38.0):
                            continue
                        col_penalty += sh_lab_dist * 0.03

                score = dist_m + col_penalty
                if score < best_score:
                    best_score = score
                    best_tid = old_tid

            if best_tid is not None:
                self._id_remap[raw_id] = best_tid
                return best_tid

        return raw_id

    def _resolve_role_hysteresis(
        self,
        track_id: int,
        detected_role: str,
        det_conf: float = 0.7,
        color_bgr: list[float] | None = None,
    ) -> str:
        """Multi-evidence role stabilizer supporting UNKNOWN on persistent ambiguity."""
        counts = self._player_role_counts.setdefault(track_id, {})
        counts[detected_role] = counts.get(detected_role, 0) + 1
        scores = self._player_role_conf_scores.setdefault(track_id, {})
        scores[detected_role] = scores.get(detected_role, 0.0) + max(0.1, float(det_conf))

        total_obs = sum(counts.values())
        ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
        top_role, top_score = ranked[0]
        second_score = ranked[1][1] if len(ranked) > 1 else 0.0

        # If mixed role evidence is genuinely ambiguous after >= 6 observations, hold UNKNOWN rather than forcing a bad label
        if total_obs >= 6 and second_score > 0.0:
            margin = (top_score - second_score) / max(1e-6, top_score)
            if margin < 0.22:
                return "unknown"

        # Appearance outlier check ONLY when BOTH Team A & Team B Lab clusters are clearly separated and non-dark
        if (
            top_role == "player"
            and color_bgr is not None
            and self._team_centers_lab is not None
            and float(np.linalg.norm(self._team_centers_lab[0] - self._team_centers_lab[1])) >= 28.0
        ):
            c_lab = _bgr_to_weighted_lab([color_bgr])[0]
            l0 = float(self._team_centers_lab[0][0]) / 0.45
            l1 = float(self._team_centers_lab[1][0]) / 0.45
            d_min = min(
                float(np.linalg.norm(c_lab - self._team_centers_lab[0])),
                float(np.linalg.norm(c_lab - self._team_centers_lab[1])),
            )
            c_light = float(c_lab[0]) / 0.45
            # Statistical team-cluster outlier gate for lone non-team-kit entities (e.g. black-kit ref between bright teams)
            if l0 > 110.0 and l1 > 110.0 and c_light < 92.0:
                sp_min = min(self._team_cluster_spreads_lab) if self._team_cluster_spreads_lab else 14.0
                outlier_thresh = max(42.0, 2.5 * sp_min)
                if (d_min > outlier_thresh and len(self.player_teams) >= 8) or (d_min > 48.0 and (total_obs >= 5 or counts.get("referee", 0) >= 1)):
                    return "unknown"

        prev_role = self.player_roles.get(track_id)
        if prev_role is not None and prev_role != "unknown" and counts.get(prev_role, 0) >= 5:
            if counts.get(detected_role, 0) < counts[prev_role] + 3:
                return prev_role
        return top_role

    def is_closeup_boxes(self, player_result, frame_h: int) -> bool:
        """Fast pre-check on YOLO player box sizes to avoid recalibrating pitch during close-ups."""
        boxes = getattr(player_result, "boxes", None)
        if boxes is None or len(boxes) == 0:
            return False
        xyxy = boxes.xyxy.cpu().numpy()
        cls_arr = boxes.cls.cpu().numpy().astype(int) if boxes.cls is not None else np.zeros(len(xyxy), dtype=int)
        hs = [float(b[3] - b[1]) / max(1.0, float(frame_h)) for b, c in zip(xyxy, cls_arr) if int(c) in (1, 2, 3) and b[3] > b[1]]
        if not hs:
            return False
        return (float(np.median(hs)) >= 0.28) or (len(hs) <= 6 and float(max(hs)) >= 0.42)

    def _update_metric_analytics(
        self,
        track_id: int,
        frame_index: int,
        spx: float,
        spy: float,
        team_id: int | None,
        clear_window: bool = False,
        in_pitch: bool = True,
    ):
        """Update calibrated distance (m), time-weighted speed (km/h), fixed pitch thirds, and heatmaps."""
        if track_id not in self.player_distance_m:
            self.player_distance_m[track_id] = 0.0
            self.player_speed_kmh[track_id] = 0.0
            self.player_max_speed_kmh[track_id] = 0.0
            self._player_speed_samples[track_id] = []
            self._player_metric_window[track_id] = deque(maxlen=self._speed_window_len)
            self._player_active_time_s[track_id] = 0.0
            self._player_rejected_speed_frames[track_id] = 0
            self._player_committed_dist_m[track_id] = 0.0
            self._player_committed_time_s[track_id] = 0.0
            self._player_dist_anchor[track_id] = (frame_index, spx, spy)
            self.player_zone_frames[track_id] = [0, 0, 0]

        win = self._player_metric_window[track_id]
        max_gap_frames = max(4, int(round(0.25 * self.fps)))
        gap_reset = clear_window or (bool(win) and (frame_index - win[-1][0]) > max_gap_frames)
        if gap_reset:
            win.clear()
            self._player_dist_anchor[track_id] = (frame_index, spx, spy)

        if len(win) >= 1:
            prev_f, prev_x, prev_y = win[-1]
            step_df = frame_index - prev_f
            if step_df >= 1:
                step_dt = step_df / self.fps
                step_raw = math.hypot(spx - prev_x, spy - prev_y)
                # If this single jump exceeds realistic acceleration after re-anchor, reset window cleanly
                if step_raw > self.MAX_HUMAN_SPEED_MPS * step_dt * 3.0 and step_raw > 2.5:
                    win.clear()
                    self._player_dist_anchor[track_id] = (frame_index, spx, spy)

        win.append((frame_index, spx, spy))

        # Fixed pitch thirds occupancy (only valid on-pitch coordinates; Left < 35m, Mid 35..70m, Right >= 70m)
        if in_pitch:
            z_idx = 0 if spx < 35.0 else (1 if spx < 70.0 else 2)
            self.player_zone_frames[track_id][z_idx] += 1

        # Compute speed and subsampled ~0.25s chord distance to suppress 30Hz/50Hz homography micro-zigzags
        chord_frames = max(5, int(round(0.25 * self.fps)))
        if len(win) >= 2:
            f0, x0, y0 = win[0]
            df = frame_index - f0
            prev_f, prev_x, prev_y = win[-2]
            step_df = frame_index - prev_f
            if 1 <= df <= self._speed_window_len * 2 and 1 <= step_df <= max_gap_frames:
                dt_s = df / self.fps
                disp_m = math.hypot(spx - x0, spy - y0)
                raw_mps = disp_m / dt_s

                if raw_mps <= self.MAX_HUMAN_SPEED_MPS:
                    eff_mps = 0.0 if raw_mps < self.MIN_MOVE_SPEED_MPS else raw_mps
                    inst_kmh = eff_mps * 3.6
                    prev_kmh = self.player_speed_kmh[track_id]
                    smooth_kmh = 0.7 * prev_kmh + 0.3 * inst_kmh
                    self.player_speed_kmh[track_id] = smooth_kmh
                    min_peak_samples = min(5, max(4, self._speed_window_len // 2))
                    if len(win) >= min_peak_samples:
                        self._player_speed_samples[track_id].append(smooth_kmh)
                        if smooth_kmh > self.player_max_speed_kmh[track_id]:
                            self.player_max_speed_kmh[track_id] = smooth_kmh
                else:
                    self._player_rejected_speed_frames[track_id] += 1
                    self.player_speed_kmh[track_id] = 0.0

        anc_f, anc_x, anc_y = self._player_dist_anchor[track_id]
        anc_df = frame_index - anc_f
        if anc_df >= 1:
            anc_dt = anc_df / self.fps
            anc_dist = math.hypot(spx - anc_x, spy - anc_y)
            anc_mps = anc_dist / anc_dt
            if anc_df >= chord_frames:
                if anc_mps <= self.MAX_HUMAN_SPEED_MPS:
                    self._player_committed_time_s[track_id] += anc_dt
                    if anc_mps >= self.MIN_MOVE_SPEED_MPS:
                        self._player_committed_dist_m[track_id] += anc_dist
                else:
                    self._player_rejected_speed_frames[track_id] += 1
                self._player_dist_anchor[track_id] = (frame_index, spx, spy)
                self.player_distance_m[track_id] = self._player_committed_dist_m[track_id]
                self._player_active_time_s[track_id] = self._player_committed_time_s[track_id]
            else:
                # Include smooth valid trailing chord for exact short-segment totals without adding jitter
                tail_dist = anc_dist if (self.MIN_MOVE_SPEED_MPS <= anc_mps <= self.MAX_HUMAN_SPEED_MPS and anc_dist > 0.15) else 0.0
                self.player_distance_m[track_id] = self._player_committed_dist_m[track_id] + tail_dist
                tail_dt = anc_dt if anc_mps <= self.MAX_HUMAN_SPEED_MPS else 0.0
                self._player_active_time_s[track_id] = self._player_committed_time_s[track_id] + tail_dt

        # Accumulate combined & team pitch heatmaps (both live visual grid and undecayed player-seconds grid)
        if in_pitch:
            ix = min(104, max(0, int(spx)))
            iy = min(67, max(0, int(spy)))
            dt_cell = 1.0 / self.fps
            self.pitch_heatmap[iy, ix] += 0.35
            self.cumulative_heatmap[iy, ix] += dt_cell
            if team_id == 0:
                self.pitch_heatmap_team_a[iy, ix] += 0.45
                self.cumulative_heatmap_team_a[iy, ix] += dt_cell
            elif team_id == 1:
                self.pitch_heatmap_team_b[iy, ix] += 0.45
                self.cumulative_heatmap_team_b[iy, ix] += dt_cell

    def process_players(
        self,
        frame_bgr: np.ndarray,
        player_result,
        player_names: dict[int, str],
        frame_index: int,
        ball_state: BallState | None = None,
    ) -> tuple[
        list[dict],
        list[tuple[int, int, int, int | None]],
        tuple[int, int] | None,
    ]:
        """Extract players/GKs/refs, stitch IDs, update metric stats & heatmaps, and log telemetry."""
        self.total_frames += 1
        frame_h, frame_w = frame_bgr.shape[:2]
        self.frame_height = max(360, int(frame_h))
        self.frame_width = max(640, int(frame_w))

        self.pitch_heatmap *= 0.992
        self.pitch_heatmap_team_a *= 0.992
        self.pitch_heatmap_team_b *= 0.992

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
                label = player_names.get(int(cls_id), "").lower()
                if label == "player":
                    if conf < self.player_conf_thresh:
                        continue
                elif label == "goalkeeper":
                    if conf < self.gk_conf_thresh:
                        continue
                elif label == "referee":
                    if conf < self.ref_conf_thresh:
                        continue
                else:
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

                torso_bbox = None
                shorts_bbox = None
                if label == "player":
                    cw, ch = x2 - x1, y2 - y1
                    jy1, jy2 = y1 + int(ch * 0.18), y1 + int(ch * 0.52)
                    jx1, jx2 = x1 + int(cw * 0.22), x1 + int(cw * 0.78)
                    if jy2 > jy1 and jx2 > jx1:
                        torso_bbox = (jx1, jy1, jx2, jy2)
                    sy1, sy2 = y1 + int(ch * 0.54), y1 + int(ch * 0.78)
                    sx1, sx2 = x1 + int(cw * 0.24), x1 + int(cw * 0.76)
                    if sy2 > sy1 and sx2 > sx1:
                        shorts_bbox = (sx1, sy1, sx2, sy2)

                raw_entries.append(
                    {
                        "raw_id": int(raw_id),
                        "label": label,
                        "det_conf": float(conf),
                        "bbox": (x1, y1, x2, y2),
                        "torso_bbox": torso_bbox,
                        "shorts_bbox": shorts_bbox,
                        "center": (cx, cy),
                        "foot": foot_pos,
                        "color": None,
                        "shorts_color": None,
                        "color_occluded": False,
                    }
                )
                raw_centers.append([cx, y2])

        all_bboxes = [e["bbox"] for e in raw_entries]
        for idx, entry in enumerate(raw_entries):
            tbox = entry["torso_bbox"]
            if tbox is not None:
                entry["color_occluded"] = _torso_overlap_ratio(tbox, all_bboxes, idx) > 0.15
                jx1, jy1, jx2, jy2 = tbox
                entry["color"] = extract_jersey_color_bgr(frame_bgr[jy1:jy2, jx1:jx2])
            sbox = entry["shorts_bbox"]
            if sbox is not None:
                sx1, sy1, sx2, sy2 = sbox
                entry["shorts_color"] = extract_jersey_color_bgr(frame_bgr[sy1:sy2, sx1:sx2])

        # Support synthetic/external homography injection in unit tests seamlessly
        if self.homography_matrix is not None and self.homography_quality is None:
            self.homography_quality = HomographyQuality(
                tier="HIGH",
                confidence=0.95,
                inliers=8,
                rmse_m=0.0,
                x_span_m=90.0,
                y_span_m=60.0,
                hull_area_m2=5400.0,
                hull_coverage_pct=75.6,
                calibration_age=0,
                is_fresh=True,
                inlier_pitch_bounds=None,
                reason="external_matrix",
            )
            self._base_homography_quality = self.homography_quality

        cmc_cut = self.last_cmc_result is not None and self.last_cmc_result.is_camera_cut
        cmc_reliable = bool(self.last_cmc_result and self.last_cmc_result.reliable)
        cmc_feats = int(self.last_cmc_result.feature_count) if self.last_cmc_result else 40
        valid_kp = self.last_valid_kp_count if self.last_valid_kp_count > 0 else (8 if self.homography_quality and self.homography_quality.reason == "external_matrix" else 0)
        scene = self.scene_classifier.classify(
            frame_h=frame_h,
            player_bboxes=all_bboxes,
            valid_kp_count=valid_kp,
            homography_quality=self.homography_quality,
            is_camera_cut=cmc_cut,
            cmc_reliable=cmc_reliable,
            cmc_feature_count=cmc_feats,
        )
        self.last_scene = scene

        projected_pitch: list[tuple[float, float] | None] = [None] * len(raw_entries)
        projected_confs: list[float] = [0.0] * len(raw_entries)
        if scene.projection_allowed and self.homography_matrix is not None and raw_centers:
            pts_arr = np.asarray(raw_centers, dtype=np.float32).reshape(-1, 1, 2)
            projected = cv2.perspectiveTransform(pts_arr, self.homography_matrix)
            for i in range(len(raw_entries)):
                px = float(projected[i][0][0])
                py = float(projected[i][0][1])
                if -2.0 <= px <= 107.0 and -2.0 <= py <= 70.0:
                    cpx = min(104.9, max(0.0, px))
                    cpy = min(67.9, max(0.0, py))
                    p_conf = projection_confidence_at_point(cpx, cpy, self.homography_quality)
                    if p_conf >= 0.25:
                        projected_pitch[i] = (cpx, cpy)
                        projected_confs[i] = p_conf

        # Pass 1: Resolve canonical track IDs, stabilize roles (with UNKNOWN guard), and update clean jersey EMA
        resolved_entries = []
        used_ids_this_frame: set[int] = set()
        for entry, raw_pitch_xy, p_conf in zip(raw_entries, projected_pitch, projected_confs):
            det_role = entry["label"]
            track_id = self._resolve_track_id(
                entry["raw_id"],
                det_role,
                frame_index,
                raw_pitch_xy,
                entry["color"],
                used_ids_this_frame,
                shorts_bgr=entry["shorts_color"],
            )
            if track_id in used_ids_this_frame:
                continue
            used_ids_this_frame.add(track_id)

            role = self._resolve_role_hysteresis(
                track_id,
                det_role,
                det_conf=entry["det_conf"],
                color_bgr=entry["color"] if not entry["color_occluded"] else None,
            )
            self.player_roles[track_id] = role

            if role == "player" and entry["color"] is not None:
                if track_id not in self.player_colors:
                    self.player_colors[track_id] = entry["color"]
                elif not entry["color_occluded"]:
                    old_c = self.player_colors[track_id]
                    new_c = entry["color"]
                    self.player_colors[track_id] = [
                        0.7 * old_c[0] + 0.3 * new_c[0],
                        0.7 * old_c[1] + 0.3 * new_c[1],
                        0.7 * old_c[2] + 0.3 * new_c[2],
                    ]
                if entry["shorts_color"] is not None:
                    if track_id not in self._player_shorts_colors:
                        self._player_shorts_colors[track_id] = entry["shorts_color"]
                    elif not entry["color_occluded"]:
                        os_c = self._player_shorts_colors[track_id]
                        ns_c = entry["shorts_color"]
                        self._player_shorts_colors[track_id] = [
                            0.7 * os_c[0] + 0.3 * ns_c[0],
                            0.7 * os_c[1] + 0.3 * ns_c[1],
                            0.7 * os_c[2] + 0.3 * ns_c[2],
                        ]
            elif role != "player" and track_id in self.player_teams:
                self.player_teams.pop(track_id, None)

            resolved_entries.append((track_id, role, entry, raw_pitch_xy, p_conf))

        # Pass 2: Team classification (CIE Lab + centroid inertia + per-frame clean vote hysteresis)
        n_colors = len([pid for pid in self.player_colors if self.player_roles.get(pid, "player") == "player"])
        if n_colors >= 4 and (
            frame_index % self.team_update_interval == 0
            or not self.player_teams
            or n_colors >= self._last_kmeans_color_count + 4
        ):
            self._update_teams()

        if self._team_centers_lab is not None:
            for track_id, role, entry, _rp, _pc in resolved_entries:
                if role != "player":
                    continue
                if not entry["color_occluded"] and entry["color"] is not None:
                    c_lab = _bgr_to_weighted_lab([entry["color"]])[0]
                    d0 = float(np.linalg.norm(c_lab - self._team_centers_lab[0]))
                    d1 = float(np.linalg.norm(c_lab - self._team_centers_lab[1]))
                    if abs(d0 - d1) >= 6.0 or track_id not in self.player_teams:
                        inst_team = 0 if d0 <= d1 else 1
                        votes = self._player_team_votes.setdefault(track_id, [0, 0])
                        votes[inst_team] += 1
                if track_id in self._player_team_votes:
                    va, vb = self._player_team_votes[track_id]
                    cur_t = self.player_teams.get(track_id)
                    if cur_t is None:
                        self.player_teams[track_id] = 0 if va >= vb else 1
                    elif cur_t == 0 and vb >= va + 6 and vb >= 8:
                        self.player_teams[track_id] = 1
                    elif cur_t == 1 and va >= vb + 6 and va >= 8:
                        self.player_teams[track_id] = 0
                elif track_id in self.player_colors and track_id not in self.player_teams:
                    c_lab = _bgr_to_weighted_lab([self.player_colors[track_id]])[0]
                    d0 = float(np.linalg.norm(c_lab - self._team_centers_lab[0]))
                    d1 = float(np.linalg.norm(c_lab - self._team_centers_lab[1]))
                    self.player_teams[track_id] = 0 if d0 <= d1 else 1

        # Pass 3: Kalman pitch projection, metric distance/speed/zones, heatmaps, and telemetry
        players_data = []
        pitch_players: list[tuple[int, int, int, int | None]] = []
        telemetry_players = []
        long_gap_thresh = max(8, int(round(0.30 * self.fps)))
        team_a_xs: list[float] = []
        team_b_xs: list[float] = []
        gk_pts: list[tuple[float, float]] = []

        for track_id, role, entry, raw_pitch_xy, p_conf in resolved_entries:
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

            prev_seen = self._player_last_seen.get(track_id)
            gap = (frame_index - prev_seen) if prev_seen is not None else 1
            if raw_pitch_xy is not None:
                self._player_last_seen[track_id] = frame_index
            elif track_id in self._player_metric_window:
                self._player_metric_window[track_id].clear()

            smooth_pitch_xy = None
            team_code = (
                -1 if role == "goalkeeper" else (-2 if role == "referee" else (-3 if role == "unknown" else self.player_teams.get(track_id)))
            )

            if raw_pitch_xy is not None:
                px, py = raw_pitch_xy
                kf = self._player_pitch_kf.get(track_id)
                clear_metric_window = False
                if kf is None or cmc_cut or gap > long_gap_thresh:
                    kf = KalmanFilter2D(px, py, process_noise=0.06, measurement_noise=0.85)
                    self._player_pitch_kf[track_id] = kf
                    self._player_outlier_streak.pop(track_id, None)
                    spx, spy = px, py
                    clear_metric_window = True
                else:
                    pred_px, pred_py = kf.predict(dt=min(float(gap), 6.0), damping=0.92 ** min(gap, 6))
                    dt_s = max(1.0, float(gap)) / self.fps
                    gate_m = max(2.2, self.MAX_HUMAN_SPEED_MPS * dt_s * 1.5 + 1.2)
                    if math.hypot(px - pred_px, py - pred_py) <= gate_m:
                        spx, spy = kf.update(px, py)
                        self._player_outlier_streak.pop(track_id, None)
                    else:
                        prev_out = self._player_outlier_streak.get(track_id)
                        if prev_out is not None:
                            out_streak, (ox, oy) = prev_out
                            if math.hypot(px - ox, py - oy) <= max(2.5, self.MAX_HUMAN_SPEED_MPS * dt_s * 1.5 + 1.0):
                                kf = KalmanFilter2D(px, py, process_noise=0.06, measurement_noise=0.85)
                                self._player_pitch_kf[track_id] = kf
                                self._player_outlier_streak.pop(track_id, None)
                                spx, spy = px, py
                                clear_metric_window = True
                            else:
                                self._player_outlier_streak[track_id] = (out_streak + 1, (px, py))
                                spx, spy = pred_px, pred_py
                        else:
                            self._player_outlier_streak[track_id] = (1, (px, py))
                            spx, spy = pred_px, pred_py

                spx = min(104.9, max(0.0, spx))
                spy = min(67.9, max(0.0, spy))
                smooth_pitch_xy = (round(spx, 3), round(spy, 3))
                self._player_last_pitch[track_id] = (spx, spy)
                self.player_pitch_confidence[track_id] = p_conf

                self._update_metric_analytics(
                    track_id,
                    frame_index,
                    spx,
                    spy,
                    team_code if role == "player" else None,
                    clear_window=clear_metric_window,
                    in_pitch=True,
                )

                if role == "player":
                    if team_code == 0:
                        team_a_xs.append(spx)
                    elif team_code == 1:
                        team_b_xs.append(spx)
                elif role == "goalkeeper":
                    gk_pts.append((spx, spy))

                draw_x = int(20.0 + spx * (1010.0 / 105.0))
                draw_y = int(20.0 + spy * (640.0 / 68.0))
                pitch_players.append((draw_x, draw_y, track_id, team_code))

            players_data.append(
                {
                    "track_id": track_id,
                    "label": role,
                    "bbox": entry["bbox"],
                    "center": new_center,
                    "foot": foot_pos,
                    "speed_kmh": round(self.player_speed_kmh.get(track_id, 0.0), 1),
                    "distance_m": round(self.player_distance_m.get(track_id, 0.0), 1),
                    "pitch_xy": smooth_pitch_xy,
                    "pitch_confidence": p_conf if smooth_pitch_xy else 0.0,
                    "team": team_code if role == "player" else None,
                    "det_conf": round(entry["det_conf"], 3),
                }
            )
            if self.record_telemetry:
                telemetry_players.append(
                    {
                        "id": track_id,
                        "role": role,
                        "team": self.player_teams.get(track_id) if role == "player" else None,
                        "det_conf": round(entry["det_conf"], 3),
                        "bbox": list(entry["bbox"]),
                        "pitch_xy": list(smooth_pitch_xy) if smooth_pitch_xy else None,
                        "pitch_conf": round(p_conf, 3) if smooth_pitch_xy else 0.0,
                        "speed_kmh": round(self.player_speed_kmh.get(track_id, 0.0), 2),
                        "distance_m": round(self.player_distance_m.get(track_id, 0.0), 2),
                    }
                )

        if scene.projection_allowed:
            self.attack_dir_estimator.update(
                frame_index,
                team_a_xs=team_a_xs,
                team_b_xs=team_b_xs,
                gk_points=gk_pts,
            )

        pitch_ball = None
        if scene.projection_allowed and ball_state is not None and ball_state.pitch_pos is not None:
            bx, by = ball_state.pitch_pos
            pitch_ball = (
                int(20.0 + bx * (1010.0 / 105.0)),
                int(20.0 + by * (640.0 / 68.0)),
            )

        if self.record_telemetry:
            self.telemetry_frames.append(
                {
                    "frame": frame_index,
                    "t_sec": round(frame_index / self.fps, 4),
                    "scene_type": scene.scene_type,
                    "projection_allowed": scene.projection_allowed,
                    "homography_ready": self.homography_matrix is not None,
                    "homography_tier": self.homography_quality.tier if self.homography_quality else "INVALID",
                    "homography_conf": self.homography_quality.confidence if self.homography_quality else 0.0,
                    "calibration_age": self.calibration_age,
                    "attack_dir_team_a": self.attack_dir_estimator.team_a_dir,
                    "attack_dir_conf": self.attack_dir_estimator.confidence,
                    "cmc_source": self.last_cmc_result.source if self.last_cmc_result else "none",
                    "cmc_reliable": self.last_cmc_result.reliable if self.last_cmc_result else False,
                    "ball_detected": bool(ball_state and ball_state.is_real_detection),
                    "ball_source": ball_state.detector_source if ball_state else "none",
                    "ball_status": ball_state.tracking_status if ball_state else "LOST",
                    "ball_missing_frames": ball_state.consecutive_missing if ball_state else 0,
                    "ball_airborne": bool(ball_state and ball_state.is_airborne),
                    "ball_confidence": ball_state.confidence if ball_state else 0.0,
                    "ball_image_xy": list(ball_state.image_pos) if (ball_state and ball_state.image_pos) else None,
                    "ball_pitch_xy": [round(ball_state.pitch_pos[0], 3), round(ball_state.pitch_pos[1], 3)] if (scene.projection_allowed and ball_state and ball_state.pitch_pos) else None,
                    "players": telemetry_players,
                }
            )

        return players_data, pitch_players, pitch_ball

    def _update_teams(self):
        """Cluster grass-masked outfield player jersey colors in CIE Lab with centroid inertia."""
        player_ids = [
            pid for pid in self.player_colors.keys()
            if self.player_roles.get(pid, "player") == "player"
        ]
        if len(player_ids) < 2:
            return
        bgr_data = np.asarray([self.player_colors[pid] for pid in player_ids], dtype=np.float32)
        lab_data = _bgr_to_weighted_lab(bgr_data)
        if np.unique(np.round(lab_data, 2), axis=0).shape[0] < 2:
            return

        kmeans = KMeans(n_clusters=2, random_state=0, n_init=5, max_iter=100)
        labels = kmeans.fit_predict(lab_data)
        lab_centers = kmeans.cluster_centers_

        # Align clusters stably: once initialized, match nearest previous Lab centroids so Team A/B never flip
        if self._team_centers_lab is not None:
            prev0, prev1 = self._team_centers_lab[0], self._team_centers_lab[1]
            cost_same = float(np.linalg.norm(lab_centers[0] - prev0) + np.linalg.norm(lab_centers[1] - prev1))
            cost_swap = float(np.linalg.norm(lab_centers[0] - prev1) + np.linalg.norm(lab_centers[1] - prev0))
            if cost_same <= cost_swap:
                remap = {0: 0, 1: 1}
            else:
                remap = {0: 1, 1: 0}
        else:
            # First initialization: deterministic ordering by weighted lightness L* (tie-break chroma a*+b*)
            k0 = (float(lab_centers[0][0]), float(lab_centers[0][1] + lab_centers[0][2]))
            k1 = (float(lab_centers[1][0]), float(lab_centers[1][1] + lab_centers[1][2]))
            remap = {0: 0, 1: 1} if k0 <= k1 else {0: 1, 1: 0}

        idx0 = 0 if remap[0] == 0 else 1
        idx1 = 1 - idx0
        self._team_centers_lab = np.asarray([lab_centers[idx0], lab_centers[idx1]], dtype=np.float32)
        sp0 = float(np.median(np.linalg.norm(lab_data[labels == idx0] - lab_centers[idx0], axis=1))) if np.any(labels == idx0) else 14.0
        sp1 = float(np.median(np.linalg.norm(lab_data[labels == idx1] - lab_centers[idx1], axis=1))) if np.any(labels == idx1) else 14.0
        self._team_cluster_spreads_lab = (max(10.0, sp0), max(10.0, sp1))
        bgr_c0 = bgr_data[labels == idx0].mean(axis=0) if np.any(labels == idx0) else np.zeros(3, dtype=np.float32)
        bgr_c1 = bgr_data[labels == idx1].mean(axis=0) if np.any(labels == idx1) else np.zeros(3, dtype=np.float32)
        self._team_centers = np.asarray([bgr_c0, bgr_c1], dtype=np.float32)

        # Seed/update vote totals cleanly so vote-stabilized players do not flip from noisy single updates
        for pid, lbl in zip(player_ids, labels):
            lbl_mapped = remap[int(lbl)]
            if pid not in self.player_teams:
                self.player_teams[pid] = lbl_mapped
                votes = self._player_team_votes.setdefault(pid, [0, 0])
                votes[lbl_mapped] = max(votes[lbl_mapped], 1)
            elif pid not in self._player_team_votes:
                self.player_teams[pid] = lbl_mapped
        self._last_kmeans_color_count = len(player_ids)

    def build_player_summary(self) -> list[dict]:
        """Compile calibrated per-player physical & spatial/team-relative report rows sorted by distance."""
        rows = []
        tdir_a = self.attack_dir_estimator.team_a_dir
        tdir_b = self.attack_dir_estimator.team_b_dir
        for tid in sorted(self.player_distance_m.keys()):
            role = self.player_roles.get(tid, "player")
            team_id = self.player_teams.get(tid) if role == "player" else None
            team_label = (
                "Team A" if team_id == 0 else ("Team B" if team_id == 1 else role.upper())
            )
            dist_m = self.player_distance_m.get(tid, 0.0)
            active_s = self._player_active_time_s.get(tid, 0.0)
            avg_kmh = min(self.MAX_HUMAN_SPEED_MPS * 3.6, (dist_m / active_s) * 3.6) if active_s > 0.0 else 0.0
            max_kmh = self.player_max_speed_kmh.get(tid, 0.0)
            rejected = self._player_rejected_speed_frames.get(tid, 0) > 0

            z = self.player_zone_frames.get(tid, [0, 0, 0])
            z_tot = max(1, sum(z))
            left_pct = round(100.0 * z[0] / z_tot, 1)
            mid_pct = round(100.0 * z[1] / z_tot, 1)
            right_pct = round(100.0 * z[2] / z_tot, 1)

            tdir = tdir_a if team_id == 0 else (tdir_b if team_id == 1 else 0)
            if tdir == 1:
                rel_def, rel_mid, rel_att = left_pct, mid_pct, right_pct
                dir_str = "L->R"
            elif tdir == -1:
                rel_def, rel_mid, rel_att = right_pct, mid_pct, left_pct
                dir_str = "R->L"
            else:
                rel_def, rel_mid, rel_att = None, None, None
                dir_str = "UNKNOWN"

            rows.append(
                {
                    "track_id": tid,
                    "role": role,
                    "team": team_label,
                    "frames_tracked": sum(z),
                    "active_time_s": round(active_s, 2),
                    "distance_m": round(dist_m, 2),
                    "avg_speed_kmh": round(avg_kmh, 2),
                    "max_speed_kmh": round(max_kmh, 2),
                    "left_third_pct": left_pct,
                    "mid_third_pct": mid_pct,
                    "right_third_pct": right_pct,
                    "def_third_pct": rel_def if rel_def is not None else left_pct,
                    "att_third_pct": rel_att if rel_att is not None else right_pct,
                    "rel_def_third_pct": rel_def,
                    "rel_mid_third_pct": rel_mid,
                    "rel_att_third_pct": rel_att,
                    "attack_direction": dir_str,
                    "implausible_rejected": rejected,
                }
            )
        rows.sort(key=lambda r: r["distance_m"], reverse=True)
        return rows
