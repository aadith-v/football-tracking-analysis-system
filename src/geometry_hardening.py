"""Phase 1: Spatial Homography Spread Validation, Scene Classification, Role Reliability, and Attack Direction."""

from collections import deque
from dataclasses import dataclass, field
import math
import cv2
import numpy as np


@dataclass
class GeometryThresholds:
    """Configurable thresholds for spatial homography validation and staleness decay."""

    min_inliers_valid: int = 4
    min_inliers_high: int = 6
    max_rmse_valid_m: float = 2.2
    max_rmse_high_m: float = 1.25
    max_rmse_medium_m: float = 1.85
    min_x_span_low_m: float = 8.0
    min_y_span_low_m: float = 6.0
    min_hull_area_low_m2: float = 65.0
    min_x_span_med_m: float = 10.5
    min_y_span_med_m: float = 9.0
    min_hull_area_med_m2: float = 110.0
    min_x_span_high_m: float = 18.0
    min_y_span_high_m: float = 16.0
    min_hull_area_high_m2: float = 260.0
    max_prop_high_age_frames: int = 8
    max_prop_med_age_frames: int = 20
    max_prop_low_age_frames: int = 45
    horizon_margin_w_thresh: float = 0.04


@dataclass
class HomographyQuality:
    """Detailed geometry quality & spatial spread assessment for image->pitch calibration."""

    tier: str  # "HIGH", "MEDIUM", "LOW", "INVALID"
    confidence: float
    inliers: int
    rmse_m: float
    x_span_m: float
    y_span_m: float
    hull_area_m2: float
    hull_coverage_pct: float
    calibration_age: int
    is_fresh: bool
    inlier_pitch_bounds: tuple[float, float, float, float] | None  # (xmin, ymin, xmax, ymax)
    reason: str


def _has_projective_distortion(
    H: np.ndarray,
    frame_w: int,
    frame_h: int,
    w_thresh: float = 0.04,
) -> tuple[bool, str]:
    """Detect horizon singularities, orientation flips, or inverted perspective inside the pitch band."""
    # Sample a 3x3 grid across lower/mid broadcast pitch region (y in 25%..90% of frame)
    xs = [frame_w * 0.2, frame_w * 0.5, frame_w * 0.8]
    ys = [frame_h * 0.28, frame_h * 0.58, frame_h * 0.88]
    w_vals = []
    dets = []
    for y in ys:
        for x in xs:
            w = float(H[2, 0] * x + H[2, 1] * y + H[2, 2])
            w_vals.append(w)
            # Local 2x2 Jacobian determinant of projective mapping
            u_num = float(H[0, 0] * x + H[0, 1] * y + H[0, 2])
            v_num = float(H[1, 0] * x + H[1, 1] * y + H[1, 2])
            if abs(w) < 1e-8:
                return True, "projective_horizon_singularity"
            du_dx = (H[0, 0] * w - u_num * H[2, 0]) / (w * w)
            du_dy = (H[0, 1] * w - u_num * H[2, 1]) / (w * w)
            dv_dx = (H[1, 0] * w - v_num * H[2, 0]) / (w * w)
            dv_dy = (H[1, 1] * w - v_num * H[2, 1]) / (w * w)
            dets.append(float(du_dx * dv_dy - du_dy * dv_dx))

    # Orientation/w-sign must stay consistent inside playable region
    if min(w_vals) <= w_thresh and max(w_vals) >= -w_thresh:
        if any(w <= 0.0 for w in w_vals):
            return True, "projective_horizon_cross"
    signs = [1 if d > 0 else (-1 if d < 0 else 0) for d in dets]
    if 0 in signs or len(set(signs)) > 1:
        return True, "orientation_twist"

    # Reject extreme zoom/stretch singularities (Jacobian ratio blow-up > 120x across frame)
    abs_dets = [abs(d) for d in dets]
    if min(abs_dets) < 1e-9 or (max(abs_dets) / max(min(abs_dets), 1e-12)) > 120.0:
        return True, "extreme_projective_stretch"
    return False, "ok"


def evaluate_homography_spatial_quality(
    H: np.ndarray | None,
    img_inliers: np.ndarray,
    pitch_inliers: np.ndarray,
    rmse_m: float,
    frame_w: int,
    frame_h: int,
    cfg: GeometryThresholds | None = None,
) -> HomographyQuality:
    """Assess spatial spread, convex hull area, and perspective sanity of RANSAC homography."""
    cfg = cfg or GeometryThresholds()
    inliers = int(len(pitch_inliers)) if pitch_inliers is not None else 0

    if H is None or inliers < cfg.min_inliers_valid:
        return HomographyQuality(
            tier="INVALID",
            confidence=0.0,
            inliers=inliers,
            rmse_m=round(rmse_m, 3),
            x_span_m=0.0,
            y_span_m=0.0,
            hull_area_m2=0.0,
            hull_coverage_pct=0.0,
            calibration_age=0,
            is_fresh=True,
            inlier_pitch_bounds=None,
            reason="insufficient_inliers",
        )

    if rmse_m > cfg.max_rmse_valid_m:
        return HomographyQuality(
            tier="INVALID",
            confidence=0.0,
            inliers=inliers,
            rmse_m=round(rmse_m, 3),
            x_span_m=0.0,
            y_span_m=0.0,
            hull_area_m2=0.0,
            hull_coverage_pct=0.0,
            calibration_age=0,
            is_fresh=True,
            inlier_pitch_bounds=None,
            reason=f"high_reproj_rmse:{rmse_m:.2f}m",
        )

    xmin = float(np.min(pitch_inliers[:, 0]))
    xmax = float(np.max(pitch_inliers[:, 0]))
    ymin = float(np.min(pitch_inliers[:, 1]))
    ymax = float(np.max(pitch_inliers[:, 1]))
    x_span = xmax - xmin
    y_span = ymax - ymin

    hull_area = 0.0
    if len(pitch_inliers) >= 3:
        hull = cv2.convexHull(pitch_inliers.astype(np.float32))
        hull_area = float(cv2.contourArea(hull))
    hull_cov = min(100.0, 100.0 * hull_area / 7140.0)

    # Also require meaningful image-space span so keypoints aren't bunched in one corner
    img_x_span = (float(np.max(img_inliers[:, 0]) - np.min(img_inliers[:, 0]))) / max(1.0, float(frame_w))
    img_y_span = (float(np.max(img_inliers[:, 1]) - np.min(img_inliers[:, 1]))) / max(1.0, float(frame_h))

    if (
        hull_area < cfg.min_hull_area_low_m2
        or x_span < cfg.min_x_span_low_m
        or y_span < cfg.min_y_span_low_m
        or img_x_span < 0.12
        or img_y_span < 0.08
    ):
        return HomographyQuality(
            tier="INVALID",
            confidence=0.05,
            inliers=inliers,
            rmse_m=round(rmse_m, 3),
            x_span_m=round(x_span, 2),
            y_span_m=round(y_span, 2),
            hull_area_m2=round(hull_area, 1),
            hull_coverage_pct=round(hull_cov, 2),
            calibration_age=0,
            is_fresh=True,
            inlier_pitch_bounds=(xmin, ymin, xmax, ymax),
            reason=f"degenerate_spread(dx={x_span:.1f},dy={y_span:.1f},hull={hull_area:.0f}m2)",
        )

    distorted, dist_reason = _has_projective_distortion(H, frame_w, frame_h, cfg.horizon_margin_w_thresh)
    if distorted:
        return HomographyQuality(
            tier="INVALID",
            confidence=0.0,
            inliers=inliers,
            rmse_m=round(rmse_m, 3),
            x_span_m=round(x_span, 2),
            y_span_m=round(y_span, 2),
            hull_area_m2=round(hull_area, 1),
            hull_coverage_pct=round(hull_cov, 2),
            calibration_age=0,
            is_fresh=True,
            inlier_pitch_bounds=(xmin, ymin, xmax, ymax),
            reason=dist_reason,
        )

    # Classify HIGH / MEDIUM / LOW based on spread + error + inliers
    if (
        inliers >= cfg.min_inliers_high
        and rmse_m <= cfg.max_rmse_high_m
        and x_span >= cfg.min_x_span_high_m
        and y_span >= cfg.min_y_span_high_m
        and hull_area >= cfg.min_hull_area_high_m2
        and img_x_span >= 0.25
        and img_y_span >= 0.18
    ):
        conf = min(1.0, 0.72 + 0.14 * min(1.0, hull_area / 900.0) + 0.14 * max(0.0, 1.0 - rmse_m / 1.5))
        tier = "HIGH"
        reason = "good_2d_spread"
    elif (
        rmse_m <= cfg.max_rmse_medium_m
        and x_span >= cfg.min_x_span_med_m
        and y_span >= cfg.min_y_span_med_m
        and hull_area >= cfg.min_hull_area_med_m2
    ):
        conf = min(0.84, 0.52 + 0.18 * min(1.0, hull_area / 500.0) + 0.12 * max(0.0, 1.0 - rmse_m / 2.0))
        tier = "MEDIUM"
        reason = "partial_pitch_spread"
    else:
        conf = min(0.45, 0.25 + 0.15 * min(1.0, hull_area / 200.0))
        tier = "LOW"
        reason = f"narrow_cluster(dx={x_span:.1f},dy={y_span:.1f})"

    return HomographyQuality(
        tier=tier,
        confidence=round(conf, 3),
        inliers=inliers,
        rmse_m=round(rmse_m, 3),
        x_span_m=round(x_span, 2),
        y_span_m=round(y_span, 2),
        hull_area_m2=round(hull_area, 1),
        hull_coverage_pct=round(hull_cov, 2),
        calibration_age=0,
        is_fresh=True,
        inlier_pitch_bounds=(xmin, ymin, xmax, ymax),
        reason=reason,
    )


def decay_propagated_quality(
    base: HomographyQuality,
    age_frames: int,
    cmc_conf: float,
    cfg: GeometryThresholds | None = None,
) -> HomographyQuality:
    """Degrade calibration tier and confidence honestly as propagated age increases."""
    cfg = cfg or GeometryThresholds()
    age_factor = math.exp(-0.045 * age_frames)
    conf = round(max(0.05, min(0.95, base.confidence * age_factor * max(0.45, cmc_conf))), 3)

    if age_frames > cfg.max_prop_low_age_frames:
        tier = "INVALID"
    elif age_frames > cfg.max_prop_med_age_frames or base.tier == "LOW":
        tier = "LOW"
    elif age_frames > cfg.max_prop_high_age_frames or base.tier == "MEDIUM":
        tier = "MEDIUM"
    else:
        tier = "HIGH"

    return HomographyQuality(
        tier=tier,
        confidence=conf,
        inliers=base.inliers,
        rmse_m=base.rmse_m,
        x_span_m=base.x_span_m,
        y_span_m=base.y_span_m,
        hull_area_m2=base.hull_area_m2,
        hull_coverage_pct=base.hull_coverage_pct,
        calibration_age=age_frames,
        is_fresh=False,
        inlier_pitch_bounds=base.inlier_pitch_bounds,
        reason=f"propagated_age_{age_frames}",
    )


def projection_confidence_at_point(
    px: float,
    py: float,
    hq: HomographyQuality | None,
) -> float:
    """Compute point-level spatial confidence considering extrapolation beyond calibrated keypoint hull."""
    if hq is None or hq.tier == "INVALID":
        return 0.0
    conf = hq.confidence
    if hq.inlier_pitch_bounds is not None:
        xmin, ymin, xmax, ymax = hq.inlier_pitch_bounds
        # Extrapolation distance beyond calibrated keypoint bounding box
        dx_out = max(0.0, xmin - px, px - xmax)
        dy_out = max(0.0, ymin - py, py - ymax)
        # Penalize steep vertical extrapolation (primary cause of touchline y-drift)
        if dy_out > 16.0:
            conf *= max(0.25, 1.0 - 0.025 * (dy_out - 16.0))
        if dx_out > 22.0:
            conf *= max(0.35, 1.0 - 0.015 * (dx_out - 22.0))
    if hq.tier == "LOW":
        conf = min(conf, 0.40)
    return round(max(0.0, min(1.0, conf)), 3)


@dataclass
class SceneClassification:
    """Multi-signal camera/broadcast view classification."""

    scene_type: str  # WIDE_PITCH, ZOOMED_PITCH, CLOSE_UP, SCENE_CUT, INSUFFICIENT_PITCH, REPLAY_OR_OTHER
    projection_allowed: bool
    recalibration_allowed: bool
    confidence: float
    median_player_height_ratio: float
    max_player_height_ratio: float
    reason: str


class SceneClassifier:
    """Combines box scale, keypoint spread, homography tier, and CMC optical-flow signals."""

    def __init__(
        self,
        closeup_median_h_ratio: float = 0.28,
        closeup_max_h_ratio: float = 0.42,
        zoom_median_h_ratio: float = 0.145,
    ):
        self.closeup_median_h_ratio = closeup_median_h_ratio
        self.closeup_max_h_ratio = closeup_max_h_ratio
        self.zoom_median_h_ratio = zoom_median_h_ratio
        self._last_scene: str = "WIDE_PITCH"
        self._wide_recovery_streak: int = 0

    def classify(
        self,
        frame_h: int,
        player_bboxes: list[tuple[int, int, int, int]],
        valid_kp_count: int,
        homography_quality: HomographyQuality | None,
        is_camera_cut: bool,
        cmc_reliable: bool,
        cmc_feature_count: int,
    ) -> SceneClassification:
        """Classify current frame view and determine whether metric pitch projection is trustworthy."""
        h_ratios = [(y2 - y1) / max(1.0, float(frame_h)) for (_, y1, _, y2) in player_bboxes if y2 > y1]
        med_h = float(np.median(h_ratios)) if h_ratios else 0.0
        max_h = float(max(h_ratios)) if h_ratios else 0.0
        n_boxes = len(h_ratios)
        h_tier = homography_quality.tier if homography_quality is not None else "INVALID"

        # 1. Explicit scene cut
        if is_camera_cut:
            self._last_scene = "SCENE_CUT"
            self._wide_recovery_streak = 0
            return SceneClassification(
                scene_type="SCENE_CUT",
                projection_allowed=(h_tier in ("HIGH", "MEDIUM") and homography_quality.is_fresh),
                recalibration_allowed=True,
                confidence=0.92,
                median_player_height_ratio=round(med_h, 3),
                max_player_height_ratio=round(max_h, 3),
                reason="cmc_scene_cut_detected",
            )

        # 2. Close-up player view: oversized player crops relative to frame + few/no wide pitch landmarks
        is_closeup = (
            (n_boxes >= 1 and med_h >= self.closeup_median_h_ratio)
            or (1 <= n_boxes <= 6 and max_h >= self.closeup_max_h_ratio)
        )
        if is_closeup:
            self._last_scene = "CLOSE_UP"
            self._wide_recovery_streak = 0
            return SceneClassification(
                scene_type="CLOSE_UP",
                projection_allowed=False,
                recalibration_allowed=False,
                confidence=round(min(0.98, 0.68 + max(med_h, max_h * 0.7)), 3),
                median_player_height_ratio=round(med_h, 3),
                max_player_height_ratio=round(max_h, 3),
                reason=f"oversized_player_crops(med={med_h:.2f},max={max_h:.2f})",
            )

        # 2b. Tight close-up / cutaway with zero normal player boxes right after a scene cut
        if self._last_scene in ("SCENE_CUT", "CLOSE_UP", "REPLAY_OR_OTHER") and n_boxes == 0:
            self._wide_recovery_streak = 0
            return SceneClassification(
                scene_type="INSUFFICIENT_PITCH" if valid_kp_count >= 2 else "CLOSE_UP",
                projection_allowed=False,
                recalibration_allowed=False,
                confidence=0.80,
                median_player_height_ratio=0.0,
                max_player_height_ratio=0.0,
                reason="zero_player_boxes_post_cut",
            )

        # 3. Unrelated/replay with no pitch landmarks & weak/no optical flow
        if valid_kp_count <= 1 and h_tier == "INVALID" and not cmc_reliable and cmc_feature_count < 12:
            self._last_scene = "REPLAY_OR_OTHER"
            self._wide_recovery_streak = 0
            return SceneClassification(
                scene_type="REPLAY_OR_OTHER",
                projection_allowed=False,
                recalibration_allowed=False,
                confidence=0.75,
                median_player_height_ratio=round(med_h, 3),
                max_player_height_ratio=round(max_h, 3),
                reason="no_pitch_features_or_landmarks",
            )

        # 4. Insufficient visible pitch geometry (cannot project reliably)
        if h_tier == "INVALID":
            self._last_scene = "INSUFFICIENT_PITCH"
            self._wide_recovery_streak = 0
            return SceneClassification(
                scene_type="INSUFFICIENT_PITCH",
                projection_allowed=False,
                recalibration_allowed=True,
                confidence=0.80,
                median_player_height_ratio=round(med_h, 3),
                max_player_height_ratio=round(max_h, 3),
                reason=homography_quality.reason if homography_quality else "no_homography",
            )

        # 5. Normal tactical view: require brief hysteresis to recover out of close-up/cut
        candidate_scene = "ZOOMED_PITCH" if med_h >= self.zoom_median_h_ratio else "WIDE_PITCH"
        if self._last_scene in ("CLOSE_UP", "REPLAY_OR_OTHER") and self._wide_recovery_streak < 2:
            self._wide_recovery_streak += 1
            return SceneClassification(
                scene_type="CLOSE_UP" if self._last_scene == "CLOSE_UP" else candidate_scene,
                projection_allowed=False,
                recalibration_allowed=True,
                confidence=0.55,
                median_player_height_ratio=round(med_h, 3),
                max_player_height_ratio=round(max_h, 3),
                reason="post_closeup_stabilizing",
            )

        self._last_scene = candidate_scene
        self._wide_recovery_streak += 1
        proj_ok = h_tier in ("HIGH", "MEDIUM")
        return SceneClassification(
            scene_type=candidate_scene,
            projection_allowed=proj_ok,
            recalibration_allowed=True,
            confidence=homography_quality.confidence if homography_quality else 0.5,
            median_player_height_ratio=round(med_h, 3),
            max_player_height_ratio=round(max_h, 3),
            reason=f"{candidate_scene.lower()}_{h_tier.lower()}",
        )


class AttackDirectionEstimator:
    """Evidence-weighted estimator of Team A / Team B attacking directions with half-time shift awareness.

    Convention:
      +1 = attacks Left -> Right (increasing X toward 105m goal)
      -1 = attacks Right -> Left (decreasing X toward 0m goal)
       0 = UNKNOWN (insufficient evidence or low confidence)
    """

    def __init__(self, fps: float = 30.0, window_seconds: float = 45.0):
        self.fps = max(1.0, float(fps))
        maxlen = max(90, int(round(self.fps * window_seconds)))
        self._history: deque[tuple[int, float]] = deque(maxlen=maxlen)  # (frame_idx, dir_score in [-1, +1])
        self.team_a_dir: int = 0
        self.team_b_dir: int = 0
        self.confidence: float = 0.0
        self.evidence: str = "insufficient_observations"

    def update(
        self,
        frame_index: int,
        team_a_xs: list[float],
        team_b_xs: list[float],
        gk_points: list[tuple[float, float]] | None = None,
        ball_vx_mps: float | None = None,
    ) -> tuple[int, int, float, str]:
        """Accumulate team spatial separation & GK context to infer attacking direction cautiously."""
        score = 0.0
        cues = []

        if len(team_a_xs) >= 3 and len(team_b_xs) >= 3:
            mean_a = float(np.mean(team_a_xs))
            mean_b = float(np.mean(team_b_xs))
            diff = mean_b - mean_a  # positive => Team A is further left, Team B further right

            # Combine GK goal-end anchor when GK is clearly inside either penalty box
            gk_cue = 0.0
            if gk_points:
                for gx, gy in gk_points:
                    if 13.0 <= gy <= 55.0:
                        if gx <= 18.0:
                            # A GK defends left goal: closest team defends left -> attacks RIGHT (+1)
                            dist_a_to_gk = abs(float(np.percentile(team_a_xs, 15)) - gx)
                            dist_b_to_gk = abs(float(np.percentile(team_b_xs, 15)) - gx)
                            if dist_a_to_gk + 2.5 < dist_b_to_gk:
                                gk_cue += 0.65
                                cues.append(f"gk_left(x={gx:.1f})_near_A")
                            elif dist_b_to_gk + 2.5 < dist_a_to_gk:
                                gk_cue -= 0.65
                                cues.append(f"gk_left(x={gx:.1f})_near_B")
                        elif gx >= 87.0:
                            dist_a_to_gk = abs(float(np.percentile(team_a_xs, 85)) - gx)
                            dist_b_to_gk = abs(float(np.percentile(team_b_xs, 85)) - gx)
                            if dist_b_to_gk + 2.5 < dist_a_to_gk:
                                gk_cue += 0.65
                                cues.append(f"gk_right(x={gx:.1f})_near_B")
                            elif dist_a_to_gk + 2.5 < dist_b_to_gk:
                                gk_cue -= 0.65
                                cues.append(f"gk_right(x={gx:.1f})_near_A")

            # Positional centroid & backline ordering cue
            sep_cue = 0.0
            if abs(diff) >= 4.0:
                sep_cue = max(-0.6, min(0.6, diff / 22.0))
                cues.append(f"centroid_dx={diff:+.1f}m")
            elif len(team_a_xs) >= 4 and len(team_b_xs) >= 4:
                # Subtle backline order cue when attacking in one half (both teams pushed high)
                min_diff = float(np.percentile(team_b_xs, 20)) - float(np.percentile(team_a_xs, 20))
                if abs(min_diff) >= 3.5:
                    sep_cue = max(-0.35, min(0.35, min_diff / 20.0))
                    cues.append(f"backline_dx={min_diff:+.1f}m")

            score = max(-1.0, min(1.0, gk_cue + sep_cue))

        if abs(score) > 0.05:
            self._history.append((frame_index, score))

        min_samples = max(25, int(round(self.fps * 0.9)))
        if len(self._history) < min_samples:
            self.team_a_dir = 0
            self.team_b_dir = 0
            self.confidence = round(len(self._history) / float(min_samples) * 0.4, 3)
            self.evidence = f"warming_up({len(self._history)}/{min_samples}_wide_frames)"
            return self.team_a_dir, self.team_b_dir, self.confidence, self.evidence

        # Weight recent tail higher so half-time reversals adapt smoothly within ~10-15s
        scores = np.array([s for _, s in self._history], dtype=np.float32)
        recent_n = min(len(scores), max(30, int(round(self.fps * 5.0))))
        recent_mean = float(np.mean(scores[-recent_n:]))
        overall_mean = float(np.mean(scores))

        # Check for half-time flip: strong opposite recent signal vs earlier baseline
        if abs(recent_mean) >= 0.30 and (recent_mean * overall_mean < 0):
            active_score = recent_mean
        else:
            active_score = 0.65 * recent_mean + 0.35 * overall_mean

        conf = min(0.95, abs(active_score) * 1.45)
        if abs(active_score) >= 0.22 and conf >= 0.45:
            self.team_a_dir = 1 if active_score > 0 else -1
            self.team_b_dir = -self.team_a_dir
            self.confidence = round(conf, 3)
            dir_str = "L->R" if self.team_a_dir == 1 else "R->L"
            self.evidence = f"TeamA={dir_str} (score={active_score:+.2f}, {','.join(cues[:2]) or 'window'})"
        else:
            self.team_a_dir = 0
            self.team_b_dir = 0
            self.confidence = round(conf, 3)
            self.evidence = f"ambiguous_orientation(score={active_score:+.2f})"

        return self.team_a_dir, self.team_b_dir, self.confidence, self.evidence
