"""Robust Camera Motion Compensation 2.0 for Football Broadcast Footage.

Combines:
1. Dynamic-region-masked pyramidal Lucas-Kanade optical flow + forward-backward check + RANSAC Affine2D.
2. Pitch-homography frame-to-frame derivation (H_curr^-1 @ H_prev) when consecutive landmark calibrations are valid.
3. Explicit reliability gating, camera-cut detection, and confidence reporting.
"""

from dataclasses import dataclass
import math
import time
import cv2
import numpy as np


@dataclass
class CameraMotionResult:
    """Result of frame-to-frame camera motion estimation (prev_img -> curr_img)."""

    transform_3x3: np.ndarray
    source: str  # "homography", "lk_affine", or "none"
    reliable: bool
    is_camera_cut: bool
    confidence: float
    feature_count: int
    inlier_count: int
    reproj_error_px: float
    translation_px: tuple[float, float]
    scale_factor: float
    rotation_deg: float
    latency_ms: float


def warp_point_3x3(M: np.ndarray, pt: tuple[float, float]) -> tuple[float, float]:
    """Warp a single 2D point (x, y) using a 3x3 homography/affine matrix."""
    x, y = pt
    nx = M[0, 0] * x + M[0, 1] * y + M[0, 2]
    ny = M[1, 0] * x + M[1, 1] * y + M[1, 2]
    nw = M[2, 0] * x + M[2, 1] * y + M[2, 2]
    if abs(nw) < 1e-8:
        return x, y
    return float(nx / nw), float(ny / nw)


def warp_points_3x3(M: np.ndarray, pts: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Warp a list of integer (x, y) points in one vectorized matrix multiply."""
    if not pts:
        return []
    arr = np.asarray(pts, dtype=np.float64)
    ones = np.ones((arr.shape[0], 1), dtype=np.float64)
    hom = np.hstack([arr, ones]) @ M.T
    w = hom[:, 2:3]
    w = np.where(np.abs(w) < 1e-8, 1.0, w)
    xy = hom[:, :2] / w
    return [(int(round(px)), int(round(py))) for px, py in xy]


class CameraMotionEstimator:
    """Estimates 2D camera motion (pan, zoom, rotation, perspective) on football footage."""

    def __init__(
        self,
        work_width: int = 640,
        max_corners: int = 180,
        min_inliers: int = 8,
        ransac_thresh_px: float = 2.0,
        fb_thresh_px: float = 1.8,
        top_ignore_ratio: float = 0.18,
        bottom_ignore_ratio: float = 0.04,
        box_pad_px: int = 14,
    ):
        self.work_width = max(320, int(work_width))
        self.max_corners = max_corners
        self.min_inliers = min_inliers
        self.ransac_thresh_px = ransac_thresh_px
        self.fb_thresh_px = fb_thresh_px
        self.top_ignore_ratio = top_ignore_ratio
        self.bottom_ignore_ratio = bottom_ignore_ratio
        self.box_pad_px = box_pad_px

        self._prev_gray: np.ndarray | None = None
        self._prev_mask: np.ndarray | None = None
        self._pitch_ref_gray: np.ndarray | None = None
        self.last_mad: float = 0.0

    def reset(self):
        """Reset temporal state (e.g., on camera cut or new video)."""
        self._prev_gray = None
        self._prev_mask = None
        self._pitch_ref_gray = None
        self.last_mad = 0.0

    def _build_static_mask(
        self,
        work_w: int,
        work_h: int,
        full_w: int,
        full_h: int,
        dynamic_boxes: list[tuple[int, int, int, int]] | None,
    ) -> np.ndarray:
        """Build uint8 mask (255 = static pitch/background, 0 = dynamic players/ball/scoreboard)."""
        mask = np.zeros((work_h, work_w), dtype=np.uint8)
        y_top = int(round(work_h * self.top_ignore_ratio))
        y_bot = int(round(work_h * (1.0 - self.bottom_ignore_ratio)))
        x_left = int(round(work_w * 0.015))
        x_right = int(round(work_w * 0.985))
        mask[y_top:y_bot, x_left:x_right] = 255

        if dynamic_boxes:
            sx = work_w / full_w
            sy = work_h / full_h
            pad_x = max(2, int(round(self.box_pad_px * sx)))
            pad_y = max(2, int(round(self.box_pad_px * sy)))
            for x1, y1, x2, y2 in dynamic_boxes:
                wx1 = max(0, int(x1 * sx) - pad_x)
                wy1 = max(0, int(y1 * sy) - pad_y)
                wx2 = min(work_w, int(x2 * sx) + pad_x)
                wy2 = min(work_h, int(y2 * sy) + pad_y)
                if wx2 > wx1 and wy2 > wy1:
                    mask[wy1:wy2, wx1:wx2] = 0
        return mask

    def _decompose_3x3(
        self, M: np.ndarray, full_w: int, full_h: int
    ) -> tuple[tuple[float, float], float, float]:
        """Extract center translation (px), zoom scale factor, and rotation (deg)."""
        cx, cy = full_w * 0.5, full_h * 0.5
        nx, ny = warp_point_3x3(M, (cx, cy))
        tx, ty = nx - cx, ny - cy

        A = M[:2, :2]
        det = float(np.linalg.det(A))
        scale = math.sqrt(abs(det)) if det > 1e-8 else 0.0
        rot_deg = math.degrees(math.atan2(float(M[1, 0]), float(M[0, 0])))
        return (tx, ty), scale, rot_deg

    def estimate(
        self,
        frame_bgr: np.ndarray,
        dynamic_boxes: list[tuple[int, int, int, int]] | None = None,
        H_prev: np.ndarray | None = None,
        H_curr: np.ndarray | None = None,
        homography_fresh: bool = False,
    ) -> CameraMotionResult:
        """Estimate prev_frame -> curr_frame camera transformation matrix M (3x3).

        Combines dynamic-masked Lucas-Kanade + RANSAC Affine2D with projective
        pitch-homography derivation (inv(H_curr) @ H_prev) when both calibrations are reliable.
        """
        t0 = time.perf_counter()
        full_h, full_w = frame_bgr.shape[:2]
        work_w = min(self.work_width, full_w)
        work_h = max(64, int(round(full_h * (work_w / full_w))))
        scale_x = full_w / work_w
        scale_y = full_h / work_h

        if work_w == full_w:
            curr_gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        else:
            resized = cv2.resize(frame_bgr, (work_w, work_h), interpolation=cv2.INTER_LINEAR)
            curr_gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)

        curr_mask = self._build_static_mask(work_w, work_h, full_w, full_h, dynamic_boxes)

        if self._pitch_ref_gray is None:
            self.last_mad = 255.0
        else:
            self.last_mad = float(cv2.absdiff(curr_gray, self._pitch_ref_gray).mean())

        eye3 = np.eye(3, dtype=np.float64)
        if self._prev_gray is None:
            self._prev_gray = curr_gray
            self._prev_mask = curr_mask
            return CameraMotionResult(
                transform_3x3=eye3,
                source="none",
                reliable=False,
                is_camera_cut=False,
                confidence=0.0,
                feature_count=0,
                inlier_count=0,
                reproj_error_px=0.0,
                translation_px=(0.0, 0.0),
                scale_factor=1.0,
                rotation_deg=0.0,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )

        # 1. Masked Lucas-Kanade sparse optical flow + Forward-Backward check + RANSAC
        pts0 = cv2.goodFeaturesToTrack(
            self._prev_gray,
            maxCorners=self.max_corners,
            qualityLevel=0.01,
            minDistance=14,
            mask=self._prev_mask,
        )
        if pts0 is None or len(pts0) < 25:
            # Relax threshold slightly for smooth grassy frames
            pts0 = cv2.goodFeaturesToTrack(
                self._prev_gray,
                maxCorners=self.max_corners,
                qualityLevel=0.004,
                minDistance=12,
                mask=self._prev_mask,
            )

        M_lk = None
        feat_count = 0
        inlier_count = 0
        reproj_err = 999.0
        lk_reliable = False

        if pts0 is not None and len(pts0) >= self.min_inliers:
            pts1, st1, _ = cv2.calcOpticalFlowPyrLK(
                self._prev_gray,
                curr_gray,
                pts0,
                None,
                winSize=(19, 19),
                maxLevel=3,
                criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 25, 0.01),
            )
            pts0_back, st2, _ = cv2.calcOpticalFlowPyrLK(
                curr_gray,
                self._prev_gray,
                pts1,
                None,
                winSize=(19, 19),
                maxLevel=3,
                criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 25, 0.01),
            )

            valid = (st1.ravel() == 1) & (st2.ravel() == 1)
            fb_err = np.linalg.norm(
                pts0.reshape(-1, 2) - pts0_back.reshape(-1, 2), axis=1
            )
            valid &= fb_err <= self.fb_thresh_px

            # Also reject points that landed inside a current frame dynamic box (player/ball)
            if np.any(valid):
                p1_valid = pts1.reshape(-1, 2)
                ix = np.clip(np.round(p1_valid[:, 0]).astype(int), 0, work_w - 1)
                iy = np.clip(np.round(p1_valid[:, 1]).astype(int), 0, work_h - 1)
                valid &= curr_mask[iy, ix] > 0

            good0 = pts0.reshape(-1, 2)[valid]
            good1 = pts1.reshape(-1, 2)[valid]
            feat_count = len(good0)

            if feat_count >= self.min_inliers:
                M_aff, inl_mask = cv2.estimateAffine2D(
                    good0,
                    good1,
                    method=cv2.RANSAC,
                    ransacReprojThreshold=self.ransac_thresh_px,
                    maxIters=1500,
                    confidence=0.995,
                )
                if M_aff is not None and inl_mask is not None:
                    inl_b = inl_mask.ravel().astype(bool)
                    inlier_count = int(inl_b.sum())
                    if inlier_count >= self.min_inliers:
                        pred = (good0[inl_b] @ M_aff[:, :2].T) + M_aff[:, 2]
                        reproj_err = float(
                            np.mean(np.linalg.norm(pred - good1[inl_b], axis=1))
                        )
                        # Lift work-resolution affine into full-resolution 3x3 matrix
                        M_work = np.eye(3, dtype=np.float64)
                        M_work[:2, :] = M_aff
                        S = np.diag([scale_x, scale_y, 1.0])
                        S_inv = np.diag([1.0 / scale_x, 1.0 / scale_y, 1.0])
                        M_lk = S @ M_work @ S_inv

                        tx_ty, sc, _ = self._decompose_3x3(M_lk, full_w, full_h)
                        inlier_ratio = inlier_count / max(1, feat_count)
                        if (
                            0.85 <= sc <= 1.18
                            and reproj_err <= 2.5
                            and (feat_count < 16 or inlier_ratio >= 0.30)
                            and abs(tx_ty[0]) <= full_w * 0.22
                            and abs(tx_ty[1]) <= full_h * 0.25
                        ):
                            lk_reliable = True

        # 2. Check projective pitch-homography derivation: M_hom = inv(H_curr) @ H_prev
        M_final = None
        source = "none"
        reliable = False
        is_cut = not lk_reliable and self.last_mad > 32.0

        if (
            homography_fresh
            and H_prev is not None
            and H_curr is not None
            and not is_cut
        ):
            try:
                H_curr_inv = np.linalg.inv(H_curr)
                M_hom = H_curr_inv @ H_prev
                if abs(float(M_hom[2, 2])) > 1e-8:
                    M_hom = M_hom / M_hom[2, 2]
                    tx_h, sc_h, _ = self._decompose_3x3(M_hom, full_w, full_h)
                    hom_sane = (
                        0.85 <= sc_h <= 1.18
                        and abs(tx_h[0]) <= full_w * 0.22
                        and abs(tx_h[1]) <= full_h * 0.25
                    )
                    if hom_sane:
                        # Cross-check against LK when both are available
                        if lk_reliable and M_lk is not None:
                            tx_lk, _, _ = self._decompose_3x3(M_lk, full_w, full_h)
                            discrepancy = math.hypot(tx_h[0] - tx_lk[0], tx_h[1] - tx_lk[1])
                            if discrepancy <= max(25.0, full_w * 0.015):
                                M_final = M_hom
                                source = "homography"
                                reliable = True
                        else:
                            M_final = M_hom
                            source = "homography"
                            reliable = True
            except np.linalg.LinAlgError:
                pass

        if not reliable and lk_reliable and M_lk is not None:
            M_final = M_lk
            source = "lk_affine"
            reliable = True

        if M_final is None:
            M_final = eye3
            # Distinguish sudden broadcast cut from low-texture momentary uncertainty
            if inlier_count < max(6, self.min_inliers) and (
                feat_count < self.min_inliers or self.last_mad > 28.0
            ):
                is_cut = True

        tx_ty, sc, rot_deg = self._decompose_3x3(M_final, full_w, full_h)
        if reliable:
            inlier_score = min(1.0, inlier_count / 60.0)
            err_score = max(0.0, 1.0 - reproj_err / 2.5)
            conf = 0.65 * inlier_score + 0.35 * err_score
            if source == "homography":
                conf = max(conf, 0.85)
        else:
            conf = 0.0

        self._prev_gray = curr_gray
        self._prev_mask = curr_mask

        return CameraMotionResult(
            transform_3x3=M_final,
            source=source,
            reliable=reliable,
            is_camera_cut=is_cut,
            confidence=round(float(conf), 3),
            feature_count=feat_count,
            inlier_count=inlier_count,
            reproj_error_px=round(float(reproj_err), 3) if reproj_err < 900 else 0.0,
            translation_px=(round(tx_ty[0], 2), round(tx_ty[1], 2)),
            scale_factor=round(float(sc), 4),
            rotation_deg=round(float(rot_deg), 3),
            latency_ms=(time.perf_counter() - t0) * 1000.0,
        )

    def update_pitch_reference(self, frame_bgr: np.ndarray):
        """Update grayscale reference after pitch keypoint detection runs."""
        full_h, full_w = frame_bgr.shape[:2]
        work_w = min(self.work_width, full_w)
        work_h = max(64, int(round(full_h * (work_w / full_w))))
        if work_w == full_w:
            self._pitch_ref_gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        else:
            resized = cv2.resize(frame_bgr, (work_w, work_h), interpolation=cv2.INTER_LINEAR)
            self._pitch_ref_gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
