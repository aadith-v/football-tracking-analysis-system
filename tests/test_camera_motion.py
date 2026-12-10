"""Synthetic validation suite for CameraMotionEstimator 2.0 (Section 6)."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import cv2
import numpy as np
from camera_motion import CameraMotionEstimator, warp_point_3x3


def make_synthetic_pitch_frame(w: int = 1280, h: int = 720) -> np.ndarray:
    """Create a rich synthetic textured pitch image (grass stripes, lines, circles, corners)."""
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[:] = (34, 118, 38)
    # Alternating grass mowing stripes
    for sx in range(0, w, 80):
        if (sx // 80) % 2 == 0:
            img[:, sx:sx + 80] = (40, 130, 44)
    # Field lines and landmarks inside static pitch region
    cv2.rectangle(img, (80, 160), (w - 80, h - 60), (235, 235, 235), 3)
    cv2.line(img, (w // 2, 160), (w // 2, h - 60), (235, 235, 235), 3)
    cv2.circle(img, (w // 2, h // 2 + 40), 90, (235, 235, 235), 3)
    cv2.rectangle(img, (80, 260), (260, 560), (235, 235, 235), 3)
    cv2.rectangle(img, (w - 260, 260), (w - 80, 560), (235, 235, 235), 3)
    # Deterministic grass texture dots so corners are well-distributed across the pitch
    rng = np.random.default_rng(123)
    for _ in range(300):
        px = int(rng.integers(40, w - 40))
        py = int(rng.integers(155, h - 35))
        col = (int(rng.integers(20, 70)), int(rng.integers(90, 160)), int(rng.integers(20, 70)))
        cv2.circle(img, (px, py), int(rng.integers(2, 5)), col, -1)
    return img


def run_synthetic_case(name: str, frame1: np.ndarray, frame2: np.ndarray, pt1: tuple[float, float], expected_pt2: tuple[float, float], boxes2=None, tol_px: float = 1.0):
    est = CameraMotionEstimator(work_width=640)
    est.estimate(frame1)
    res = est.estimate(frame2, dynamic_boxes=boxes2)
    warped = warp_point_3x3(res.transform_3x3, pt1)
    err = float(np.hypot(warped[0] - expected_pt2[0], warped[1] - expected_pt2[1]))
    status = "PASS" if (res.reliable and err <= tol_px) else "FAIL"
    print(
        f"[{status}] {name:38s} | warped=({warped[0]:.2f}, {warped[1]:.2f}) "
        f"expected=({expected_pt2[0]:.2f}, {expected_pt2[1]:.2f}) | err={err:.3f}px "
        f"| inliers={res.inlier_count}/{res.feature_count} | conf={res.confidence:.2f}"
    )
    assert res.reliable and err <= tol_px, f"Failed {name}: err={err:.3f}px"


def main():
    w, h = 1280, 720
    base = make_synthetic_pitch_frame(w, h)
    # Use a wider canvas and crop so shifting/zooming introduces zero black border artifacts
    big = make_synthetic_pitch_frame(w + 200, h + 200)
    f1 = big[100:100 + h, 100:100 + w].copy()
    static_pt = (640.0, 400.0)

    # 1. Camera moves RIGHT by +30 px -> static object shifts LEFT by -30 px in f2
    f2_right = big[100:100 + h, 130:130 + w].copy()
    run_synthetic_case("1. Camera moves RIGHT (+30px)", f1, f2_right, static_pt, (610.0, 400.0))

    # 2. Camera moves LEFT by -30 px -> static object shifts RIGHT by +30 px in f2
    f2_left = big[100:100 + h, 70:70 + w].copy()
    run_synthetic_case("2. Camera moves LEFT (-30px)", f1, f2_left, static_pt, (670.0, 400.0))

    # 3a. Camera moves DOWN by +24 px -> static object shifts UP by -24 px in f2
    f2_down = big[124:124 + h, 100:100 + w].copy()
    run_synthetic_case("3a. Camera moves DOWN (+24px)", f1, f2_down, static_pt, (640.0, 376.0))

    # 3b. Camera moves UP by -24 px -> static object shifts DOWN by +24 px in f2
    f2_up = big[76:76 + h, 100:100 + w].copy()
    run_synthetic_case("3b. Camera moves UP (-24px)", f1, f2_up, static_pt, (640.0, 424.0))

    # 4a. Camera zooms IN by 1.08x around center (640, 360) -> static point moves away from center
    M_zin = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), 0.0, 1.08)
    f2_zin = cv2.warpAffine(f1, M_zin, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    exp_zin = (w * 0.5 + (static_pt[0] - w * 0.5) * 1.08, h * 0.5 + (static_pt[1] - h * 0.5) * 1.08)
    run_synthetic_case("4a. Camera zooms IN (1.08x)", f1, f2_zin, static_pt, exp_zin)

    # 4b. Camera zooms OUT by 0.92x around center (640, 360)
    M_zout = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), 0.0, 0.92)
    f2_zout = cv2.warpAffine(f1, M_zout, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    exp_zout = (w * 0.5 + (static_pt[0] - w * 0.5) * 0.92, h * 0.5 + (static_pt[1] - h * 0.5) * 0.92)
    run_synthetic_case("4b. Camera zooms OUT (0.92x)", f1, f2_zout, static_pt, exp_zout)

    # 5. Moving object (huge moving player/ball box) with stationary camera
    f1_stat = f1.copy()
    f2_stat = f1.copy()
    cv2.rectangle(f1_stat, (450, 320), (540, 480), (255, 255, 255), -1)
    cv2.rectangle(f2_stat, (560, 320), (650, 480), (255, 255, 255), -1)
    run_synthetic_case(
        "5. Moving object, stationary cam",
        f1_stat,
        f2_stat,
        static_pt,
        static_pt,
        boxes2=[(560, 320, 650, 480)],
    )

    # 6. Camera rotation (+2.0 deg) + pan
    M_rot = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), 2.0, 1.0)
    f2_rot = cv2.warpAffine(f1, M_rot, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    exp_rot = tuple((M_rot @ np.array([static_pt[0], static_pt[1], 1.0])).tolist())
    run_synthetic_case("6. Camera rotation (+2.0 deg)", f1, f2_rot, static_pt, exp_rot)

    # 7. Broadcast cut (completely unrelated scene)
    est = CameraMotionEstimator(work_width=640)
    est.estimate(f1)
    unrelated = np.full((h, w, 3), (180, 40, 40), dtype=np.uint8)
    cv2.putText(unrelated, "REPLAY CUT", (300, 360), cv2.FONT_HERSHEY_SIMPLEX, 3.0, (255, 255, 255), 6)
    res_cut = est.estimate(unrelated)
    print(
        f"[{'PASS' if res_cut.is_camera_cut and not res_cut.reliable else 'FAIL'}] "
        f"7. Broadcast camera cut detection      | is_cut={res_cut.is_camera_cut} reliable={res_cut.reliable} inliers={res_cut.inlier_count}"
    )
    assert res_cut.is_camera_cut and not res_cut.reliable


if __name__ == "__main__":
    main()
